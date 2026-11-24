"""E21 add-on (zero training): noise-augmented single network B-A entering the frozen member pool.

Pools (seed s, same-seed B-A):  D-M+B-A (5 + 1 members), D-S+B-A (5 + 1 members);
controls D-M, D-S, B-A alone.  Weight spaces W0 (simplex) and W1 (weights >= 0, sum <= 1; null
member free), solved on the full calibration role of each condition and evaluated on the test
role -- exactly the e21_ladder.fit_eval / orig moment files (members share one moment matrix, so no
re-computation from predictions is needed).  Conditions: N, O1-M, O1-H on both platforms; sim also
O1-L and O2-B.  Seeds 0-4.

Output <res>/e21_pool_aug.csv, one row per (pool, space, cond): test nMSE mean, seed sd, 95% CI
(cluster bootstrap over training seed x test unit), mean weight of B-A, mean null weight, and paired
differences (pool - reference) with 95% cluster-bootstrap intervals for the references
  DM_W1    D-M alone, W1            BA_W1    B-A alone, W1
  BA_same  B-A alone, same space    base_W1  the pool's own clean base (D-M or D-S) alone, W1
(reference = a negative difference means the pool is better).

python e21_pool_aug.py --platform sim --res ../results/sim [--boot 1000]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import MomFile, cboot, member_blocks
from e21_ladder import fit_eval, stack_units

COND = {"sim": [("N", "N"), ("O1-M", "O1_0.7"), ("O1-H", "O1_1.0"), ("O1-L", "O1_0.35"), ("O2-B", "O2B_0.7")],
        "sarcos": [("N", "N"), ("O1-M", "O1_0.5"), ("O1-H", "O1_0.7")]}
SPACES = ["W0", "W1"]
POOLS = ["D-M+B-A", "D-S+B-A", "D-M", "D-S", "B-A"]
BASE = {"D-M+B-A": "D-M", "D-S+B-A": "D-S", "D-M": "D-M", "D-S": "D-S", "B-A": "B-A"}


def pool_members(platform, seed):
    B = member_blocks(platform, seed, "core")
    return {"D-M+B-A": B["dm"] + B["ba"], "D-S+B-A": B["ds"] + B["ba"], "D-M": B["dm"], "D-S": B["ds"], "B-A": B["ba"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rows, units = [], {}
    for lab, fl in COND[args.platform]:
        Fc = MomFile(os.path.join(args.res, "orig", f"moments_cal_{fl}.npz"))
        Ft = MomFile(os.path.join(args.res, "orig", f"moments_test_{fl}.npz"))
        for seed in seeds:
            for pool, mids in pool_members(args.platform, seed).items():
                assert Fc.has_members(seed, mids) and Ft.has_members(seed, mids), (pool, seed)
                cal, test = Fc.sel(seed, mids), Ft.sel(seed, mids)
                for sp in SPACES:
                    r, ur, nu = fit_eval(sp, cal, test, units=True)
                    w = np.array(json.loads(r["weights"]))
                    r.update({"cond": lab, "seed": seed, "pool": pool, "space": sp, "n_members": len(mids),
                              "w_ba": float(w[-1]) if "B-A" in pool else float("nan"),
                              "w_clean": float(w[:-1].sum()) if "+" in pool else float("nan")})
                    rows.append(r)
                    units[(lab, pool, sp, seed)] = (ur, nu)
        print("cond", lab, "done", flush=True)
    df = pd.DataFrame(rows)
    df.drop(columns=["weights"]).to_csv(os.path.join(args.res, "e21_pool_aug_seeds.csv"), index=False)

    def diff(lab, a, b):
        st = stack_units(units, [(1.0, (lab,) + a), (-1.0, (lab,) + b)], seeds)
        return cboot(st[0], st[1], {"seed": st[2], "unit": st[3]}, n_boot=args.boot, seed=1)

    out = []
    for lab, _ in COND[args.platform]:
        for pool in POOLS:
            for sp in SPACES:
                sub = df[(df.cond == lab) & (df.pool == pool) & (df.space == sp)]
                st = stack_units(units, [(1.0, (lab, pool, sp))], seeds)
                pt, lo, hi = cboot(st[0], st[1], {"seed": st[2], "unit": st[3]}, n_boot=args.boot)
                rec = {"platform": args.platform, "pool": pool, "space": sp, "cond": lab, "n_seeds": len(sub),
                       "n_members": int(sub.n_members.iloc[0]), "nmse_mean": sub.nmse.mean(), "seed_sd": sub.nmse.std(ddof=1),
                       "ci_lo": lo, "ci_hi": hi, "w_ba_mean": sub.w_ba.mean(), "w_ba_sd": sub.w_ba.std(ddof=1),
                       "w_clean_mean": sub.w_clean.mean(), "null_weight_mean": sub.null_weight.mean(),
                       "n_exec_mean": sub.n_exec.mean(), "beta": sub.beta.mean(), "nu2": sub.nu2.mean()}
                refs = {"DM_W1": ("D-M", "W1"), "BA_W1": ("B-A", "W1"), "BA_same": ("B-A", sp), "base_W1": (BASE[pool], "W1")}
                for k, (rp, rs) in refs.items():
                    if (rp, rs) == (pool, sp):
                        d, l, h = 0.0, 0.0, 0.0
                    else:
                        d, l, h = diff(lab, (pool, sp), (rp, rs))
                    rec[f"diff_{k}"], rec[f"diff_{k}_lo"], rec[f"diff_{k}_hi"] = d, l, h
                out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(args.res, "e21_pool_aug.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(res[["pool", "space", "cond", "nmse_mean", "seed_sd", "w_ba_mean", "null_weight_mean", "diff_DM_W1", "diff_DM_W1_lo", "diff_DM_W1_hi"]].round(4).to_string())


if __name__ == "__main__":
    main()
