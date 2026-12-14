"""E33: seed-balanced D-M ensembles from the 25 trained D-M members (no training).

Members dm_<surr>_s<k> (surr in the fixed order atan, sigmoid, ste, triangular, sre; k = 0..4,
torch seed k). Ensembles:
  orig_s   the original D-M groups (every surrogate with seed s)
  latin_r  Latin square of the plan (E33.1): surrogate j gets seed (r + j) mod 5
  ref      same surrogate, seeds 0-4: dm_sigmoid_s0..4 (arm), dm_triangular_s0..4 (SARCOS)
  ds_s     the original D-S groups (ds_<strong>_s<s>_m0..4, seeds 1000+10s+i)
  perm_p   all 5! = 120 assignments of distinct seeds to the five surrogates
Every ensemble is fitted with the locked procedure (e31_rules.py: W0, Wc, W1) on the full
calibration role and evaluated on the test units; moments from e32_dump_cross.py (stored
predictions, original noise). All ensembles use the same 25 (+25 D-S) frozen models, so the
120 permutations are a descriptive sensitivity of a fixed model library, not independent
training runs; intervals resample test units only (10,000, seed 33001).

python e33_seedbal.py --platform sim --res ../results/sim
Outputs: e33_groups.csv (one row per ensemble), e33_summary.csv, e33_perm.csv
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import SURR, STRONG  # noqa: E402
from e31_rules import RULES, Boot, fit_eval, fit_row, mom_from_cross  # noqa: E402

LATIN = [[(r + j) % 5 for j in range(5)] for r in range(5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot_seed", type=int, default=33001)
    args = ap.parse_args()
    t0 = time.time()
    P = args.platform
    st = STRONG[P]
    labs = {"sim": {"O1-M": "O1_0.7", "O1-H": "O1_1.0", "N": "N"},
            "sarcos": {"O1-M": "O1_0.5", "O1-H": "O1_0.7", "N": "N"}}[P]
    ens = {}
    for s in range(5):
        ens[f"orig_s{s}"] = ("orig", [f"dm_{x}_s{s}" for x in SURR])
        ens[f"ds_s{s}"] = ("ds", [f"ds_{st}_s{s}_m{i}" for i in range(5)])
    for r, row in enumerate(LATIN):
        ens[f"latin_r{r}"] = ("latin", [f"dm_{x}_s{k}" for x, k in zip(SURR, row)])
    ens["ref"] = ("ref", [f"dm_{st}_s{k}" for k in range(5)])
    for perm in itertools.permutations(range(5)):
        ens["perm_" + "".join(map(str, perm))] = ("perm", [f"dm_{x}_s{k}" for x, k in zip(SURR, perm)])
    rows, summ, prow = [], [], []
    for lab, flab in labs.items():
        zc = dict(np.load(os.path.join(args.res, "e32_cross", f"cross_cal_{flab}.npz")))
        zt = dict(np.load(os.path.join(args.res, "e32_cross", f"cross_test_{flab}.npz")))
        U, n_ref = {}, None
        for name, (kind, names) in ens.items():
            fit, ur, n = fit_eval(mom_from_cross(zc, names), mom_from_cross(zt, names))
            n_ref = n if n_ref is None else n_ref
            U[name] = ur
            rec = {"platform": P, "cond": lab, "ensemble": name, "kind": kind, "members": json.dumps(names), **fit_row(fit)}
            for r in RULES:
                rec[f"R_{r}"] = float(np.sum(ur[r] * n) / n.sum())
            rec["A"], rec["B"] = rec["R_W0"] - rec["R_Wc"], rec["R_Wc"] - rec["R_W1"]
            if kind in ("orig", "latin", "perm"):
                rec["w_ste_W0"], rec["w_ste_W1"] = float(fit["u"][2]), float(fit["v"][2])
            rows.append(rec)
        boot = Boot(1, n_ref, B=args.boot, seed=args.boot_seed)      # test units only
        mean_of = lambda pre, r: np.mean([U[k][r] for k in U if k.startswith(pre)], axis=0)
        sets = {"DM_orig": "orig_s", "DM_latin": "latin_r", "DS": "ds_s"}
        G = {g: {r: mean_of(pre, r) for r in RULES} for g, pre in sets.items()}
        G["REF"] = {r: U["ref"][r] for r in RULES}

        def add(q, x, note=""):
            X = x[None, :]
            lo, hi = np.percentile(boot.means(X), [2.5, 97.5])
            summ.append({"platform": P, "cond": lab, "quantity": q, "point": boot.point(X), "ci_lo": lo, "ci_hi": hi,
                         "ci_type": "test units only (fixed model library)", "note": note})
        for r in RULES:
            for g in G:
                add(f"R_{g}_{r}", G[g][r])
            for g in ("DM_orig", "DM_latin", "REF"):
                add(f"Delta_{r}[DS-{g}]", G["DS"][r] - G[g][r])
            add(f"R_{r}[DM_latin-DM_orig]", G["DM_latin"][r] - G["DM_orig"][r])
            add(f"R_{r}[REF-DM_orig]", G["REF"][r] - G["DM_orig"][r])
            add(f"R_{r}[REF-DM_latin]", G["REF"][r] - G["DM_latin"][r])
            add(f"R_{r}[REF-DS]", G["REF"][r] - G["DS"][r])
        for g in ("DM_orig", "DM_latin", "REF"):
            Ad, Bd = G[g]["W0"] - G[g]["Wc"], G[g]["Wc"] - G[g]["W1"]
            As, Bs = G["DS"]["W0"] - G["DS"]["Wc"], G["DS"]["Wc"] - G["DS"]["W1"]
            add(f"G_c[DS-{g}]", As - Ad)
            add(f"G_w[DS-{g}]", Bs - Bd)
        # the 120 assignments: descriptive distribution
        df = pd.DataFrame([r for r in rows if r["cond"] == lab])
        ds_mean = {r: df[df.kind == "ds"][f"R_{r}"].mean() for r in RULES}
        pm = df[df.kind == "perm"]
        orig_mean = {r: df[df.kind == "orig"][f"R_{r}"].mean() for r in RULES}
        for r in RULES:
            for q, vals in ((f"R_{r}", pm[f"R_{r}"].values), (f"Delta_{r}[DS-perm]", ds_mean[r] - pm[f"R_{r}"].values)):
                prow.append({"platform": P, "cond": lab, "quantity": q, "n": len(vals), "median": float(np.median(vals)),
                             "min": float(np.min(vals)), "max": float(np.max(vals)), "q10": float(np.quantile(vals, 0.1)),
                             "q90": float(np.quantile(vals, 0.9)), "mean": float(np.mean(vals)),
                             "frac_pos": float(np.mean(vals > 0)),
                             "orig_DM_mean": orig_mean[r] if q.startswith("R_") else ds_mean[r] - orig_mean[r],
                             "latin_mean": float(df[df.kind == "latin"][f"R_{r}"].mean()) if q.startswith("R_")
                             else ds_mean[r] - float(df[df.kind == "latin"][f"R_{r}"].mean())})
        print(f"{P} {lab} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.res, "e33_groups.csv"), index=False)
    sm = pd.DataFrame(summ)
    sm["n_boot"], sm["boot_seed"] = args.boot, args.boot_seed
    sm.to_csv(os.path.join(args.res, "e33_summary.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(args.res, "e33_perm.csv"), index=False)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
