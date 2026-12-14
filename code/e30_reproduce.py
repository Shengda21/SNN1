"""E30: reproduction of the W0 / W1 / W5 risks and margins, data inventory, isolation check.

Run after e31_decomp.py, e32_dump_cross.py (with --perm_test_seed).
 1. reproduction: per-seed W0/W1/W5 test nMSE recomputed by e31_decomp.py (results/<p>/e31_seeds.csv)
    against E21 (results/<p>/e21_ladder_seeds.csv) and the plan's 4-decimal table; the original
    1,000-replicate shared-index bootstrap (e21_ladder.boot_samples, seed 1) is re-run on the
    recomputed per-unit losses and compared with results/<p>/e21_attribution.csv.
 2. inventory: rows / trajectories / units of every role, split_manifest.json, noise channels and
    standard deviation of the injected noise per condition (apply_condition), noise seeds;
    unit index (one row per role x condition x unit) and member index (train seed, sha256 of
    model.pt) -> e30_unit_index.csv, e30_member_index.csv
 3. isolation (30.5): the test labels are permuted across rows (e32_dump_cross --perm_test_seed
    30005) and the fit stage is re-run for every D-S / D-M group (E31), every E32 cell and every
    E33 ensemble at O1-M and O1-H; W0 / Wc / W1 weights, c and the null weight must be bitwise equal.
python e30_reproduce.py --platform sim --res ../results/sim --data_dir ../data_sim --runs ../runs25/sim
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import SURR, STRONG, FROZEN_LEVELS, unit_layout  # noqa: E402
from e21_ladder import boot_samples  # noqa: E402
from e31_rules import fit_eval, mom_from_cross  # noqa: E402
from e32_dump_cross import load_data, member_list  # noqa: E402
from e33_seedbal import LATIN  # noqa: E402

PLAN_RISK = {"sim": {"D-S": (0.3758, 0.3281, 0.2528), "D-M": (0.3548, 0.3281, 0.2551)},
             "sarcos": {"D-S": (0.2898, 0.2695, 0.2043), "D-M": (0.2519, 0.2441, 0.2019)}}
PLAN_DELTA = {("sim", "O1-M"): (0.0210, 0.0000, -0.0023), ("sim", "O1-H"): (0.0925, 0.0055, -0.0019),
              ("sarcos", "O1-M"): (0.0379, 0.0254, 0.0024), ("sarcos", "O1-H"): (0.0904, 0.0520, 0.0044),
              ("sarcos", "O1qqd"): (0.0095, 0.0092, 0.0001)}
PLAN_CI = {("sim", "O1-M", "W1"): (-0.0017, 0.0021), ("sim", "O1-H", "W1"): (0.0031, 0.0081),
           ("sarcos", "O1-M", "W5"): (-0.0014, 0.0062), ("sarcos", "O1-H", "W5"): (-0.0003, 0.0091)}
COND_STR = {"sim": {"N": "N", "O1-L": "O1:0.35", "O1-M": "O1:0.7", "O1-H": "O1:1.0", "O2B": "O2B:0.7"},
            "sarcos": {"N": "N", "O1-L": "O1:0.25", "O1-M": "O1:0.5", "O1-H": "O1:0.7", "O1qqd": "O1qqd:0.5"}}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def reproduction(P, res):
    s31 = pd.read_csv(os.path.join(res, "e31_seeds.csv"))
    e21 = pd.read_csv(os.path.join(res, "e21_ladder_seeds.csv"))
    rows = []
    for (cond, D), g in s31.groupby(["cond", "dict"]):
        for sp, col in (("W0", "R_W0"), ("W1", "R_W1"), ("W5", "R_W5")):
            ref = e21[(e21.cond == cond) & (e21.method == D) & (e21.space == sp)].set_index("seed")["nmse"]
            mine = g.set_index("seed")[col]
            d = (mine - ref.reindex(mine.index)).abs()
            r = {"platform": P, "cond": cond, "dict": D, "rule": sp, "recomputed_mean": float(mine.mean()),
                 "e21_mean": float(ref.mean()), "max_abs_seed_diff_vs_e21": float(d.max())}
            if cond == "O1-M":
                pv = PLAN_RISK[P][D][("W0", "W1", "W5").index(sp)]
                r.update({"plan_4dp": pv, "recomputed_4dp": round(float(mine.mean()), 4), "match_4dp": round(float(mine.mean()), 4) == pv})
            rows.append(r)
    # margins and the original 1,000-replicate bootstrap (seed 1, e21_ladder.boot_samples)
    U = np.load(os.path.join(res, "e31_units.npz"))
    att = pd.read_csv(os.path.join(res, "e21_attribution.csv")).set_index("cond")
    mrows = []
    for cond in sorted(set(s31.cond)):
        n = U[f"{cond}|n"]
        cols, names = [], []
        for nm, r in (("margin_W0", "W0"), ("angle_part", "W1"), ("rem_est_W1", "W5")):
            if f"{cond}|D-S|0|{r}" not in U.files:
                continue
            cols.append(np.concatenate([U[f"{cond}|D-S|{s}|{r}"] - U[f"{cond}|D-M|{s}|{r}"] for s in range(5)]))
            names.append((nm, r))
        C = np.stack(cols, 1)
        w0 = np.tile(n, 5)
        cs, cu = np.repeat(np.arange(5), len(n)), np.tile(np.arange(len(n)), 5)
        pts = (w0 @ C) / w0.sum()
        bs = boot_samples(C, w0, {"seed": cs, "unit": cu}, 1000, seed=1)
        for i, (nm, r) in enumerate(names):
            lo, hi = np.percentile(bs[:, i], 2.5), np.percentile(bs[:, i], 97.5)
            rec = {"platform": P, "cond": cond, "rule": r, "delta": pts[i], "ci_lo_1000": lo, "ci_hi_1000": hi,
                   "e21_delta": att.loc[cond, nm], "e21_lo": att.loc[cond, nm + "_lo"], "e21_hi": att.loc[cond, nm + "_hi"]}
            rec["max_abs_diff_vs_e21"] = max(abs(rec["delta"] - rec["e21_delta"]), abs(lo - rec["e21_lo"]), abs(hi - rec["e21_hi"]))
            pd_ = PLAN_DELTA.get((P, cond))
            if pd_:
                rec["plan_delta_4dp"] = pd_[("W0", "W1", "W5").index(r)]
                rec["match_4dp"] = round(pts[i], 4) == rec["plan_delta_4dp"] or (round(pts[i], 4) == 0 and rec["plan_delta_4dp"] == 0)
            pc = PLAN_CI.get((P, cond, r))
            if pc:
                rec["plan_ci"] = json.dumps(pc)
                rec["ci_match_4dp"] = (round(lo, 4), round(hi, 4)) == pc
            mrows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(mrows)


def inventory(P, D, runs, data_dir):
    if P == "sim":
        from sim.data import apply_condition, CONDITION_SEEDS
    else:
        from sarcos.data import apply_condition, CONDITION_SEEDS
    inv, uidx = [], []
    roles = [r for r in D["Y"]]
    for role in roles:
        N = len(D["Y"][role])
        rec = {"platform": P, "role": role, "rows": N}
        if P == "sim":
            g = np.asarray(D["groups"][role])
            rec.update({"trajectories": int(g.max() + 1), "rows_per_traj": int(np.bincount(g)[0])})
        inv.append(rec)
    man = None
    if P == "sarcos":
        man = json.load(open(os.path.join(data_dir, "split_manifest.json")))
    # noise check per condition on the cal and test roles
    noise = []
    for lab, cond in COND_STR[P].items():
        if cond == "N":
            continue
        for role in ("cal", "test"):
            X = D["X"][role]
            Xc = apply_condition(X, role, cond)
            dlt = (Xc.astype(np.float64) - X.astype(np.float64))
            sd = dlt.std(0)
            kind, rho = cond.split(":")
            seed = CONDITION_SEEDS[role] * 1000 + int(round(float(rho) * 10000)) + (7 if kind in ("O2B", "O1qqd") else 0)
            noise.append({"platform": P, "cond": lab, "cond_str": cond, "role": role, "rho": float(rho), "noise_seed": seed,
                          "noisy_channels": json.dumps([int(i) for i in np.where(np.abs(dlt).max(0) > 0)[0]]),
                          "sd_qqd_mean": float(sd[:14].mean()), "sd_acc_mean": float(sd[14:].mean())})
    # unit index
    for lab, cond in list(COND_STR[P].items()) + ([("P1", "N")] if P == "sim" else []):
        for role in (("cal_P1", "test_P1") if lab == "P1" else ("cal", "test")):
            sub, parent = unit_layout(P, D, role, seg=1)
            cnt = np.bincount(sub)
            starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            if cond == "N":
                seed = None
            else:
                kind, rho = cond.split(":")
                seed = CONDITION_SEEDS[role] * 1000 + int(round(float(rho) * 10000)) + (7 if kind in ("O2B", "O1qqd") else 0)
            for u in range(len(cnt)):
                if P == "sim":
                    base = f"{role}:traj{u}"
                elif role == "test":
                    base = f"official_test_rows[{starts[u]}:{starts[u] + cnt[u]}]"
                else:
                    base = f"manifest.rows.{role}[{starts[u]}:{starts[u] + cnt[u]}]"
                uidx.append({"platform": P, "split": role, "condition": lab, "unit_id": u, "base_record_id": base,
                             "n_rows": int(cnt[u]), "noise_seed": seed})
    midx = []
    for mid in member_list(P, ["dm", "ds", "uf", "cap"]):
        c = json.load(open(os.path.join(runs, mid, "config.json")))
        dic = {"dm": "D-M", "ds": "D-S"}.get(mid.split("_")[0], "E14")
        midx.append({"platform": P, "dictionary": dic, "member": mid, "surrogate": c["surrogate"], "width": c["width"],
                     "train_seed": c["seed"], "best_epoch": c["best_epoch"], "best_dev": c["best_dev"],
                     "checkpoint_sha256": sha(os.path.join(runs, mid, "model.pt"))})
    return pd.DataFrame(inv), man, pd.DataFrame(noise), pd.DataFrame(uidx), pd.DataFrame(midx)


def isolation(P, res):
    st = STRONG[P]
    labs = {"sim": {"O1-M": "O1_0.7", "O1-H": "O1_1.0"}, "sarcos": {"O1-M": "O1_0.5", "O1-H": "O1_0.7"}}[P]
    rows = []
    for lab, flab in labs.items():
        zc = dict(np.load(os.path.join(res, "e32_cross", f"cross_cal_{flab}.npz")))
        zt = dict(np.load(os.path.join(res, "e32_cross", f"cross_test_{flab}.npz")))
        zp = dict(np.load(os.path.join(res, "e32_cross", f"cross_test_{flab}__permY.npz")))
        groups = {}
        for s in range(5):
            groups[f"E31 D-M s{s}"] = [f"dm_{x}_s{s}" for x in SURR]
            groups[f"E31 D-S s{s}"] = [f"ds_{st}_s{s}_m{i}" for i in range(5)]
            H = [f"dm_{x}_s{s}" for x in SURR if x != "ste"]
            groups[f"E32 H s{s}"] = H
            for X in ([f"ds_{st}_s{s}_m{k}" for k in range(5)] + [f"uf_{st}_s{s}_b", f"uf_{st}_s{s}_a", f"cap16_{st}_s{s}", f"cap8_{st}_s{s}", f"cap4_{st}_s{s}"]):
                groups[f"E32 H+{X}"] = H + [X]
        for r, row in enumerate(LATIN):
            groups[f"E33 latin r{r}"] = [f"dm_{x}_s{k}" for x, k in zip(SURR, row)]
        groups["E33 ref"] = [f"dm_{st}_s{k}" for k in range(5)]
        for name, mids in groups.items():
            cal = mom_from_cross(zc, mids)
            f1, u1, n = fit_eval(cal, mom_from_cross(zt, mids))
            f2, u2, _ = fit_eval(cal, mom_from_cross(zp, mids))
            same = all(np.array_equal(np.asarray(f1[k]), np.asarray(f2[k])) for k in ("u", "wc", "v", "c", "null_w", "c_raw"))
            same_bytes = all(np.asarray(f1[k], np.float64).tobytes() == np.asarray(f2[k], np.float64).tobytes() for k in ("u", "wc", "v"))
            rows.append({"platform": P, "cond": lab, "group": name, "weights_c_null_identical": bool(same and same_bytes),
                         "test_R0_true_labels": float(np.sum(u1["W0"] * n) / n.sum()),
                         "test_R0_permuted_labels": float(np.sum(u2["W0"] * n) / n.sum()),
                         "test_risk_changed": bool(not np.allclose(u1["W0"], u2["W0"]))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    P = args.platform
    rep, mar = reproduction(P, args.res)
    rep.to_csv(os.path.join(args.res, "e30_reproduce.csv"), index=False)
    mar.to_csv(os.path.join(args.res, "e30_margins.csv"), index=False)
    D = load_data(P, args.data_dir)
    inv, man, noise, uidx, midx = inventory(P, D, args.runs, args.data_dir)
    inv.to_csv(os.path.join(args.res, "e30_inventory.csv"), index=False)
    noise.to_csv(os.path.join(args.res, "e30_noise.csv"), index=False)
    uidx.to_csv(os.path.join(args.res, "e30_unit_index.csv"), index=False)
    midx.to_csv(os.path.join(args.res, "e30_member_index.csv"), index=False)
    meta = {"frozen_levels": FROZEN_LEVELS[P], "x_std_train_min": float(np.min(D["x_std"])),
            "manifest_sizes": man["sizes"] if man else None, "manifest_test": man.get("test") if man else None}
    if man:
        meta["manifest_rows_match_loader"] = all(len(man["rows"][r]) == len(D["Y"][r]) for r in ("train", "dev", "cal"))
    json.dump(meta, open(os.path.join(args.res, "e30_meta.json"), "w"), indent=1)
    iso = isolation(P, args.res)
    iso.to_csv(os.path.join(args.res, "e30_isolation.csv"), index=False)
    print(rep.to_string(), "\n", mar.to_string(), "\n", inv.to_string(), "\n", noise.to_string(), "\n", meta, flush=True)
    print("isolation: groups", len(iso), "all identical", bool(iso.weights_c_null_identical.all()),
          "all test risks changed", bool(iso.test_risk_changed.all()), flush=True)


if __name__ == "__main__":
    main()
