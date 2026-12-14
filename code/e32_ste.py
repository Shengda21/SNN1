"""E32: deleting, nulling and replacing the straight-through member (STE) of D-M.

H = the four window members of D-M (atan, sigmoid, triangular, sre) of one outer seed;
H+X = H plus a fifth member X. Every cell is refitted with the locked procedure of
e31_rules.py (W0, Wc, W1) on the full calibration role; nothing is obtained by deleting
weights and renormalising. Fifth members X:
  STE        dm_ste_s<seed>                                (the D-M cell, R_M)
  copy:<x>   an exact copy of the window member x of H     (self-test: same optimal cal risk)
  new_m<k>   ds_<strong>_s<seed>_m<k>, k=0..4              (same-capacity new window; m0 is the
             pre-specified replacement, m1-m4 the sensitivity analysis; strong = sigmoid on
             the arm, triangular on SARCOS)
  uf_b/uf_a  early checkpoint of the strong surrogate at/below (b) or above (a) the STE
             development error (E14 members, Table S56)
  cap16/8/4  the strong surrogate with 16/8/4 hidden units (E14, Table S56)
Quantities: R_{X,r}, J_r = R_{H,r} - R_{X,r} (gain of adding X under rule r), J_0 - J_1,
R_{H,1} - R_{M,0}, weights, null weight, number of executed (non-zero) members.
Intervals: paired two-level bootstrap (outer seed x test unit), 10,000, seed 32001.

Sources: conditions N, O1-M, O1-H use e32_dump_cross files (all members); the other E21
conditions (O1-L, O2-B, P1 / O1-L, O1qqd) use the E21 moment files, where only STE, copy
and new_m<k> exist.

python e32_ste.py --platform sim --res ../results/sim [--old ../results/sim]
Outputs: e32_rows.csv (seed level), e32_summary.csv, e32_fig2.csv, e32_checks.csv.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import SURR, STRONG, MomFile  # noqa: E402
from e21_ladder import conditions  # noqa: E402
from e31_rules import RULES, Boot, fit_eval, fit_row, mom_from_cross, dup_member, summarize  # noqa: E402

WINDOW = [x for x in SURR if x != "ste"]
# Table S56 (manuscript/tables/s8_e14.tex): W-Q(5) test nMSE of H + X at O1-M / O1-H
S56 = {"sim": {"none": (0.382, 0.659), "STE": (0.355, 0.556), "uf_b": (0.373, 0.615), "uf_a": (0.380, 0.648),
               "cap16": (0.378, 0.654), "cap8": (0.370, 0.628), "cap4": (0.347, 0.564)},
       "sarcos": {"none": (0.295, 0.504), "STE": (0.252, 0.405), "uf_b": (0.283, 0.480), "uf_a": (0.286, 0.485),
                  "cap16": (0.293, 0.499), "cap8": (0.288, 0.488), "cap4": (0.272, 0.442)}}
OLD_NAME = {"none": "D-M-STE", "STE": "D-M", "uf_b": "D-M[STE->early {s}:b]", "uf_a": "D-M[STE->early {s}:a]",
            "cap16": "D-M[STE->hidden 16]", "cap8": "D-M[STE->hidden 8]", "cap4": "D-M[STE->hidden 4]"}


def variants(platform, seed, full):
    st = STRONG[platform]
    V = {"STE": f"dm_ste_s{seed}"}
    for x in WINDOW:
        V[f"copy:{x}"] = ("copy", WINDOW.index(x))
    for k in range(5):
        V[f"new_m{k}"] = f"ds_{st}_s{seed}_m{k}"
    if full:
        V.update({"uf_b": f"uf_{st}_s{seed}_b", "uf_a": f"uf_{st}_s{seed}_a", "cap16": f"cap16_{st}_s{seed}",
                  "cap8": f"cap8_{st}_s{seed}", "cap4": f"cap4_{st}_s{seed}"})
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--old", default=None, help="dir with the original e14_summary.csv (Table S56 source)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot_seed", type=int, default=32001)
    args = ap.parse_args()
    t0 = time.time()
    P = args.platform
    seeds = [0, 1, 2, 3, 4]
    cross_lab = {"sim": {"N": "N", "O1-M": "O1_0.7", "O1-H": "O1_1.0"},
                 "sarcos": {"N": "N", "O1-M": "O1_0.5", "O1-H": "O1_0.7"}}[P]
    old = None
    if args.old and os.path.exists(os.path.join(args.old, "e14_summary.csv")):
        old = pd.read_csv(os.path.join(args.old, "e14_summary.csv"))
    rows, summ, fig, checks = [], [], [], []
    for lab, cal_role, test_role, flab in conditions(P, "orig"):
        full = lab in cross_lab
        if full:
            zc = dict(np.load(os.path.join(args.res, "e32_cross", f"cross_cal_{cross_lab[lab]}.npz")))
            zt = dict(np.load(os.path.join(args.res, "e32_cross", f"cross_test_{cross_lab[lab]}.npz")))
            get = lambda role, s, names: mom_from_cross(zc if role == "cal" else zt, names)
        else:
            Fc = MomFile(os.path.join(args.res, "orig", f"moments_{cal_role}_{flab}.npz"))
            Ft = MomFile(os.path.join(args.res, "orig", f"moments_{test_role}_{flab}.npz"))
            get = lambda role, s, names: (Fc if role == "cal" else Ft).sel(s, names)
        R = {}          # variant -> rule -> list over seeds of per-unit risks
        n_ref = None
        for s in seeds:
            H = [f"dm_{x}_s{s}" for x in WINDOW]
            cells = {"none": H}
            V = variants(P, s, full)
            for v, X in V.items():
                cells[v] = X
            for v, X in cells.items():
                if isinstance(X, tuple):           # exact copy of a column of H
                    cal, test = dup_member(get("cal", s, H), X[1]), dup_member(get("test", s, H), X[1])
                    names = H + [H[X[1]] + "(copy)"]
                else:
                    names = H if v == "none" else H + [X]
                    cal, test = get("cal", s, names), get("test", s, names)
                fit, ur, n = fit_eval(cal, test)
                n_ref = n if n_ref is None else n_ref
                assert np.array_equal(n, n_ref)
                rec = {"platform": P, "cond": lab, "seed": s, "variant": v, "members": json.dumps(names), **fit_row(fit)}
                for r in RULES:
                    rec[f"R_{r}"] = float(np.sum(ur[r] * n) / n.sum())
                    R.setdefault(v, {}).setdefault(r, []).append(ur[r])
                if v != "none":
                    rec["w5_W0"], rec["w5_Wc"], rec["w5_W1"] = float(fit["u"][-1]), float(fit["wc"][-1]), float(fit["v"][-1])
                rows.append(rec)
            # copy-column self-test: same optimal calibration risk as H
            base = [r for r in rows if r["cond"] == lab and r["seed"] == s and r["variant"] == "none"][0]
            for x in WINDOW:
                cp = [r for r in rows if r["cond"] == lab and r["seed"] == s and r["variant"] == f"copy:{x}"][0]
                checks.append({"platform": P, "cond": lab, "seed": s, "check": f"copy:{x}",
                               "abs_R0cal_diff": abs(cp["R0_cal"] - base["R0_cal"]), "abs_R1cal_diff": abs(cp["R1_cal"] - base["R1_cal"]),
                               "abs_Rccal_diff": abs(cp["Rc_cal"] - base["Rc_cal"]),
                               "abs_testR0_diff": abs(cp["R_W0"] - base["R_W0"]), "abs_testR1_diff": abs(cp["R_W1"] - base["R_W1"])})
        boot = Boot(len(seeds), n_ref, B=args.boot, seed=args.boot_seed)
        A = {v: {r: np.stack(R[v][r]) for r in RULES} for v in R}
        # mean over the five same-capacity replacements
        A["new_mean"] = {r: np.mean([A[f"new_m{k}"][r] for k in range(5)], axis=0) for r in RULES}
        sub = pd.DataFrame([r for r in rows if r["cond"] == lab])
        for v in A:
            ex = {"platform": P, "cond": lab, "variant": v}
            if v != "none":
                sv = sub[sub.variant == v] if v != "new_mean" else sub[sub.variant.str.startswith("new_m")]
                ex.update({"mean_nz_W0": sv.nz_W0.mean(), "mean_nz_W1": sv.nz_W1.mean(), "mean_null_W1": sv.null_w.mean(),
                           "mean_w5_W0": sv.w5_W0.mean(), "mean_w5_W1": sv.w5_W1.mean(), "mean_c": sv.c.mean()})
            else:
                sv = sub[sub.variant == "none"]
                ex.update({"mean_nz_W0": sv.nz_W0.mean(), "mean_nz_W1": sv.nz_W1.mean(), "mean_null_W1": sv.null_w.mean(), "mean_c": sv.c.mean()})
            for r in RULES:
                summ.append(summarize(f"R_{r}", A[v][r], boot, extra=ex))
                if v != "none":
                    summ.append(summarize(f"J_{r}", A["none"][r] - A[v][r], boot, extra=ex))
            if v != "none":
                summ.append(summarize("J_W0-J_W1", (A["none"]["W0"] - A[v]["W0"]) - (A["none"]["W1"] - A[v]["W1"]), boot, extra=ex))
                summ.append(summarize("J_W0-J_Wc", (A["none"]["W0"] - A[v]["W0"]) - (A["none"]["Wc"] - A[v]["Wc"]), boot, extra=ex))
            if v == "STE":
                summ.append(summarize("R_H1-R_M0", A["none"]["W1"] - A["STE"]["W0"], boot, extra=ex))
                summ.append(summarize("R_H1-R_M1", A["none"]["W1"] - A["STE"]["W1"], boot, extra=ex))
            if v.startswith("new_m") or v in ("uf_b", "uf_a", "cap16", "cap8", "cap4", "new_mean"):
                # difference to the STE cell: J_r(STE) - J_r(X) = R_{X,r} - R_{M,r}
                for r in RULES:
                    summ.append(summarize(f"R_{r}(X)-R_{r}(STE)", A[v][r] - A["STE"][r], boot, extra=ex))
        # range over the five replacements of the seed-mean J_r
        for r in RULES:
            Js = [boot.point(A["none"][r] - A[f"new_m{k}"][r]) for k in range(5)]
            summ.append({"platform": P, "cond": lab, "variant": "new_m0..4", "quantity": f"J_{r}_range",
                         "point": float(np.mean(Js)), "ci_lo": float(np.min(Js)), "ci_hi": float(np.max(Js)),
                         "seed_values": json.dumps(Js), "note": "point = mean over k; ci_lo/ci_hi = min/max over k (not an interval)"})
        # comparison with Table S56 / the original E14 output
        if lab in ("O1-M", "O1-H"):
            j = 0 if lab == "O1-M" else 1
            for v, vals in S56[P].items():
                if v not in A:
                    continue
                pt = boot.point(A[v]["W0"])
                rec = {"platform": P, "cond": lab, "check": f"S56:{v}", "table_S56": vals[j], "recomputed_W0": pt,
                       "abs_diff_vs_rounded": abs(round(pt, 3) - vals[j])}
                if old is not None:
                    key = OLD_NAME[v].format(s=STRONG[P])
                    cond_old = {"sim": {"O1-M": "O1:0.7", "O1-H": "O1:1.0"}, "sarcos": {"O1-M": "O1:0.5", "O1-H": "O1:0.7"}}[P][lab]
                    o = old[(old.cond == cond_old) & (old.dictionary == key)]
                    if len(o):
                        rec["old_e14_full_precision"] = float(o.nmse_mean.iloc[0])
                        rec["abs_diff_vs_old_full"] = abs(float(o.nmse_mean.iloc[0]) - pt)
                checks.append(rec)
        print(f"{P} {lab} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.res, "e32_rows.csv"), index=False)
    sm = pd.DataFrame(summ)
    sm["n_boot"], sm["boot_seed"] = args.boot, args.boot_seed
    sm.to_csv(os.path.join(args.res, "e32_summary.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(args.res, "e32_checks.csv"), index=False)
    # Fig. 2 (right half): risks and gains of H + X per rule, O1-M and O1-H
    keep = ["none", "STE", "copy:" + STRONG[P], "new_m0", "new_mean", "uf_b", "uf_a", "cap16", "cap8", "cap4"]
    f2 = sm[sm.cond.isin(["O1-M", "O1-H"]) & sm.variant.isin(keep) & sm.quantity.isin(
        [f"R_{r}" for r in RULES] + [f"J_{r}" for r in RULES] + ["J_W0-J_W1", "R_H1-R_M0"])]
    f2 = f2[["platform", "cond", "variant", "quantity", "point", "ci_lo", "ci_hi", "seed_values", "mean_nz_W0", "mean_nz_W1",
             "mean_null_W1", "mean_w5_W0", "mean_w5_W1"]]
    f2.to_csv(os.path.join(args.res, "e32_fig2.csv"), index=False)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
