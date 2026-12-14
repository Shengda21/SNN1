"""E31: fixed-direction shrinkage (Wc) between W0 and W1, and the two-dictionary decomposition
Delta_0 - Delta_1 = G_c + G_w, on the E21 moment files (original noise realisation, 'orig').

For every platform, condition, outer seed and dictionary (D-S, D-M) the locked procedure of
e31_rules.py is fitted on the full calibration role and evaluated on the test units
(sim: 40 trajectories; sarcos: 45 blocks of 100 rows, last 49). W5 = the label-free input
estimator (wfe moment files) followed by W1, exactly as E21 (reported for Fig. 1 only).

Outputs (results/<platform>/):
  e31_seeds.csv    one row per condition x seed x dictionary: c, c_raw, cal risks, test risks
                   R0/Rc/R1/A/B, W5 risks, weights, solver checks, 31.4 identity residual
  e31_paired.csv   per condition: risks, A, B, Delta_0/c/1/W5, G_c, G_w, Delta_0-Delta_1,
                   G_c - (Delta_0-Delta_1)/2; point, 95% CI (paired two-level bootstrap,
                   10,000, seed 31001), independent-library CI, per-seed values
  e31_fig1.csv     Delta per rule (W0/Wc/W1/W5) per seed (unit-bootstrap CI) and pooled
  e31_checks.csv   single-member checks (31.5.2), Appendix-A cross-check (31.5 / verify_scaling)
  e31_units.npz    per-unit test risks (key cond|dict|seed|rule) and unit row counts (key cond|n)

python e31_decomp.py --platform sim --res ../results/sim
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import MomFile, member_blocks  # noqa: E402
from e21_ladder import conditions  # noqa: E402
from e31_rules import RULES, Boot, contrast, fit_eval, fit_rules, fit_row, pooled_jm, risk, summarize, units_jm  # noqa: E402
import e31_verify_scaling as vs  # noqa: E402

DICTS = {"D-S": "ds", "D-M": "dm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot_seed", type=int, default=31001)
    args = ap.parse_args()
    t0 = time.time()
    P = args.platform
    f = lambda role, lab, var="": os.path.join(args.res, "orig", f"moments_{role}_{lab}{var}.npz")
    seeds = [0, 1, 2, 3, 4]
    rows, checks, prs, fig = [], [], [], []
    units = {}
    for lab, cal_role, test_role, flab in conditions(P, "orig"):
        Fc, Ft = MomFile(f(cal_role, flab)), MomFile(f(test_role, flab))
        has5 = os.path.exists(f(cal_role, flab, "__wfe")) and os.path.exists(f(test_role, flab, "__wfe"))
        if has5:
            F5c, F5t = MomFile(f(cal_role, flab, "__wfe")), MomFile(f(test_role, flab, "__wfe"))
        R = {D: {r: [] for r in list(RULES) + ["W5", "W5s", "W5c"]} for D in DICTS}
        n_ref = None
        for s in seeds:
            B = member_blocks(P, s, "core")
            for D, blk in DICTS.items():
                names = B[blk]
                cal, test = Fc.sel(s, names), Ft.sel(s, names)
                fit, ur, n = fit_eval(cal, test)
                n_ref = n if n_ref is None else n_ref
                assert np.array_equal(n, n_ref)
                rec = {"platform": P, "cond": lab, "seed": s, "dict": D, "members": json.dumps(names), **fit_row(fit)}
                for r in RULES:
                    rec[f"R_{r}"] = float(np.sum(ur[r] * n) / n.sum())
                    R[D][r].append(ur[r])
                    units[f"{lab}|{D}|{s}|{r}"] = ur[r]
                rec["A"], rec["B"] = rec["R_W0"] - rec["R_Wc"], rec["R_Wc"] - rec["R_W1"]
                # 31.4: A = q_t (1 - s_t)^2 - q_t (c - s_t)^2 on the pooled test role
                Pt, gt, yt = pooled_jm(test)
                qt = float(fit["u"] @ Pt @ fit["u"]); st = float(fit["u"] @ gt) / qt
                rec["q_test"], rec["s_test"] = qt, st
                rec["S_test"] = qt * (1 - st) ** 2
                rec["A_identity_resid"] = rec["A"] - (qt * (1 - st) ** 2 - qt * (fit["c"] - st) ** 2)
                rec["s_cal"] = fit["c_raw"]
                if has5:
                    fit5, ur5, n5 = fit_eval(F5c.sel(s, names), F5t.sel(s, names))
                    assert np.array_equal(n5, n_ref)
                    rec["R_W5"] = float(np.sum(ur5["W1"] * n) / n.sum())     # E21 W5 = estimator + W1
                    rec["R_W5s"] = float(np.sum(ur5["W0"] * n) / n.sum())    # estimator + W0
                    rec["R_W5c"] = float(np.sum(ur5["Wc"] * n) / n.sum())    # estimator + Wc
                    rec["c_W5"] = fit5["c"]; rec["null_W5"] = fit5["null_w"]
                    for r5, rr in (("W5", "W1"), ("W5s", "W0"), ("W5c", "Wc")):
                        R[D][r5].append(ur5[rr]); units[f"{lab}|{D}|{s}|{r5}"] = ur5[rr]
                rows.append(rec)
                # 31.5.2 single-member checks: Wc and W1 coincide for one member
                Phi, g, Py = pooled_jm(cal)
                for j, m in enumerate(names):
                    f1 = fit_rules(Phi[np.ix_([j], [j])], g[[j]], Py)
                    checks.append({"platform": P, "cond": lab, "seed": s, "dict": D, "check": "single_member", "member": m,
                                   "c": f1["c"], "c_raw": f1["c_raw"], "w_W1": float(f1["v"][0]),
                                   "abs_c_minus_wW1": abs(f1["c"] - float(f1["v"][0])),
                                   "abs_Rc_minus_R1_cal": abs(f1["Rc_cal"] - f1["R1_cal"]),
                                   "s_cal_ge1_keeps_W0": (f1["c_raw"] < 1) or (abs(f1["R0_cal"] - f1["R1_cal"]) < 1e-12 and f1["c"] == 1.0)})
                # Appendix A cross-check (verify_scaling.fit) for seed 0 of O1-M and O1-H
                if s == 0 and lab in ("O1-M", "O1-H"):
                    cA, VA = vs.fit((Phi, g, Py))
                    checks.append({"platform": P, "cond": lab, "seed": s, "dict": D, "check": "appendixA_vs_e21_solver",
                                   "c": cA, "abs_c_diff": abs(cA - fit["c"]),
                                   "max_abs_w0_diff": float(np.max(np.abs(VA[0] - fit["u"]))),
                                   "max_abs_w1_diff": float(np.max(np.abs(VA[2] - fit["v"]))),
                                   "abs_R0cal_diff": abs(vs.risk((Phi, g, Py), VA[0]) - fit["R0_cal"]),
                                   "abs_R1cal_diff": abs(vs.risk((Phi, g, Py), VA[2]) - fit["R1_cal"]),
                                   "abs_testR1_diff": abs(risk(VA[2], *pooled_jm(test)) - rec["R_W1"])})
        units[f"{lab}|n"] = n_ref
        RS = {r: np.stack(v) for r, v in R["D-S"].items() if v}
        RM = {r: np.stack(v) for r, v in R["D-M"].items() if v}
        boot = Boot(len(seeds), n_ref, B=args.boot, seed=args.boot_seed)
        extra = [r for r in ("W5", "W5s", "W5c") if r in RS]
        pr, ident = contrast(RS, RM, boot, extra_rules=extra)
        for r in pr:
            r.update({"platform": P, "cond": lab, "identity_max_abs": ident, "n_boot": boot.B, "boot_seed": boot.seed})
        prs += pr
        # Fig. 1 table: Delta per rule, pooled and per seed (unit-only bootstrap within a seed)
        for r in ("W0", "Wc", "W1", "W5"):
            if r not in RS:
                continue
            X = RS[r] - RM[r]
            pt = boot.point(X); lo, hi = np.percentile(boot.means(X), [2.5, 97.5])
            fig.append({"platform": P, "cond": lab, "rule": r, "seed": "all", "delta": pt, "ci_lo": lo, "ci_hi": hi,
                        "ci_type": "two-level (seed x unit), paired"})
            for i, s in enumerate(seeds):
                v = float(np.sum(X[i] * boot.n_u) / boot.n_u.sum())
                lo, hi = np.percentile(boot.unit_means(X[i]), [2.5, 97.5])
                fig.append({"platform": P, "cond": lab, "rule": r, "seed": s, "delta": v, "ci_lo": lo, "ci_hi": hi,
                            "ci_type": "test units within seed"})
        print(f"{P} {lab} done ({time.time() - t0:.0f}s), identity max {ident:.2e}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.res, "e31_seeds.csv"), index=False)
    cols = ["platform", "cond", "quantity", "point", "ci_lo", "ci_hi", "ci_lo_indep", "ci_hi_indep", "seed_values",
            "n_seeds_pos", "n_seeds", "identity_max_abs", "n_boot", "boot_seed"]
    pd.DataFrame(prs)[cols].to_csv(os.path.join(args.res, "e31_paired.csv"), index=False)
    pd.DataFrame(fig).to_csv(os.path.join(args.res, "e31_fig1.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(args.res, "e31_checks.csv"), index=False)
    np.savez_compressed(os.path.join(args.res, "e31_units.npz"), **units)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
