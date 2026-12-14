"""E38 evaluation of the locked E31 / E32 procedure on the new hold-out test data.

Nothing is fitted on new data. The W0 / Wc / W1 weights and c of every group are fitted on the
ORIGINAL calibration role by e31_decomp.py / e32_ste.py; the stored weights and c of
e31_seeds.csv and e32_rows.csv are used as they are (a refit on the original calibration
moments is reported as a check only). They are then evaluated on
  sim     40 new test trajectories (trajectory seed 70001), test noise seed 70101
          (data_e38/sim/preds_test38__raw__<cond>.npz, clipped to the torque limits as in
          e2x_dump_paired.py; labels and trajectory ids from e38_data.load_platform_e38)
  sarcos  the official test rows with 10 new noise seeds 70201-70210
          (data_e38/sarcos/preds_seed<k>__raw__<cond>.npz; N: preds_N__raw__N.npz)
Groups: E31 D-S and D-M of outer seeds 0-4; E32 H (four window members), H+STE, H+ds_<strong>_s<k>_m0.
Per-unit losses (sim: trajectories; sarcos: 100-row blocks, last 49 rows) are computed within
each noise seed; for sarcos they are then averaged over the 10 noise seeds within every block
before the two-level bootstrap (outer seed x unit, 10,000, shared indices; seed 31001 for E31,
32001 for E32, as in the original runs). Per-noise-seed results are reported as well.
Conditions: O1-M (primary), O1-H, N, sim P1, sarcos O1qqd.

--selftest runs the identical code path on the ORIGINAL test role (stored pred_test_*.npy) and
compares with e31_paired.csv / e32_summary.csv; it never reads the new data.

python e31_e38_eval.py --platform sim --res ../results/sim [--selftest]
Outputs (new data): e38_e31_paired.csv, e38_e31_seeds.csv, e38_e31_noise.csv, e38_e32_summary.csv,
e38_e32_rows.csv, e38_e31e32_checks.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import SURR, STRONG, MomFile, compute_moments, unit_layout  # noqa: E402
from e31_rules import RULES, Boot, contrast, fit_rules, pooled_jm, units_jm, eval_rules, mom_from_cross, summarize  # noqa: E402
from e32_dump_cross import clipper  # noqa: E402

COND = {"sim": [("O1-M", "cal", "test", "O1_0.7"), ("O1-H", "cal", "test", "O1_1.0"), ("N", "cal", "test", "N"),
                ("P1", "cal_P1", "test_P1", "P1_N")],
        "sarcos": [("O1-M", "cal", "test", "O1_0.5"), ("O1-H", "cal", "test", "O1_0.7"), ("N", "cal", "test", "N"),
                   ("O1qqd", "cal", "test", "O1qqd_0.5")]}
CAL_LAB = {"P1_N": "N"}
SARCOS_SEEDS = list(range(70201, 70211))


def groups_of(P, s):
    st = STRONG[P]
    H = [f"dm_{x}_s{s}" for x in SURR if x != "ste"]
    return {("E31", "D-S"): [f"ds_{st}_s{s}_m{i}" for i in range(5)], ("E31", "D-M"): [f"dm_{x}_s{s}" for x in SURR],
            ("E32", "H"): H, ("E32", "H+STE"): H + [f"dm_ste_s{s}"], ("E32", "H+new_m0"): H + [f"ds_{st}_s{s}_m0"]}


def stored_weights(res, P, lab, s, kind, name):
    if kind == "E31":
        d = pd.read_csv(os.path.join(res, "e31_seeds.csv"), float_precision="round_trip")
        r = d[(d.cond == lab) & (d.seed == s) & (d.dict == name)]
    else:
        v = {"H": "none", "H+STE": "STE", "H+new_m0": "new_m0"}[name]
        d = pd.read_csv(os.path.join(res, "e32_rows.csv"), float_precision="round_trip")
        r = d[(d.cond == lab) & (d.seed == s) & (d.variant == v)]
    if len(r) != 1:
        return None
    r = r.iloc[0]
    return {k: np.array(json.loads(r[f"w_{k}"])) for k in RULES}, float(r["c"])


def test_sources(P, lab, flab, role, selftest, D, runs):
    """list of (noise_tag, Z) with Z an e32_dump_cross-like dict of per-unit moment sums of all members."""
    clip = clipper(P, D)
    Y = D["Y"][role].astype(np.float64)
    sub, parent = unit_layout(P, D, role, seg=1)
    out = []
    if selftest:
        files = [("orig", None)]
    elif P == "sim":
        files = [("70101", f"../data_e38/sim/preds_test38__raw__{flab}.npz")]
    elif flab == "N":
        files = [("N", "../data_e38/sarcos/preds_N__raw__N.npz")]
    else:
        files = [(str(k), f"../data_e38/sarcos/preds_seed{k}__raw__{flab}.npz") for k in SARCOS_SEEDS]
    for tag, f in files:
        if f is None:
            names = sorted({m for s in range(5) for g in groups_of(P, s).values() for m in g})
            Pm = np.stack([np.load(os.path.join(runs, m, f"pred_{role}_{CAL_LAB.get(flab, flab)}.npy")) for m in names])
        else:
            z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f))
            names, Pm = [str(x) for x in z["names"]], z["P"]
        Pm = clip(Pm.astype(np.float64))
        bad = int((~np.isfinite(Pm)).sum())
        mo = compute_moments(Pm, Y, sub)
        out.append((tag, {"names": np.array(names), "FF": mo["FF"], "FY": mo["FY"], "YY": mo["YY"], "n": mo["n"],
                          "parent": parent}, bad))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()
    P = args.platform
    runs = args.runs or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs25", P)
    if args.selftest:
        from e32_dump_cross import load_data
        D = load_data(P, "../data_sim" if P == "sim" else "..")
    else:
        from e38_data import load_platform_e38
        D, _ = load_platform_e38(P)
    pre = "e38selftest_" if args.selftest else "e38_"
    seeds_rows, prs, noise_rows, e32_rows, e32_summ, checks = [], [], [], [], [], []
    for lab, cal_role, test_role, flab in COND[P]:
        Fc = MomFile(os.path.join(args.res, "orig", f"moments_{cal_role}_{CAL_LAB.get(flab, flab)}.npz"))
        fits = {}
        for s in range(5):
            for (kind, name), mids in groups_of(P, s).items():
                # the ORIGINAL fitted weights (e31_seeds.csv / e32_rows.csv) are used; the refit on the same
                # calibration moments is only a check
                fit = fit_rules(*pooled_jm(Fc.sel(s, mids)))
                w, c = stored_weights(args.res, P, lab, s, kind, name)
                dw = max(float(np.max(np.abs(w[k] - {"W0": fit["u"], "Wc": fit["wc"], "W1": fit["v"]}[k]))) for k in RULES)
                checks.append({"platform": P, "cond": lab, "seed": s, "group": f"{kind}:{name}", "max_abs_w_refit_vs_stored": dw,
                               "abs_c_refit_vs_stored": abs(c - fit["c"]), "degenerate": fit["degenerate"]})
                fit = dict(fit, u=w["W0"], wc=w["Wc"], v=w["W1"], c=c, null_w=1.0 - float(w["W1"].sum()),
                           nz_W0=int(np.sum(w["W0"] > 1e-10)), nz_W1=int(np.sum(w["W1"] > 1e-10)))
                fits[(s, kind, name)] = (fit, mids)
        srcs = test_sources(P, lab, flab, test_role, args.selftest, D, runs)
        # per-unit risks per noise source
        UR = {}   # (tag, s, kind, name) -> {rule: [U]}
        for tag, Z, bad in srcs:
            checks.append({"platform": P, "cond": lab, "group": f"noise:{tag}", "nonfinite_predictions": bad})
            for (s, kind, name), (fit, mids) in fits.items():
                Pu, gu, yu, n, _ = units_jm(mom_from_cross(Z, mids))
                UR[(tag, s, kind, name)] = eval_rules(fit, Pu, gu, yu)
        tags = [t for t, _, _ in srcs]
        n_u = n
        avg = lambda s, kind, name, r: np.mean([UR[(t, s, kind, name)][r] for t in tags], axis=0)
        for s in range(5):
            for (kind, name) in groups_of(P, s):
                fit = fits[(s, kind, name)][0]
                rec = {"platform": P, "cond": lab, "seed": s, "experiment": kind, "group": name, "c": fit["c"],
                       "null_w": fit["null_w"], "nz_W0": fit["nz_W0"], "nz_W1": fit["nz_W1"], "noise": "mean" if len(tags) > 1 else tags[0]}
                for r in RULES:
                    rec[f"R_{r}"] = float(np.sum(avg(s, kind, name, r) * n_u) / n_u.sum())
                rec["A"], rec["B"] = rec["R_W0"] - rec["R_Wc"], rec["R_Wc"] - rec["R_W1"]
                (seeds_rows if kind == "E31" else e32_rows).append(rec)
        # E31 contrast on noise-averaged unit losses, and per noise seed
        for which, tl in [("mean", tags)] + ([(t, [t]) for t in tags] if len(tags) > 1 else []):
            RS = {r: np.stack([np.mean([UR[(t, s, "E31", "D-S")][r] for t in tl], axis=0) for s in range(5)]) for r in RULES}
            RM = {r: np.stack([np.mean([UR[(t, s, "E31", "D-M")][r] for t in tl], axis=0) for s in range(5)]) for r in RULES}
            boot = Boot(5, n_u, B=args.boot, seed=31001)
            rows, ident = contrast(RS, RM, boot)
            for r in rows:
                r.update({"platform": P, "cond": lab, "noise": which, "identity_max_abs": ident, "n_boot": boot.B, "boot_seed": boot.seed})
            (prs if which == "mean" else noise_rows).extend(rows)
            if which == "mean":
                # E32: J_r = R_H - R_X (X = STE, new_m0), on the same averaged unit losses
                b2 = Boot(5, n_u, B=args.boot, seed=32001)
                A = {nm: {r: np.stack([np.mean([UR[(t, s, "E32", nm)][r] for t in tl], axis=0) for s in range(5)]) for r in RULES}
                     for nm in ("H", "H+STE", "H+new_m0")}
                ex = {"platform": P, "cond": lab, "noise": which, "n_boot": b2.B, "boot_seed": b2.seed}
                for nm in ("H", "H+STE", "H+new_m0"):
                    for r in RULES:
                        e32_summ.append(summarize(f"R_{r}", A[nm][r], b2, extra={**ex, "variant": nm}))
                for nm in ("H+STE", "H+new_m0"):
                    for r in RULES:
                        e32_summ.append(summarize(f"J_{r}", A["H"][r] - A[nm][r], b2, extra={**ex, "variant": nm}))
                    e32_summ.append(summarize("J_W0-J_W1", (A["H"]["W0"] - A[nm]["W0"]) - (A["H"]["W1"] - A[nm]["W1"]), b2, extra={**ex, "variant": nm}))
                e32_summ.append(summarize("R_H1-R_M0", A["H"]["W1"] - A["H+STE"]["W0"], b2, extra={**ex, "variant": "H+STE"}))
                e32_summ.append(summarize("J_W1(STE)-J_W1(new_m0)", A["H+new_m0"]["W1"] - A["H+STE"]["W1"], b2, extra={**ex, "variant": "H+STE vs H+new_m0"}))
        print(f"{P} {lab} done ({time.time() - t0:.0f}s), noise sources {tags}", flush=True)
    res = args.res
    pd.DataFrame(prs).to_csv(os.path.join(res, f"{pre}e31_paired.csv"), index=False)
    pd.DataFrame(seeds_rows).to_csv(os.path.join(res, f"{pre}e31_seeds.csv"), index=False)
    if noise_rows:
        pd.DataFrame(noise_rows).to_csv(os.path.join(res, f"{pre}e31_noise.csv"), index=False)
    pd.DataFrame(e32_summ).to_csv(os.path.join(res, f"{pre}e32_summary.csv"), index=False)
    pd.DataFrame(e32_rows).to_csv(os.path.join(res, f"{pre}e32_rows.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(res, f"{pre}e31e32_checks.csv"), index=False)
    ck = pd.DataFrame(checks)
    print("refit vs stored: max |w diff|", float(ck["max_abs_w_refit_vs_stored"].max()), "max |c diff|",
          float(ck["abs_c_refit_vs_stored"].max()), "| nonfinite preds:",
          int(ck["nonfinite_predictions"].fillna(0).sum()), f"| done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
