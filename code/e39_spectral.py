"""E39 item B: spectral prediction of the crossing frequency (simulated arm, O1-M, open-loop pseudo-torque).

Nothing is refitted: weights and estimator matrices are the locked ones of E36 (results/sim/e36_locked.npz;
fitting groups = calibration trajectories 0-9, 10-19, 20-29). Candidates (e36_bandwidth.CANDS): DS_W0, DS_est_W1
(D-S + full input estimator + W1), DS_null_W1 (D-S W1), DM_W0, MLP.
Pairs (a - b):  main      DS_est_W1 - DS_W0     (E36 main pair)
                W1_vs_W0  DS_null_W1 - DS_W0    (shrinkage of the weight sum alone)
                W5_vs_W1  DS_est_W1 - DS_null_W1 (input estimator alone, same back end)
                sup2_DM, sup3_est_vs_MLP (E36 supplementary pairs; reported, not part of the criterion)
Stage predict (prediction set = calibration trajectories 30-99, manuscript O1:0.7 noise; no test data):
  residuals of every candidate, per (seed, group); (i) the E36 two-window formula (r10, r25 -> S, W, L*;
  continuous fs/(pi L*), discrete), (ii) the empirical scan of the E36 filter on the 70 trajectories, and (iii) the
  SPECTRAL prediction: Welch PSD (e39_common.WELCH, samples t >= 100) x exact |H|^2 of the discrete first-order
  low-pass, root of MS_a - MS_b in [1, 50] Hz (e39_common.spectral_crossing). Levels pooled (all seeds x groups),
  per seed (groups averaged), per seed x group. Bootstrap of the spectral prediction: two levels (outer seed x
  prediction trajectory, groups averaged within seed), 10,000 draws, seed 3602. Sensitivity (development only):
  nperseg 128 and 512.  -> e39_spec_predictions.csv, e39_spec_pred_psd.npz
Stage devtest (development, test sets already seen): measured crossings on the original test role and on the E38
  hold-out recomputed with the E36 test protocol (zero-initialised filter, first 100 samples dropped, 79-point log
  grid 1-50 Hz); spectral crossing of the TEST residuals (diagnostic of the implementation). -> e39_spec_dev.csv
Stage e39: the same measurement on the E39 hold-out (trajectory seed 71001, noise seed 71101) against the locked
  predictions of e39_spec_predictions.csv; 5/40 Hz differences with the two-level bootstrap (seed 3601);
  bootstrap interval of the measured crossing (same draws). -> e39_spec_e39.csv
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e34_common as K  # noqa: E402
import e39_common as E  # noqa: E402
import e36_bandwidth as B  # noqa: E402

PAIRS = [("main", "DS_est_W1", "DS_W0"), ("W1_vs_W0", "DS_null_W1", "DS_W0"), ("W5_vs_W1", "DS_est_W1", "DS_null_W1"),
         ("sup2_DM", "DM_W0", "DS_W0"), ("sup3_est_vs_MLP", "DS_est_W1", "MLP")]
CRIT_PAIRS = ["main", "W1_vs_W0", "W5_vs_W1"]
CANDS = B.CANDS
METRICS = B.METRICS
BOOT_PRED, BOOT_TEST = 3602, B.BOOT_SEED
FC_BOOT = np.geomspace(E.FC_LO, E.FC_HI, 400)


def residuals(D, X, Y, nT, T, L, seed, args, dev):
    """Residuals [cand][group] -> E [nT, T, 7] (standardized) with the locked E36 weights."""
    names, idx = K.flat_index("sim", seed)
    bank = K.Bank(args.runs, names, dev, clip=D["clip"])
    P_raw = bank.predict(X)
    ds_bank = K.Bank(args.runs, [names[i] for i in idx["D-S"]], dev, clip=D["clip"])
    out = {}
    for gr in B.GROUPS:
        P_est = ds_bank.predict(K.apply_front(X, D["mu"], L[f"Kt__g{gr}"]))
        W = {c: L[f"W__s{seed}__g{gr}__{c}"] for c in CANDS}
        for c in CANDS:
            out[(c, gr)] = (B.cand_pred(c, W, P_raw, P_est, idx) - Y).reshape(nT, T, 7)
    del bank, ds_bank
    return out


def psd_traj(Eres, ys, **over):
    """Per-trajectory metric PSDs: {metric: [nT, F]}, f."""
    from scipy.signal import welch
    kw = dict(E.WELCH); kw.update(over)
    f, P = welch(np.asarray(Eres, np.float64)[:, E.SPEC_START:, :], axis=1, **kw)      # [nT, F, d]
    return f, {"phys": (P * (ys ** 2)[None, None, :]).mean(2), "nmse": P.mean(2)}


def boot_cross_spec(f, Pa, Pb, cs, cu):
    """Pa, Pb [S, nT, F] (groups averaged); two-level draws -> crossing per draw (first sign change, log-linear
    interpolation on FC_BOOT; NaN unless exactly one sign change)."""
    G = E.lp_gain2(f[None, :], FC_BOOT[:, None]) * float(f[1] - f[0])       # [nfc, F]
    dP = Pa - Pb                                                            # [S, nT, F]
    num = np.einsum("bs,bsf->bf", cs, np.einsum("bt,stf->bsf", cu, dP))
    den = (cs.sum(1) * cu.sum(1))[:, None]
    d = (num / den) @ G.T                                                   # [B, nfc]
    return cross_from_curves(FC_BOOT, d)


def cross_from_curves(grid, d):
    s = np.sign(d)
    ch = (s[:, :-1] * s[:, 1:]) < 0
    n = ch.sum(1)
    out = np.full(len(d), np.nan)
    for b in np.where(n == 1)[0]:
        i = int(np.argmax(ch[b]))
        t = d[b, i] / (d[b, i] - d[b, i + 1])
        out[b] = float(np.exp(np.log(grid[i]) + t * (np.log(grid[i + 1]) - np.log(grid[i]))))
    return out, n


# ----------------------------------------------------------------------------- predict
def stage_predict(args):
    t0 = time.time()
    D, apply_condition = K.load_data("sim", args.data_dir)
    dev = K.device()
    ys = D["y_std"].astype(np.float64)
    L = np.load(os.path.join(args.res, "e36_locked.npz"))
    Xc, Yc, g = B.cal_data(D, apply_condition)
    T = int(np.bincount(g)[0])
    rows = np.where(np.isin(g, B.PRED_TRAJ))[0]
    nT = len(B.PRED_TRAJ)
    X, Y = Xc[rows], Yc[rows]
    S, Gn = len(K.SEEDS), len(B.GROUPS)
    PS = {m: np.zeros((S, Gn, len(CANDS), nT, 129)) for m in METRICS}
    PS_sens = {n: {m: np.zeros((S, Gn, len(CANDS), 1 + n // 2)) for m in METRICS} for n in (128, 512)}
    recs, emp = [], {}
    f = None
    for si, seed in enumerate(K.SEEDS):
        Eall = residuals(D, X, Y, nT, T, L, seed, args, dev)
        for gi, gr in enumerate(B.GROUPS):
            for ci_, c in enumerate(CANDS):
                Er = Eall[(c, gr)]
                f, pt = psd_traj(Er, ys)
                for m in METRICS:
                    PS[m][si, gi, ci_] = pt[m]
                for n in (128, 512):
                    _, ps = psd_traj(Er, ys, nperseg=n, noverlap=n // 2)
                    for m in METRICS:
                        PS_sens[n][m][si, gi, ci_] = ps[m].mean(0)
                rec = {"seed": seed, "group": gr, "cand": c}
                for m, sc in (("phys", ys), ("nmse", np.ones(7))):
                    rec[f"r10_{m}"] = B.ma_risk(Er, 10, sc); rec[f"r25_{m}"] = B.ma_risk(Er, 25, sc)
                cv = B.curves(Er, ys)
                emp[(seed, gr, c)] = {m: cv[m].mean(1) for m in METRICS}
                recs.append(rec)
        print(f"predict seed {seed} done {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(recs)
    # self-check against the stored E36 prediction-set risks and curves
    old = pd.read_csv(os.path.join(args.res, "e36_predset_risks.csv"))
    mg = old.merge(R, on=["seed", "group", "cand"], suffixes=("_old", ""))
    chk = {f"max_rel_diff_{c}": float(((mg[f"{c}_old"] - mg[c]).abs() / mg[f"{c}_old"].abs()).max())
           for c in ("r10_phys", "r25_phys", "r10_nmse", "r25_nmse")}
    Cn = {c: i for i, c in enumerate(CANDS)}
    out = []
    levels = [("pooled", [(s, g) for s in range(S) for g in range(Gn)])]
    levels += [(f"seed{K.SEEDS[s]}", [(s, g) for g in range(Gn)]) for s in range(S)]
    levels += [(f"seed{K.SEEDS[s]}_g{B.GROUPS[g]}", [(s, g)]) for s in range(S) for g in range(Gn)]
    for pname, a, b in PAIRS:
        for m in METRICS:
            for lev, cells in levels:
                Pa = np.mean([PS[m][s, g, Cn[a]].mean(0) for s, g in cells], 0)
                Pb = np.mean([PS[m][s, g, Cn[b]].mean(0) for s, g in cells], 0)
                sp = E.spectral_crossing(f, Pa, Pb)
                sel = R[R.apply(lambda r: (K.SEEDS.index(r.seed), B.GROUPS.index(r.group)) in cells, axis=1)]
                ra = sel[sel.cand == a][[f"r10_{m}", f"r25_{m}"]].mean(); rb = sel[sel.cand == b][[f"r10_{m}", f"r25_{m}"]].mean()
                Sa, Wa = B.sw_fit(ra.iloc[0], ra.iloc[1]); Sb, Wb = B.sw_fit(rb.iloc[0], rb.iloc[1])
                pc = B.predict_cross(Sa, Wa, Sb, Wb)
                ca = np.mean([emp[(K.SEEDS[s], B.GROUPS[g], a)][m] for s, g in cells], 0)
                cb = np.mean([emp[(K.SEEDS[s], B.GROUPS[g], b)][m] for s, g in cells], 0)
                sc = B.sign_changes(B.FGRID, (ca - cb)[3:])
                rec = {"pair": pname, "a": a, "b": b, "metric": m, "level": lev,
                       "f_spec": sp["f"], "spec_n_roots": sp["n"], "spec_roots": json.dumps(sp["roots"]),
                       "spec_diff_at_5": sp["diff_at_5"], "spec_diff_at_40": sp["diff_at_40"],
                       "f_cont": pc["f_cont"], "f_disc": pc["f_disc"], "L_star": pc["L_star"], "formula_valid": pc["valid"],
                       "f_emp": B.unique_cross(sc), "emp_n_cross": sc["n"]}
                if lev == "pooled":
                    for n in (128, 512):
                        fs_ = np.fft.rfftfreq(n, 1.0 / E.FS)
                        Pa_ = PS_sens[n][m][:, :, Cn[a]].mean((0, 1)); Pb_ = PS_sens[n][m][:, :, Cn[b]].mean((0, 1))
                        rec[f"f_spec_nperseg{n}"] = E.spectral_crossing(fs_, Pa_, Pb_)["f"]
                    cs, cu = K.boot_counts(S, nT, K.N_BOOT, BOOT_PRED)
                    fb, nb = boot_cross_spec(f, PS[m][:, :, Cn[a]].mean(1), PS[m][:, :, Cn[b]].mean(1), cs, cu)
                    rec.update({"spec_boot_lo": float(np.nanpercentile(fb, 2.5)), "spec_boot_hi": float(np.nanpercentile(fb, 97.5)),
                                "spec_boot_frac_unique": float(np.mean(nb == 1)), "spec_boot_seed": BOOT_PRED})
                out.append(rec)
    P = pd.DataFrame(out)
    P.to_csv(os.path.join(args.res, "e39_spec_predictions.csv"), index=False)
    R.to_csv(os.path.join(args.res, "e39_spec_predset_risks.csv"), index=False)
    np.savez_compressed(os.path.join(args.res, "e39_spec_pred_psd.npz"), f=f, cands=np.array(CANDS),
                        **{f"PS_{m}": PS[m].astype(np.float32) for m in METRICS})
    json.dump({"selfcheck_vs_e36_predset_risks": chk, "welch": E.WELCH, "spec_start": E.SPEC_START,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(args.res, "e39_spec_predict_meta.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250)
    print(json.dumps(chk))
    print(P[P.level == "pooled"][["pair", "metric", "f_spec", "spec_n_roots", "spec_boot_lo", "spec_boot_hi", "f_cont",
                                 "f_disc", "f_emp", "f_spec_nperseg128", "f_spec_nperseg512"]].to_string())
    print("E39_SPEC_PREDICT_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- measurement on a test set
def measure(args, which):
    t0 = time.time()
    D, apply_condition = K.load_data("sim", args.data_dir)
    dev = K.device()
    ys = D["y_std"].astype(np.float64)
    L = np.load(os.path.join(args.res, "e36_locked.npz"))
    if which == "orig":
        X = np.asarray(apply_condition(D["X"]["test"], "test", f"O1:{B.RHO}"), np.float32)
        Y = D["Y"]["test"].astype(np.float64); g = np.asarray(D["groups"]["test"])
    elif which == "e38":
        import e34_e38_adapter as A
        X0, Y, g = A.test_role("sim")
        X = A.noisy_test("sim", X0, {"kind": "orig", "cond": f"O1:{B.RHO}"}, A.noise_seeds("sim")[0], g)
    else:
        X0, Y, g = E.e39_test_role("test")
        X = E.e39_noisy(X0, {"kind": "orig", "cond": f"O1:{B.RHO}"}, g)
    nT = len(np.unique(g)); T = len(g) // nT
    S, Gn = len(K.SEEDS), len(B.GROUPS)
    MS = {m: np.zeros((S, Gn, len(CANDS), 3 + len(B.FGRID), nT)) for m in METRICS}
    PT = {m: np.zeros((S, Gn, len(CANDS), 129)) for m in METRICS}
    f = None
    for si, seed in enumerate(K.SEEDS):
        Eall = residuals(D, np.asarray(X, np.float32), Y, nT, T, L, seed, args, dev)
        for gi, gr in enumerate(B.GROUPS):
            for ci_, c in enumerate(CANDS):
                cv = B.curves(Eall[(c, gr)], ys)
                f, pt = psd_traj(Eall[(c, gr)], ys)
                for m in METRICS:
                    MS[m][si, gi, ci_] = cv[m]
                    PT[m][si, gi, ci_] = pt[m].mean(0)
        print(f"[{which}] seed {seed} done {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(args.res, f"e39_spec_ms_{which}.npz"), **{f"MS_{m}": MS[m] for m in METRICS},
                        **{f"PT_{m}": PT[m] for m in METRICS}, f=f)
    return MS, PT, f, nT


def compare(args, which):
    MS, PT, f, nT = measure(args, which)
    P = pd.read_csv(os.path.join(args.res, "e39_spec_predictions.csv"))
    Cn = {c: i for i, c in enumerate(CANDS)}
    S = len(K.SEEDS)
    cs, cu = K.boot_counts(S, nT, K.N_BOOT, BOOT_TEST)
    rows = []
    for pname, a, b in PAIRS:
        for m in METRICS:
            Mg = MS[m].mean(1)                                          # [S, C, F, T]
            levels = [("pooled", Mg[:, :, 3:, :].mean((0, 3)), PT[m].mean((0, 1)))]
            levels += [(f"seed{K.SEEDS[s]}", Mg[s, :, 3:, :].mean(2), PT[m][s].mean(0)) for s in range(S)]
            for lev, cur, pt in levels:
                sc = B.sign_changes(B.FGRID, cur[Cn[a]] - cur[Cn[b]])
                fm = B.unique_cross(sc)
                spt = E.spectral_crossing(f, pt[Cn[a]], pt[Cn[b]])
                pr = P[(P.pair == pname) & (P.metric == m) & (P.level == lev)].iloc[0]
                rec = {"test": which, "pair": pname, "a": a, "b": b, "metric": m, "level": lev, "f_measured": fm,
                       "n_cross": sc["n"], "crossings": json.dumps(sc["crossings"]),
                       "f_spec_on_test_residuals_diag": spt["f"]}
                for k in ("f_spec", "f_cont", "f_disc", "f_emp"):
                    rec[f"pred_{k}"] = pr[k]
                    rec[f"err_{k}"] = pr[k] - fm if np.isfinite(pr[k]) and np.isfinite(fm) else np.nan
                if lev == "pooled":
                    rec["pred_spec_boot_lo"] = pr["spec_boot_lo"]; rec["pred_spec_boot_hi"] = pr["spec_boot_hi"]
                    # bootstrap of the measured crossing (seed x trajectory, groups averaged)
                    d = Mg[:, Cn[a], 3:, :] - Mg[:, Cn[b], 3:, :]       # [S, F, T]
                    num = np.einsum("bs,bsf->bf", cs, np.einsum("bt,sft->bsf", cu, d))
                    fb, nb = cross_from_curves(B.FGRID, num / (cs.sum(1) * cu.sum(1))[:, None])
                    rec.update({"meas_boot_lo": float(np.nanpercentile(fb, 2.5)), "meas_boot_hi": float(np.nanpercentile(fb, 97.5)),
                                "meas_boot_frac_unique": float(np.mean(nb == 1)), "meas_boot_seed": BOOT_TEST,
                                "abs_err_spec_lt_cont": bool(abs(rec["err_f_spec"]) < abs(rec["err_f_cont"]))
                                if np.isfinite(rec["err_f_spec"]) and np.isfinite(rec["err_f_cont"]) else None})
                    # 5 / 40 Hz and raw differences (as e36 stage_test)
                    for fi, fl in enumerate(["raw", "5", "40"]):
                        V = np.stack([Mg[:, Cn[a], fi, :], Mg[:, Cn[b], fi, :]], -1)
                        ptv, dr = K.boot_means(V, np.ones(nT), cs, cu)
                        tr = np.sqrt if m == "phys" else (lambda x: x)
                        db = tr(dr[:, 0]) - tr(dr[:, 1])
                        sm = K.seed_means(V, np.ones(nT))
                        ps = tr(sm[:, 0]) - tr(sm[:, 1])
                        rec.update({f"diff_{fl}": tr(ptv[0]) - tr(ptv[1]), f"diff_{fl}_lo": np.percentile(db, 2.5),
                                    f"diff_{fl}_hi": np.percentile(db, 97.5), f"diff_{fl}_seeds_pos": int(np.sum(ps > 0))})
                rows.append(rec)
    O = pd.DataFrame(rows)
    O.to_csv(os.path.join(args.res, f"e39_spec_{'dev_' + which if which != 'e39' else 'e39'}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(O[O.level == "pooled"][["pair", "metric", "f_measured", "meas_boot_lo", "meas_boot_hi", "pred_f_spec", "pred_f_cont",
                                  "pred_f_disc", "pred_f_emp", "f_spec_on_test_residuals_diag", "diff_5", "diff_40"]].to_string())
    print(f"E39_SPEC_{which.upper()}_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--stage", required=True, choices=["predict", "devtest", "e39"])
    args = ap.parse_args()
    if args.stage == "predict":
        stage_predict(args)
    elif args.stage == "devtest":
        compare(args, "orig"); compare(args, "e38")
    else:
        compare(args, "e39")


if __name__ == "__main__":
    main()
