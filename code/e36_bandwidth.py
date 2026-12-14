"""E36: task bandwidth on independent trajectories (simulated arm, O1-M, open-loop spurious interaction torque).

Pairs (a = attenuating candidate, b = reference); risk difference diff(f) = risk_a(f) - risk_b(f)
  main   a = D-S behind the label-free input estimator (front end 'full' of E34 = eq. (S27), noise variances from
             the fitting group only) + W1;          b = D-S, W0 (simplex; = 'D-S:W-Q5' of E27)
  sup1   a = D-S + null, W1 (raw inputs)         b = D-S, W0
  sup2   a = D-M, W0                             b = D-S, W0
  sup3   a = D-S + estimator, W1                 b = single MLP (bn_mlp, weight 1, uncalibrated, as E27)

Stages
  repro    old E27 protocol through e27_common (weights 'D-S:W-Q5', 'D-S|est:W-Q5', 'D-S+null:W-Q5', 'D-M:W-Q5',
           'B-N'; groups 0-2 of 10 trajectories; low-pass initialised at the first sample; S/W from moving averages
           on the 40 test trajectories) -> e36_repro.csv, compared with results/sim/e27_filtered.csv, e27_crossing.csv
  predict  new design, NO test data touched: the 100 O1-M calibration trajectories (manuscript noise) are split
           into fitting groups 0-2 (trajectories 0-9, 10-19, 20-29; weights and estimator noise statistics) and the
           prediction set (trajectories 30-99). On the prediction set, per candidate: causal moving-average residual
           risks r10, r25 (window inside each trajectory, both evaluated from the 25th sample on),
           W = (r10 - r25)/(1/10 - 1/25), S = r25 - W/25, L* = (W_b - W_a)/(S_a - S_b); invalid ('no valid
           internal crossing') if |S_a - S_b| <= 1e-12 max(|S_a|,|S_b|), any S or W < 0, L* not finite or L* <= 1.
           f_cont = fs/(pi L*), f_disc = fs/(2 pi) log((L*+1)/(L*-1)), fs = 100 Hz; empirical baseline = unique sign
           change of the filtered risk difference on the prediction set (same filter and grid as the test).
           -> e36_locked.npz (weights, estimator matrices), e36_predictions.csv, e36_predictions_locked.json
  test     locked weights and predictions; first-order causal low-pass a_f = exp(-2 pi f/fs),
           z_t = a_f z_{t-1} + (1 - a_f) e_t per trajectory with z_{-1} = 0, the first WARMUP = 100 samples (1 s)
           dropped; mean square over (trajectory, t >= 100, joint) per seed and fitting group, averaged over the
           groups within a seed; RMS = sqrt of the pooled mean square (N m, unstandardized residuals) and nMSE
           (residuals standardized per joint by the training scale). 5 and 40 Hz computed explicitly; 79-point log
           grid 1-50 Hz, every sign change located by linear interpolation in log f; exact zeros recorded.
           --test_npz/--noise_seed evaluate new trajectories (E38) with the locked rules.
           -> e36_test[_tag].csv, e36_crossings[_tag].csv, e36_fig5[_tag].csv
python e36_bandwidth.py --stage repro   --data_dir ../data_sim --runs ../runs25/sim --frozen ../runs25/sim/frozen.json --res ../results/sim
python e36_bandwidth.py --stage predict --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim
python e36_bandwidth.py --stage test    --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim [--test_npz F --noise_seed S --tag T]
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e34_common as K  # noqa: E402

FS = 100.0
WARMUP = 100                      # samples dropped after the zero-initialised filter (test and empirical baseline)
MA_START = 24                     # 0-based index of the 25th sample: first sample of both moving-average windows
FGRID = np.geomspace(1.0, 50.0, 79)
F_EXPLICIT = [5.0, 40.0]
RHO = 0.7
GROUPS = [0, 1, 2]
PRED_TRAJ = list(range(30, 100))
BOOT_SEED = 3601
CANDS = ["DS_W0", "DS_est_W1", "DS_null_W1", "DM_W0", "MLP"]
PAIRS = [("main", "DS_est_W1", "DS_W0"), ("sup1_null", "DS_null_W1", "DS_W0"), ("sup2_DM", "DM_W0", "DS_W0"),
         ("sup3_est_vs_MLP", "DS_est_W1", "MLP")]
METRICS = ["phys", "nmse"]


# ----------------------------------------------------------------------------- filters and statistics
def lowpass_zero(E, f):
    """z_t = a z_{t-1} + (1-a) e_t along axis 1, z_{-1} = 0."""
    a = math.exp(-2.0 * math.pi * f / FS)
    return lfilter([1.0 - a], [1.0, -a], E, axis=1)


def ms_traj(E, scale):
    """Per-trajectory mean square over t >= WARMUP and joints. E [n,T,d] standardized; scale [d] (y_std for N m)."""
    Z = E[:, WARMUP:, :] * scale
    return (Z ** 2).mean((1, 2))


def curves(E, ys):
    """Per-trajectory mean squares for raw, explicit and grid frequencies, both metrics.
    Returns dict metric -> [n_f, n_traj] with f order: raw, 5, 40, FGRID."""
    out = {m: [] for m in METRICS}
    for f in [None] + F_EXPLICIT + list(FGRID):
        Ef = E if f is None else lowpass_zero(E, f)
        out["phys"].append(ms_traj(Ef, ys))
        out["nmse"].append(ms_traj(Ef, np.ones_like(ys)))
    return {m: np.stack(v) for m, v in out.items()}


def ma_risk(E, L, scale):
    """Causal L-step moving average inside each trajectory, evaluated for t >= MA_START."""
    c = np.cumsum(np.concatenate([np.zeros_like(E[:, :1]), E], 1), 1)
    ma = (c[:, L:] - c[:, :-L]) / L                  # index j <-> time t = j + L - 1
    ma = ma[:, MA_START - (L - 1):, :] * scale
    return float((ma ** 2).mean())


def sw_fit(r10, r25):
    W = (r10 - r25) / (1.0 / 10 - 1.0 / 25)
    return r25 - W / 25.0, W


def predict_cross(Sa, Wa, Sb, Wb):
    rec = {"S_a": Sa, "W_a": Wa, "S_b": Sb, "W_b": Wb}
    den = Sa - Sb
    reason = ""
    if min(Sa, Wa, Sb, Wb) < 0:
        reason = "negative_power"
    elif abs(den) <= 1e-12 * max(abs(Sa), abs(Sb), 1e-300):
        reason = "degenerate_denominator"
    else:
        L = (Wb - Wa) / den
        rec["L_star"] = L
        if not np.isfinite(L) or L <= 1.0:
            reason = "L_star_le_1"
        else:
            rec["f_cont"] = FS / (math.pi * L)
            rec["f_disc"] = FS / (2 * math.pi) * math.log((L + 1.0) / (L - 1.0))
            rec["orientation"] = "a_worse_low_f" if den > 0 else "a_better_low_f"
    rec.setdefault("L_star", np.nan); rec.setdefault("f_cont", np.nan); rec.setdefault("f_disc", np.nan)
    rec["valid"] = reason == ""
    rec["invalid_reason"] = reason
    return rec


def sign_changes(fgrid, diff):
    """All sign changes of diff on the grid (log-linear interpolation), exact zeros and zero runs."""
    s = np.sign(diff)
    zeros = [float(fgrid[i]) for i in range(len(diff)) if diff[i] == 0]
    nz = np.where(s != 0)[0]
    cross = []
    for i, j in zip(nz[:-1], nz[1:]):
        if s[i] == s[j]:
            continue
        if j == i + 1:
            t = diff[i] / (diff[i] - diff[j])
            f = float(np.exp(np.log(fgrid[i]) + t * (np.log(fgrid[j]) - np.log(fgrid[i]))))
            cross.append({"f": f, "dir": "pos_to_neg" if s[i] > 0 else "neg_to_pos", "via_zero_run": False})
        else:
            f = float(np.sqrt(fgrid[i + 1] * fgrid[j - 1]))
            cross.append({"f": f, "dir": "pos_to_neg" if s[i] > 0 else "neg_to_pos", "via_zero_run": True})
    return {"n": len(cross), "crossings": cross, "zeros": zeros, "sign_low": int(s[0]), "sign_high": int(s[-1])}


def unique_cross(sc):
    return sc["crossings"][0]["f"] if sc["n"] == 1 else np.nan


# ----------------------------------------------------------------------------- shared prediction helpers
def setup(args):
    D, apply_condition = K.load_data("sim", args.data_dir)
    return D, apply_condition


def fit_group(bank_P_raw, P_est, Y, idx):
    """Weights of every candidate from fitting-group predictions. bank_P_raw [11, n, 7], P_est [5, n, 7]."""
    from e35_labelsplit import pooled_from_preds
    W = {}
    info = {}
    for cand, P, rule in (("DS_W0", bank_P_raw[idx["D-S"]], "W0"), ("DS_null_W1", bank_P_raw[idx["D-S"]], "W1"),
                          ("DM_W0", bank_P_raw[idx["D-M"]], "W0"), ("DS_est_W1", P_est, "W1")):
        w, inf = K.fit_rules(*pooled_from_preds(P, Y))
        W[cand] = w[rule]
        info[cand] = {"risk_cal": inf[{"W0": "R0_cal", "W1": "R1_cal"}[rule]], "null": float(1 - w[rule].sum()),
                      "monotone_ok": inf["monotone_ok"], "kkt_W1": inf["kkt_W1"]}
    W["MLP"] = np.ones(1)
    return W, info


def cand_pred(cand, W, P_raw, P_est, idx):
    if cand == "DS_est_W1":
        return np.einsum("m,mnl->nl", W[cand], P_est)
    if cand == "MLP":
        return P_raw[idx["MLP"][0]]
    blk = "D-M" if cand.startswith("DM") else "D-S"
    return np.einsum("m,mnl->nl", W[cand], P_raw[idx[blk]])


def cal_data(D, apply_condition):
    Xc = np.asarray(apply_condition(D["X"]["cal"], "cal", f"O1:{RHO}"), np.float32)
    Yc = D["Y"]["cal"].astype(np.float64)
    g = np.asarray(D["groups"]["cal"])
    return Xc, Yc, g


# ----------------------------------------------------------------------------- stage predict
def stage_predict(args):
    t0 = time.time()
    D, apply_condition = setup(args)
    dev = K.device()
    ys = D["y_std"].astype(np.float64)
    Xc, Yc, g = cal_data(D, apply_condition)
    T = int(np.bincount(g)[0])
    pred_rows = np.where(np.isin(g, PRED_TRAJ))[0]
    fit_rows = {gr: np.where(np.isin(g, np.arange(10 * gr, 10 * gr + 10)))[0] for gr in GROUPS}
    locked = {}
    est = {}
    for gr in GROUPS:
        vh = K.v_hat(Xc[fit_rows[gr]], D["v_train"])
        Kt, info = K.frontend("full", D["Sig"], vh)
        est[gr] = Kt
        locked[f"Kt__g{gr}"] = Kt; locked[f"vhat__g{gr}"] = vh
        print(f"group {gr}: estimator cond {info['cond']:.2f} pinv {info['pinv']}, rho_hat "
              f"{np.sqrt(vh[:14].mean()):.4f}", flush=True)
    recs, wrows = [], []
    emp = {}                                                # (seed, group, cand) -> {metric: [n_f] pooled}
    for seed in K.SEEDS:
        names, idx = K.flat_index("sim", seed)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        P_raw_all = bank.predict(Xc)
        ds_bank = K.Bank(args.runs, [names[i] for i in idx["D-S"]], dev, clip=D["clip"])
        for gr in GROUPS:
            rows_g = np.concatenate([fit_rows[gr], pred_rows])
            P_est_all = ds_bank.predict(K.apply_front(Xc[rows_g], D["mu"], est[gr]))
            nf = len(fit_rows[gr])
            W, info = fit_group(P_raw_all[:, fit_rows[gr]], P_est_all[:, :nf], Yc[fit_rows[gr]], idx)
            for cand in CANDS:
                locked[f"W__s{seed}__g{gr}__{cand}"] = W[cand]
                wrows.append({"seed": seed, "group": gr, "cand": cand, "weights": K.jlist(W[cand]),
                              **({k: v for k, v in info[cand].items()} if cand in info else {})})
            Pr, Pe = P_raw_all[:, pred_rows], P_est_all[:, nf:]
            Yp = Yc[pred_rows]
            for cand in CANDS:
                E = (cand_pred(cand, W, Pr, Pe, idx) - Yp).reshape(len(PRED_TRAJ), T, 7)
                rec = {"seed": seed, "group": gr, "cand": cand}
                for m, sc in (("phys", ys), ("nmse", np.ones(7))):
                    rec[f"r10_{m}"] = ma_risk(E, 10, sc); rec[f"r25_{m}"] = ma_risk(E, 25, sc)
                    rec[f"r1_{m}"] = float(((E[:, MA_START:, :] * sc) ** 2).mean())
                cv = curves(E, ys)
                emp[(seed, gr, cand)] = {m: cv[m].mean(1) for m in METRICS}
                recs.append(rec)
            print(f"seed {seed} group {gr} done {time.time() - t0:.0f}s", flush=True)
        del bank, ds_bank, P_raw_all
    R = pd.DataFrame(recs)
    # --------------------------------------------------- predictions (fixed before any test data is read)
    prow = []
    fl = ["raw"] + [f"{f:g}" for f in F_EXPLICIT] + [f"{f:.6g}" for f in FGRID]
    for pname, a, b in PAIRS:
        for metric in METRICS:
            for level in ["pooled"] + [f"seed{s}" for s in K.SEEDS] + [f"seed{s}_g{gr}" for s in K.SEEDS for gr in GROUPS]:
                if level == "pooled":
                    sel = R
                    ekeys = [(s, gr) for s in K.SEEDS for gr in GROUPS]
                elif "_g" in level:
                    s, gr = int(level[4:].split("_g")[0]), int(level.split("_g")[1])
                    sel = R[(R.seed == s) & (R.group == gr)]; ekeys = [(s, gr)]
                else:
                    s = int(level[4:]); sel = R[R.seed == s]; ekeys = [(s, gr) for gr in GROUPS]
                ra = sel[sel.cand == a][[f"r10_{metric}", f"r25_{metric}"]].mean()
                rb = sel[sel.cand == b][[f"r10_{metric}", f"r25_{metric}"]].mean()
                Sa, Wa = sw_fit(ra.iloc[0], ra.iloc[1]); Sb, Wb = sw_fit(rb.iloc[0], rb.iloc[1])
                pc = predict_cross(Sa, Wa, Sb, Wb)
                ca = np.mean([emp[(s, gr, a)][metric] for s, gr in ekeys], 0)
                cb = np.mean([emp[(s, gr, b)][metric] for s, gr in ekeys], 0)
                sc = sign_changes(FGRID, (ca - cb)[3:])
                prow.append({"pair": pname, "a": a, "b": b, "metric": metric, "level": level, **pc,
                             "f_emp": unique_cross(sc), "emp_n_cross": sc["n"],
                             "emp_crossings": json.dumps(sc["crossings"]), "emp_zeros": json.dumps(sc["zeros"]),
                             "r10_a": ra.iloc[0], "r25_a": ra.iloc[1], "r10_b": rb.iloc[0], "r25_b": rb.iloc[1]})
    P = pd.DataFrame(prow)
    np.savez_compressed(os.path.join(args.res, "e36_locked.npz"), **locked)
    P.to_csv(os.path.join(args.res, "e36_predictions.csv"), index=False)
    R.to_csv(os.path.join(args.res, "e36_predset_risks.csv"), index=False)
    pd.DataFrame(wrows).to_csv(os.path.join(args.res, "e36_weights.csv"), index=False)
    E = pd.DataFrame([{"seed": s, "group": gr, "cand": c, "metric": m, "f": fl[i], "ms": emp[(s, gr, c)][m][i]}
                      for (s, gr, c) in emp for m in METRICS for i in range(len(fl))])
    E.to_csv(os.path.join(args.res, "e36_predset_curves.csv"), index=False)
    lock = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": "predictions fixed before reading test data",
            "predictions": P[P.level == "pooled"][["pair", "metric", "L_star", "f_cont", "f_disc", "f_emp", "valid",
                                                    "invalid_reason", "emp_n_cross"]].to_dict("records"),
            "locked_npz_sha256": K.sha256_file(os.path.join(args.res, "e36_locked.npz")),
            "predictions_csv_sha256": K.sha256_file(os.path.join(args.res, "e36_predictions.csv")),
            "constants": {"FS": FS, "WARMUP": WARMUP, "MA_START": MA_START, "RHO": RHO, "GROUPS": GROUPS,
                          "PRED_TRAJ": [PRED_TRAJ[0], PRED_TRAJ[-1]], "FGRID": [1.0, 50.0, 79]}}
    json.dump(lock, open(os.path.join(args.res, "e36_predictions_locked.json"), "w"), indent=1, default=float)
    print(P[P.level == "pooled"][["pair", "metric", "L_star", "f_cont", "f_disc", "f_emp", "valid"]].to_string())
    print("E36_PREDICT_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- stage test
def stage_test(args):
    t0 = time.time()
    D, apply_condition = setup(args)
    dev = K.device()
    ys = D["y_std"].astype(np.float64)
    L = np.load(os.path.join(args.res, "e36_locked.npz"))
    P = pd.read_csv(os.path.join(args.res, "e36_predictions.csv"))
    tag = f"_{args.tag}" if args.tag else ""
    if args.noise_source == "e38":            # E38 hold-out: inputs and noise streams of e38_data (adapter only)
        import e34_e38_adapter as A
        X0, Yt, gt = A.test_role("sim")
        Xt = A.noisy_test("sim", X0, {"kind": "orig", "cond": f"O1:{RHO}"}, A.noise_seeds("sim")[0], gt)
    elif args.test_npz:
        X0, Yt, gt, _ = K.npz_to_xy(args.test_npz, D)
        xi = np.random.default_rng(int(args.noise_seed)).standard_normal((len(X0), 21))
        Xt = K.add_noise(X0, RHO, xi, K.channel_mask(14))
        Yt = Yt.astype(np.float64)
    else:
        Xt = np.asarray(apply_condition(D["X"]["test"], "test", f"O1:{RHO}"), np.float32)
        Yt = D["Y"]["test"].astype(np.float64); gt = np.asarray(D["groups"]["test"])
    nT = len(np.unique(gt)); T = len(gt) // nT
    nf = 3 + len(FGRID)
    MS = {m: np.zeros((len(K.SEEDS), len(GROUPS), len(CANDS), nf, nT)) for m in METRICS}
    MA = {m: np.zeros((len(K.SEEDS), len(GROUPS), len(CANDS), 2)) for m in METRICS}   # r10, r25 of test residuals
    for si, seed in enumerate(K.SEEDS):
        names, idx = K.flat_index("sim", seed)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        P_raw = bank.predict(Xt)
        ds_bank = K.Bank(args.runs, [names[i] for i in idx["D-S"]], dev, clip=D["clip"])
        for gi, gr in enumerate(GROUPS):
            P_est = ds_bank.predict(K.apply_front(Xt, D["mu"], L[f"Kt__g{gr}"]))
            W = {c: L[f"W__s{seed}__g{gr}__{c}"] for c in CANDS}
            for ci_, cand in enumerate(CANDS):
                E = (cand_pred(cand, W, P_raw, P_est, idx) - Yt).reshape(nT, T, 7)
                cv = curves(E, ys)
                for m in METRICS:
                    MS[m][si, gi, ci_] = cv[m]
                    sc = ys if m == "phys" else np.ones(7)
                    MA[m][si, gi, ci_] = [ma_risk(E, 10, sc), ma_risk(E, 25, sc)]
        print(f"seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank, ds_bank
    np.savez_compressed(os.path.join(args.res, f"e36_test_ms{tag}.npz"), **{f"MS_{m}": MS[m] for m in METRICS})
    Mg = {m: MS[m].mean(1) for m in METRICS}            # [seed, cand, f, traj], groups averaged within seed
    C = {c: i for i, c in enumerate(CANDS)}
    cs, cu = K.boot_counts(len(K.SEEDS), nT, K.N_BOOT, BOOT_SEED)
    cs1 = np.ones_like(cs)
    nunit = np.ones(nT)
    rows, crows, f5 = [], [], []
    flab = ["raw"] + [f"{f:g}" for f in F_EXPLICIT]
    for pname, a, b in PAIRS:
        for m in METRICS:
            # 5 / 40 Hz and raw differences with bootstrap (seed x trajectory, and trajectory only)
            for fi, fl in enumerate(flab):
                Va = Mg[m][:, C[a], fi, :]; Vb = Mg[m][:, C[b], fi, :]
                V = np.stack([Va, Vb], -1)
                pt, dr = K.boot_means(V, nunit, cs, cu)
                _, dr1 = K.boot_means(V, nunit, cs1, cu)
                tr = np.sqrt if m == "phys" else (lambda x: x)
                d_pt = tr(pt[0]) - tr(pt[1])
                d_b = tr(dr[:, 0]) - tr(dr[:, 1]); d_b1 = tr(dr1[:, 0]) - tr(dr1[:, 1])
                sm = K.seed_means(V, nunit)
                per_seed = tr(sm[:, 0]) - tr(sm[:, 1])
                rows.append({"pair": pname, "a": a, "b": b, "metric": m, "f": fl,
                             "value_a": tr(pt[0]), "value_b": tr(pt[1]), "diff": d_pt,
                             "ci_lo": np.percentile(d_b, 2.5), "ci_hi": np.percentile(d_b, 97.5),
                             "ci_traj_lo": np.percentile(d_b1, 2.5), "ci_traj_hi": np.percentile(d_b1, 97.5),
                             "seeds_pos": int(np.sum(per_seed > 0)), "per_seed": K.jlist(per_seed),
                             "unit": "N m (RMS)" if m == "phys" else "nMSE"})
            # measured crossings: pooled curve, per seed, per seed x group
            levels = [("pooled", MS[m][:, :, :, 3:, :].mean((0, 1, 4)))]
            levels += [(f"seed{s}", MS[m][si, :, :, 3:, :].mean((0, 3))) for si, s in enumerate(K.SEEDS)]
            levels += [(f"seed{s}_g{gr}", MS[m][si, gi, :, 3:, :].mean(2)) for si, s in enumerate(K.SEEDS)
                       for gi, gr in enumerate(GROUPS)]
            for lev, cur in levels:
                diff = cur[C[a]] - cur[C[b]]
                sc = sign_changes(FGRID, diff)
                pr = P[(P.pair == pname) & (P.metric == m) & (P.level == lev)]
                rec = {"pair": pname, "a": a, "b": b, "metric": m, "level": lev, "n_cross": sc["n"],
                       "f_measured": unique_cross(sc), "crossings": json.dumps(sc["crossings"]),
                       "zeros": json.dumps(sc["zeros"]), "sign_low": sc["sign_low"], "sign_high": sc["sign_high"],
                       "status": "unique" if sc["n"] == 1 else ("none" if sc["n"] == 0 else "multiple")}
                if len(pr):
                    pr = pr.iloc[0]
                    for k in ("f_cont", "f_disc", "f_emp"):
                        rec[f"pred_{k}"] = pr[k]
                        ok = np.isfinite(pr[k]) and np.isfinite(rec["f_measured"])
                        rec[f"err_{k}_Hz"] = pr[k] - rec["f_measured"] if ok else np.nan
                        rec[f"pred_{k}_in_range"] = bool(np.isfinite(pr[k]) and 1.0 <= pr[k] <= 50.0)
                    rec["pred_valid"] = bool(pr["valid"]); rec["pred_invalid_reason"] = pr["invalid_reason"]
                crows.append(rec)
                if lev == "pooled":
                    for i, f in enumerate(FGRID):
                        va, vb = cur[C[a], i], cur[C[b], i]
                        tr = np.sqrt if m == "phys" else (lambda x: x)
                        f5.append({"pair": pname, "a": a, "b": b, "metric": m, "kind": "curve", "f": f,
                                   "value_a": tr(va), "value_b": tr(vb), "diff_ms": va - vb, "diff_value": tr(va) - tr(vb)})
    T_ = pd.DataFrame(rows); CR = pd.DataFrame(crows)
    T_.to_csv(os.path.join(args.res, f"e36_test{tag}.csv"), index=False)
    CR.to_csv(os.path.join(args.res, f"e36_crossings{tag}.csv"), index=False)
    # crossing proportions over seeds and seed x group fits
    prop = []
    for (pname, m), sub in CR.groupby(["pair", "metric"]):
        for lv, mask in (("seed", sub.level.str.match(r"^seed\d$")), ("seed_group", sub.level.str.contains("_g"))):
            s = sub[mask]
            prop.append({"pair": pname, "metric": m, "over": lv, "n": len(s),
                         "frac_unique": float((s.status == "unique").mean()), "frac_none": float((s.status == "none").mean()),
                         "frac_multiple": float((s.status == "multiple").mean()),
                         "frac_pred_cont_valid": float(s.pred_f_cont.notna().mean()),
                         "mean_abs_err_cont_Hz": float(s["err_f_cont_Hz"].abs().mean()),
                         "mean_abs_err_disc_Hz": float(s["err_f_disc_Hz"].abs().mean()),
                         "mean_abs_err_emp_Hz": float(s["err_f_emp_Hz"].abs().mean()),
                         "n_err_cont": int(s["err_f_cont_Hz"].notna().sum()), "n_err_disc": int(s["err_f_disc_Hz"].notna().sum()),
                         "n_err_emp": int(s["err_f_emp_Hz"].notna().sum())})
    pd.DataFrame(prop).to_csv(os.path.join(args.res, f"e36_crossprop{tag}.csv"), index=False)
    # figure-5 table: raw / 5 / 40 Hz RMS rows, pooled curves, predicted and measured crossings
    for _, r in T_.iterrows():
        f5.append({"pair": r["pair"], "a": r["a"], "b": r["b"], "metric": r["metric"], "kind": f"point_{r['f']}",
                   "f": {"raw": np.inf, "5": 5.0, "40": 40.0}[r["f"]], "value_a": r["value_a"], "value_b": r["value_b"],
                   "diff_value": r["diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]})
    for _, r in CR[CR.level == "pooled"].iterrows():
        f5.append({"pair": r["pair"], "a": r["a"], "b": r["b"], "metric": r["metric"], "kind": "measured_crossing",
                   "f": r["f_measured"], "note": r["crossings"]})
        for k in ("f_cont", "f_disc", "f_emp"):
            f5.append({"pair": r["pair"], "a": r["a"], "b": r["b"], "metric": r["metric"], "kind": f"predicted_{k}",
                       "f": r.get(f"pred_{k}", np.nan)})
    pd.DataFrame(f5).to_csv(os.path.join(args.res, f"e36_fig5{tag}.csv"), index=False)
    posthoc_ref_w1(args, tag, MS, MA, cs, cu, nT)
    print(T_[T_.pair == "main"][["metric", "f", "value_a", "value_b", "diff", "ci_lo", "ci_hi", "seeds_pos"]].to_string())
    print(CR[CR.level == "pooled"][["pair", "metric", "n_cross", "f_measured", "pred_f_cont", "pred_f_disc", "pred_f_emp"]].to_string())
    print("E36_TEST_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- post-hoc reference D-S W1
POSTHOC_REFS = [("DS_W0", "pre-specified reference (main pair)"),
                ("DS_null_W1", "POST HOC diagnostic reference: D-S W1 of the same fitting group (raw inputs; "
                               "= candidate DS_null_W1, weights already locked in e36_locked.npz)")]


def posthoc_ref_w1(args, tag, MS, MA, cs, cu, nT):
    """POST HOC (added after the test results, on request after the independent V2 verification):
    a = D-S + estimator + W1 against two references b in {D-S W0 (pre-specified), D-S W1 (post hoc)}; with
    b = D-S W1 only the front end differs. Nothing is refitted: all weights are the locked ones.
    Output e36_ref_w1[_tag].csv:
      kind = endpoint            raw / 5 / 40 Hz RMS (N m) and nMSE, difference a - b, two-level bootstrap
                                 (same draws as e36_test.csv, seed 3601) and trajectory-only interval
      kind = crossing_measured   all sign changes on the 79-point grid (pooled, per seed, per seed x group)
      kind = formula             S/W formula (r10, r25 from sample 25) on the 70 prediction trajectories (from
                                 e36_predset_*; post hoc for the W1 reference) and, as a DIAGNOSTIC, the same
                                 formula on the 40 test residuals; plus the empirical scan crossing of the same set.
    The locked predictions (e36_predictions.csv) are not modified."""
    C = {c: i for i, c in enumerate(CANDS)}
    a = "DS_est_W1"
    Mg = {m: MS[m].mean(1) for m in METRICS}
    cs1 = np.ones_like(cs)
    nunit = np.ones(nT)
    rows = []
    PR = pd.read_csv(os.path.join(args.res, "e36_predset_risks.csv"))
    PC = pd.read_csv(os.path.join(args.res, "e36_predset_curves.csv"))
    PC = PC[~PC.f.astype(str).isin(["raw", "5", "40"])]
    for b, role in POSTHOC_REFS:
        base = {"post_hoc": b != "DS_W0", "a": a, "b": b, "ref_role": role}
        for m in METRICS:
            tr = np.sqrt if m == "phys" else (lambda x: x)
            for fi, fl in enumerate(["raw"] + [f"{f:g}" for f in F_EXPLICIT]):
                V = np.stack([Mg[m][:, C[a], fi, :], Mg[m][:, C[b], fi, :]], -1)
                pt, dr = K.boot_means(V, nunit, cs, cu)
                _, dr1 = K.boot_means(V, nunit, cs1, cu)
                d_b = tr(dr[:, 0]) - tr(dr[:, 1])
                d_b1 = tr(dr1[:, 0]) - tr(dr1[:, 1])
                sm = K.seed_means(V, nunit)
                per_seed = tr(sm[:, 0]) - tr(sm[:, 1])
                rows.append({**base, "kind": "endpoint", "metric": m, "f": fl, "value_a": tr(pt[0]),
                             "value_b": tr(pt[1]), "diff": tr(pt[0]) - tr(pt[1]),
                             "ci_lo": np.percentile(d_b, 2.5), "ci_hi": np.percentile(d_b, 97.5),
                             "ci_traj_lo": np.percentile(d_b1, 2.5), "ci_traj_hi": np.percentile(d_b1, 97.5),
                             "seeds_pos": int(np.sum(per_seed > 0)), "per_seed": K.jlist(per_seed),
                             "unit": "N m (RMS)" if m == "phys" else "nMSE"})
            levels = [("pooled", MS[m][:, :, :, 3:, :].mean((0, 1, 4)))]
            levels += [(f"seed{s}", MS[m][si, :, :, 3:, :].mean((0, 3))) for si, s in enumerate(K.SEEDS)]
            levels += [(f"seed{s}_g{gr}", MS[m][si, gi, :, 3:, :].mean(2)) for si, s in enumerate(K.SEEDS)
                       for gi, gr in enumerate(GROUPS)]
            for lev, cur in levels:
                sc = sign_changes(FGRID, cur[C[a]] - cur[C[b]])
                rows.append({**base, "kind": "crossing_measured", "metric": m, "level": lev, "n_cross": sc["n"],
                             "f_cross": unique_cross(sc), "crossings": json.dumps(sc["crossings"]),
                             "zeros": json.dumps(sc["zeros"]),
                             "status": "unique" if sc["n"] == 1 else ("none" if sc["n"] == 0 else "multiple")})
            ra = PR[PR.cand == a][[f"r10_{m}", f"r25_{m}"]].mean().values
            rb = PR[PR.cand == b][[f"r10_{m}", f"r25_{m}"]].mean().values
            ca = PC[(PC.cand == a) & (PC.metric == m)].groupby("f", sort=False).ms.mean()
            cb = PC[(PC.cand == b) & (PC.metric == m)].groupby("f", sort=False).ms.mean()
            sc_p = sign_changes(FGRID, ca.values - cb.loc[ca.index].values)
            ta = MA[m][:, :, C[a]].reshape(-1, 2).mean(0)
            tb = MA[m][:, :, C[b]].reshape(-1, 2).mean(0)
            cur = MS[m][:, :, :, 3:, :].mean((0, 1, 4))
            sc_t = sign_changes(FGRID, cur[C[a]] - cur[C[b]])
            for setname, (xa, xb, scx) in (("prediction_70", (ra, rb, sc_p)), ("test_40_diagnostic", (ta, tb, sc_t))):
                Sa, Wa = sw_fit(xa[0], xa[1])
                Sb, Wb = sw_fit(xb[0], xb[1])
                pc = predict_cross(Sa, Wa, Sb, Wb)
                rows.append({**base, "kind": "formula", "metric": m, "level": "pooled", "set": setname,
                             "r10_a": xa[0], "r25_a": xa[1], "r10_b": xb[0], "r25_b": xb[1], **pc,
                             "f_emp_scan_same_set": unique_cross(scx), "emp_n_cross": scx["n"],
                             "locked_before_test": bool(setname == "prediction_70" and b == "DS_W0")})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.res, f"e36_ref_w1{tag}.csv"), index=False)
    e = out[out.kind == "endpoint"]
    print(e[["b", "metric", "f", "value_a", "value_b", "diff", "ci_lo", "ci_hi", "seeds_pos"]].to_string())
    c = out[(out.kind == "crossing_measured") & (out.level == "pooled")]
    print(c[["b", "metric", "n_cross", "f_cross"]].to_string())
    f = out[out.kind == "formula"]
    print(f[["b", "metric", "set", "L_star", "f_cont", "f_disc", "f_emp_scan_same_set", "valid"]].to_string())


# ----------------------------------------------------------------------------- stage lockpair (E38 lock, section 5)
def stage_lockpair(args):
    """Pair fixed in prereg/e38_lock.md section 5: 'D-S|est:W-Q5' against 'D-S:W-Q5' of e27_candidates.json (old E27
    rules: weights and estimator noise variances from calibration groups 0-2, old filter initialised at the first
    sample, every sample counted), plus the other three old pairs, on the E38 hold-out test (or the original test
    without --noise_source e38). No crossing prediction is re-estimated on the test data (no S/W on the test set).
    -> e36_lockpair[_tag].csv: RMS (mean over seed x group as the old table S58, and sqrt of the pooled mean square),
    differences with the two-level bootstrap (seed x trajectory, seed 3601) and every sign change of the pooled and
    per-seed 79-point curves."""
    t0 = time.time()
    import e27_common as C
    from e27_filtered import FC_FINE
    ctx = C.setup(args.data_dir, args.frozen)
    cfg = C.load_config(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e27_candidates.json"))
    names = ["D-S:W-Q5", "D-S|est:W-Q5", "D-S+null:W-Q5", "D-M:W-Q5", "B-N"]
    pairs = [("lock_main", "D-S|est:W-Q5", "D-S:W-Q5"), ("sup1_null", "D-S+null:W-Q5", "D-S:W-Q5"),
             ("sup2_DM", "D-M:W-Q5", "D-S:W-Q5"), ("sup3_est_vs_MLP", "D-S|est:W-Q5", "B-N")]
    ys = ctx["ys"]
    tag = f"_{args.tag}" if args.tag else ""
    if args.noise_source == "e38":
        import e34_e38_adapter as A
        X0, Yt, gt = A.test_role("sim")
        Xt = A.noisy_test("sim", X0, {"kind": "orig", "cond": f"O1:{RHO}"}, A.noise_seeds("sim")[0], gt)
        te = {"X": Xt.astype(np.float64), "Y": Yt, "g": gt}
    else:
        te = C.test_inputs(ctx, "O1M")
    nT = len(np.unique(te["g"]))
    fl = [np.inf, 5.0, 40.0] + list(FC_FINE)
    ms = {}                                    # (seed, group, cand) -> {metric: [n_f, n_traj]}
    rows = []
    for seed in K.SEEDS:
        mem = C.Members(ctx, args.runs, seed)
        for g in C.GROUPS:
            cs_ = C.cal_split(ctx, "O1M", g)
            ctag = f"cal:O1M:g{g}"
            for name in names:
                if g not in C.cand_groups(cfg, name):
                    continue
                items, w = C.candidate_weights(ctx, cfg, mem, name, cs_, ctag)
                Pp = C.candidate_predict(ctx, mem, items, w, te["X"], cs_["W"], "test38:O1M", f"test38:O1M:g{g}:est")
                E = ((Pp - te["Y"]) * ys).reshape(nT, -1, 7)
                cur = {"phys": [], "nmse": []}
                for fc in fl:
                    Ef = E if not np.isfinite(fc) else C.lowpass(E, fc)
                    cur["phys"].append((Ef ** 2).mean((1, 2)))
                    cur["nmse"].append(((Ef / ys) ** 2).mean((1, 2)))
                    if fc in (np.inf, 5.0, 40.0):
                        mse = (Ef ** 2).mean((0, 1))
                        rows.append({"seed": seed, "group": g, "cand": name, "fc": fc, "rmse_Nm": float(np.sqrt(mse.mean())),
                                     "nmse": float(np.mean(mse / ys ** 2))})
                ms[(seed, g, name)] = {m: np.stack(v) for m, v in cur.items()}
            mem.drop(ctag); mem.drop(f"test38:O1M:g{g}")
        print(f"lockpair seed {seed} done {time.time() - t0:.0f}s", flush=True)
    F = pd.DataFrame(rows)
    tab = F.groupby(["cand", "fc"])["rmse_Nm"].mean()
    cs, cu = K.boot_counts(len(K.SEEDS), nT, K.N_BOOT, BOOT_SEED)
    cs1 = np.ones_like(cs)
    nunit = np.ones(nT)

    def seedcurve(name, m):                    # [seed, n_f, traj], groups averaged within seed
        return np.stack([np.mean([ms[(s, g, name)][m] for g in C.GROUPS if (s, g, name) in ms], 0) for s in K.SEEDS])
    out = []
    for name in names:
        for fc in [np.inf, 5.0, 40.0]:
            out.append({"kind": "S58_rms_mean_of_rms", "cand": name, "fc": fc, "value": float(tab[(name, fc)])})
    for pname, a, b in pairs:
        for m in METRICS:
            Sa, Sb = seedcurve(a, m), seedcurve(b, m)
            tr = np.sqrt if m == "phys" else (lambda x: x)
            for fi, fc in enumerate([np.inf, 5.0, 40.0]):
                V = np.stack([Sa[:, fi, :], Sb[:, fi, :]], -1)
                pt, dr = K.boot_means(V, nunit, cs, cu)
                _, dr1 = K.boot_means(V, nunit, cs1, cu)
                d_b = tr(dr[:, 0]) - tr(dr[:, 1]); d_b1 = tr(dr1[:, 0]) - tr(dr1[:, 1])
                sm = K.seed_means(V, nunit)
                per_seed = tr(sm[:, 0]) - tr(sm[:, 1])
                rec = {"kind": "endpoint_pooled", "pair": pname, "cand": a, "ref": b, "metric": m, "fc": fc,
                       "value_a": tr(pt[0]), "value_b": tr(pt[1]), "value": tr(pt[0]) - tr(pt[1]),
                       "ci_lo": np.percentile(d_b, 2.5), "ci_hi": np.percentile(d_b, 97.5),
                       "ci_traj_lo": np.percentile(d_b1, 2.5), "ci_traj_hi": np.percentile(d_b1, 97.5),
                       "seeds_pos": int(np.sum(per_seed > 0)), "per_seed": K.jlist(per_seed)}
                if m == "phys":
                    rec["diff_mean_of_rms"] = float(tab[(a, fc)] - tab[(b, fc)])
                out.append(rec)
            grid = np.asarray(FC_FINE)
            for lev in ["pooled"] + [f"seed{s}" for s in K.SEEDS]:
                if lev == "pooled":
                    da, db = Sa[:, 3:, :].mean((0, 2)), Sb[:, 3:, :].mean((0, 2))
                else:
                    si = K.SEEDS.index(int(lev[4:]))
                    da, db = Sa[si, 3:, :].mean(1), Sb[si, 3:, :].mean(1)
                sc = sign_changes(grid, da - db)
                out.append({"kind": "crossing_measured", "pair": pname, "cand": a, "ref": b, "metric": m, "seed": lev,
                            "value": unique_cross(sc), "n_sign_changes": sc["n"], "crossings": json.dumps(sc["crossings"]),
                            "zeros": json.dumps(sc["zeros"])})
    O = pd.DataFrame(out)
    O["noise_source"] = args.noise_source
    O.to_csv(os.path.join(args.res, f"e36_lockpair{tag}.csv"), index=False)
    print(O[O.kind == "endpoint_pooled"][["pair", "metric", "fc", "value_a", "value_b", "value", "ci_lo", "ci_hi",
                                         "seeds_pos"]].to_string())
    print(O[(O.kind == "crossing_measured") & (O.seed == "pooled")][["pair", "metric", "value", "n_sign_changes"]].to_string())
    print("E36_LOCKPAIR_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- stage repro (old E27 protocol)
def stage_repro(args):
    t0 = time.time()
    import e27_common as C
    from e27_filtered import first_crossing, FC_FINE
    ctx = C.setup(args.data_dir, args.frozen)
    cfg = C.load_config(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e27_candidates.json"))
    names = ["D-S:W-Q5", "D-S|est:W-Q5", "D-S+null:W-Q5", "D-M:W-Q5", "B-N"]
    pairs = [("main", "D-S|est:W-Q5", "D-S:W-Q5"), ("sup1_null", "D-S+null:W-Q5", "D-S:W-Q5"),
             ("sup2_DM", "D-M:W-Q5", "D-S:W-Q5"), ("sup3_est_vs_MLP", "D-S|est:W-Q5", "B-N")]
    ys = ctx["ys"]
    rows, fine, sw = [], [], []
    for seed in K.SEEDS:
        mem = C.Members(ctx, args.runs, seed)
        te = C.test_inputs(ctx, "O1M")
        nT = len(np.unique(te["g"]))
        for g in C.GROUPS:
            cs = C.cal_split(ctx, "O1M", g)
            ctag = f"cal:O1M:g{g}"
            for name in names:
                if g not in C.cand_groups(cfg, name):
                    continue
                items, w = C.candidate_weights(ctx, cfg, mem, name, cs, ctag)
                Pp = C.candidate_predict(ctx, mem, items, w, te["X"], cs["W"], "test:O1M", f"test:O1M:g{g}:est")
                E = ((Pp - te["Y"]) * ys).reshape(nT, -1, 7)
                En = E / ys
                m = {L: (C.moving_average_3d(En, L) ** 2).mean((0, 1)) for L in (10, 25)}
                S, Wt = C.slow_white(m[10], m[25])
                sw.append({"seed": seed, "group": g, "cand": name, "S": float(np.mean(S)), "W": float(np.mean(Wt)),
                           "S_Nm2": float(np.mean(S * ys ** 2)), "W_Nm2": float(np.mean(Wt * ys ** 2))})
                for fc in [np.inf, 5, 40]:
                    Ef = E if not np.isfinite(fc) else C.lowpass(E, fc)
                    mse = (Ef ** 2).mean((0, 1))
                    rows.append({"seed": seed, "group": g, "cand": name, "fc": fc, "rmse_Nm": float(np.sqrt(mse.mean())),
                                 "nmse": float(np.mean(mse / ys ** 2))})
                for fc in FC_FINE:
                    mse = (C.lowpass(E, fc) ** 2).mean((0, 1))
                    fine.append({"seed": seed, "group": g, "cand": name, "fc": float(fc), "mse_all": float(mse.mean()),
                                 "nmse": float(np.mean(mse / ys ** 2))})
            mem.drop(ctag); mem.drop(f"test:O1M:g{g}")
        print(f"repro seed {seed} done {time.time() - t0:.0f}s", flush=True)
    F = pd.DataFrame(rows); FI = pd.DataFrame(fine); SW = pd.DataFrame(sw)
    out = []
    tab = F.groupby(["cand", "fc"])["rmse_Nm"].mean()
    for name in names:
        for fc in [np.inf, 5, 40]:
            out.append({"kind": "S58_rms", "cand": name, "fc": fc, "value": float(tab[(name, fc)])})
    fin = FI.groupby(["cand", "seed", "fc"], as_index=False)[["mse_all", "nmse"]].mean()
    swa = SW.groupby(["cand", "seed"], as_index=False)[["S", "W", "S_Nm2", "W_Nm2"]].mean()
    for pname, a, b in pairs:
        for fc in [5, 40, np.inf]:
            out.append({"kind": "S58_diff", "pair": pname, "cand": a, "ref": b, "fc": fc,
                        "value": float(tab[(a, fc)] - tab[(b, fc)])})
        for metric, col, scol, wcol in (("nmse", "nmse", "S", "W"), ("rms_Nm", "mse_all", "S_Nm2", "W_Nm2")):
            ca = fin[fin.cand == a].pivot(index="seed", columns="fc", values=col)
            cb = fin[fin.cand == b].pivot(index="seed", columns="fc", values=col)
            for sd in K.SEEDS + ["mean"]:
                if sd == "mean":
                    da, db = ca.mean(0).values, cb.mean(0).values
                    sa = swa[swa.cand == a][[scol, wcol]].mean(); sb = swa[swa.cand == b][[scol, wcol]].mean()
                else:
                    da, db = ca.loc[sd].values, cb.loc[sd].values
                    sa = swa[(swa.cand == a) & (swa.seed == sd)][[scol, wcol]].mean()
                    sb = swa[(swa.cand == b) & (swa.seed == sd)][[scol, wcol]].mean()
                fcx, nch, _, _ = first_crossing(ca.columns.values, da - db)
                dS = sa[scol] - sb[scol]; dW = sb[wcol] - sa[wcol]
                Lx = dW / dS if (dS > 0 and dW > 0) else np.nan
                out.append({"kind": "S59_cross", "pair": pname, "cand": a, "ref": b, "metric": metric, "seed": sd,
                            "value": fcx, "n_sign_changes": nch, "L_pred": Lx, "f_pred_cont": C.fc_from_leq_cont(Lx),
                            "f_pred_exact": C.fc_from_leq_exact(Lx)})
    O = pd.DataFrame(out)
    # comparison with the stored E27 outputs
    ref_f = os.path.join(args.res, "e27_filtered.csv"); ref_c = os.path.join(args.res, "e27_crossing.csv")
    if os.path.exists(ref_f):
        Rf = pd.read_csv(ref_f)
        Rf = Rf[(Rf.cond == "O1M") & (Rf.joint == "all")]
        mg = Rf.merge(F, left_on=["seed", "group", "candidate", "fc"], right_on=["seed", "group", "cand", "fc"],
                      suffixes=("_ref", ""))
        O.attrs["max_abs_diff_rmse"] = float((mg.rmse_Nm_ref - mg.rmse_Nm).abs().max())
        print("repro vs e27_filtered: n", len(mg), "max |diff| rmse", O.attrs["max_abs_diff_rmse"], flush=True)
        O = pd.concat([O, pd.DataFrame([{"kind": "check_e27_filtered", "value": O.attrs["max_abs_diff_rmse"],
                                          "n_sign_changes": len(mg)}])], ignore_index=True)
    if os.path.exists(ref_c):
        Rc = pd.read_csv(ref_c)
        Rc = Rc[(Rc.cond == "O1M")]
        mine = O[O.kind == "S59_cross"]
        diffs = []
        for _, r in mine.iterrows():
            q = Rc[(Rc.a == r["cand"]) & (Rc.b == r["ref"]) & (Rc.metric == r["metric"]) & (Rc.seed.astype(str) == str(r["seed"]))]
            if len(q):
                diffs.append(abs(float(q.iloc[0]["fc_cross_measured"]) - r["value"]))
        O = pd.concat([O, pd.DataFrame([{"kind": "check_e27_crossing", "value": float(np.nanmax(diffs)) if diffs else np.nan,
                                          "n_sign_changes": len(diffs)}])], ignore_index=True)
        print("repro vs e27_crossing: n", len(diffs), "max |diff| Hz", np.nanmax(diffs) if diffs else None, flush=True)
    O.to_csv(os.path.join(args.res, "e36_repro.csv"), index=False)
    print(O[O.kind.isin(["S58_rms", "S58_diff"])].to_string())
    print(O[(O.kind == "S59_cross") & (O.seed.astype(str) == "mean")].to_string())
    print("E36_REPRO_DONE", time.time() - t0, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["repro", "predict", "test", "lockpair"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--frozen", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--test_npz", default="")
    ap.add_argument("--noise_seed", default="")
    ap.add_argument("--noise_source", default="default", choices=["default", "e38"])
    args = ap.parse_args()
    {"repro": stage_repro, "predict": stage_predict, "test": stage_test, "lockpair": stage_lockpair}[args.stage](args)


if __name__ == "__main__":
    main()
