"""E37 analysis (after training and the E15 / moment dumps).

$PY e37_analyze.py --platform sim

Inputs : results/<p>/e15_members_w37.csv (E15 position pipeline, test role), e37_members.csv (training diagnostics),
         results/<p>/orig/moments_{cal,test}_<cond>__w37.npz (e2x_dump_paired --tag w37: w37_* and the five dm_* members of
         the same seed; original 'orig' noise conditions of E21, tables S25-S31).
Outputs: results/<p>/e37_beta.csv        member-level beta, s, nu2, R at N, O1-M, O1-H (E15 definitions) + training columns
         results/<p>/e37_paired.csv      per seed and theta: d_theta = beta_STE - beta_tri (also s, nu2, R differences) and
                                         the contrasts d_0.8 - d_1.0, d_1.2 - d_1.0; summary rows with the mean over seeds and
                                         two-level (seed x test unit) bootstrap 95% intervals (10,000 draws, shared indices)
         results/<p>/e37_j.csv           per seed x cell x condition: W0 / Wc / W1 test risks of the 4-window set H and of
                                         the five-member sets M_theta (H + w37 STE) and M_orig (H + dm_ste), J0, Jc, J1
         results/<p>/e37_j_summary.csv   means over seeds, bootstrap intervals, 1.0-cell versus original checks
         results/<p>/e37_fig3.csv        tidy table for figure 3
Weights are fitted on the calibration role of the same condition only (E31 rule: u = W0 solution, c = clip_[0,1](u'g/u'Phi u),
w_c = c u, W1 = simplex plus null), then frozen; the bootstrap resamples seeds and test units with the weights fixed
(conditional interval).  Failed (non-finite) trainings are kept as missing cells and excluded from the seed averages of the
affected statistic.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e2x_common import MomFile, simplex_solve, w1_via_nnls, kkt_w1

COND = {"sim": {"N": "N", "M": "O1:0.7", "H": "O1:1.0"}, "sarcos": {"N": "N", "M": "O1:0.5", "H": "O1:0.7"}}
THETAS = [0.8, 1.0, 1.2]
SEEDS = [0, 1, 2, 3, 4]
WIN4 = ["atan", "sigmoid", "triangular", "sre"]
BOOT_SEED = 37001
N_BOOT = 10000
DEG_TOL = 1e-12


def tstr(t):
    return repr(float(t))


def mid(sur, th, s):
    return f"w37_{sur}_t{tstr(th)}_s{s}"


# ------------------------------------------------------------------ bootstrap helpers
class Boot:
    def __init__(self, S, U, B=N_BOOT, seed=BOOT_SEED):
        rng = np.random.default_rng(seed)
        self.Cs = rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(np.float64)   # [B,S]
        self.Cu = rng.multinomial(U, np.full(U, 1.0 / U), size=B).astype(np.float64)   # [B,U]
        self.B = B

    def pooled(self, X, n):
        """X [S,U,...] per-unit means (weights n[U]) -> bootstrap pooled means [B,S,...]."""
        W = self.Cu * n[None, :]
        W = W / W.sum(1, keepdims=True)
        S, U = X.shape[:2]
        out = np.einsum("bu,suk->bsk", W, X.reshape(S, U, -1))
        return out.reshape((self.B, S) + X.shape[2:])

    def seed_mean(self, V, mask):
        """V [B,S] (NaN allowed), mask [S] bool of seeds that have the statistic -> [B]."""
        w = self.Cs * mask[None, :]
        Vz = np.where(mask[None, :], V, 0.0)
        return (w * Vz).sum(1) / w.sum(1)


def ci(b):
    b = b[np.isfinite(b)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (np.nan, np.nan)


# ------------------------------------------------------------------ part 1: member-level table
def beta_table(plat, res, tag="w37"):
    d = os.path.join(res, plat)
    E = pd.read_csv(os.path.join(d, f"e15_members_{tag}.csv"))
    T = E[E.role == "test"]
    M = pd.read_csv(os.path.join(d, "e37_members.csv"))
    rows = []
    for sur in ("ste", "tri"):
        for th in THETAS:
            for s in SEEDS:
                m = mid(sur, th, s)
                r = {"platform": plat, "member": m, "surrogate": sur, "theta3": th, "seed": s}
                tr = M[M.member == m]
                r["trained"] = bool(len(tr) and tr.ok.iloc[0])
                for k in ("best_dev", "best_epoch_count", "epochs_run", "test_nmse_N", "stalled_best_dev_gt_0.9", "hit_max_epochs",
                          "best_rate_l1", "best_rate_l2", "best_rate_l3", "best_thr3_frac_near_init", "best_thr3_frac_near_1",
                          "dz3_mean"):
                    r[k] = tr[k].iloc[0] if len(tr) and k in tr else np.nan
                for lab, c in COND[plat].items():
                    t = T[(T.member == m) & (T.cond == c)]
                    for q in ("R", "beta", "nu2", "slope", "R_angle", "scale_cost"):
                        r[f"{q}_{lab}"] = float(t[q].iloc[0]) if len(t) else np.nan
                    if lab == "M":
                        r["r_O1M"] = float(t["r_O1M"].iloc[0]) if len(t) else np.nan
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, "e37_beta.csv"), index=False)
    return df


# ------------------------------------------------------------------ part 2: paired d_theta
def paired(plat, res, B_df, mom):
    """mom: dict cond_label -> {seed: dict(names, F_test (MomFile.sel))}. Returns per-seed rows and summary rows."""
    d = os.path.join(res, plat)
    rows = []
    for lab in ("M", "H", "N"):
        for q in ("beta", "slope", "nu2", "R"):
            piv = {(sur, th): B_df[(B_df.surrogate == sur) & (B_df.theta3 == th)].sort_values("seed")[f"{q}_{lab}"].to_numpy()
                   for sur in ("ste", "tri") for th in THETAS}
            for th in THETAS:
                for i, s in enumerate(SEEDS):
                    rows.append({"platform": plat, "cond": lab, "quantity": q, "theta3": th, "seed": s,
                                 "ste": piv[("ste", th)][i], "tri": piv[("tri", th)][i],
                                 "d": piv[("ste", th)][i] - piv[("tri", th)][i]})
    P = pd.DataFrame(rows)
    # contrasts per seed
    C = []
    for (lab, q), g in P.groupby(["cond", "quantity"]):
        d1 = g[g.theta3 == 1.0].set_index("seed")["d"]
        for th in (0.8, 1.2):
            dth = g[g.theta3 == th].set_index("seed")["d"]
            for s in SEEDS:
                C.append({"platform": plat, "cond": lab, "quantity": q, "theta3": th, "seed": s,
                          "contrast": f"d_{th}-d_1.0", "value": dth[s] - d1[s]})
    C = pd.DataFrame(C)
    # two-level bootstrap from moments (beta, slope, nu2, R pooled per member)
    summ, chk_rows = [], []
    for lab in ("M", "H", "N"):
        z = mom[lab]
        n = z["n"]; S, U = len(SEEDS), len(n)
        bt = Boot(S, U)
        # basic per-unit means: FY, FF, Py for each of the six (sur, theta) members
        keys = [(sur, th) for sur in ("ste", "tri") for th in THETAS]
        FY = np.full((S, U, len(keys)), np.nan); FF = np.full((S, U, len(keys)), np.nan); PY = np.full((S, U), np.nan)
        ok = np.zeros((S, len(keys)), bool)
        for si, s in enumerate(SEEDS):
            if s not in z["sel"]:
                continue
            m = z["sel"][s]
            Pu, gu, yu, nn, _ = m["mom"].per_unit()
            PY[si] = yu.mean(1)
            for ki, (sur, th) in enumerate(keys):
                name = mid(sur, th, s)
                if name in m["names"]:
                    j = m["names"].index(name)
                    FY[si, :, ki] = gu[:, :, j].mean(1); FF[si, :, ki] = Pu[:, :, j, j].mean(1); ok[si, ki] = True
        Xall = np.concatenate([FY, FF, PY[:, :, None]], 2)                 # [S,U,2K+1]
        Xall = np.nan_to_num(Xall, nan=0.0)
        pooled = bt.pooled(Xall, n)                                        # [B,S,2K+1]
        K = len(keys)
        fy, ff, py = pooled[:, :, :K], pooled[:, :, K:2 * K], pooled[:, :, 2 * K]
        w0 = n / n.sum()
        pp = np.einsum("u,suk->sk", w0, Xall)
        stats = {}
        for q in ("beta", "slope", "nu2", "R"):
            def f(fy, ff, py):
                be = fy / py[..., None]
                return {"beta": be, "slope": fy / ff, "nu2": ff - be ** 2 * py[..., None], "R": ff - 2 * fy + py[..., None]}[q]
            stats[q] = (f(fy, ff, py), f(pp[:, :K], pp[:, K:2 * K], pp[:, 2 * K]))
        # consistency of the moment-based pooled quantities with the E15 member table
        for qq, colq in (("beta", "beta"), ("slope", "slope"), ("nu2", "nu2"), ("R", "R")):
            pv_ = stats[qq][1]
            for ki, (sur, th) in enumerate(keys):
                for si, s in enumerate(SEEDS):
                    if ok[si, ki]:
                        v15 = B_df[(B_df.surrogate == sur) & (B_df.theta3 == th) & (B_df.seed == s)][f"{colq}_{lab}"]
                        chk_rows.append({"platform": plat, "cond": lab, "quantity": qq, "member": mid(sur, th, s),
                                         "moments": float(pv_[si, ki]), "e15": float(v15.iloc[0]) if len(v15) else np.nan})
        for q, (bv, pv) in stats.items():                                  # bv [B,S,K], pv [S,K]
            idx = {k: i for i, k in enumerate(keys)}
            dd_b, dd_p, okd = {}, {}, {}
            for th in THETAS:
                a, b = idx[("ste", th)], idx[("tri", th)]
                dd_b[th] = bv[:, :, a] - bv[:, :, b]; dd_p[th] = pv[:, a] - pv[:, b]; okd[th] = ok[:, a] & ok[:, b]
            for th in THETAS:
                lo, hi = ci(bt.seed_mean(dd_b[th], okd[th]))
                summ.append({"platform": plat, "cond": lab, "quantity": q, "what": f"d_{th}", "theta3": th,
                             "n_seeds": int(okd[th].sum()), "mean": float(dd_p[th][okd[th]].mean()) if okd[th].any() else np.nan,
                             "ci_lo": lo, "ci_hi": hi, "seed_sd": float(np.std(dd_p[th][okd[th]], ddof=1)) if okd[th].sum() > 1 else np.nan})
            for th in (0.8, 1.2):
                m_ = okd[th] & okd[1.0]
                vb = dd_b[th] - dd_b[1.0]; vp = dd_p[th] - dd_p[1.0]
                lo, hi = ci(bt.seed_mean(vb, m_))
                summ.append({"platform": plat, "cond": lab, "quantity": q, "what": f"d_{th}-d_1.0", "theta3": th,
                             "n_seeds": int(m_.sum()), "mean": float(vp[m_].mean()) if m_.any() else np.nan, "ci_lo": lo, "ci_hi": hi,
                             "seed_sd": float(np.std(vp[m_], ddof=1)) if m_.sum() > 1 else np.nan,
                             "n_seeds_positive": int((vp[m_] > 0).sum())})
            # single-member pooled values for each cell (mean over seeds) with intervals, for plots
            for (sur, th), i in idx.items():
                m_ = ok[:, i]
                lo, hi = ci(bt.seed_mean(bv[:, :, i], m_))
                summ.append({"platform": plat, "cond": lab, "quantity": q, "what": f"{sur}_{th}", "theta3": th,
                             "n_seeds": int(m_.sum()), "mean": float(pv[m_, i].mean()) if m_.any() else np.nan, "ci_lo": lo, "ci_hi": hi,
                             "seed_sd": float(np.std(pv[m_, i], ddof=1)) if m_.sum() > 1 else np.nan})
    CK = pd.DataFrame(chk_rows)
    if len(CK):
        CK["abs_diff"] = (CK.moments - CK.e15).abs()
    CK.to_csv(os.path.join(d, "e37_moment_vs_e15_check.csv"), index=False)
    S_ = pd.DataFrame(summ)
    P.merge(C.rename(columns={"value": "contrast_value"}), on=["platform", "cond", "quantity", "theta3", "seed"], how="left") \
        .to_csv(os.path.join(d, "e37_paired.csv"), index=False)
    S_.to_csv(os.path.join(d, "e37_paired_summary.csv"), index=False)
    return P, C, S_


# ------------------------------------------------------------------ part 3: J0 / J1
def fit_rules(Phi, g, Py):
    u, _, _, _ = simplex_solve(Phi, g, Py, null=False)
    q = float(u @ Phi @ u)
    degenerate = q <= DEG_TOL
    c = 1.0 if degenerate else float(np.clip(float(u @ g) / q, 0.0, 1.0))
    v, null_w, _, _ = simplex_solve(Phi, g, Py, null=True)
    return {"W0": u, "Wc": c * u, "W1": v, "c": c, "degenerate": degenerate, "null_w": float(null_w)}


def risk(w, Phi, g, Py):
    return float(w @ Phi @ w - 2.0 * g @ w + Py)


def j_tables(plat, res, mom_cal, mom_test):
    d = os.path.join(res, plat)
    rows, unit_store = [], {}
    cells = [("theta", th) for th in THETAS] + [("orig", None)]
    for lab in ("M", "H", "N"):
        zc, zt = mom_cal[lab], mom_test[lab]
        for si, s in enumerate(SEEDS):
            if s not in zt["sel"] or s not in zc["sel"]:
                continue
            mc, mt = zc["sel"][s], zt["sel"][s]
            names = mt["names"]
            Phic, gc, yc = mc["mom"].pooled()
            Phic, gc, Pyc = Phic.mean(0), gc.mean(0), float(yc.mean())
            Pu, gu, yu, nn, _ = mt["mom"].per_unit()
            Pu, gu, yu = Pu.mean(1), gu.mean(1), yu.mean(1)
            nw = nn / nn.sum()
            win_idx = [names.index(f"dm_{x}_s{s}") for x in WIN4]
            for kind, th in cells:
                ste_name = f"dm_ste_s{s}" if kind == "orig" else mid("ste", th, s)
                label = "orig" if kind == "orig" else tstr(th)
                if ste_name not in names:
                    rows.append({"platform": plat, "cond": lab, "seed": s, "cell": label, "available": False})
                    continue
                idxM = win_idx + [names.index(ste_name)]
                rec = {"platform": plat, "cond": lab, "seed": s, "cell": label, "available": True}
                for setname, idx in (("H", win_idx), ("M", idxM)):
                    sub = np.ix_(idx, idx)
                    fit = fit_rules(Phic[sub], gc[idx], Pyc)
                    for rule in ("W0", "Wc", "W1"):
                        w = fit[rule]
                        ur = np.einsum("i,uij,j->u", w, Pu[:, idx][:, :, idx], w) - 2.0 * gu[:, idx] @ w + yu
                        rec[f"R_{setname}_{rule}"] = float(nw @ ur)
                        rec[f"Rcal_{setname}_{rule}"] = risk(w, Phic[sub], gc[idx], Pyc)
                        unit_store[(lab, s, label, setname, rule)] = ur
                    rec[f"c_{setname}"] = fit["c"]; rec[f"degenerate_{setname}"] = fit["degenerate"]
                    rec[f"null_w1_{setname}"] = fit["null_w"]
                    rec[f"nexec_W1_{setname}"] = int(np.sum(fit["W1"] > 1e-10))
                    if setname == "M":
                        rec["w0_ste"] = float(fit["W0"][-1]); rec["w1_ste"] = float(fit["W1"][-1])
                        rec["wc_ste"] = float(fit["Wc"][-1])
                for rule in ("W0", "Wc", "W1"):
                    rec[f"J_{rule}"] = rec[f"R_H_{rule}"] - rec[f"R_M_{rule}"]
                rec["J0_minus_J1"] = rec["J_W0"] - rec["J_W1"]
                rec["R_H_W1_minus_R_M_W0"] = rec["R_H_W1"] - rec["R_M_W0"]
                rows.append(rec)
    J = pd.DataFrame(rows)
    J.to_csv(os.path.join(d, "e37_j.csv"), index=False)
    # summary with bootstrap
    summ = []
    for lab in ("M", "H", "N"):
        nn = mom_test[lab]["n"]; S, U = len(SEEDS), len(nn)
        bt = Boot(S, U)
        w0 = nn / nn.sum()
        for label in [tstr(t) for t in THETAS] + ["orig"]:
            sub = J[(J.cond == lab) & (J.cell == label) & J.available]
            have = np.array([s in set(sub.seed) for s in SEEDS])
            def arr(key):
                out = np.full((S, U), np.nan)
                for si, s in enumerate(SEEDS):
                    if have[si]:
                        out[si] = unit_store[(lab, s, label, key[0], key[1])]
                return out
            ur = {(sn, r): arr((sn, r)) for sn in ("H", "M") for r in ("W0", "Wc", "W1")}
            bres = {}
            for key, a in ur.items():
                bres[key] = bt.pooled(np.nan_to_num(a, nan=0.0), nn)          # [B,S]
            for r in ("W0", "Wc", "W1"):
                for nm, (bv, pv) in {f"R_H_{r}": (bres[("H", r)], ur[("H", r)]), f"R_M_{r}": (bres[("M", r)], ur[("M", r)]),
                                     f"J_{r}": (bres[("H", r)] - bres[("M", r)], ur[("H", r)] - ur[("M", r)])}.items():
                    pm = (pv @ w0)
                    lo, hi = ci(bt.seed_mean(bv, have))
                    summ.append({"platform": plat, "cond": lab, "cell": label, "quantity": nm, "n_seeds": int(have.sum()),
                                 "mean": float(np.mean(pm[have])) if have.any() else np.nan, "ci_lo": lo, "ci_hi": hi,
                                 "seed_sd": float(np.std(pm[have], ddof=1)) if have.sum() > 1 else np.nan})
            for nm, (bv, pv) in {"J0_minus_J1": (bres[("H", "W0")] - bres[("M", "W0")] - bres[("H", "W1")] + bres[("M", "W1")],
                                                 ur[("H", "W0")] - ur[("M", "W0")] - ur[("H", "W1")] + ur[("M", "W1")]),
                                 "RH1_minus_RM0": (bres[("H", "W1")] - bres[("M", "W0")], ur[("H", "W1")] - ur[("M", "W0")])}.items():
                pm = pv @ w0
                lo, hi = ci(bt.seed_mean(bv, have))
                summ.append({"platform": plat, "cond": lab, "cell": label, "quantity": nm, "n_seeds": int(have.sum()),
                             "mean": float(np.mean(pm[have])) if have.any() else np.nan, "ci_lo": lo, "ci_hi": hi,
                             "seed_sd": float(np.std(pm[have], ddof=1)) if have.sum() > 1 else np.nan})
        # contrasts between cells, J1 and J0
        for r in ("W0", "W1"):
            def jarr(label):
                out = np.full((S, U), np.nan); hv = np.zeros(S, bool)
                for si, s in enumerate(SEEDS):
                    if (lab, s, label, "H", r) in unit_store and (lab, s, label, "M", r) in unit_store:
                        out[si] = unit_store[(lab, s, label, "H", r)] - unit_store[(lab, s, label, "M", r)]; hv[si] = True
                return out, hv
            j1, h1 = jarr("1.0")
            for other in ("0.8", "1.2", "orig"):
                jo, ho = jarr(other)
                m_ = h1 & ho
                if not m_.any():
                    continue
                dv = np.nan_to_num(jo - j1, nan=0.0)
                bv = bt.pooled(dv, nn)
                pm = dv @ w0
                lo, hi = ci(bt.seed_mean(bv, m_))
                summ.append({"platform": plat, "cond": lab, "cell": f"{other}-1.0", "quantity": f"J_{r}_diff", "n_seeds": int(m_.sum()),
                             "mean": float(np.mean(pm[m_])), "ci_lo": lo, "ci_hi": hi, "seed_sd": float(np.std(pm[m_], ddof=1)) if m_.sum() > 1 else np.nan})
    S_ = pd.DataFrame(summ)
    S_.to_csv(os.path.join(d, "e37_j_summary.csv"), index=False)
    # 1.0 cell versus original STE: max abs difference of every risk column over seeds
    chk = []
    for lab in ("M", "H", "N"):
        a = J[(J.cond == lab) & (J.cell == "1.0") & J.available].set_index("seed")
        b = J[(J.cond == lab) & (J.cell == "orig") & J.available].set_index("seed")
        com = a.index.intersection(b.index)
        cols = [c for c in a.columns if c.startswith(("R_", "J_", "Rcal_"))]
        chk.append({"platform": plat, "cond": lab, "n_seeds": len(com),
                    "max_abs_diff_risk_columns": float(np.abs(a.loc[com, cols].to_numpy(float) - b.loc[com, cols].to_numpy(float)).max()) if len(com) else np.nan})
    pd.DataFrame(chk).to_csv(os.path.join(d, "e37_j_check_repro.csv"), index=False)
    return J, S_


# ------------------------------------------------------------------ moments loading
def load_moments(plat, res, tag="w37"):
    cal, test = {}, {}
    for lab, c in COND[plat].items():
        fl = c.replace(":", "_")
        for role, store in (("cal", cal), ("test", test)):
            path = os.path.join(res, plat, "orig", f"moments_{role}_{fl}__{tag}.npz")
            F = MomFile(path)
            sel = {}
            for s in F.seeds:
                names = F.names[s]
                sel[s] = {"names": names, "mom": F.sel(s, names)}
            store[lab] = {"sel": sel, "n": F.n if role == "test" else None}
            if role == "test":
                # unit sizes at parent level (test: seg = 1)
                import numpy as _np
                ids = _np.unique(F.parent)
                store[lab]["n"] = _np.array([F.n[F.parent == i].sum() for i in ids])
    return cal, test


def fig3(plat, res, B_df, P, S_, Jsum, J):
    d = os.path.join(res, plat)
    rows = []
    Pm = P[(P.cond == "M") & (P.quantity == "beta")]
    for th in THETAS:
        for s in SEEDS:
            g = Pm[(Pm.theta3 == th) & (Pm.seed == s)].iloc[0]
            g1 = Pm[(Pm.theta3 == 1.0) & (Pm.seed == s)].iloc[0]
            jr = J[(J.cond == "M") & (J.cell == tstr(th)) & (J.seed == s)]
            row = {"platform": plat, "theta3": th, "seed": s, "beta_ste": g.ste, "beta_tri": g.tri, "d_theta": g.d,
                   "d_minus_d_at_1": g.d - g1.d}
            for lab in ("N", "H"):
                q = P[(P.cond == lab) & (P.quantity == "beta") & (P.theta3 == th) & (P.seed == s)]
                row[f"d_theta_{lab}"] = float(q.d.iloc[0]) if len(q) else np.nan
            if len(jr) and bool(jr.available.iloc[0]):
                row.update({"J0": jr.J_W0.iloc[0], "Jc": jr.J_Wc.iloc[0], "J1": jr.J_W1.iloc[0]})
            for sur in ("ste", "tri"):
                bm = B_df[(B_df.surrogate == sur) & (B_df.theta3 == th) & (B_df.seed == s)]
                if len(bm):
                    row[f"best_dev_{sur}"] = bm.best_dev.iloc[0]; row[f"best_epoch_{sur}"] = bm.best_epoch_count.iloc[0]
                    row[f"rate3_{sur}"] = bm.best_rate_l3.iloc[0]; row[f"thr3_near_init_{sur}"] = bm.best_thr3_frac_near_init.iloc[0]
                    row[f"beta_O1M_{sur}"] = bm.beta_M.iloc[0]; row[f"R_O1M_{sur}"] = bm.R_M.iloc[0]
                    row[f"stalled_{sur}"] = bm["stalled_best_dev_gt_0.9"].iloc[0]
            row["row_type"] = "seed"
            rows.append(row)
    F = pd.DataFrame(rows)
    # summary rows
    sm = S_[(S_.cond == "M") & (S_.quantity == "beta") & S_.what.str.startswith("d_")]
    for _, r in sm.iterrows():
        F = pd.concat([F, pd.DataFrame([{"platform": plat, "theta3": r.theta3, "seed": -1, "row_type": f"summary:{r.what}",
                                         "d_theta": r["mean"], "d_minus_d_at_1": r["mean"] if "-" in r.what else np.nan,
                                         "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "n_seeds": r.n_seeds}])], ignore_index=True)
    F.to_csv(os.path.join(d, "e37_fig3.csv"), index=False)
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--res", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--tag", default="w37")
    args = ap.parse_args()
    plat, res = args.platform, args.res
    Bd = beta_table(plat, res, args.tag)
    cal, test = load_moments(plat, res, args.tag)
    P, C, S_ = paired(plat, res, Bd, test)
    J, Jsum = j_tables(plat, res, cal, test)
    F = fig3(plat, res, Bd, P, S_, Jsum, J)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S_[(S_.cond == "M") & (S_.quantity == "beta")].round(4).to_string())
    print(Jsum[(Jsum.cond == "M") & Jsum.quantity.isin(["J_W0", "J_W1", "J_Wc", "J0_minus_J1"])].round(4).to_string())
    print(pd.read_csv(os.path.join(res, plat, "e37_j_check_repro.csv")).to_string())


if __name__ == "__main__":
    main()
