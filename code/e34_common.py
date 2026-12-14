"""Shared helpers for E34-E36 (new file; the modules of the original code are imported, never modified).

Contents
  * data and frozen members: load_platform (run_train), load_member (dump_preds), predictions clipped to
    the torque limits on the arm exactly as in e2x_dump_paired.py;
  * the dictionaries D-S (5 members of one surrogate, sigmoid on the arm, triangular on SARCOS),
    D-M (5 surrogates) and the single MLP (bn_mlp);
  * the linear input front ends of E34:  x_hat = mu + C (C + V)^{-1} (x_tilde - mu)
        none   x_hat = x_tilde
        diag   C = diag(diag Sigma_x), V = V_hat
        full   C = Sigma_x,            V = V_hat          (= eq. (S27) of the old supplement, W5 front end)
        oracle C = Sigma_x,            V = true noise variance (reference)
        full_mask  C = Sigma_x, V = V_hat restricted to the known perturbed channels (separate prior)
    V_hat = diag(max(0, Var_cal(x_tilde) - Var_train(x)))  (population variances, as e2x_dump_paired).
    Implementation: Kt = solve(C + V, C) so that x_hat = mu + (x_tilde - mu) @ Kt  (C, V symmetric).
    PSEUDO-INVERSE RULE (fixed before any result): if cond_2(C + V) > COND_MAX = 1e10 or the solve raises,
    Kt = pinv(C + V, rcond=1e-10) @ C; the condition number and the flag are recorded.
  * the three back-end rules on calibration second moments (plan E31, lines 279-345):
        W0  u = argmin_{w >= 0, 1'w = 1} R_cal(w)
        Wc  c_hat = clip_[0,1](u'g / u'Phi u), w = c_hat u   (u'Phi u <= 1e-12 * tr(Phi)/M: keep u, flag)
        W1  v = argmin_{w >= 0, 1'w <= 1} R_cal(w)
    solved with the exact face enumeration of e2x_common.simplex_solve (deterministic tie breaking);
  * two-level cluster bootstrap (training seed x test unit, shared draws for every statistic, row-count
    weights) with 10,000 draws and a fixed generator seed per experiment.
Risks are nMSE in standardized units: R = mean over rows of (1/d) sum_l (F_l - Y_l)^2.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from e2x_common import (SEEDS, STRONG, XI_SEED, simplex_solve, w1_via_nnls, kkt_w1,  # noqa: E402
                        unit_layout, compute_moments)

N_BOOT = 10000
COND_MAX = 1e10
PINV_RCOND = 1e-10
DICTS = ["D-S", "D-M", "MLP"]
RULES = ["W0", "Wc", "W1"]
Q_QD = list(range(14))


# ----------------------------------------------------------------------------- members
def dict_members(platform, seed):
    s = STRONG[platform]
    return {"D-S": [f"ds_{s}_s{seed}_m{i}" for i in range(5)],
            "D-M": [f"dm_{x}_s{seed}" for x in ["atan", "sigmoid", "ste", "triangular", "sre"]],
            "MLP": [f"bn_mlp_s{seed}"]}


def flat_index(platform, seed, dicts=DICTS):
    B = dict_members(platform, seed)
    names, idx = [], {}
    for k in dicts:
        idx[k] = list(range(len(names), len(names) + len(B[k])))
        names += B[k]
    return names, idx


def load_data(platform, data_dir):
    from run_train import load_platform
    D, apply_condition = load_platform(platform, data_dir)
    if platform == "sim":
        from sim.panda_env import TORQUE_LIMIT
        lo = (-TORQUE_LIMIT - D["y_mean"]) / D["y_std"]
        hi = (TORQUE_LIMIT - D["y_mean"]) / D["y_std"]
        clip = lambda P: np.clip(P, lo, hi)  # noqa: E731
    else:
        clip = lambda P: P  # noqa: E731
    Xtr = D["X"]["train"].astype(np.float64)
    D["mu"], D["Sig"], D["v_train"] = Xtr.mean(0), np.cov(Xtr.T), Xtr.var(0)
    D["clip"] = clip
    return D, apply_condition


class Bank:
    """Frozen members of one seed kept on the device."""

    def __init__(self, runs, names, device, n_in=21, d=7, clip=None):
        import torch  # noqa: F401
        from dump_preds import load_member
        self.names = list(names)
        self.models = [load_member(runs, m, n_in, d, device) for m in self.names]
        self.device, self.clip, self.d = device, clip, d

    def predict(self, X, batch=32768):
        """[M, N, d] float64 clipped standardized predictions."""
        from common.models import predict
        X = np.asarray(X, np.float32)
        P = np.empty((len(self.models), len(X), self.d), np.float64)
        for i, m in enumerate(self.models):
            p = predict(m, X, self.device, batch=batch).astype(np.float64)
            P[i] = self.clip(p) if self.clip is not None else p
        return P


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- noise
def paired_xi(role, n, n_in=21):
    """The fixed paired standard-normal array of e2x_dump_paired (one per role, seed XI_SEED[role])."""
    return np.random.default_rng(XI_SEED[role]).standard_normal((n, n_in))


def channel_mask(n_ch, n_in=21):
    m = np.zeros(n_in)
    m[:n_ch] = 1.0
    return m


def add_noise(X, rho, xi, mask):
    """Same arithmetic as e2x_dump_paired grid mode: float64 sum, cast to float32."""
    return (np.asarray(X, np.float64) + rho * xi * mask).astype(np.float32)


# ----------------------------------------------------------------------------- front ends
def v_hat(Xcal_noisy, v_train):
    return np.maximum(np.asarray(Xcal_noisy, np.float64).var(0) - v_train, 0.0)


def frontend(kind, Sig, v):
    """Returns (Kt or None, info). x_hat = mu + (x_tilde - mu) @ Kt."""
    if kind == "none":
        return None, {"cond": 1.0, "pinv": False}
    C = np.diag(np.diag(Sig)) if kind == "diag" else np.asarray(Sig, np.float64)
    A = C + np.diag(np.asarray(v, np.float64))
    cnd = float(np.linalg.cond(A))
    use_pinv = (not np.isfinite(cnd)) or cnd > COND_MAX
    Kt = None
    if not use_pinv:
        try:
            Kt = np.linalg.solve(A, C)
        except np.linalg.LinAlgError:
            use_pinv = True
    if use_pinv:
        Kt = np.linalg.pinv(A, rcond=PINV_RCOND) @ C
    return Kt, {"cond": cnd, "pinv": bool(use_pinv)}


def apply_front(X, mu, Kt):
    if Kt is None:
        return np.asarray(X, np.float32)
    return (mu + (np.asarray(X, np.float64) - mu) @ Kt).astype(np.float32)


# ----------------------------------------------------------------------------- moments and rules
def unit_moments(P, Y, sub):
    """Per-unit sums: FF [U,d,M,M], FY [U,d,M], YY [U,d] (diagonal), n [U]."""
    mo = compute_moments(P, Y, sub)
    return {"FF": mo["FF"], "FY": mo["FY"], "YY": np.einsum("ull->ul", mo["YY"]), "n": mo["n"].astype(np.float64)}


def select(mo, idx, units=None):
    FF = mo["FF"][:, :, idx][:, :, :, idx]
    FY = mo["FY"][:, :, idx]
    YY, n = mo["YY"], mo["n"]
    if units is not None:
        FF, FY, YY, n = FF[units], FY[units], YY[units], n[units]
    return {"FF": FF, "FY": FY, "YY": YY, "n": n}


def add_moments(a, b):
    return {k: a[k] + b[k] for k in ("FF", "FY", "YY", "n")}


def pooled(mo):
    """Pooled means over all units: Phi, g, Py averaged over joints (joint-shared weights)."""
    N = mo["n"].sum()
    Phil = mo["FF"].sum(0) / N
    gl = mo["FY"].sum(0) / N
    Pyl = mo["YY"].sum(0) / N
    return Phil.mean(0), gl.mean(0), float(Pyl.mean())


def cal_risk(w, Phi, g, Py):
    w = np.asarray(w, np.float64)
    return float(w @ Phi @ w - 2 * g @ w + Py)


def fit_rules(Phi, g, Py):
    """W0, Wc, W1 on one calibration target. Returns {rule: w}, info."""
    M = len(g)
    w0, _, v0, kkt0 = simplex_solve(Phi, g, Py, null=False)
    den = float(w0 @ Phi @ w0)
    ident = den > 1e-12 * max(1.0, float(np.trace(Phi)) / M)
    c_raw = float(w0 @ g) / den if ident else np.nan
    c_hat = float(np.clip(c_raw, 0.0, 1.0)) if ident else 1.0
    wc = c_hat * w0
    w1, _, v1, kkt1 = simplex_solve(Phi, g, Py, null=True)
    wn, vn = w1_via_nnls(Phi, g, Py)
    R0, Rc, R1 = cal_risk(w0, Phi, g, Py), cal_risk(wc, Phi, g, Py), cal_risk(w1, Phi, g, Py)
    tol = 1e-8 * max(1.0, R0)
    info = {"c_hat": c_hat, "c_raw": c_raw, "c_identifiable": bool(ident), "R0_cal": R0, "Rc_cal": Rc, "R1_cal": R1,
            "monotone_ok": bool(R1 <= Rc + tol and Rc <= R0 + tol), "kkt_W0": kkt0, "kkt_W1": kkt1,
            "kkt_W1_cone": kkt_w1(Phi, g, w1), "nnls_gap_W1": abs(vn - v1), "null_W1": float(1 - w1.sum())}
    return {"W0": w0, "Wc": wc, "W1": w1}, info


def unit_risk(w, mo):
    """Per-unit mean risk of joint-shared weights w on per-unit sums mo."""
    w = np.asarray(w, np.float64)
    d = mo["YY"].shape[1]
    FF = np.einsum("m,ulmn,n->u", w, mo["FF"], w) / d
    FY = np.einsum("m,ulm->u", w, mo["FY"]) / d
    return (FF - 2 * FY + mo["YY"].sum(1) / d) / mo["n"]


# ----------------------------------------------------------------------------- bootstrap
def boot_counts(n_seeds, n_units, B=N_BOOT, seed=0):
    """Shared two-level draws: counts over seeds [B,S] and over test units [B,U]."""
    rng = np.random.default_rng(seed)
    cs = np.zeros((B, n_seeds)); cu = np.zeros((B, n_units))
    for b in range(B):
        cs[b] = np.bincount(rng.integers(0, n_seeds, n_seeds), minlength=n_seeds)
        cu[b] = np.bincount(rng.integers(0, n_units, n_units), minlength=n_units)
    return cs, cu


def boot_means(V, n, cs, cu):
    """V [S,U,K] per (seed, unit) values; n [U] row weights. Returns point [K], draws [B,K] of the
    row-weighted mean over the resampled (seed, unit) cells."""
    V = np.asarray(V, np.float64)
    if V.ndim == 2:
        V = V[:, :, None]
    S, U, K = V.shape
    wu = cu * n[None, :]                                    # [B,U]
    tmp = np.einsum("bu,suk->bsk", wu, V)                   # [B,S,K]
    num = np.einsum("bs,bsk->bk", cs, tmp)
    den = cs.sum(1) * wu.sum(1)
    point = np.einsum("u,suk->k", n, V) / (S * n.sum())
    return point, num / den[:, None]


def ci(draws, axis=0):
    return np.percentile(draws, 2.5, axis=axis), np.percentile(draws, 97.5, axis=axis)


def seed_means(V, n):
    """Per-seed row-weighted means [S,K]."""
    V = np.asarray(V, np.float64)
    if V.ndim == 2:
        V = V[:, :, None]
    return np.einsum("u,suk->sk", n, V) / n.sum()


# ----------------------------------------------------------------------------- misc
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jlist(x):
    return json.dumps([float(v) for v in np.ravel(x)])


def test_units(platform, D, role):
    sub, parent = unit_layout(platform, D, role, seg=1)
    return sub


def npz_to_xy(path, D):
    """New arm trajectories (E38): npz with q, qd, qdd, tau [n, T, 7] in physical units ->
    standardized X [n*T, 21], Y [n*T, 7], groups [n*T] (training standardization)."""
    z = np.load(path)
    X = np.concatenate([z["q"], z["qd"], z["qdd"]], 2)
    n, T, _ = X.shape
    Y = z["tau"]
    Xs = ((X.reshape(n * T, 21) - D["x_mean"]) / D["x_std"]).astype(np.float32)
    Ys = ((Y.reshape(n * T, 7) - D["y_mean"]) / D["y_std"]).astype(np.float32)
    return Xs, Ys, np.repeat(np.arange(n), T), Y.reshape(n * T, 7)


def blocks_sub(N, block_rows=100):
    return (np.arange(N) // block_rows).astype(np.int64)
