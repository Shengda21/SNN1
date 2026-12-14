"""E39-A statistics helpers: Kaplan-Meier curves, RMST, two-level (seed x episode) cluster bootstrap.

Event times are in seconds; censoring is administrative at T_MAX = 10 s for every episode
(a failure at control step k is detected after the k-th physics advance: t = (k + 1) Ts).
With a common censoring time the Kaplan-Meier estimate equals the empirical survival function and
RMST(T_MAX) = mean(min(T, T_MAX)); km_curve still uses the general product-limit form.
"""
import numpy as np

TS = 0.01
T_MAX = 10.0
N_BOOT = 10000
BOOT_SEED = 3901


def event_time(step):
    """step >= 0: event at control step `step` -> (step + 1) Ts; step < 0: censored at T_MAX."""
    step = np.asarray(step, float)
    t = np.where(step >= 0, (step + 1) * TS, T_MAX)
    ev = step >= 0
    return t, ev


def km_curve(t, ev, grid):
    """Product-limit curve sampled on `grid` (s). Event times and grid are compared as integer control
    steps (round(t / Ts)), not as floats: (step + 1) * 0.01 is not exactly representable, and a float
    comparison would move an event that falls on a grid point to the next grid point (fixed after
    V7, issue 1; RMST does not use this function)."""
    k = np.rint(np.asarray(t, float) / TS).astype(np.int64); ev = np.asarray(ev, bool)
    gk = np.rint(np.asarray(grid, float) / TS).astype(np.int64)
    times = np.unique(k[ev])
    S = 1.0; surv_at = []
    for u in times:
        at_risk = (k >= u).sum(); d = ((k == u) & ev).sum()
        S *= 1.0 - d / at_risk
        surv_at.append(S)
    surv_at = np.array(surv_at)
    out = np.ones(len(gk))
    for i, g in enumerate(gk):
        j = np.searchsorted(times, g, side="right") - 1
        out[i] = surv_at[j] if j >= 0 else 1.0
    n_risk = np.array([(k >= g).sum() if g > 0 else len(k) for g in gk])
    n_ev = np.array([((k <= g) & ev).sum() for g in gk])
    return out, n_risk, n_ev


def rmst(t, ev=None, tmax=T_MAX):
    return float(np.minimum(np.asarray(t, float), tmax).mean())


def boot_indices(ns, ne, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    si = rng.integers(0, ns, (n_boot, ns))
    ei = rng.integers(0, ne, (n_boot, ne))
    return si, ei


def boot_mean(mat, idx):
    """mat [ns, ne] (seed x episode); idx from boot_indices(ns, ne). Returns mean, lo, hi, per-seed means."""
    mat = np.asarray(mat, float)
    si, ei = idx
    bm = mat[si[:, :, None], ei[:, None, :]].mean((1, 2))
    return (float(mat.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)),
            mat.mean(1).tolist())


def mcnemar_one_sided(a, b):
    """Exact one-sided McNemar p for 'b has fewer events than a' on paired binary vectors a (baseline),
    b (treatment): discordant n10 = a & ~b, n01 = ~a & b; p = P(X >= n10 | n10 + n01, 1/2)."""
    from math import comb
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n10 = int((a & ~b).sum()); n01 = int((~a & b).sum()); n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    p = sum(comb(n, k) for k in range(n10, n + 1)) / 2.0 ** n
    return float(p), n10, n01
