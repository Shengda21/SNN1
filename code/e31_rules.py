"""Locked fit / evaluate procedure of E31-E33: W0, fixed-direction shrinkage Wc, and W1.

Fit (calibration data only; the test role is never read here):
  u   = argmin_{w >= 0, 1'w = 1}  R_cal(w)              (W0; exact face enumeration,
                                                          e2x_common.simplex_solve = E21 solver)
  c   = clip_[0,1]( u'g_cal / u'Phi_cal u )            (Wc: w_c = c u)
  v   = argmin_{w >= 0, 1'w <= 1} R_cal(w)              (W1; the missing mass goes to the
                                                          training mean, F_0 = 0)
  degenerate if u'Phi_cal u <= DEG_TOL: Wc keeps u (c = 1) and the row is flagged.
Evaluate (frozen weights) on every test unit u:  R_u(w) = w'Phi_u w - 2 g_u'w + Py_u,
with Phi, g, Py the same-joint second moments averaged over rows and the d joints
(standardised units, nMSE; identical to e2x_common.pj_unit_risk with one weight vector).
A = R0 - Rc (scaling at fixed proportions), B = Rc - R1 (re-weighting).
Contrast of two dictionaries S and M:  Delta_r = R_S,r - R_M,r,  G_c = A_S - A_M,
G_w = B_S - B_M, and Delta_0 - Delta_1 = G_c + G_w per seed and test unit.

Statistics: two-level cluster bootstrap over outer seeds x test units with shared
indices (one draw of seed counts and one draw of unit counts per replicate, multiplied
with the row counts of the units), percentile 95% intervals.

Re-use on new data (E38): either call the functions below, or the CLI with a JSON spec
  python e31_rules.py --spec spec.json --out <prefix>
spec = {"cal":  {"kind": "moments", "path": "<E21-style moments npz>"}   # e2x_dump_paired format
                | {"kind": "cross", "path": "<e32_dump_cross npz>"}       # names/FF/FY/YY/n/parent
                | {"kind": "preds", "path": "<npz with P [M,N,d], names [M], Y [N,d], unit [N]>"},
        "test": {... same kinds ...},
        "groups": [{"seed": 0, "dict": "D-S", "members": [...]}, {"seed": 0, "dict": "D-M", ...}, ...],
        "contrast": ["D-S", "D-M"], "n_boot": 10000, "boot_seed": 31001}
Predictions in 'preds' files must already be standardised (training mean/std) and, on the
arm, clipped to the torque limits as in e2x_dump_paired.py. Outputs <prefix>_seeds.csv,
<prefix>_paired.csv, <prefix>_units.npz.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import simplex_solve, w1_via_nnls, kkt_w1, compute_moments, Mom, MomFile  # noqa: E402

DEG_TOL = 1e-12
RULES = ("W0", "Wc", "W1")


# ----------------------------------------------------------------------------
# moments
# ----------------------------------------------------------------------------
def pooled_jm(mom):
    """Joint-mean pooled moments of a Mom: Phi [M,M], g [M], Py."""
    Phil, gl, Pyl = mom.pooled()
    return Phil.mean(0), gl.mean(0), float(Pyl.mean())


def units_jm(mom):
    """Joint-mean per-unit moments: Phi [U,M,M], g [U,M], Py [U], n [U], unit ids."""
    Pu, gu, yu, n, ids = mom.per_unit()
    return Pu.mean(1), gu.mean(1), yu.mean(1), n, ids


def mom_from_cross(z, names):
    """Mom for the listed members from an e32_dump_cross file (dict-like npz)."""
    allnames = [str(x) for x in z["names"]]
    idx = [allnames.index(m) for m in names]
    FF = z["FF"][:, :, idx][:, :, :, idx]
    FY = z["FY"][:, :, idx]
    YYd = np.einsum("ull->ul", z["YY"])
    return Mom(FF, FY, YYd, z["n"].astype(np.float64), z["parent"])


def mom_from_preds(P, Y, unit):
    """Mom from predictions P [M,N,d] (rows contiguous by unit), labels Y [N,d], unit ids [N]."""
    unit = np.asarray(unit)
    assert np.all(np.diff(unit) >= 0), "rows must be sorted by unit"
    _, sub = np.unique(unit, return_inverse=True)
    mo = compute_moments(np.asarray(P, np.float64), np.asarray(Y, np.float64), sub.astype(np.int64))
    U = int(sub.max()) + 1
    return Mom(mo["FF"], mo["FY"], np.einsum("ull->ul", mo["YY"]), mo["n"].astype(np.float64), np.arange(U))


def dup_member(mom, j):
    """Append an exact copy of member j (copy-column self-test)."""
    M = mom.FF.shape[-1]
    idx = list(range(M)) + [j]
    return Mom(mom.FF[:, :, idx][:, :, :, idx], mom.FY[:, :, idx], mom.YYd, mom.n, mom.parent)


# ----------------------------------------------------------------------------
# fit and evaluate
# ----------------------------------------------------------------------------
def risk(w, Phi, g, Py):
    return float(w @ Phi @ w - 2.0 * g @ w + Py)


def fit_rules(Phi, g, Py):
    """W0 / Wc / W1 from calibration moments (joint-mean). Returns a dict."""
    M = len(g)
    u, _, val0, kkt0 = simplex_solve(Phi, g, Py, null=False)
    q = float(u @ Phi @ u)
    degenerate = q <= DEG_TOL
    c_raw = float(u @ g) / q if not degenerate else np.nan
    c = 1.0 if degenerate else float(np.clip(c_raw, 0.0, 1.0))
    wc = c * u
    v, null_w, val1, kkt1 = simplex_solve(Phi, g, Py, null=True)
    vn, valn = w1_via_nnls(Phi, g, Py)
    R0, Rc, R1 = risk(u, Phi, g, Py), risk(wc, Phi, g, Py), risk(v, Phi, g, Py)
    tol = 1e-8 * max(1.0, R0)
    return {"M": M, "u": u, "c": c, "c_raw": c_raw, "wc": wc, "v": v, "null_w": float(null_w), "degenerate": bool(degenerate),
            "q_cal": q, "R0_cal": R0, "Rc_cal": Rc, "R1_cal": R1, "mono_ok": bool(R1 <= Rc + tol and Rc <= R0 + tol),
            "kkt_W0": float(kkt0), "kkt_W1": float(kkt_w1(Phi, g, v)), "nnls_gap_W1": float(abs(valn - R1)),
            "nz_W0": int(np.sum(u > 1e-10)), "nz_W1": int(np.sum(v > 1e-10)), "sum_W1": float(v.sum())}


def unit_risks(w, Phi_u, g_u, Py_u):
    return np.einsum("i,uij,j->u", w, Phi_u, w) - 2.0 * g_u @ w + Py_u


def eval_rules(fit, Phi_u, g_u, Py_u):
    """Per-unit test risks of the frozen W0, Wc, W1 weights."""
    return {"W0": unit_risks(fit["u"], Phi_u, g_u, Py_u), "Wc": unit_risks(fit["wc"], Phi_u, g_u, Py_u),
            "W1": unit_risks(fit["v"], Phi_u, g_u, Py_u)}


def fit_eval(cal_mom, test_mom):
    """Fit on cal_mom (only), evaluate on test_mom. Returns (fit, per-unit risks, n_u)."""
    fit = fit_rules(*pooled_jm(cal_mom))
    Pu, gu, yu, n, _ = units_jm(test_mom)
    return fit, eval_rules(fit, Pu, gu, yu), n


def fit_row(fit):
    """Flat record of a fit (weights as JSON lists, full precision)."""
    r = {k: v for k, v in fit.items() if k not in ("u", "wc", "v")}
    r.update({"w_W0": json.dumps([float(x) for x in fit["u"]]), "w_Wc": json.dumps([float(x) for x in fit["wc"]]),
              "w_W1": json.dumps([float(x) for x in fit["v"]])})
    return r


# ----------------------------------------------------------------------------
# bootstrap
# ----------------------------------------------------------------------------
def _counts(rng, B, K):
    draws = rng.integers(0, K, size=(B, K))
    out = np.zeros((B, K))
    np.add.at(out, (np.repeat(np.arange(B), K), draws.ravel()), 1.0)
    return out


class Boot:
    """Shared two-level bootstrap draws for S seeds x U units (unit row counts n_u).
    Order of draws: seed counts [B,S], unit counts [B,U], then a second independent seed
    draw [B,S] used only for the independent-library sensitivity analysis."""

    def __init__(self, S, n_u, B=10000, seed=31001):
        self.S, self.U, self.B, self.seed = S, len(n_u), B, seed
        self.n_u = np.asarray(n_u, float)
        rng = np.random.default_rng(seed)
        self.cs = _counts(rng, B, S)
        self.cu = _counts(rng, B, self.U)
        self.cs2 = _counts(rng, B, S)
        self.wu = self.cu * self.n_u[None, :]          # [B,U]

    def means(self, X, second=False):
        """X [S,U] per-seed per-unit values -> bootstrap means [B]."""
        cs = self.cs2 if second else self.cs
        num = np.einsum("bs,su,bu->b", cs, X, self.wu)
        den = cs.sum(1) * self.wu.sum(1)
        return num / den

    def unit_means(self, x):
        """x [U] values of one seed -> bootstrap means over units [B]."""
        return (self.wu @ x) / self.wu.sum(1)

    def point(self, X):
        return float(np.sum(X * self.n_u[None, :]) / (X.shape[0] * self.n_u.sum()))

    def per_seed(self, X):
        return [float(np.sum(x * self.n_u) / self.n_u.sum()) for x in X]


def ci(b):
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize(name, X, boot, Xm=None, extra=None):
    """Row: point, 95% CI, per-seed values, seeds>0; with Xm (the M-side array of a
    difference X = Xs - Xm) also the independent-library interval."""
    pt = boot.point(X)
    lo, hi = ci(boot.means(X))
    ps = boot.per_seed(X)
    r = {"quantity": name, "point": pt, "ci_lo": lo, "ci_hi": hi, "seed_values": json.dumps(ps),
         "n_seeds_pos": int(sum(v > 0 for v in ps)), "n_seeds": len(ps)}
    if Xm is not None:
        Xs = X + Xm
        bi = boot.means(Xs) - boot.means(Xm, second=True)
        r["ci_lo_indep"], r["ci_hi_indep"] = ci(bi)
    if extra:
        r.update(extra)
    return r


def contrast(RS, RM, boot, extra_rules=()):
    """RS, RM: dict rule -> [S,U] per-unit risks of dictionaries S and M (same seeds/units).
    Returns rows for the risks, A, B, Delta_r, G_c, G_w, and checks."""
    rows = []
    for D, R in (("S", RS), ("M", RM)):
        for r in list(RULES) + list(extra_rules):
            if r in R:
                rows.append(summarize(f"R_{D}_{r}", R[r], boot))
        rows.append(summarize(f"A_{D}", R["W0"] - R["Wc"], boot))
        rows.append(summarize(f"B_{D}", R["Wc"] - R["W1"], boot))
    for r in list(RULES) + list(extra_rules):
        if r in RS and r in RM:
            rows.append(summarize(f"Delta_{r}", RS[r] - RM[r], boot, Xm=RM[r]))
    AS, AM = RS["W0"] - RS["Wc"], RM["W0"] - RM["Wc"]
    BS, BM = RS["Wc"] - RS["W1"], RM["Wc"] - RM["W1"]
    Gc, Gw = AS - AM, BS - BM
    D01 = (RS["W0"] - RM["W0"]) - (RS["W1"] - RM["W1"])
    rows.append(summarize("G_c", Gc, boot, Xm=AM))
    rows.append(summarize("G_w", Gw, boot, Xm=BM))
    rows.append(summarize("Delta_0-Delta_1", D01, boot, Xm=RM["W0"] - RM["W1"]))
    rows.append(summarize("G_c-half(Delta_0-Delta_1)", Gc - 0.5 * D01, boot, Xm=AM - 0.5 * (RM["W0"] - RM["W1"])))
    ident = float(np.max(np.abs(D01 - (Gc + Gw))))
    return rows, ident


# ----------------------------------------------------------------------------
# CLI for new data
# ----------------------------------------------------------------------------
def _source(spec):
    kind, path = spec["kind"], spec["path"]
    if kind == "moments":
        F = MomFile(path)
        def get(seed, names):
            s = seed if F.has_members(seed, names) else next(k for k in F.seeds if F.has_members(k, names))
            return F.sel(s, names)
        return get
    if kind == "cross":
        z = dict(np.load(path))
        return lambda seed, names: mom_from_cross(z, names)
    if kind == "preds":
        z = np.load(path)
        allnames = [str(x) for x in z["names"]]
        P, Y, unit = z["P"], z["Y"], z["unit"]
        return lambda seed, names: mom_from_preds(P[[allnames.index(m) for m in names]], Y, unit)
    raise ValueError(kind)


def run_spec(spec, out):
    import pandas as pd
    cal, test = _source(spec["cal"]), _source(spec["test"])
    rows, R = [], {}
    n_ref = None
    for gspec in spec["groups"]:
        s, D, names = int(gspec["seed"]), gspec["dict"], list(gspec["members"])
        fit, ur, n = fit_eval(cal(s, names), test(s, names))
        n_ref = n if n_ref is None else n_ref
        assert np.array_equal(n, n_ref), "all groups must share the test units"
        rec = {"seed": s, "dict": D, "members": json.dumps(names), **fit_row(fit)}
        for r in RULES:
            rec[f"R_{r}"] = float(np.sum(ur[r] * n) / n.sum())
        rec["A"], rec["B"] = rec["R_W0"] - rec["R_Wc"], rec["R_Wc"] - rec["R_W1"]
        rows.append(rec)
        R.setdefault(D, {})[s] = ur
    pd.DataFrame(rows).to_csv(out + "_seeds.csv", index=False)
    np.savez_compressed(out + "_units.npz", n=n_ref,
                        **{f"{D}|{s}|{r}": R[D][s][r] for D in R for s in R[D] for r in RULES})
    if "contrast" in spec:
        a, b = spec["contrast"]
        seeds = sorted(set(R[a]) & set(R[b]))
        RS = {r: np.stack([R[a][s][r] for s in seeds]) for r in RULES}
        RM = {r: np.stack([R[b][s][r] for s in seeds]) for r in RULES}
        boot = Boot(len(seeds), n_ref, B=int(spec.get("n_boot", 10000)), seed=int(spec.get("boot_seed", 31001)))
        prs, ident = contrast(RS, RM, boot)
        df = pd.DataFrame(prs)
        df["identity_max_abs"] = ident
        df["n_boot"], df["boot_seed"] = boot.B, boot.seed
        df.to_csv(out + "_paired.csv", index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_spec(json.load(open(args.spec)), args.out)


if __name__ == "__main__":
    main()
