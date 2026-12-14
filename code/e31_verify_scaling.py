"""Numerical check of the scaling identities of the fixed-direction shrinkage (E31); run: python e31_verify_scaling.py -> OK."""
import itertools
import numpy as np

def moments(F, y):
    # F[num_rows, num_members, 7] and y[num_rows, 7] in training z-scores
    F, y = np.asarray(F, float), np.asarray(y, float)
    assert F.ndim == 3 and y.shape == (F.shape[0], F.shape[2])
    assert np.isfinite(F).all() and np.isfinite(y).all() and y.size
    X = F.transpose(0, 2, 1).reshape(y.size, F.shape[1])
    t = y.ravel()
    return X.T @ X / t.size, X.T @ t / t.size, t @ t / t.size

def risk(m, w):
    Q, g, p = m
    return float(w @ Q @ w - 2 * g @ w + p)

def fit_simplex(m, null=False):
    Q, g, p = m
    n = len(g)
    if null:
        Q, g = np.pad(Q, ((0, 1), (0, 1))), np.r_[g, 0.]
    k = len(g)
    best = np.inf
    for r in range(1, k + 1):
        for ids in itertools.combinations(range(k), r):
            j = list(ids)
            K = np.ones((r + 1, r + 1))
            K[-1, -1] = 0.
            K[:-1, :-1] = Q[np.ix_(j, j)]
            rhs = np.r_[g[j], 1.]
            z = np.linalg.lstsq(K, rhs, rcond=None)[0]
            if min(z[:-1]) < -1e-9 or max(abs(K @ z - rhs)) > 1e-8:
                continue
            w = np.zeros(k)
            w[j] = np.maximum(z[:-1], 0.)
            w /= w.sum()
            value = risk((Q, g, p), w)
            if value < best:
                best, opt = value, w.copy()
    assert np.isfinite(best)
    h = Q @ opt - g
    assert opt @ h - h.min() < 1e-7
    return opt[:n]

def fit(cal):
    Q, g, _ = cal
    u = fit_simplex(cal)
    q = u @ Q @ u
    if q <= 1e-12:
        raise ValueError("Degenerate W0. Flag and inspect this run separately.")
    c = float(np.clip((u @ g) / q, 0., 1.))
    V = (u, c * u, fit_simplex(cal, null=True))
    assert np.all(np.diff([risk(cal, w) for w in V]) <= 1e-8)
    return c, V

def evaluate(trained, test):
    c, V = trained
    r0, rc, r1 = [risk(test, w) for w in V]
    return np.array([c, r0, rc, r1, r0 - rc, rc - r1])

def example(X, t):
    # examples have one row and one or two outputs
    return moments(np.array(X, float).T[None, :, :], np.array([t], float))

if __name__ == "__main__":
    a = example([[2]], [1])
    b = example([[1]], [2])
    d = example([[2, 0], [0, 1]], [.5, .25])
    np.testing.assert_allclose(evaluate(fit(a), a), [.5, 1, 0, 0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(evaluate(fit(b), b), [1, 1, 1, 1, 0, 0], atol=1e-9)
    x = evaluate(fit(d), d)
    np.testing.assert_allclose(x[:4], [41/73, .1, .9/73, 0], atol=1e-9)
    assert x[-1] > 0
    assert evaluate(fit(a), b)[4] < 0
    print("OK")
