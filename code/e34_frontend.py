"""E34: residual gain on SARCOS and input correlation (linear input front ends, frozen members).

Conditions (standardized inputs; rho in units of the training std of each channel)
  sim     orig_O1_0.70   manuscript O1-M noise (sim.data.apply_condition), q/qdot channels 0-13
          pr14_0.50      paired xi (XI_SEED, e2x_common), rho 0.5, channels 0-13   (new arm level)
          pr14_0.70      paired xi, rho 0.7, channels 0-13
  sarcos  orig_O1_0.50   manuscript O1-M, all 21 channels      ('O1:0.5')
          orig_O1qqd_0.50 manuscript O1-M on q/qdot only       ('O1qqd:0.5', its own noise draw)
          pr21_0.50 / pr14_0.50 / pr21_0.70 / pr14_0.70  paired xi (one standard-normal array per role,
                         shared by all paired conditions of the platform; the unperturbed channels only
                         have the injected noise set to zero)
Front ends (e34_common.frontend): none, diag, full, oracle, full_mask (known-mask prior, separate).
The same front end is applied to the calibration inputs, to the test inputs and hence to every member.
Back ends: W0, Wc, W1 (main) for D-S, D-M and the single MLP, fitted on the full calibration role of the
target condition (pooled moments), frozen, evaluated per test unit (arm: trajectory; SARCOS: 100-row
block, last block 49 rows, row-weighted).

Stages
  fit       fit everything on the calibration role, evaluate on the original test role, write
            e34_locked.npz (front-end matrices, V_hat, weights), e34_units.npz, e34_rows.csv, e34_inputs_units.npz
  newtest   evaluate the LOCKED front ends and weights on new test data (E38) without refitting:
            sarcos: --noise_seeds s1,...  (official test rows, new standard-normal draw per seed, every
                    condition gets rho * xi_new * mask)
            sim:    --test_npz <file with q,qd,qdd,tau [n,T,7]> --noise_seed s
            -> e34_units_<tag>.npz
  summary   bootstrap summaries -> e34_summary[_<tag>].csv, e34_inputs[_<tag>].csv, e34_fig4[_<tag>].csv

python e34_frontend.py --platform sarcos --data_dir .. --runs ../runs25/sarcos --res ../results/sarcos --stage fit
python e34_frontend.py --platform sarcos ... --stage summary
python e34_frontend.py --platform sarcos ... --stage newtest --tag e38 --noise_seeds 9101,...,9110
python e34_frontend.py --platform sarcos ... --stage summary --tag e38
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

BOOT_SEED = 3401
FRONTS = ["none", "diag", "full", "oracle", "full_mask"]


def conditions(platform):
    if platform == "sim":
        return [{"name": "orig_O1_0.70", "kind": "orig", "cond": "O1:0.7", "rho": 0.7, "n_ch": 14},
                {"name": "pr14_0.50", "kind": "paired", "rho": 0.5, "n_ch": 14},
                {"name": "pr14_0.70", "kind": "paired", "rho": 0.7, "n_ch": 14}]
    return [{"name": "orig_O1_0.50", "kind": "orig", "cond": "O1:0.5", "rho": 0.5, "n_ch": 21},
            {"name": "orig_O1qqd_0.50", "kind": "orig", "cond": "O1qqd:0.5", "rho": 0.5, "n_ch": 14},
            {"name": "pr21_0.50", "kind": "paired", "rho": 0.5, "n_ch": 21},
            {"name": "pr14_0.50", "kind": "paired", "rho": 0.5, "n_ch": 14},
            {"name": "pr21_0.70", "kind": "paired", "rho": 0.7, "n_ch": 21},
            {"name": "pr14_0.70", "kind": "paired", "rho": 0.7, "n_ch": 14}]


def noisy(D, apply_condition, c, role):
    X = D["X"][role]
    if c["kind"] == "orig":
        return np.asarray(apply_condition(X, role, c["cond"]), np.float32)
    return K.add_noise(X, c["rho"], K.paired_xi(role, len(X)), K.channel_mask(c["n_ch"]))


def fronts_for(c, D, Xc):
    mask = K.channel_mask(c["n_ch"])
    vh = K.v_hat(Xc, D["v_train"])
    vt = c["rho"] ** 2 * mask
    spec = {"none": ("none", None), "diag": ("diag", vh), "full": ("full", vh), "oracle": ("full", vt),
            "full_mask": ("full", vh * mask)}
    out = {}
    for f in FRONTS:
        kind, v = spec[f]
        Kt, info = K.frontend(kind, D["Sig"], v)
        out[f] = (Kt, info)
    return out, vh, vt, mask


def input_errors(Xt_noisy, Xt_clean, mu, fr, mask, sub):
    """Per test unit sums of squared input error, all / perturbed / unperturbed channels."""
    X0 = np.asarray(Xt_clean, np.float64)
    U = int(sub.max()) + 1
    res = {}
    raw = (np.asarray(Xt_noisy, np.float64) - X0) ** 2
    res["raw"] = (np.bincount(sub, raw.sum(1), U), np.bincount(sub, (raw * mask).sum(1), U),
                  np.bincount(sub, (raw * (1 - mask)).sum(1), U))
    for f, (Kt, _) in fr.items():
        e = (np.asarray(K.apply_front(Xt_noisy, mu, Kt), np.float64) - X0) ** 2
        res[f] = (np.bincount(sub, e.sum(1), U), np.bincount(sub, (e * mask).sum(1), U),
                  np.bincount(sub, (e * (1 - mask)).sum(1), U))
    return res


def analytic_fractions(Sig, vt):
    if vt.sum() <= 0:
        return np.nan, np.nan
    full = 1.0 - float(np.trace(Sig @ np.linalg.solve(Sig + np.diag(vt), np.diag(vt)))) / float(vt.sum())
    dg = np.diag(Sig)
    diag = 1.0 - float(np.sum(dg * vt / (dg + vt))) / float(vt.sum())
    return full, diag


# ----------------------------------------------------------------------------- fit stage
def stage_fit(args):
    t0 = time.time()
    D, apply_condition = K.load_data(args.platform, args.data_dir)
    dev = K.device()
    conds = conditions(args.platform)
    subc = K.test_units(args.platform, D, "cal")
    subt = K.test_units(args.platform, D, "test")
    Ut = int(subt.max()) + 1
    nt = np.bincount(subt, minlength=Ut).astype(np.float64)
    nC, nF, nD, nR, nS = len(conds), len(FRONTS), len(K.DICTS), len(K.RULES), len(K.SEEDS)
    R = np.full((nC, nF, nD, nR, nS, Ut), np.nan)
    locked, rows, finfo, vrows = {}, [], [], []
    inp = {}
    prepared = []
    for ci_, c in enumerate(conds):
        Xc, Xt = noisy(D, apply_condition, c, "cal"), noisy(D, apply_condition, c, "test")
        fr, vh, vt, mask = fronts_for(c, D, Xc)
        locked[f"vhat__{c['name']}"] = vh
        locked[f"vtrue__{c['name']}"] = vt
        for f, (Kt, info) in fr.items():
            if Kt is not None:
                locked[f"Kt__{c['name']}__{f}"] = Kt
            finfo.append({"platform": args.platform, "cond": c["name"], "front": f, "cond_number": info["cond"],
                          "pinv_used": info["pinv"]})
        for j in range(21):
            vrows.append({"platform": args.platform, "cond": c["name"], "channel": j, "perturbed": int(mask[j]),
                          "v_hat": vh[j], "v_true": vt[j], "v_train": D["v_train"][j], "Sig_diag": D["Sig"][j, j]})
        ie = input_errors(Xt, D["X"]["test"], D["mu"], fr, mask, subt)
        for k, (a, p, u) in ie.items():
            inp[f"{c['name']}__{k}"] = np.stack([a, p, u])
        af, ad = analytic_fractions(D["Sig"], vt)
        inp[f"{c['name']}__analytic"] = np.array([af, ad])
        prepared.append((c, Xc, Xt, fr))
        print(f"cond {c['name']}: vhat mean perturbed {vh[mask > 0].mean():.4f}, unperturbed "
              f"{(vh[mask == 0].mean() if (mask == 0).any() else float('nan')):.4f}; analytic full/diag {af:.3f}/{ad:.3f}",
              flush=True)
    Yc = D["Y"]["cal"].astype(np.float64); Yt = D["Y"]["test"].astype(np.float64)
    for si, seed in enumerate(K.SEEDS):
        names, idx = K.flat_index(args.platform, seed)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        for ci_, (c, Xc, Xt, fr) in enumerate(prepared):
            for fi, f in enumerate(FRONTS):
                Kt = fr[f][0]
                Pc = bank.predict(K.apply_front(Xc, D["mu"], Kt))
                moc = K.unit_moments(Pc, Yc, subc); del Pc
                Pt = bank.predict(K.apply_front(Xt, D["mu"], Kt))
                mot = K.unit_moments(Pt, Yt, subt); del Pt
                for di, dn in enumerate(K.DICTS):
                    Phi, g, Py = K.pooled(K.select(moc, idx[dn]))
                    W, info = K.fit_rules(Phi, g, Py)
                    mt = K.select(mot, idx[dn])
                    for ri, rn in enumerate(K.RULES):
                        locked[f"W__{c['name']}__{f}__s{seed}__{dn}__{rn}"] = W[rn]
                        ur = K.unit_risk(W[rn], mt)
                        R[ci_, fi, di, ri, si] = ur
                        rows.append({"platform": args.platform, "cond": c["name"], "front": f, "seed": seed, "dict": dn,
                                     "rule": rn, "risk_test": float(np.sum(ur * nt) / nt.sum()),
                                     "risk_cal": info[{"W0": "R0_cal", "Wc": "Rc_cal", "W1": "R1_cal"}[rn]],
                                     "weights": K.jlist(W[rn]), "weight_sum": float(np.sum(W[rn])), **info})
            print(f"seed {seed} cond {c['name']} done {time.time() - t0:.0f}s", flush=True)
        del bank
    os.makedirs(args.res, exist_ok=True)
    np.savez_compressed(os.path.join(args.res, "e34_locked.npz"), **locked)
    meta = {"conds": conds, "fronts": FRONTS, "dicts": K.DICTS, "rules": K.RULES, "seeds": K.SEEDS,
            "cond_max": K.COND_MAX, "pinv_rcond": K.PINV_RCOND, "test": "original test role"}
    np.savez_compressed(os.path.join(args.res, "e34_units.npz"), R=R, n=nt, meta=json.dumps(meta))
    np.savez_compressed(os.path.join(args.res, "e34_inputs_units.npz"), n=nt, **inp)
    pd.DataFrame(rows).to_csv(os.path.join(args.res, "e34_rows.csv"), index=False)
    pd.DataFrame(finfo).to_csv(os.path.join(args.res, "e34_frontinfo.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(args.res, "e34_vhat.csv"), index=False)
    print("E34_FIT_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- new test data (E38)
def stage_newtest(args):
    t0 = time.time()
    D, apply_condition = K.load_data(args.platform, args.data_dir)
    dev = K.device()
    conds = conditions(args.platform)
    L = np.load(os.path.join(args.res, "e34_locked.npz"))
    if args.noise_source == "e38":            # E38 hold-out: inputs and noise streams of e38_data (adapter only)
        import e34_e38_adapter as A
        X0, Y, sub = A.test_role(args.platform)
        draws = [(int(s), None) for s in A.noise_seeds(args.platform)]
    elif args.platform == "sarcos":
        X0 = D["X"]["test"]; Y = D["Y"]["test"].astype(np.float64)
        sub = K.blocks_sub(len(X0))
        draws = [(int(s), np.random.default_rng(int(s)).standard_normal((len(X0), 21)))
                 for s in args.noise_seeds.split(",")]
    else:
        X0, Yf, groups, _ = K.npz_to_xy(args.test_npz, D)
        Y = Yf.astype(np.float64)
        sub = groups.astype(np.int64)
        draws = [(int(args.noise_seed), np.random.default_rng(int(args.noise_seed)).standard_normal((len(X0), 21)))]
    U = int(sub.max()) + 1
    nt = np.bincount(sub, minlength=U).astype(np.float64)

    def make_xt(c, nseed, xi):
        if args.noise_source == "e38":
            return A.noisy_test(args.platform, X0, c, nseed, sub)
        return K.add_noise(X0, c["rho"], xi, K.channel_mask(c["n_ch"]))
    nC, nF, nD, nR, nS = len(conds), len(FRONTS), len(K.DICTS), len(K.RULES), len(K.SEEDS)
    R = np.full((len(draws), nC, nF, nD, nR, nS, U), np.nan)
    inp = {}
    for ni, (nseed, xi) in enumerate(draws):
        for ci_, c in enumerate(conds):
            mask = K.channel_mask(c["n_ch"])
            Xt = make_xt(c, nseed, xi)
            fr = {f: (L[f"Kt__{c['name']}__{f}"] if f"Kt__{c['name']}__{f}" in L.files else None, None) for f in FRONTS}
            ie = input_errors(Xt, X0, D["mu"], fr, mask, sub)
            for k, (a, p, u) in ie.items():
                inp[f"n{nseed}__{c['name']}__{k}"] = np.stack([a, p, u])
    for si, seed in enumerate(K.SEEDS):
        names, idx = K.flat_index(args.platform, seed)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        for ni, (nseed, xi) in enumerate(draws):
            for ci_, c in enumerate(conds):
                Xt = make_xt(c, nseed, xi)
                for fi, f in enumerate(FRONTS):
                    key = f"Kt__{c['name']}__{f}"
                    Kt = L[key] if key in L.files else None
                    Pt = bank.predict(K.apply_front(Xt, D["mu"], Kt))
                    mot = K.unit_moments(Pt, Y, sub); del Pt
                    for di, dn in enumerate(K.DICTS):
                        mt = K.select(mot, idx[dn])
                        for ri, rn in enumerate(K.RULES):
                            w = L[f"W__{c['name']}__{f}__s{seed}__{dn}__{rn}"]
                            R[ni, ci_, fi, di, ri, si] = K.unit_risk(w, mt)
        print(f"seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank
    meta = {"conds": conds, "fronts": FRONTS, "dicts": K.DICTS, "rules": K.RULES, "seeds": K.SEEDS,
            "noise_seeds": [d[0] for d in draws], "noise_source": args.noise_source,
            "test": args.test_npz or ("E38 hold-out (e38_data)" if args.noise_source == "e38" else "official test rows"),
            "locked_sha256": K.sha256_file(os.path.join(args.res, "e34_locked.npz"))}
    np.savez_compressed(os.path.join(args.res, f"e34_units_{args.tag}.npz"), R=R, n=nt, meta=json.dumps(meta))
    np.savez_compressed(os.path.join(args.res, f"e34_inputs_units_{args.tag}.npz"), n=nt, **inp)
    print("E34_NEWTEST_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- summary
CONTRASTS = [("diag", "full"), ("none", "full"), ("none", "diag"), ("full", "oracle"), ("full_mask", "full"),
             ("none", "oracle")]


def summarize_block(R, n, conds, platform, cs, cu, label):
    """R [nC,nF,nD,nR,nS,U]. Returns summary rows (all statistics of a condition share the draws)."""
    out = []
    F = {f: i for i, f in enumerate(FRONTS)}; Dd = {d: i for i, d in enumerate(K.DICTS)}
    for ci_, c in enumerate(conds):
        cols, meta = [], []
        for ri, rn in enumerate(K.RULES):
            for dn in K.DICTS:
                for f in FRONTS:
                    cols.append(R[ci_, F[f], Dd[dn], ri]); meta.append(("risk", dn, rn, f, ""))
                for a, b in CONTRASTS:
                    cols.append(R[ci_, F[a], Dd[dn], ri] - R[ci_, F[b], Dd[dn], ri]); meta.append(("risk_diff", dn, rn, a, b))
            delta = {f: R[ci_, F[f], Dd["D-S"], ri] - R[ci_, F[f], Dd["D-M"], ri] for f in FRONTS}
            for f in FRONTS:
                cols.append(delta[f]); meta.append(("Delta", "DS-DM", rn, f, ""))
            for a, b in CONTRASTS:
                cols.append(delta[a] - delta[b]); meta.append(("Delta_diff", "DS-DM", rn, a, b))
        V = np.stack(cols, -1)                                       # [S,U,K]
        point, draws = K.boot_means(V, n, cs, cu)
        lo, hi = K.ci(draws)
        sm = K.seed_means(V, n)
        for k, (st, dn, rn, a, b) in enumerate(meta):
            out.append({"platform": platform, "test": label, "cond": c["name"], "n_ch": c["n_ch"], "rho": c["rho"],
                        "stat": st, "dict": dn, "rule": rn, "front": a, "front_ref": b, "point": point[k],
                        "ci_lo": lo[k], "ci_hi": hi[k], "seeds_pos": int(np.sum(sm[:, k] > 0)),
                        "per_seed": K.jlist(sm[:, k])})
    return out


def input_summary(inp, n, conds, platform, cu, label, prefix=""):
    rows = []
    cs1 = np.ones((cu.shape[0], 1))
    for c in conds:
        raw = inp[f"{prefix}{c['name']}__raw"]
        for f in FRONTS:
            e = inp[f"{prefix}{c['name']}__{f}"]
            # columns: raw_all, front_all, raw_pert, front_pert, front_unpert (per-unit sums -> per-row means)
            V = np.stack([raw[0], e[0], raw[1], e[1], e[2]], -1) / n[:, None]
            point, draws = K.boot_means(V[None], n, cs1, cu)
            frac_all = 1 - draws[:, 1] / draws[:, 0]
            frac_pert = 1 - draws[:, 3] / draws[:, 2]
            rows.append({"platform": platform, "test": label, "cond": c["name"], "n_ch": c["n_ch"], "rho": c["rho"],
                         "front": f, "input_mse_raw": point[0], "input_mse_front": point[1],
                         "input_mse_front_perturbed_ch": point[3], "input_mse_front_unperturbed_ch": point[4],
                         "removed_fraction": 1 - point[1] / point[0], "removed_ci_lo": np.percentile(frac_all, 2.5),
                         "removed_ci_hi": np.percentile(frac_all, 97.5),
                         "removed_fraction_perturbed_ch": 1 - point[3] / point[2],
                         "removed_pert_ci_lo": np.percentile(frac_pert, 2.5), "removed_pert_ci_hi": np.percentile(frac_pert, 97.5)})
            an = inp.get(f"{c['name']}__analytic")
            if an is not None:
                rows[-1]["analytic_oracle_full"] = float(an[0]); rows[-1]["analytic_oracle_diag"] = float(an[1])
    return rows


def stage_summary(args):
    t0 = time.time()
    tag = f"_{args.tag}" if args.tag else ""
    z = np.load(os.path.join(args.res, f"e34_units{tag}.npz"))
    meta = json.loads(str(z["meta"]))
    conds = meta["conds"]
    R, n = z["R"], z["n"]
    zi = np.load(os.path.join(args.res, f"e34_inputs_units{tag}.npz"))
    inp = {k: zi[k] for k in zi.files}
    rows, irows = [], []
    if R.ndim == 6:
        cs, cu = K.boot_counts(R.shape[4], R.shape[5], K.N_BOOT, BOOT_SEED)
        rows += summarize_block(R, n, conds, args.platform, cs, cu, "orig_test")
        irows += input_summary(inp, n, conds, args.platform, cu, "orig_test")
    else:
        cs, cu = K.boot_counts(R.shape[5], R.shape[6], K.N_BOOT, BOOT_SEED)
        for ni, ns in enumerate(meta["noise_seeds"]):
            rows += summarize_block(R[ni], n, conds, args.platform, cs, cu, f"noise{ns}")
            irows += input_summary(inp, n, conds, args.platform, cu, f"noise{ns}", prefix=f"n{ns}__")
        if R.shape[0] > 1:     # mean over the noise repetitions (same blocks; not independent records)
            rows += summarize_block(R.mean(0), n, conds, args.platform, cs, cu, "noise_mean")
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(args.res, f"e34_summary{tag}.csv"), index=False)
    I = pd.DataFrame(irows)
    I.to_csv(os.path.join(args.res, f"e34_inputs{tag}.csv"), index=False)
    # figure-4 table: W1 risks per front end and dictionary, Delta per front end, diag-full contrasts,
    # input removal fractions
    f4 = S[(S.stat.isin(["risk", "Delta", "risk_diff", "Delta_diff"]))].copy()
    f4["quantity"] = f4["stat"]
    keep = ["platform", "test", "cond", "n_ch", "rho", "quantity", "dict", "rule", "front", "front_ref", "point",
            "ci_lo", "ci_hi", "per_seed"]
    f4 = f4[keep]
    ii = I.rename(columns={"removed_fraction": "point", "removed_ci_lo": "ci_lo", "removed_ci_hi": "ci_hi"})
    ii["quantity"] = "input_removed_fraction"; ii["dict"] = ""; ii["rule"] = ""; ii["front_ref"] = "raw"; ii["per_seed"] = ""
    f4 = pd.concat([f4, ii[keep]], ignore_index=True)
    f4.to_csv(os.path.join(args.res, f"e34_fig4{tag}.csv"), index=False)
    print("E34_SUMMARY_DONE", time.time() - t0, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--stage", required=True, choices=["fit", "newtest", "summary"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--noise_seeds", default="")
    ap.add_argument("--noise_seed", default="")
    ap.add_argument("--test_npz", default="")
    ap.add_argument("--noise_source", default="default", choices=["default", "e38"])
    args = ap.parse_args()
    if args.stage == "fit":
        stage_fit(args)
    elif args.stage == "newtest":
        assert args.tag, "--tag required for new test data"
        stage_newtest(args)
    else:
        stage_summary(args)


if __name__ == "__main__":
    main()
