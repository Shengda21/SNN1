"""E35: label-free calibration with an independent source of the noise statistics (split calibration set).

Sources of the calibration moments (the test role of the target condition is fixed):
  S0  nominal labeled records, no noise (ignores the shift)
  S1  labeled target-condition records (inputs and labels of the target condition)
  S2  nominal labeled records + simulated diagonal Gaussian noise with variance
      v_hat = max(0, Var(x_tilde_target_unlabeled) - Var_train(x))       (eq. (S27)/(S5) of the old supplement)
  S3  as S2 with the true noise variance (diagnostic)
Designs
  full    E23 reproduction: every source uses all calibration records, one simulated draw
          (xi = default_rng(SIM_SEED['cal']).standard_normal, exactly as e23_dump.py)
  dir1    the calibration records are split by record ID into halves A and B (arm: trajectories 0-49 / 50-99,
          every noisy copy of a trajectory stays in its half; SARCOS: no sequence ID, rows 0-2223 / 2224-4447 of
          the calibration role, whose order is the fixed random permutation of the official training rows).
          S2 = nominal labeled A + v_hat from the UNLABELED target inputs of B; S1 = target labels and inputs of B;
          S0, S3 use A.
  dir2    A and B swapped.
  sameA   equal-budget same-source version: S2 = nominal A + v_hat from the target inputs of A; S1 = target A.
  sameB   the same on B (supplement).
Every simulated source uses N_SIMS = 5 independent standard-normal draws per half
(default_rng([3510, target code, half, k])); each draw is fitted and evaluated separately and the test risks
are averaged (no selection). The same draw xi_{H,k} is used for S2 (cross and same-source) and S3 of half H.
Back ends: W1 (main), Wc and W0, for D-S and D-M. Targets: O1-M (both platforms), P1 (arm; target records =
cal_P1 trajectories split by their own IDs; there is no one-to-one latent state between cal and cal_P1).

Stages: fit (calibration + original test) | newtest (locked weights, new test data of E38) | summary
python e35_labelsplit.py --platform sim --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim --stage fit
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
from e2x_common import SIM_SEED  # noqa: E402

BOOT_SEED = 3501
SIM_BASE = 3510
N_SIMS = 5
DICTS = ["D-S", "D-M"]
DESIGNS = ["full", "dir1", "dir2", "sameA", "sameB"]
SOURCES = ["S0", "S1", "S2", "S3"]


def targets(platform):
    if platform == "sim":
        return [{"name": "O1-M", "code": 1, "tgt_role": "cal", "tgt_cond": "O1:0.7", "test_role": "test",
                 "test_cond": "O1:0.7", "rho": 0.7, "n_ch": 14},
                {"name": "P1", "code": 2, "tgt_role": "cal_P1", "tgt_cond": "N", "test_role": "test_P1",
                 "test_cond": "N", "rho": 0.0, "n_ch": 14}]
    return [{"name": "O1-M", "code": 1, "tgt_role": "cal", "tgt_cond": "O1:0.5", "test_role": "test",
             "test_cond": "O1:0.5", "rho": 0.5, "n_ch": 21}]


def halves(platform, D, role):
    """Row indices of halves A, B of a calibration role, split by record ID."""
    if platform == "sim":
        g = np.asarray(D["groups"][role])
        ids = np.unique(g)
        h = len(ids) // 2
        return {"A": np.where(np.isin(g, ids[:h]))[0], "B": np.where(np.isin(g, ids[h:]))[0]}, \
               {"A": ids[:h].tolist(), "B": ids[h:].tolist()}
    N = len(D["X"][role])
    h = N // 2
    return {"A": np.arange(h), "B": np.arange(h, N)}, {"A": [0, h - 1], "B": [h, N - 1]}


def pooled_from_preds(P, Y):
    """P [M,N,d], Y [N,d] -> joint-averaged Phi [M,M], g [M], Py."""
    N, d = Y.shape
    FF = np.einsum("mnl,knl->mk", P, P) / (N * d)
    FY = np.einsum("mnl,nl->m", P, Y) / (N * d)
    return FF, FY, float(np.mean(Y ** 2))


def sim_inputs(Xclean, v, xi):
    return (np.asarray(Xclean, np.float64) + np.sqrt(v) * xi).astype(np.float32)


def build_sets(platform, D, apply_condition, t):
    """All calibration input sets: name -> (X, Y, n_rows, kind). Also returns v_hat per half and metadata."""
    Xn, Yn = D["X"]["cal"], D["Y"]["cal"].astype(np.float64)
    Xt = np.asarray(apply_condition(D["X"][t["tgt_role"]], t["tgt_role"], t["tgt_cond"]), np.float32)
    Yt = D["Y"][t["tgt_role"]].astype(np.float64)
    hn, idn = halves(platform, D, "cal")
    ht, idt = halves(platform, D, t["tgt_role"])
    vtrue = t["rho"] ** 2 * K.channel_mask(t["n_ch"])
    vh = {"full": K.v_hat(Xt, D["v_train"]), "A": K.v_hat(Xt[ht["A"]], D["v_train"]),
          "B": K.v_hat(Xt[ht["B"]], D["v_train"])}
    sets = {}
    xi_full = np.random.default_rng(SIM_SEED["cal"]).standard_normal(Xn.shape)
    sets["full:S0"] = (Xn, Yn); sets["full:S1"] = (Xt, Yt)
    sets["full:S2:0"] = (sim_inputs(Xn, vh["full"], xi_full), Yn)
    if vtrue.sum() > 0:
        sets["full:S3:0"] = (sim_inputs(Xn, vtrue, xi_full), Yn)
    for hc, H in enumerate(["A", "B"]):
        other = "B" if H == "A" else "A"
        XH, YH = Xn[hn[H]], Yn[hn[H]]
        sets[f"{H}:S0"] = (XH, YH)
        sets[f"{H}:S1"] = (Xt[ht[H]], Yt[ht[H]])
        for k in range(N_SIMS):
            xi = np.random.default_rng([SIM_BASE, t["code"], hc, k]).standard_normal(XH.shape)
            sets[f"{H}:S2x:{k}"] = (sim_inputs(XH, vh[other], xi), YH)
            sets[f"{H}:S2s:{k}"] = (sim_inputs(XH, vh[H], xi), YH)
            if vtrue.sum() > 0:
                sets[f"{H}:S3:{k}"] = (sim_inputs(XH, vtrue, xi), YH)
    meta = {"halves_nominal": idn, "halves_target": idt, "n_rows": {H: int(len(hn[H])) for H in hn},
            "n_rows_target": {H: int(len(ht[H])) for H in ht}, "n_full": int(len(Xn)), "n_full_target": int(len(Xt))}
    return sets, vh, vtrue, meta


def design_map(vt_pos):
    """design -> source -> list of calibration-set names (several = simulated draws, averaged after evaluation)."""
    sims = list(range(N_SIMS))
    m = {"full": {"S0": ["full:S0"], "S1": ["full:S1"], "S2": ["full:S2:0"],
                  "S3": ["full:S3:0"] if vt_pos else ["full:S0"]}}
    for d, H, L, kind in (("dir1", "A", "B", "S2x"), ("dir2", "B", "A", "S2x"), ("sameA", "A", "A", "S2s"),
                          ("sameB", "B", "B", "S2s")):
        m[d] = {"S0": [f"{H}:S0"], "S1": [f"{L}:S1"], "S2": [f"{H}:{kind}:{k}" for k in sims],
                "S3": [f"{H}:S3:{k}" for k in sims] if vt_pos else [f"{H}:S0"]}
    return m


def label_counts(design, meta, platform):
    """Counts in rows; on the arm also in trajectories (1000 rows each)."""
    if design == "full":
        n = meta["n_full"]; nt = meta["n_full_target"]
        out = {"S1_target_labels": nt, "S2_target_labels": 0, "S2_nominal_labels": n, "S2_unlabeled_target_inputs": nt}
    else:
        H = {"dir1": "A", "dir2": "B", "sameA": "A", "sameB": "B"}[design]
        L = {"dir1": "B", "dir2": "A", "sameA": "A", "sameB": "B"}[design]
        out = {"S1_target_labels": meta["n_rows_target"][L], "S2_target_labels": 0, "S2_nominal_labels": meta["n_rows"][H],
               "S2_unlabeled_target_inputs": meta["n_rows_target"][L if design.startswith("dir") else H]}
    out["unit"] = "rows"
    if platform == "sim":
        out.update({f"{k}_traj": v // 1000 for k, v in list(out.items()) if k != "unit"})
    return out


# ----------------------------------------------------------------------------- fit stage
def stage_fit(args):
    t0 = time.time()
    D, apply_condition = K.load_data(args.platform, args.data_dir)
    dev = K.device()
    out_units, locked, rows, vrows, metas = {}, {}, [], [], {}
    tg = targets(args.platform)
    prepared = []
    for t in tg:
        sets, vh, vtrue, meta = build_sets(args.platform, D, apply_condition, t)
        Xte = np.asarray(apply_condition(D["X"][t["test_role"]], t["test_role"], t["test_cond"]), np.float32)
        Yte = D["Y"][t["test_role"]].astype(np.float64)
        sub = K.test_units(args.platform, D, t["test_role"])
        for j in range(21):
            vrows.append({"platform": args.platform, "target": t["name"], "channel": j, "v_true": vtrue[j],
                          "v_hat_full": vh["full"][j], "v_hat_A": vh["A"][j], "v_hat_B": vh["B"][j]})
        metas[t["name"]] = meta
        prepared.append((t, sets, vtrue, Xte, Yte, sub))
        print(f"target {t['name']}: {len(sets)} calibration sets; rho_hat full/A/B "
              f"{np.sqrt(vh['full'][:t['n_ch']].mean()):.4f}/{np.sqrt(vh['A'][:t['n_ch']].mean()):.4f}/"
              f"{np.sqrt(vh['B'][:t['n_ch']].mean()):.4f}", flush=True)
    for si, seed in enumerate(K.SEEDS):
        names, idx = K.flat_index(args.platform, seed, DICTS)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        for t, sets, vtrue, Xte, Yte, sub in prepared:
            mot = K.unit_moments(bank.predict(Xte), Yte, sub)
            for sname, (X, Y) in sets.items():
                P = bank.predict(X)
                for dn in DICTS:
                    Phi, g, Py = pooled_from_preds(P[idx[dn]], Y)
                    W, info = K.fit_rules(Phi, g, Py)
                    mt = K.select(mot, idx[dn])
                    for rn in K.RULES:
                        locked[f"W__{t['name']}__{sname}__s{seed}__{dn}__{rn}"] = W[rn]
                        ur = K.unit_risk(W[rn], mt)
                        out_units[(t["name"], sname, seed, dn, rn)] = ur
                        rows.append({"platform": args.platform, "target": t["name"], "calset": sname, "seed": seed,
                                     "dict": dn, "rule": rn, "risk_test": float(np.sum(ur * mt["n"]) / mt["n"].sum()),
                                     "risk_cal": info[{"W0": "R0_cal", "Wc": "Rc_cal", "W1": "R1_cal"}[rn]],
                                     "n_cal_rows": int(len(Y)), "weights": K.jlist(W[rn]), **info})
                del P
            print(f"seed {seed} target {t['name']} done {time.time() - t0:.0f}s", flush=True)
        del bank
    np.savez_compressed(os.path.join(args.res, "e35_locked.npz"), **locked)
    save_units(args, out_units, prepared, metas, "e35_units.npz", tag_meta={"test": "original test role"})
    pd.DataFrame(rows).to_csv(os.path.join(args.res, "e35_rows.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(args.res, "e35_vhat.csv"), index=False)
    print("E35_FIT_DONE", time.time() - t0, flush=True)


def save_units(args, out_units, prepared, metas, fname, tag_meta):
    arrs = {}
    for t, sets, vtrue, Xte, Yte, sub in prepared:
        U = int(sub.max()) + 1
        n = np.bincount(sub, minlength=U).astype(np.float64)
        arrs[f"n__{t['name']}"] = n
        for sname in sets:
            arrs[f"R__{t['name']}__{sname}"] = np.stack([np.stack([np.stack([out_units[(t["name"], sname, s, dn, rn)]
                                                                              for s in K.SEEDS]) for rn in K.RULES])
                                                         for dn in DICTS])          # [dict, rule, seed, U]
    meta = {"targets": [p[0] for p in prepared], "sets": {p[0]["name"]: list(p[1].keys()) for p in prepared},
            "vt_pos": {p[0]["name"]: bool(p[2].sum() > 0) for p in prepared}, "halves": metas, "dicts": DICTS,
            "rules": K.RULES, "seeds": K.SEEDS, **tag_meta}
    np.savez_compressed(os.path.join(args.res, fname), meta=json.dumps(meta), **arrs)


# ----------------------------------------------------------------------------- new test data (E38)
def stage_newtest(args):
    t0 = time.time()
    D, apply_condition = K.load_data(args.platform, args.data_dir)
    dev = K.device()
    L = np.load(os.path.join(args.res, "e35_locked.npz"))
    z = np.load(os.path.join(args.res, "e35_units.npz"))
    meta0 = json.loads(str(z["meta"]))
    tg = [t for t in targets(args.platform) if t["name"] == "O1-M" or args.test_npz_p1]
    draws = []
    if args.noise_source == "e38":            # E38 hold-out: inputs and noise streams of e38_data (adapter only)
        import e34_e38_adapter as A
        tg = targets(args.platform)
        tests = {"O1-M": A.test_role(args.platform, "test")}
        if args.platform == "sim":
            tests["P1"] = A.test_role("sim", "test_P1")
        draws = A.noise_seeds(args.platform)
    elif args.platform == "sarcos":
        X0 = D["X"]["test"]; Y = D["Y"]["test"].astype(np.float64); sub = K.blocks_sub(len(X0))
        tests = {"O1-M": (X0, Y, sub)}
        draws = [int(s) for s in args.noise_seeds.split(",")]
    else:
        X0, Yf, g, _ = K.npz_to_xy(args.test_npz, D)
        tests = {"O1-M": (X0, Yf.astype(np.float64), g.astype(np.int64))}
        if args.test_npz_p1:
            X1, Y1, g1, _ = K.npz_to_xy(args.test_npz_p1, D)
            tests["P1"] = (X1, Y1.astype(np.float64), g1.astype(np.int64))
        draws = [int(args.noise_seed)]
    res = {}
    for si, seed in enumerate(K.SEEDS):
        names, idx = K.flat_index(args.platform, seed, DICTS)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        for t in tg:
            X0, Y, sub = tests[t["name"]]
            for ns in draws:
                if args.noise_source == "e38":
                    Xte = A.noisy_test(args.platform, X0, {"kind": "orig", "cond": t["test_cond"]}, ns, sub)
                elif t["rho"] > 0:
                    xi = np.random.default_rng(ns).standard_normal((len(X0), 21))
                    Xte = K.add_noise(X0, t["rho"], xi, K.channel_mask(t["n_ch"]))
                else:
                    Xte = np.asarray(X0, np.float32)
                mot = K.unit_moments(bank.predict(Xte), Y, sub)
                for sname in meta0["sets"][t["name"]]:
                    for dn in DICTS:
                        mt = K.select(mot, idx[dn])
                        for rn in K.RULES:
                            res[(f"{t['name']}@n{ns}", sname, seed, dn, rn)] = K.unit_risk(
                                L[f"W__{t['name']}__{sname}__s{seed}__{dn}__{rn}"], mt)
        print(f"seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank
    arrs = {}
    tlist = []
    for t in tg:
        X0, Y, sub = tests[t["name"]]
        n = np.bincount(sub).astype(np.float64)
        for ns in draws:
            tn = f"{t['name']}@n{ns}"
            tt = dict(t, name=tn)
            tlist.append(tt)
            arrs[f"n__{tn}"] = n
            for sname in meta0["sets"][t["name"]]:
                arrs[f"R__{tn}__{sname}"] = np.stack([np.stack([np.stack([res[(tn, sname, s, dn, rn)] for s in K.SEEDS])
                                                                for rn in K.RULES]) for dn in DICTS])
    meta = dict(meta0, targets=tlist, sets={tt["name"]: meta0["sets"][tt["name"].split("@")[0]] for tt in tlist},
                vt_pos={tt["name"]: meta0["vt_pos"][tt["name"].split("@")[0]] for tt in tlist},
                test=args.test_npz or ("E38 hold-out (e38_data)" if args.noise_source == "e38" else "official test rows"),
                noise_seeds=draws, noise_source=args.noise_source,
                locked_sha256=K.sha256_file(os.path.join(args.res, "e35_locked.npz")))
    np.savez_compressed(os.path.join(args.res, f"e35_units_{args.tag}.npz"), meta=json.dumps(meta), **arrs)
    print("E35_NEWTEST_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- summary
def stage_summary(args):
    tag = f"_{args.tag}" if args.tag else ""
    z0 = np.load(os.path.join(args.res, f"e35_units{tag}.npz"))
    meta = json.loads(str(z0["meta"]))
    z = {k: z0[k] for k in z0.files}
    # new test data with several noise seeds (E38): add the mean over the noise repetitions as '<target>@mean'
    # (same test rows in every repetition, so the repetitions are not independent records)
    bases = sorted({t["name"].split("@")[0] for t in meta["targets"] if "@" in t["name"]})
    for b in bases:
        reps = [t for t in meta["targets"] if t["name"].startswith(b + "@")]
        if len(reps) < 2:
            continue
        tn = f"{b}@mean"
        z[f"n__{tn}"] = z[f"n__{reps[0]['name']}"]
        for sname in meta["sets"][reps[0]["name"]]:
            z[f"R__{tn}__{sname}"] = np.mean([z[f"R__{t['name']}__{sname}"] for t in reps], 0)
        meta["targets"].append(dict(reps[0], name=tn))
        meta["vt_pos"][tn] = meta["vt_pos"][reps[0]["name"]]
    rows, simrows, lrows = [], [], []
    for t in meta["targets"]:
        tn = t["name"]
        base = tn.split("@")[0]
        n = z[f"n__{tn}"]
        dm = design_map(meta["vt_pos"][tn])
        get = lambda s: z[f"R__{tn}__{s}"]  # noqa: E731   [dict, rule, seed, U]
        cs, cu = K.boot_counts(len(K.SEEDS), len(n), K.N_BOOT, BOOT_SEED)
        for di, dn in enumerate(DICTS):
            for ri, rn in enumerate(K.RULES):
                src = {}       # (design, source) -> [S,U] averaged over simulated draws
                for d in DESIGNS:
                    for s in SOURCES:
                        src[(d, s)] = np.mean([get(x)[di, ri] for x in dm[d][s]], 0)
                for s in SOURCES:
                    src[("cross_mean", s)] = 0.5 * (src[("dir1", s)] + src[("dir2", s)])
                    src[("same_mean", s)] = 0.5 * (src[("sameA", s)] + src[("sameB", s)])
                cols, names = [], []
                for d in DESIGNS + ["cross_mean", "same_mean"]:
                    for s in SOURCES:
                        cols.append(src[(d, s)]); names.append((d, f"R_{s}"))
                    for a, b in (("S2", "S1"), ("S0", "S1"), ("S3", "S1"), ("S2", "S3")):
                        cols.append(src[(d, a)] - src[(d, b)]); names.append((d, f"{a}-{b}"))
                # design contrasts
                extra = {("dir1-sameA", "R_S2"): src[("dir1", "S2")] - src[("sameA", "S2")],
                         ("dir2-sameB", "R_S2"): src[("dir2", "S2")] - src[("sameB", "S2")],
                         ("cross_mean-same_mean", "S2-S1"): (src[("cross_mean", "S2")] - src[("cross_mean", "S1")])
                         - (src[("same_mean", "S2")] - src[("same_mean", "S1")]),
                         ("dir1-sameA", "S2-S1"): (src[("dir1", "S2")] - src[("dir1", "S1")])
                         - (src[("sameA", "S2")] - src[("sameA", "S1")]),
                         ("cross_mean-full", "S2-S1"): (src[("cross_mean", "S2")] - src[("cross_mean", "S1")])
                         - (src[("full", "S2")] - src[("full", "S1")]),
                         ("half-full", "R_S1"): src[("same_mean", "S1")] - src[("full", "S1")]}
                for k, v in extra.items():
                    cols.append(v); names.append(k)
                V = np.stack(cols, -1)
                point, draws = K.boot_means(V, n, cs, cu)
                lo, hi = K.ci(draws)
                sm = K.seed_means(V, n)
                for k, (d, st) in enumerate(names):
                    rows.append({"platform": args.platform, "target": tn, "dict": dn, "rule": rn, "design": d,
                                 "stat": st, "point": point[k], "ci_lo": lo[k], "ci_hi": hi[k],
                                 "seeds_pos": int(np.sum(sm[:, k] > 0)), "per_seed": K.jlist(sm[:, k])})
                # simulation variability of the simulated sources (per seed: sd over the 5 draws)
                for d in ("dir1", "dir2", "sameA", "sameB"):
                    for s in ("S2", "S3"):
                        if len(dm[d][s]) < 2:
                            continue
                        per_k = np.stack([K.seed_means(get(x)[di, ri], n)[:, 0] for x in dm[d][s]], 1)   # [S, k]
                        s1 = K.seed_means(src[(d, "S1")], n)[:, 0]
                        Dk = per_k - s1[:, None]
                        simrows.append({"platform": args.platform, "target": tn, "dict": dn, "rule": rn, "design": d,
                                        "source": s, "sd_over_draws_mean_seeds": float(per_k.std(1, ddof=1).mean()),
                                        "sd_over_draws_max_seed": float(per_k.std(1, ddof=1).max()),
                                        "D_draw_min": float(Dk.min()), "D_draw_max": float(Dk.max()),
                                        "D_draws_mean_over_seeds": K.jlist(Dk.mean(0)),
                                        "risk_per_seed_draw": json.dumps(np.round(per_k, 8).tolist())})
        if "@" not in tn:
            for d in DESIGNS:
                lrows.append({"platform": args.platform, "target": tn, "design": d,
                              **label_counts(d, meta["halves"][base], args.platform)})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(args.res, f"e35_summary{tag}.csv"), index=False)
    pd.DataFrame(simrows).to_csv(os.path.join(args.res, f"e35_simvar{tag}.csv"), index=False)
    if lrows:
        pd.DataFrame(lrows).to_csv(os.path.join(args.res, "e35_labels.csv"), index=False)
    f4 = S[S.stat.isin(["R_S0", "R_S1", "R_S2", "R_S3", "S2-S1", "S0-S1", "S3-S1"])].copy()
    f4.to_csv(os.path.join(args.res, f"e35_fig4{tag}.csv"), index=False)
    print("E35_SUMMARY_DONE", flush=True)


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
    ap.add_argument("--test_npz_p1", default="")
    ap.add_argument("--noise_source", default="default", choices=["default", "e38"])
    args = ap.parse_args()
    if args.stage == "fit":
        stage_fit(args)
    elif args.stage == "newtest":
        assert args.tag
        stage_newtest(args)
    else:
        stage_summary(args)


if __name__ == "__main__":
    main()
