"""E39 item C, second part: label-free calibration S2 of E35 with the time-difference variance estimator (arm only).

Identical to e35_labelsplit.py (same halves, same simulated draws xi_{H,k} = default_rng([3510, target code, half, k]),
same S0/S1/S2/S3 sources and designs; its functions halves / sim_inputs / pooled_from_preds are imported), plus
  S2d  = S2 with v_hat replaced by V_diff_k (e39_common.vhat_diff, frozen k of e39_k.json) estimated from the same
         unlabeled target inputs (cross design: the other half; same-source design: the same half; full: all).
The SAME draw xi_{H,k} is used for S2, S2d and S3 of half H, so S2d - S2 isolates the variance estimator.
Targets: O1-M (cal with the manuscript O1:0.7 noise -> test O1:0.7) and P1 (cal_P1 -> test_P1, no noise).
Back ends W1 (main), Wc, W0; dictionaries D-S, D-M. Test sets: orig, e38 (development, seen), e39 (confirmation).
Stages: fit (calibration + evaluation on orig and e38) | e39 | summary --tag orig|e38|e39
Bootstrap: two levels (outer seed x trajectory), 10,000 draws, seed 3501 (as E35).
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
from e2x_common import SIM_SEED  # noqa: E402
from e35_labelsplit import halves, sim_inputs, pooled_from_preds, targets, SIM_BASE, N_SIMS  # noqa: E402

BOOT_SEED = 3501
DICTS = ["D-S", "D-M"]
DESIGNS = ["full", "dir1", "dir2", "sameA", "sameB"]
SOURCES = ["S0", "S1", "S2", "S2d", "S3"]


def build_sets(D, apply_condition, t, k, base):
    Xn, Yn = D["X"]["cal"], D["Y"]["cal"].astype(np.float64)
    Xt = np.asarray(apply_condition(D["X"][t["tgt_role"]], t["tgt_role"], t["tgt_cond"]), np.float32)
    Yt = D["Y"][t["tgt_role"]].astype(np.float64)
    gt = np.asarray(D["groups"][t["tgt_role"]])
    hn, _ = halves("sim", D, "cal")
    ht, _ = halves("sim", D, t["tgt_role"])
    vtrue = t["rho"] ** 2 * K.channel_mask(t["n_ch"])
    vh = {"full": K.v_hat(Xt, D["v_train"]), "A": K.v_hat(Xt[ht["A"]], D["v_train"]),
          "B": K.v_hat(Xt[ht["B"]], D["v_train"])}
    vd = {"full": E.vhat_diff(Xt, gt, None, None, k, base=base),
          "A": E.vhat_diff(Xt[ht["A"]], gt[ht["A"]], None, None, k, base=base),
          "B": E.vhat_diff(Xt[ht["B"]], gt[ht["B"]], None, None, k, base=base)}
    sets = {}
    xi_full = np.random.default_rng(SIM_SEED["cal"]).standard_normal(Xn.shape)
    sets["full:S0"] = (Xn, Yn); sets["full:S1"] = (Xt, Yt)
    sets["full:S2:0"] = (sim_inputs(Xn, vh["full"], xi_full), Yn)
    sets["full:S2d:0"] = (sim_inputs(Xn, vd["full"], xi_full), Yn)
    if vtrue.sum() > 0:
        sets["full:S3:0"] = (sim_inputs(Xn, vtrue, xi_full), Yn)
    for hc, H in enumerate(["A", "B"]):
        other = "B" if H == "A" else "A"
        XH, YH = Xn[hn[H]], Yn[hn[H]]
        sets[f"{H}:S0"] = (XH, YH)
        sets[f"{H}:S1"] = (Xt[ht[H]], Yt[ht[H]])
        for kk in range(N_SIMS):
            xi = np.random.default_rng([SIM_BASE, t["code"], hc, kk]).standard_normal(XH.shape)
            sets[f"{H}:S2x:{kk}"] = (sim_inputs(XH, vh[other], xi), YH)
            sets[f"{H}:S2s:{kk}"] = (sim_inputs(XH, vh[H], xi), YH)
            sets[f"{H}:S2xd:{kk}"] = (sim_inputs(XH, vd[other], xi), YH)
            sets[f"{H}:S2sd:{kk}"] = (sim_inputs(XH, vd[H], xi), YH)
            if vtrue.sum() > 0:
                sets[f"{H}:S3:{kk}"] = (sim_inputs(XH, vtrue, xi), YH)
    return sets, vh, vd, vtrue


def design_map(vt_pos):
    sims = list(range(N_SIMS))
    m = {"full": {"S0": ["full:S0"], "S1": ["full:S1"], "S2": ["full:S2:0"], "S2d": ["full:S2d:0"],
                  "S3": ["full:S3:0"] if vt_pos else ["full:S0"]}}
    for d, H, Lh, kind in (("dir1", "A", "B", "x"), ("dir2", "B", "A", "x"), ("sameA", "A", "A", "s"), ("sameB", "B", "B", "s")):
        m[d] = {"S0": [f"{H}:S0"], "S1": [f"{Lh}:S1"], "S2": [f"{H}:S2{kind}:{kk}" for kk in sims],
                "S2d": [f"{H}:S2{kind}d:{kk}" for kk in sims],
                "S3": [f"{H}:S3:{kk}" for kk in sims] if vt_pos else [f"{H}:S0"]}
    return m


def test_sets(which, D, apply_condition):
    out = {}
    for t in targets("sim"):
        role = t["test_role"]
        if which == "orig":
            X = np.asarray(apply_condition(D["X"][role], role, t["test_cond"]), np.float32)
            Y = D["Y"][role].astype(np.float64); sub = np.asarray(D["groups"][role]).astype(np.int64)
        elif which == "e38":
            import e34_e38_adapter as A
            X0, Y, sub = A.test_role("sim", role)
            X = A.noisy_test("sim", X0, {"kind": "orig", "cond": t["test_cond"]}, A.noise_seeds("sim")[0], sub)
        else:
            X0, Y, sub = E.e39_test_role(role)
            X = E.e39_noisy(X0, {"kind": "orig", "cond": t["test_cond"]}, sub)
        out[t["name"]] = (np.asarray(X, np.float32), Y, sub)
    return out


def stage_fit(args):
    t0 = time.time()
    D, apply_condition = K.load_data("sim", args.data_dir)
    k = E.load_k(args.res)
    base = E.diff_stat(D["X"]["train"], D["groups"]["train"], k)
    dev = K.device()
    L = {"k": np.array(k)}
    prepared, vrows, rows = [], [], []
    for t in targets("sim"):
        sets, vh, vd, vt = build_sets(D, apply_condition, t, k, base)
        for H in ("full", "A", "B"):
            L[f"vorig__{t['name']}__{H}"] = vh[H]; L[f"vdiff__{t['name']}__{H}"] = vd[H]
            for j in range(21):
                vrows.append({"target": t["name"], "part": H, "channel": j, "v_true": vt[j], "v_orig": vh[H][j],
                              "v_diff": vd[H][j], "k": k})
        prepared.append((t, sets, vt))
        print(f"{t['name']}: {len(sets)} sets; rho_hat orig full/A/B "
              f"{np.sqrt(vh['full'][:14].mean()):.4f}/{np.sqrt(vh['A'][:14].mean()):.4f}/{np.sqrt(vh['B'][:14].mean()):.4f}"
              f"; diff {np.sqrt(vd['full'][:14].mean()):.4f}/{np.sqrt(vd['A'][:14].mean()):.4f}/{np.sqrt(vd['B'][:14].mean()):.4f}",
              flush=True)
    for seed in K.SEEDS:
        names, idx = K.flat_index("sim", seed, DICTS)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        for t, sets, vt in prepared:
            for sname, (X, Y) in sets.items():
                P = bank.predict(X)
                for dn in DICTS:
                    W, info = K.fit_rules(*pooled_from_preds(P[idx[dn]], Y))
                    for rn in K.RULES:
                        L[f"W__{t['name']}__{sname}__s{seed}__{dn}__{rn}"] = W[rn]
                    rows.append({"target": t["name"], "calset": sname, "seed": seed, "dict": dn, "n_cal_rows": len(Y),
                                 **{kk: v for kk, v in info.items() if not isinstance(v, np.ndarray)},
                                 **{f"w_{rn}": K.jlist(W[rn]) for rn in K.RULES}})
                del P
        print(f"fit seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank
    meta = {"sets": {t["name"]: list(s.keys()) for t, s, _ in prepared},
            "vt_pos": {t["name"]: bool(vt.sum() > 0) for t, _, vt in prepared}}
    L["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(os.path.join(args.res, "e39_lf_locked.npz"), **L)
    pd.DataFrame(rows).to_csv(os.path.join(args.res, "e39_lf_fits.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(args.res, "e39_lf_vhat.csv"), index=False)
    for which in ("orig", "e38"):
        evaluate(args, D, apply_condition, which)
    print("E39_LF_FIT_DONE", time.time() - t0, flush=True)


def evaluate(args, D, apply_condition, which):
    t0 = time.time()
    L = np.load(os.path.join(args.res, "e39_lf_locked.npz"))
    meta = json.loads(str(L["meta"]))
    dev = K.device()
    T = test_sets(which, D, apply_condition)
    arrs = {}
    res = {}
    for seed in K.SEEDS:
        names, idx = K.flat_index("sim", seed, DICTS)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        for t in targets("sim"):
            X, Y, sub = T[t["name"]]
            mo = K.unit_moments(bank.predict(X), Y, sub)
            arrs[f"n__{t['name']}"] = mo["n"]
            for sname in meta["sets"][t["name"]]:
                for dn in DICTS:
                    mt = K.select(mo, idx[dn])
                    for rn in K.RULES:
                        res[(t["name"], sname, seed, dn, rn)] = K.unit_risk(L[f"W__{t['name']}__{sname}__s{seed}__{dn}__{rn}"], mt)
        print(f"[{which}] seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank
    for t in targets("sim"):
        for sname in meta["sets"][t["name"]]:
            arrs[f"R__{t['name']}__{sname}"] = np.stack([np.stack([np.stack([res[(t["name"], sname, s, dn, rn)]
                                                                              for s in K.SEEDS]) for rn in K.RULES])
                                                         for dn in DICTS])          # [dict, rule, seed, U]
    m2 = dict(meta, test=which, dicts=DICTS, rules=K.RULES, seeds=K.SEEDS, k=int(L["k"]),
              locked_sha256=K.sha256_file(os.path.join(args.res, "e39_lf_locked.npz")))
    np.savez_compressed(os.path.join(args.res, f"e39_lf_units_{which}.npz"), meta=json.dumps(m2), **arrs)
    print(f"E39_LF_EVAL_{which.upper()}_DONE", time.time() - t0, flush=True)


def stage_e39(args):
    D, apply_condition = K.load_data("sim", args.data_dir)
    evaluate(args, D, apply_condition, "e39")


PAIRS = [("S2", "S1"), ("S2d", "S1"), ("S2d", "S2"), ("S0", "S1"), ("S3", "S1"), ("S2d", "S3"), ("S2d", "S0")]


def stage_summary(args):
    tag = args.tag
    z0 = np.load(os.path.join(args.res, f"e39_lf_units_{tag}.npz"))
    meta = json.loads(str(z0["meta"]))
    rows = []
    for t in targets("sim"):
        tn = t["name"]
        n = z0[f"n__{tn}"]
        dm = design_map(meta["vt_pos"][tn])
        get = lambda s: z0[f"R__{tn}__{s}"]  # noqa: E731
        cs, cu = K.boot_counts(len(K.SEEDS), len(n), K.N_BOOT, BOOT_SEED)
        for di, dn in enumerate(DICTS):
            for ri, rn in enumerate(K.RULES):
                src = {}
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
                    for a, b in PAIRS:
                        cols.append(src[(d, a)] - src[(d, b)]); names.append((d, f"{a}-{b}"))
                V = np.stack(cols, -1)
                point, draws = K.boot_means(V, n, cs, cu)
                lo, hi = K.ci(draws)
                sm = K.seed_means(V, n)
                for kk, (d, st) in enumerate(names):
                    rows.append({"test": tag, "target": tn, "dict": dn, "rule": rn, "design": d, "stat": st,
                                 "point": point[kk], "ci_lo": lo[kk], "ci_hi": hi[kk],
                                 "seeds_pos": int(np.sum(sm[:, kk] > 0)), "per_seed": K.jlist(sm[:, kk])})
    pd.DataFrame(rows).to_csv(os.path.join(args.res, f"e39_lf_{tag}_summary.csv"), index=False)
    print("E39_LF_SUMMARY_DONE", tag, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--stage", required=True, choices=["fit", "e39", "summary"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    {"fit": stage_fit, "e39": stage_e39, "summary": stage_summary}[args.stage](args)


if __name__ == "__main__":
    main()
