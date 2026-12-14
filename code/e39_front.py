"""E39 items C (W5 front end with the time-difference variance estimator) and E (arm, all 21 channels noisy).

Arm only. Frozen members of runs25/sim; dictionaries D-S (ds_sigmoid_s<k>_m0..4), D-M (5 surrogates), MLP.
Conditions (standardized inputs; calibration role -> test role)
  N              cal   -> test      no noise
  P1             cal_P1 -> test_P1  payload plant, no noise
  orig_O1_0.70   cal   -> test      manuscript O1-M noise (sim.data.apply_condition), q/qd channels
  pr14_0.50/0.70 cal   -> test      paired xi (e34_common.paired_xi, XI_SEED 2902/2903), channels 0-13
  pr21_0.50/0.70 cal   -> test      the SAME paired xi on all 21 channels (item E; the SARCOS pr21 construction of E34)
Front ends x_hat = mu + C (C + V)^{-1} (x~ - mu)  (e34_common.frontend, same pseudo-inverse rule)
  none | diag (C = diag Sigma_x, V = V_orig) | full (C = Sigma_x, V = V_orig = max(0, Var_cal - Var_train), = E34/W5)
  full_diff (C = Sigma_x, V = V_diff_k, e39_common.vhat_diff with the frozen k of e39_k.json) | oracle (true V)
V_orig and V_diff are estimated on the full calibration role of the condition (inputs only).
Back ends W0 / Wc / W1 (e34_common.fit_rules) for D-S, D-M, MLP on every front end; on the raw inputs (front none)
also the E32 groups H (4 window members of D-M), H+STE, H+new_m<i> (H + ds_sigmoid_s<k>_m<i>, i = 0..4).
Units: trajectories. Test sets
  orig  original test role (original noise / XI_SEED test)                 development (seen)
  e38   E38 hold-out (e34_e38_adapter; seeds 70001/70101)                  development (seen)
  e39   E39 hold-out (e39_common; seeds 71001/71101)                       confirmation, run once after the lock
Stages
  fit      fit on the calibration roles, write e39_front_locked.npz, evaluate the locked rules on orig and e38
  e39      evaluate the locked rules on the E39 data only (no fitting) -> e39_front_units_e39.npz
  summary  --tag orig|e38|e39: E34-type, E31-type and E32-type summaries -> e39_front_<tag>_*.csv
Bootstrap: two levels (outer seed x trajectory), 10,000 draws; seeds 3401 (E34 type, e34_common.boot_counts),
31001 (E31 type, e31_rules.Boot/contrast), 32001 (E32 type, e31_rules.summarize).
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

FRONTS = ["none", "diag", "full", "full_diff", "oracle"]
DICTS = K.DICTS
RULES = K.RULES
G32 = ["H", "H+STE"] + [f"H+new_m{i}" for i in range(5)]
BOOT34, BOOT31, BOOT32 = 3401, 31001, 32001
CONDS = [{"name": "N", "kind": "clean", "cal_role": "cal", "test_role": "test", "rho": 0.0, "n_ch": 0},
         {"name": "P1", "kind": "clean", "cal_role": "cal_P1", "test_role": "test_P1", "rho": 0.0, "n_ch": 0},
         {"name": "orig_O1_0.70", "kind": "orig", "cond": "O1:0.7", "cal_role": "cal", "test_role": "test",
          "rho": 0.7, "n_ch": 14},
         {"name": "pr14_0.50", "kind": "paired", "cal_role": "cal", "test_role": "test", "rho": 0.5, "n_ch": 14},
         {"name": "pr14_0.70", "kind": "paired", "cal_role": "cal", "test_role": "test", "rho": 0.7, "n_ch": 14},
         {"name": "pr21_0.50", "kind": "paired", "cal_role": "cal", "test_role": "test", "rho": 0.5, "n_ch": 21},
         {"name": "pr21_0.70", "kind": "paired", "cal_role": "cal", "test_role": "test", "rho": 0.7, "n_ch": 21}]


def groups32(seed):
    H = [f"dm_{x}_s{seed}" for x in ("atan", "sigmoid", "triangular", "sre")]
    g = {"H": H, "H+STE": H + [f"dm_ste_s{seed}"]}
    for i in range(5):
        g[f"H+new_m{i}"] = H + [f"ds_sigmoid_s{seed}_m{i}"]
    return g


def cal_inputs(D, apply_condition, c):
    X = D["X"][c["cal_role"]]
    if c["kind"] == "clean":
        return np.asarray(X, np.float32)
    if c["kind"] == "orig":
        return np.asarray(apply_condition(X, c["cal_role"], c["cond"]), np.float32)
    return K.add_noise(X, c["rho"], K.paired_xi(c["cal_role"], len(X)), K.channel_mask(c["n_ch"]))


def test_sets(which, D, apply_condition):
    """which in {orig, e38, e39} -> {cond name: (X noisy, Y, sub)}."""
    out = {}
    for c in CONDS:
        role = c["test_role"]
        if which == "orig":
            X0 = D["X"][role]; Y = D["Y"][role].astype(np.float64); sub = np.asarray(D["groups"][role]).astype(np.int64)
            if c["kind"] == "clean":
                X = np.asarray(X0, np.float32)
            elif c["kind"] == "orig":
                X = np.asarray(apply_condition(X0, role, c["cond"]), np.float32)
            else:
                X = K.add_noise(X0, c["rho"], K.paired_xi(role, len(X0)), K.channel_mask(c["n_ch"]))
        elif which == "e38":
            import e34_e38_adapter as A
            X0, Y, sub = A.test_role("sim", role)
            spec = {"kind": "orig", "cond": "N"} if c["kind"] == "clean" else (
                {"kind": "orig", "cond": c["cond"]} if c["kind"] == "orig" else {"kind": "paired", "rho": c["rho"], "n_ch": c["n_ch"]})
            X = A.noisy_test("sim", X0, spec, A.noise_seeds("sim")[0], sub)
        else:
            X0, Y, sub = E.e39_test_role(role)
            spec = {"kind": "orig", "cond": "N"} if c["kind"] == "clean" else (
                {"kind": "orig", "cond": c["cond"]} if c["kind"] == "orig" else {"kind": "paired", "rho": c["rho"], "n_ch": c["n_ch"]})
            X = E.e39_noisy(X0, spec, sub)
        out[c["name"]] = (np.asarray(X, np.float32), Y, sub)
    return out


# ----------------------------------------------------------------------------- fit
def stage_fit(args):
    t0 = time.time()
    D, apply_condition = K.load_data("sim", args.data_dir)
    k = E.load_k(args.res)
    base = E.diff_stat(D["X"]["train"], D["groups"]["train"], k)
    dev = K.device()
    L, vrows, finfo = {"k": np.array(k)}, [], []
    prepared = []
    for c in CONDS:
        Xc = cal_inputs(D, apply_condition, c)
        gc = D["groups"][c["cal_role"]]
        vo = K.v_hat(Xc, D["v_train"])
        vd = E.vhat_diff(Xc, gc, None, None, k, base=base)
        vt = c["rho"] ** 2 * K.channel_mask(c["n_ch"])
        spec = {"none": None, "diag": ("diag", vo), "full": ("full", vo), "full_diff": ("full", vd), "oracle": ("full", vt)}
        for f in FRONTS:
            if spec[f] is None:
                continue
            Kt, info = K.frontend(spec[f][0], D["Sig"], spec[f][1])
            L[f"Kt__{c['name']}__{f}"] = Kt
            finfo.append({"cond": c["name"], "front": f, "cond_number": info["cond"], "pinv_used": info["pinv"]})
        L[f"vorig__{c['name']}"] = vo; L[f"vdiff__{c['name']}"] = vd; L[f"vtrue__{c['name']}"] = vt
        for j in range(21):
            vrows.append({"cond": c["name"], "channel": j, "v_true": vt[j], "v_orig": vo[j], "v_diff": vd[j], "k": k})
        prepared.append((c, Xc))
        print(f"{c['name']}: rho_hat orig {np.sqrt(vo[:14].mean()):.4f} diff {np.sqrt(vd[:14].mean()):.4f}; "
              f"qdd mean v orig {vo[14:].mean():.5f} diff {vd[14:].mean():.2e}", flush=True)
    fits = []
    for seed in K.SEEDS:
        names, idx = K.flat_index("sim", seed)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        g32 = {g: [names.index(m) for m in mm] for g, mm in groups32(seed).items()}
        for c, Xc in prepared:
            Yc = D["Y"][c["cal_role"]].astype(np.float64)
            subc = np.asarray(D["groups"][c["cal_role"]]).astype(np.int64)
            for f in FRONTS:
                Kt = L.get(f"Kt__{c['name']}__{f}")
                mo = K.unit_moments(bank.predict(K.apply_front(Xc, D["mu"], Kt)), Yc, subc)
                sets = {dn: idx[dn] for dn in DICTS}
                if f == "none":
                    sets.update({f"E32:{g}": ii for g, ii in g32.items()})
                for gname, ii in sets.items():
                    W, info = K.fit_rules(*K.pooled(K.select(mo, ii)))
                    for rn in RULES:
                        L[f"W__{c['name']}__{f}__s{seed}__{gname}__{rn}"] = W[rn]
                    fits.append({"cond": c["name"], "front": f, "seed": seed, "group": gname, **{
                        kk: v for kk, v in info.items() if not isinstance(v, np.ndarray)},
                        **{f"w_{rn}": K.jlist(W[rn]) for rn in RULES}})
        print(f"fit seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank
    np.savez_compressed(os.path.join(args.res, "e39_front_locked.npz"), **L)
    pd.DataFrame(fits).to_csv(os.path.join(args.res, "e39_front_fits.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(args.res, "e39_front_vhat.csv"), index=False)
    pd.DataFrame(finfo).to_csv(os.path.join(args.res, "e39_front_info.csv"), index=False)
    print("locked written", time.time() - t0, flush=True)
    for which in ("orig", "e38"):
        evaluate(args, D, apply_condition, which)
    print("E39_FRONT_FIT_DONE", time.time() - t0, flush=True)


# ----------------------------------------------------------------------------- evaluate (locked)
def evaluate(args, D, apply_condition, which):
    t0 = time.time()
    L = np.load(os.path.join(args.res, "e39_front_locked.npz"))
    dev = K.device()
    T = test_sets(which, D, apply_condition)
    U = int(next(iter(T.values()))[2].max()) + 1
    R = np.full((len(CONDS), len(FRONTS), len(DICTS), len(RULES), len(K.SEEDS), U), np.nan)
    R32 = np.full((len(CONDS), len(G32), len(RULES), len(K.SEEDS), U), np.nan)
    nU = None
    for si, seed in enumerate(K.SEEDS):
        names, idx = K.flat_index("sim", seed)
        bank = K.Bank(args.runs, names, dev, clip=D["clip"])
        g32 = {g: [names.index(m) for m in mm] for g, mm in groups32(seed).items()}
        for ci_, c in enumerate(CONDS):
            X, Y, sub = T[c["name"]]
            for fi, f in enumerate(FRONTS):
                key = f"Kt__{c['name']}__{f}"
                Kt = L[key] if key in L.files else None
                mo = K.unit_moments(bank.predict(K.apply_front(X, D["mu"], Kt)), Y, sub)
                nU = mo["n"]
                for di, dn in enumerate(DICTS):
                    mt = K.select(mo, idx[dn])
                    for ri, rn in enumerate(RULES):
                        R[ci_, fi, di, ri, si] = K.unit_risk(L[f"W__{c['name']}__{f}__s{seed}__{dn}__{rn}"], mt)
                if f == "none":
                    for gi, g in enumerate(G32):
                        mt = K.select(mo, g32[g])
                        for ri, rn in enumerate(RULES):
                            R32[ci_, gi, ri, si] = K.unit_risk(L[f"W__{c['name']}__none__s{seed}__E32:{g}__{rn}"], mt)
        print(f"[{which}] seed {seed} done {time.time() - t0:.0f}s", flush=True)
        del bank
    meta = {"conds": CONDS, "fronts": FRONTS, "dicts": DICTS, "rules": RULES, "seeds": K.SEEDS, "g32": G32,
            "test": which, "k": int(L["k"]),
            "locked_sha256": K.sha256_file(os.path.join(args.res, "e39_front_locked.npz"))}
    np.savez_compressed(os.path.join(args.res, f"e39_front_units_{which}.npz"), R=R, R32=R32, n=nU, meta=json.dumps(meta))
    print(f"E39_FRONT_EVAL_{which.upper()}_DONE", time.time() - t0, flush=True)


def stage_e39(args):
    D, apply_condition = K.load_data("sim", args.data_dir)
    evaluate(args, D, apply_condition, "e39")


# ----------------------------------------------------------------------------- summary
CONTRASTS = [("full_diff", "oracle"), ("full", "oracle"), ("full_diff", "full"), ("none", "full_diff"),
             ("none", "full"), ("diag", "full"), ("none", "diag"), ("none", "oracle")]


def stage_summary(args):
    from e31_rules import Boot, contrast, summarize
    tag = args.tag
    z = np.load(os.path.join(args.res, f"e39_front_units_{tag}.npz"))
    meta = json.loads(str(z["meta"]))
    R, R32, n = z["R"], z["R32"], z["n"]
    S, U = R.shape[4], R.shape[5]
    cs, cu = K.boot_counts(S, U, K.N_BOOT, BOOT34)
    F = {f: i for i, f in enumerate(FRONTS)}; Dd = {d: i for i, d in enumerate(DICTS)}
    rows34, rows31, rows32 = [], [], []
    for ci_, c in enumerate(CONDS):
        cols, mt = [], []
        for ri, rn in enumerate(RULES):
            for dn in DICTS:
                for f in FRONTS:
                    cols.append(R[ci_, F[f], Dd[dn], ri]); mt.append(("risk", dn, rn, f, ""))
                for a, b in CONTRASTS:
                    cols.append(R[ci_, F[a], Dd[dn], ri] - R[ci_, F[b], Dd[dn], ri]); mt.append(("risk_diff", dn, rn, a, b))
            delta = {f: R[ci_, F[f], Dd["D-S"], ri] - R[ci_, F[f], Dd["D-M"], ri] for f in FRONTS}
            for f in FRONTS:
                cols.append(delta[f]); mt.append(("Delta", "DS-DM", rn, f, ""))
            for a, b in CONTRASTS:
                cols.append(delta[a] - delta[b]); mt.append(("Delta_diff", "DS-DM", rn, a, b))
        V = np.stack(cols, -1)
        point, draws = K.boot_means(V, n, cs, cu)
        lo, hi = K.ci(draws)
        sm = K.seed_means(V, n)
        for kk, (st, dn, rn, a, b) in enumerate(mt):
            rows34.append({"test": tag, "cond": c["name"], "n_ch": c["n_ch"], "rho": c["rho"], "stat": st, "dict": dn,
                           "rule": rn, "front": a, "front_ref": b, "point": point[kk], "ci_lo": lo[kk], "ci_hi": hi[kk],
                           "seeds_pos": int(np.sum(sm[:, kk] > 0)), "per_seed": K.jlist(sm[:, kk])})
        # E31 type (raw inputs, D-S vs D-M)
        RS = {rn: R[ci_, F["none"], Dd["D-S"], ri] for ri, rn in enumerate(RULES)}
        RM = {rn: R[ci_, F["none"], Dd["D-M"], ri] for ri, rn in enumerate(RULES)}
        boot = Boot(S, n, B=K.N_BOOT, seed=BOOT31)
        prs, ident = contrast(RS, RM, boot)
        for r in prs:
            r.update({"test": tag, "cond": c["name"], "n_ch": c["n_ch"], "rho": c["rho"], "identity_max_abs": ident,
                      "boot_seed": BOOT31})
        rows31 += prs
        # E32 type
        b2 = Boot(S, n, B=K.N_BOOT, seed=BOOT32)
        G = {g: {rn: R32[ci_, gi, ri] for ri, rn in enumerate(RULES)} for gi, g in enumerate(G32)}
        ex = {"test": tag, "cond": c["name"], "n_ch": c["n_ch"], "rho": c["rho"], "boot_seed": BOOT32}
        for g in G32:
            for rn in RULES:
                rows32.append(summarize(f"R_{rn}", G[g][rn], b2, extra={**ex, "variant": g}))
        for g in G32[1:]:
            for rn in RULES:
                rows32.append(summarize(f"J_{rn}", G["H"][rn] - G[g][rn], b2, extra={**ex, "variant": g}))
            rows32.append(summarize("J_W0-J_W1", (G["H"]["W0"] - G[g]["W0"]) - (G["H"]["W1"] - G[g]["W1"]), b2,
                                    extra={**ex, "variant": g}))
        newmean = {rn: np.mean([G[f"H+new_m{i}"][rn] for i in range(5)], 0) for rn in RULES}
        for rn in RULES:
            rows32.append(summarize(f"J_{rn}", G["H"][rn] - newmean[rn], b2, extra={**ex, "variant": "H+new_mean(m0-m4)"}))
        rows32.append(summarize("R_H1-R_M0", G["H"]["W1"] - G["H+STE"]["W0"], b2, extra={**ex, "variant": "H+STE"}))
        rows32.append(summarize("J_W1(STE)-J_W1(new_m0)", G["H+new_m0"]["W1"] - G["H+STE"]["W1"], b2,
                                extra={**ex, "variant": "H+STE vs H+new_m0"}))
        rows32.append(summarize("J_W1(STE)-J_W1(new_mean)", newmean["W1"] - G["H+STE"]["W1"], b2,
                                extra={**ex, "variant": "H+STE vs mean(H+new_m0..m4)"}))
        rows32.append(summarize("J_W0(STE)-J_W0(new_m0)", G["H+new_m0"]["W0"] - G["H+STE"]["W0"], b2,
                                extra={**ex, "variant": "H+STE vs H+new_m0"}))
    pre = os.path.join(args.res, f"e39_front_{tag}")
    pd.DataFrame(rows34).to_csv(pre + "_e34.csv", index=False)
    pd.DataFrame(rows31).to_csv(pre + "_e31.csv", index=False)
    pd.DataFrame(rows32).to_csv(pre + "_e32.csv", index=False)
    print("E39_FRONT_SUMMARY_DONE", tag, flush=True)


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
