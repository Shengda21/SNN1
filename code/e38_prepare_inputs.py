"""E38 step 2: reusable noisy-input files and frozen-member forward predictions on the new data.
NO labels, no risk, no moments, no statistics of any label-dependent quantity are computed here.

$PY e38_prepare_inputs.py --platform sim|sarcos

Inputs (standardized units, float32; test role only, all noise from the fresh E38 streams):
  <out>/<platform>/inputs_*.npz       raw__<cond>, wfe__<cond> (label-free Wiener input estimator of
        frontend_preds / e2x_dump_paired: mu, Sigma = training moments, v = max(var(noisy cal) - var(train), 0) from the
        LOCKED OLD calibration record under the same condition), wfo__<cond> (oracle noise variance)
  <out>/sim/xi_test38.npy             paired-noise standard-normal array (E21 'grid' source), seed [SIM_NOISE_SEED, 99999]
Predictions (frozen members of runs25, raw network outputs in standardized units, NOT clipped):
  <out>/<platform>/preds_<tag>.npz    names [M], P [M, N, 7] float32; members = D-M (5 surrogates), D-S (5), bn_mlp for
        seeds 0-4 in e2x_common.member_blocks(core) order dm, ds, bn per seed.
Conditions: sim N, O1-L 0.35, O1-M 0.7, O1-H 1.0, O2B 0.7 (inputs), P1 (payload plant, N); predictions for N, O1-M, O1-H, P1
sarcos (per noise seed): O1-L 0.25, O1-M 0.5, O1-H 0.7, O1qqd 0.5 (inputs); predictions for N, O1-M, O1-H, O1qqd.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common.models import predict
from e2x_common import member_blocks, SEEDS
from e2x_dump_paired import load_any, find_run
from e38_data import (load_platform_e38, noise_e38, xi_test, wiener, SIM_NOISE_SEED, SARCOS_NOISE_SEEDS, OUT_E38,
                      SIM_TRAJ_SEED, DATA_SIM_E38)

RUNS = {"sim": os.path.join(HERE, "..", "runs25", "sim"), "sarcos": os.path.join(HERE, "..", "runs25", "sarcos")}
COND_IN = {"sim": ["N", "O1:0.35", "O1:0.7", "O1:1.0", "O2B:0.7"],
           "sarcos": ["N", "O1:0.25", "O1:0.5", "O1:0.7", "O1qqd:0.5"]}
COND_PRED = {"sim": ["N", "O1:0.7", "O1:1.0"], "sarcos": ["N", "O1:0.5", "O1:0.7", "O1qqd:0.5"]}


def cn(c):
    return c.replace(":", "_")


def oracle_var(platform, cond, n_in):
    v = np.zeros(n_in)
    if cond == "N":
        return v
    kind, rho = cond.split(":")
    rho = float(rho)
    if platform == "sarcos" and kind == "O1":
        v[:] = rho ** 2
    else:
        v[:14] = rho ** 2
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    args = ap.parse_args()
    plat = args.platform
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D, apply_old = load_platform_e38(plat)
    n_in, d = D["n_in"], D["n_out"]
    Xte = D["X"]["test"]
    out_dir = os.path.join(OUT_E38, plat)
    os.makedirs(out_dir, exist_ok=True)
    Xtr = D["X"]["train"].astype(np.float64)
    mu, Sig, v_train = Xtr.mean(0), np.cov(Xtr.T), Xtr.var(0)
    groups = D["groups"]["test"] if plat == "sim" else None
    # members
    names = []
    for s in SEEDS:
        B = member_blocks(plat, s, "core")
        for b in ("dm", "ds", "bn"):
            names += B[b]
    models = [load_any(find_run([RUNS[plat]], m), m, n_in, d, dev) for m in names]
    print(f"{plat}: {len(names)} members loaded", flush=True)

    def estimator(cond, cal_role):
        """Wiener matrices from the locked old calibration record (label-free) and the oracle."""
        Xcal = (D["X"][cal_role] if cond == "N" else apply_old(D["X"][cal_role], cal_role, cond)).astype(np.float64)
        v_fe = np.maximum(Xcal.var(0) - v_train, 0.0)
        return {"wfe": (wiener(Sig, v_fe), v_fe), "wfo": (wiener(Sig, oracle_var(plat, cond, n_in)),
                                                              oracle_var(plat, cond, n_in))}

    def make_inputs(noise_seed, role, tag):
        """dict key -> float32 array; plus per-condition meta."""
        arrs, meta = {}, {}
        conds = COND_IN[plat] + (["P1:N"] if plat == "sim" else [])
        for cond in conds:
            if cond == "P1:N":
                Xc, cal_role, c0, test_role = D["X"]["test_P1"], "cal_P1", "N", "test_P1"
            else:
                Xc = Xte + noise_e38(plat, Xte, cond, noise_seed, groups) if cond != "N" else Xte
                cal_role, c0, test_role = "cal", cond, "test"
            arrs[f"raw__{cn(cond)}"] = Xc.astype(np.float32)
            est = estimator(c0, cal_role)
            for var, (Wm, v) in est.items():
                arrs[f"{var}__{cn(cond)}"] = (mu + (Xc.astype(np.float64) - mu) @ Wm.T).astype(np.float32)
                meta[f"{var}__{cn(cond)}"] = {"v_noise": v.tolist(), "cal_role": cal_role, "cal_cond": c0}
        return arrs, meta

    def predict_all(arrs, tag):
        keys = [f"raw__{cn(c)}" for c in COND_PRED[plat]] + [f"wfe__{cn(c)}" for c in COND_PRED[plat]]
        if plat == "sim":
            keys += ["raw__P1_N", "wfe__P1_N"]
        for k in keys:
            P = np.stack([predict(m, arrs[k], dev, batch=32768) for m in models]).astype(np.float32)
            np.savez(os.path.join(out_dir, f"preds_{tag}__{k}.npz"), names=np.array(names), P=P)
            print("  preds", tag, k, P.shape, "finite", bool(np.isfinite(P).all()), f"{time.time() - t0:.0f}s", flush=True)

    meta_all = {"platform": plat, "members": names, "traj_seed": SIM_TRAJ_SEED if plat == "sim" else None,
                "x_mean": D["x_mean"].tolist(), "x_std": D["x_std"].tolist(), "cond_inputs": COND_IN[plat],
                "cond_pred": COND_PRED[plat], "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if plat == "sim":
        arrs, meta = make_inputs(SIM_NOISE_SEED, "test", "test38")
        np.savez(os.path.join(out_dir, "inputs_test38.npz"), groups=groups.astype(np.int32), **arrs)
        np.save(os.path.join(out_dir, "xi_test38.npy"), xi_test(plat, SIM_NOISE_SEED, Xte.shape))
        meta_all.update({"noise_seed": SIM_NOISE_SEED, "estimators": meta, "n_rows": int(len(Xte))})
        predict_all(arrs, "test38")
    else:
        # noise-free inputs once; then one file per noise seed
        for ns in SARCOS_NOISE_SEEDS:
            arrs, meta = make_inputs(ns, "test", f"seed{ns}")
            if ns == SARCOS_NOISE_SEEDS[0]:
                np.savez(os.path.join(out_dir, "inputs_test_N.npz"),
                         **{k: v for k, v in arrs.items() if k.endswith("__N")})
                meta_all["estimators"] = meta
            np.savez(os.path.join(out_dir, f"inputs_test_seed{ns}.npz"), **{k: v for k, v in arrs.items() if not k.endswith("__N")})
            keys_pred = [k for k in arrs if not k.endswith("__N") and k.split("__")[1] in [cn(c) for c in COND_PRED[plat]]]
            for k in keys_pred:
                if k.startswith("wfo"):
                    continue
                P = np.stack([predict(m, arrs[k], dev, batch=32768) for m in models]).astype(np.float32)
                np.savez(os.path.join(out_dir, f"preds_seed{ns}__{k}.npz"), names=np.array(names), P=P)
            print(" sarcos noise seed", ns, "done", f"{time.time() - t0:.0f}s", flush=True)
        # noise-free predictions (N, raw and wfe)
        arrs, _ = make_inputs(SARCOS_NOISE_SEEDS[0], "test", "N")
        for k in ("raw__N", "wfe__N"):
            P = np.stack([predict(m, arrs[k], dev, batch=32768) for m in models]).astype(np.float32)
            np.savez(os.path.join(out_dir, f"preds_N__{k}.npz"), names=np.array(names), P=P)
        meta_all.update({"noise_seeds": SARCOS_NOISE_SEEDS, "n_rows": int(len(Xte))})
    json.dump(meta_all, open(os.path.join(out_dir, "inputs_meta.json"), "w"), indent=1)
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
