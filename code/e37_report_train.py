"""E37 training diagnostics -> results/<platform>/e37_members.csv, e37_traj.csv, e37_repro.csv

$PY e37_report_train.py --platform sim [--runs ../runs] [--ref ../runs25]

e37_members.csv  one row per w37_* member (also failed ones): config, best epoch (0-based index and 1-based count),
                 best_dev, epochs_run, test nMSE at N, first-batch local derivative of layer 3 and pre-clip
                 gradient norms before the first update, dev firing rates / threshold statistics at the best
                 checkpoint, instability descriptors (non-finite epochs, max dev loss, stalled = best_dev > 0.9).
e37_traj.csv     long format, one row per member x epoch (epoch 0 = before any update, gradient columns of epoch 0 are the
                 first-batch norms, later epochs the mean over the batches of that epoch), with the rate and threshold
                 statistics of the dev set; `selected` marks epochs 0, 1, 2, 5, 10 and the best checkpoint.
e37_repro.csv    theta = 1.0 members against their original D-M counterparts (dm_ste_s*, dm_triangular_s*): best_dev,
                 best epoch, epochs run, max |difference| of the per-epoch (train, dev) history over the common
                 epochs, of all state-dict tensors, and of the stored test predictions pred_test_N.npy.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GROUPS = ["fc1", "fc2", "fc3", "fc4", "fc5", "thr1", "thr2", "thr3", "beta1", "beta2", "beta3", "beta4", "beta5"]
SELECT = (0, 1, 2, 5, 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--runs", default=os.path.join(HERE, "..", "runs"))
    ap.add_argument("--ref", default=os.path.join(HERE, "..", "runs25"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--pattern", default="w37_*")
    args = ap.parse_args()
    plat = args.platform
    rd = os.path.join(args.runs, plat)
    od = os.path.join(args.out, plat)
    os.makedirs(od, exist_ok=True)
    rows, traj, repro = [], [], []
    for d in sorted(glob.glob(os.path.join(rd, args.pattern))):
        mid = os.path.basename(d)
        ok = os.path.exists(os.path.join(d, "config.json"))
        cfgf = os.path.join(d, "config.json" if ok else "failed.json")
        if not os.path.exists(cfgf) or not os.path.exists(os.path.join(d, "e37_log.json")):
            continue
        cfg = json.load(open(cfgf)); L = json.load(open(os.path.join(d, "e37_log.json")))
        hist = json.load(open(os.path.join(d, "history.json")))
        ld = L["local_deriv_first_batch"]
        r = {"platform": plat, "member": mid, "surrogate": cfg["family"], "theta3": cfg["theta3"], "seed": cfg["seed"],
             "ok": ok, "best_dev": cfg["best_dev"], "best_epoch_index": cfg["best_epoch"],
             "best_epoch_count": cfg["best_epoch"] + 1, "epochs_run": cfg["epochs_run"],
             "test_nmse_N": cfg.get("test_nmse_N"), "train_time_s": cfg["train_time_s"],
             "spikes_dev_l1": (cfg.get("spikes_per_sample_per_layer_dev") or [None] * 3)[0],
             "spikes_dev_l2": (cfg.get("spikes_per_sample_per_layer_dev") or [None] * 3)[1],
             "spikes_dev_l3": (cfg.get("spikes_per_sample_per_layer_dev") or [None] * 3)[2],
             "dz3_mean": ld["mean"], "dz3_min": ld["min"], "dz3_max": ld["max"], "dz3_mean_spiking": ld["mean_spiking"],
             "dz3_frac_spiking": ld["frac_spiking"], "dz3_max_abs_err_vs_analytic": ld["max_abs_err_vs_analytic"],
             "dz3_detached_ref_mean": L["local_deriv_first_batch_detached_reset_ref"]["mean"],
             "first_batch_loss": L["first_batch_loss"]}
        for g in GROUPS:
            r[f"grad0_{g}"] = L["grad_first_batch"][g]
        dl = np.array([h[2] for h in hist], float); tl = np.array([h[1] for h in hist], float)
        r["n_nonfinite_dev_epochs"] = int((~np.isfinite(dl)).sum()); r["n_nonfinite_train_epochs"] = int((~np.isfinite(tl)).sum())
        r["max_dev_loss"] = float(np.nanmax(dl)) if np.isfinite(dl).any() else float("nan")
        r["stalled_best_dev_gt_0.9"] = bool(cfg["best_dev"] is not None and cfg["best_dev"] > 0.9)
        r["hit_max_epochs"] = bool(cfg["epochs_run"] >= cfg["max_epochs"])
        if "best" in L:
            b = L["best"]
            for k in range(3):
                r[f"best_rate_l{k + 1}"] = b["rate"][k]
                for s in ("mean", "sd", "frac_near_init", "frac_near_1", "q05", "q50", "q95"):
                    r[f"best_thr{k + 1}_{s}"] = b["thr"][k][s]
        # epoch table
        def trow(ep, rec, kind):
            t = {"platform": plat, "member": mid, "surrogate": cfg["family"], "theta3": cfg["theta3"], "seed": cfg["seed"],
                 "epoch": ep, "grad_kind": kind}
            for k in range(3):
                t[f"rate_l{k + 1}"] = rec["rate"][k]; t[f"spikes_l{k + 1}"] = rec["spikes_per_sample"][k]
                for s in ("mean", "sd", "frac_near_init", "frac_near_1"):
                    t[f"thr{k + 1}_{s}"] = rec["thr"][k][s]
            return t
        t0 = trow(0, L["init"], "first_batch")
        t0.update({"train_loss": L["first_batch_loss"], "dev_loss": float("nan"), "lr": 1e-3, "selected": True})
        for g in GROUPS:
            t0[f"grad_{g}"] = L["grad_first_batch"][g]
        t0["grad_total_mean"] = t0["grad_total_max"] = float(math.sqrt(sum(L["grad_first_batch"][g] ** 2 for g in GROUPS)))
        traj.append(t0)
        for rec in L["epochs"]:
            t = trow(rec["epoch"], rec, "epoch_mean")
            t.update({"train_loss": rec["train_loss"], "dev_loss": rec["dev_loss"], "lr": rec["lr"],
                      "grad_total_mean": rec["grad_total_mean"], "grad_total_max": rec["grad_total_max"],
                      "clip_frac": rec["clip_frac"], "selected": rec["epoch"] in SELECT})
            for g in GROUPS:
                t[f"grad_{g}"] = rec["grad_mean"][g]
            traj.append(t)
        if "best" in L:
            b = L["best"]
            t = trow(b["epoch_count"], b, "best_checkpoint")
            t.update({"train_loss": float("nan"), "dev_loss": cfg["best_dev"], "selected": True})
            for g in GROUPS:   # gradient columns of the best epoch = that epoch's mean
                t[f"grad_{g}"] = L["epochs"][b["epoch_index"]]["grad_mean"][g]
            t["grad_total_mean"] = L["epochs"][b["epoch_index"]]["grad_total_mean"]
            traj.append(t)
        rows.append(r)
        # reproduction against the original member
        if ok and abs(cfg["theta3"] - 1.0) < 1e-12:
            ref = os.path.join(args.ref, plat, cfg["dm_counterpart"])
            if os.path.exists(os.path.join(ref, "config.json")):
                rc = json.load(open(os.path.join(ref, "config.json")))
                rh = json.load(open(os.path.join(ref, "history.json")))
                n = min(len(rh), len(hist))
                dh = max(max(abs(a[1] - b[1]), abs(a[2] - b[2])) for a, b in zip(rh[:n], hist[:n]))
                sd_new = torch.load(os.path.join(d, "model.pt"), map_location="cpu")
                sd_old = torch.load(os.path.join(ref, "model.pt"), map_location="cpu")
                dw = max(float((sd_new[k].double() - sd_old[k].double()).abs().max()) for k in sd_new)
                dp = float(np.abs(np.load(os.path.join(d, "pred_test_N.npy")).astype(np.float64)
                                  - np.load(os.path.join(ref, "pred_test_N.npy")).astype(np.float64)).max())
                repro.append({"platform": plat, "member": mid, "reference": cfg["dm_counterpart"], "seed": cfg["seed"],
                              "best_dev_new": cfg["best_dev"], "best_dev_ref": rc["best_dev"],
                              "best_epoch_new": cfg["best_epoch"], "best_epoch_ref": rc["best_epoch"],
                              "epochs_run_new": cfg["epochs_run"], "epochs_run_ref": rc["epochs_run"],
                              "hist_max_abs_diff": dh, "n_common_epochs": n, "state_dict_max_abs_diff": dw,
                              "pred_test_N_max_abs_diff": dp, "bitwise_identical": bool(dh == 0 and dw == 0 and dp == 0)})
    pd.DataFrame(rows).sort_values(["surrogate", "theta3", "seed"]).to_csv(os.path.join(od, "e37_members.csv"), index=False)
    pd.DataFrame(traj).to_csv(os.path.join(od, "e37_traj.csv"), index=False)
    pd.DataFrame(repro).to_csv(os.path.join(od, "e37_repro.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    M = pd.DataFrame(rows)
    if len(M):
        print(M[["member", "ok", "best_dev", "best_epoch_count", "epochs_run", "test_nmse_N", "dz3_mean", "best_rate_l3",
                 "best_thr3_frac_near_init", "stalled_best_dev_gt_0.9"]].sort_values("member").round(4).to_string())
    if repro:
        print(pd.DataFrame(repro).to_string())


if __name__ == "__main__":
    main()
