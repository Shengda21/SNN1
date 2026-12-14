"""E37 training worker: third-layer initial threshold x {all-layer STE, all-layer triangular}.

python e37_train.py --tasks ../logs/e37_tasks.jsonl --worker 0 [--claims ...] [--fail_log ...]

Training behaviour is a line-by-line copy of common.train.train_model (snapshot_cycles = 0,
no augmentation): Adam 1e-3, batch 512, per-internal-step MSE, grad-norm clip 1,
ReduceLROnPlateau(0.5, 8) stepped on the clean-dev loss, early stopping on the clean dev
set (patience 30, max 300 epochs), set_seed(seed) before the model is built (same
initialization and batch order as dm_* of the same seed). The ONLY change is that the
layer-3 threshold parameter lif3.thr is overwritten with theta after construction (no RNG
is consumed, so every other parameter, the batch order and the evaluation inputs are those
of the theta = 1 member). The effective threshold is the raw parameter (common.models
LeakyLayer uses self.thr directly, no transform).

Added logging (read-only; no RNG draw, no change of any tensor used by training):
  - local derivative d(mem after reset)/d(mem before reset) of layer 3 at the first batch,
    before the first update (autograd through the actual spike_fn; the analytic value
    1 - thr * g(u - thr) is evaluated independently and compared);
  - pre-clip gradient norms per group (fc1..fc5, thr1..3, beta1..5, total) at the first
    batch (before update) and their mean over the batches of every epoch;
  - dev-set firing rates (spikes per neuron per internal step), spikes per sample, and
    threshold distributions (mean/sd/quantiles, fraction within 0.02 of the layer's own
    initial value and within 0.02 of 1) before training, after every epoch and at the best
    checkpoint.
Output: <runs>/<platform>/<member_id>/{model.pt, history.json, e37_log.json, pred_*.npy,
config.json} (config.json last; failed.json for a non-finite best dev loss).
"""
import argparse
import json
import math
import os
import socket
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common.models import n_params, spike_stats
from common.train import set_seed, _batches
from e16_models import SNNX
from e16_train import load_platform, dump_predictions, FROZEN

RUNS = os.environ.get("E37_RUNS", os.path.join(HERE, "..", "runs"))
MAX_EPOCHS, PATIENCE, LR, BATCH = int(os.environ.get("E37_MAX_EPOCHS", 300)), 30, 1e-3, 512
NEAR = 0.02
GROUPS = ["fc1", "fc2", "fc3", "fc4", "fc5", "thr1", "thr2", "thr3", "beta1", "beta2", "beta3", "beta4", "beta5"]


# --------------------------------------------------------------------------- helpers
def group_params(model):
    pm = dict(model.named_parameters())
    g = {f"fc{k}": [pm[f"fc{k}.weight"], pm[f"fc{k}.bias"]] for k in range(1, 6)}
    for k in (1, 2, 3):
        g[f"thr{k}"] = [pm[f"lif{k}.thr"]]
        g[f"beta{k}"] = [pm[f"lif{k}.beta"]]
    g["beta4"] = [pm["li4.beta"]]
    g["beta5"] = [pm["li5.beta"]]
    # li4 / li5 thresholds exist as parameters but are unused (non-spiking): not logged
    return [g[k] for k in GROUPS]


def grad_group_norms(gps):
    """Pre-clip L2 norm of the gradient of every group, as one GPU tensor [len(GROUPS)]."""
    out = []
    for ps in gps:
        gs = [p.grad.reshape(-1) for p in ps if p.grad is not None]
        out.append(torch.cat(gs).norm() if gs else torch.zeros((), device=ps[0].device))
    return torch.stack(out)


@torch.no_grad()
def mem3_trace(model, x):
    """Hard-spiking forward (same arithmetic as SNNX.forward) returning the layer-3 membrane
    before its reset at every internal step: [T, B, H]."""
    B = x.shape[0]
    H = model.hidden
    dev = x.device
    m1 = torch.zeros(B, H, device=dev); m2 = torch.zeros_like(m1); m3 = torch.zeros_like(m1)
    pre = []
    for _ in range(model.T):
        b1 = model.lif1.beta.clamp(0.0, 1.0); b2 = model.lif2.beta.clamp(0.0, 1.0); b3 = model.lif3.beta.clamp(0.0, 1.0)
        m1 = b1 * m1 + model.fc1(x)
        s1 = ((m1 - model.lif1.thr) > 0).to(m1.dtype); m1 = m1 - s1 * model.lif1.thr
        m2 = b2 * m2 + model.fc2(s1)
        s2 = ((m2 - model.lif2.thr) > 0).to(m2.dtype); m2 = m2 - s2 * model.lif2.thr
        m3 = b3 * m3 + model.fc3(s2)
        pre.append(m3.clone())
        s3 = ((m3 - model.lif3.thr) > 0).to(m3.dtype); m3 = m3 - s3 * model.lif3.thr
    return torch.stack(pre, 0)


def analytic_g(layers_spec, u):
    """Independent numpy float64 evaluation of the surrogate derivative g of layer 3."""
    fam = layers_spec[2][0]
    if fam == "ste":
        return np.ones_like(u)
    if fam == "tri":
        d = 2.0 * float(layers_spec[2][1])
        return np.clip(1.0 - np.abs(u) / d, 0.0, None)
    raise ValueError(fam)


def local_derivative(model, x, detach=False):
    """Autograd derivative of (layer-3 membrane after reset) w.r.t. (membrane before reset),
    element-wise (every element enters only its own reset), at the current parameters."""
    pre = mem3_trace(model, x)
    lif = model.lif3
    thr = lif.thr.detach()
    with torch.enable_grad():
        u = pre.clone().requires_grad_(True)
        spk = lif.spike_fn(u - thr)
        after = u - (spk.detach() if detach else spk) * thr
        g, = torch.autograd.grad(after.sum(), u)
    pre64 = pre.double().cpu().numpy(); thr64 = thr.double().cpu().numpy()
    v = pre64 - thr64
    gv = analytic_g(model.layers_spec, v)
    ref = 1.0 if detach else 1.0 - thr64 * gv
    ref = np.broadcast_to(ref, v.shape)
    gn = g.double().cpu().numpy()
    spiking = v > 0
    st = {"mean": float(gn.mean()), "sd": float(gn.std()), "min": float(gn.min()), "max": float(gn.max()),
          "mean_spiking": float(gn[spiking].mean()) if spiking.any() else float("nan"),
          "mean_nonspiking": float(gn[~spiking].mean()) if (~spiking).any() else float("nan"),
          "frac_spiking": float(spiking.mean()),
          "frac_abs_lt_1e-6": float((np.abs(gn) < 1e-6).mean()),
          "frac_eq_1": float((np.abs(gn - 1.0) < 1e-6).mean()),
          "max_abs_err_vs_analytic": float(np.abs(gn - ref).max()),
          "mean_abs_err_vs_analytic": float(np.abs(gn - ref).mean()),
          "n_elements": int(gn.size), "thr3_mean": float(thr64.mean()), "thr3_min": float(thr64.min()),
          "thr3_max": float(thr64.max()), "detach_reset": bool(detach)}
    return st


@torch.no_grad()
def snapshot(model, Xdev_t, thr_init):
    """Dev firing rates and threshold distributions (eval mode, no RNG)."""
    was = model.training
    model.eval()
    tot = None; n = 0
    for i in range(0, len(Xdev_t), 8192):
        xb = Xdev_t[i:i + 8192]
        _, spk = model(xb, return_spikes=True)           # [T, B, 3]
        s = spk.double().sum((0, 1))
        tot = s if tot is None else tot + s
        n += xb.shape[0]
    sps = (tot / n).cpu().numpy()                          # spikes per sample over the internal window
    rate = sps / (model.T * model.hidden)
    thr = []
    for k, lif in enumerate([model.lif1, model.lif2, model.lif3]):
        t = lif.thr.detach().double().cpu().numpy()
        q = np.quantile(t, [0.05, 0.5, 0.95])
        thr.append({"mean": float(t.mean()), "sd": float(t.std()), "min": float(t.min()), "q05": float(q[0]),
                    "q50": float(q[1]), "q95": float(q[2]), "max": float(t.max()),
                    "frac_near_init": float((np.abs(t - thr_init[k]) < NEAR).mean()),
                    "frac_near_1": float((np.abs(t - 1.0) < NEAR).mean()),
                    "frac_nonpos": float((t <= 0).mean())})
    if was:
        model.train()
    return {"rate": rate.tolist(), "spikes_per_sample": sps.tolist(), "thr": thr}


# --------------------------------------------------------------------------- training
def train_logged(model, Xtr, Ytr, Xdev, Ydev, device, seed, thr_init, detach, layers_spec, log, tag):
    model = model.to(device)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.float32, device=device)
    Xdev_t = torch.as_tensor(Xdev, dtype=torch.float32, device=device)
    Ydev_t = torch.as_tensor(Ydev, dtype=torch.float32, device=device)
    gps = group_params(model)
    best, best_state, best_ep, bad = math.inf, None, -1, 0
    hist, elog = [], []
    mse = nn.MSELoss()
    L = {"init": snapshot(model, Xdev_t, thr_init)}
    t0 = time.time()
    for ep in range(MAX_EPOCHS):
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        tr_losses = []
        acc = torch.zeros(len(GROUPS), device=device); tot_acc = torch.zeros((), device=device)
        tot_max = torch.zeros((), device=device); nclip = torch.zeros((), device=device); nb = 0
        for bi, idx in enumerate(_batches(len(Xtr_t), BATCH, gen)):
            xb, yb = Xtr_t[idx], Ytr_t[idx]
            out = model(xb)                        # [T, B, d]
            loss = mse(out, yb.unsqueeze(0).expand_as(out))
            if ep == 0 and bi == 0:
                # before the first update: local derivative of layer 3 (pure read) and the
                # first-batch gradient norms are logged below after backward
                L["local_deriv_first_batch"] = local_derivative(model, xb, detach)
                L["local_deriv_first_batch_detached_reset_ref"] = local_derivative(model, xb, True)
                L["first_batch_loss"] = float(loss)
            opt.zero_grad()
            loss.backward()
            gn = grad_group_norms(gps)
            if ep == 0 and bi == 0:
                L["grad_first_batch"] = dict(zip(GROUPS, gn.double().cpu().tolist()))
            tn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            acc += gn; tot_acc += tn; tot_max = torch.maximum(tot_max, tn); nclip += (tn > 1.0).to(nclip.dtype); nb += 1
            opt.step()
            if torch.isfinite(loss):
                tr_losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pd_ = torch.cat([model(Xdev_t[i:i + 8192])[-1] for i in range(0, len(Xdev_t), 8192)], 0)
            dev_loss = float(((pd_ - Ydev_t) ** 2).mean())
        hist.append((ep, float(np.mean(tr_losses)) if tr_losses else float("nan"), dev_loss))
        rec = {"epoch": ep + 1, "train_loss": hist[-1][1], "dev_loss": dev_loss, "lr": lr_now,
               "grad_mean": dict(zip(GROUPS, (acc / max(nb, 1)).double().cpu().tolist())),
               "grad_total_mean": float(tot_acc / max(nb, 1)), "grad_total_max": float(tot_max),
               "clip_frac": float(nclip / max(nb, 1)), "n_batches": nb}
        rec.update(snapshot(model, Xdev_t, thr_init))
        elog.append(rec)
        if ep % 10 == 0 or ep == MAX_EPOCHS - 1:
            log(f"[{tag}] ep {ep} train {hist[-1][1]:.4f} dev {dev_loss:.4f}")
        sched.step(dev_loss)
        if np.isfinite(dev_loss) and dev_loss < best - 1e-7:
            best, best_ep, bad = dev_loss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
        L["best"] = {"epoch_index": best_ep, "epoch_count": best_ep + 1, **snapshot(model, Xdev_t, thr_init)}
    L["epochs"] = elog
    return {"history": hist, "best_epoch": best_ep, "best_dev": best, "train_time": train_time,
            "epochs_run": len(hist), "log": L}


def run_task(task, cache, device, log):
    plat = task["platform"]
    if plat not in cache:
        D, ac = load_platform(plat)
        cache[plat] = (D, ac, json.load(open(FROZEN[plat])))
    D, apply_condition, frozen = cache[plat]
    n_in, n_out = D["n_in"], D["n_out"]
    mid = task["member_id"]; seed = int(task["seed"])
    theta = float(task["theta3"])
    thr_init = [float(x) for x in task["thr_init"]]
    detach = bool(task.get("detach_reset", False))
    out_dir = os.path.join(RUNS, plat, mid)
    set_seed(seed)
    model = SNNX(n_in, n_out, task["layers"], mem_noise=0.0, detach_reset=detach)
    with torch.no_grad():                    # the only intervention; consumes no RNG
        model.lif1.thr.fill_(thr_init[0]); model.lif2.thr.fill_(thr_init[1]); model.lif3.thr.fill_(thr_init[2])
    assert float(model.lif3.thr.min()) == float(model.lif3.thr.max()) == float(np.float32(theta))
    res = train_logged(model, D["X"]["train"], D["Y"]["train"], D["X"]["dev"], D["Y"]["dev"], device, seed,
                       thr_init, detach, task["layers"], log, f"{plat}/{mid}")
    ok = res["best_dev"] is not None and math.isfinite(res["best_dev"])
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(res["history"], f)
    with open(os.path.join(out_dir, "e37_log.json"), "w") as f:
        json.dump(res["log"], f)
    cfg = {k: v for k, v in task.items() if k not in ("layers", "kind")}
    cfg.update({"platform": plat, "seed": seed, "learnable_width": False, "snapshot_cycles": 0,
                "aug_sigma": 0.0, "aug_family": "none", "dev_sel": "clean",
                "lr": LR, "batch": BATCH, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                "model_class": "SNNX", "hidden": 128, "surrogate_layers": task["layers"],
                "layer_params": model.layer_params, "membrane_noise": 0.0, "activation": "spike",
                "detach_reset": bool(model.detach_reset), "n_params": n_params(model),
                "best_epoch": res["best_epoch"], "best_dev": res["best_dev"], "train_time_s": res["train_time"],
                "epochs_run": res["epochs_run"], "train_failed": not ok})
    cfg["spikes_per_sample_per_layer_dev"] = spike_stats(model, D["X"]["dev"], device) if ok else None
    cfg["local_deriv_mean_first_batch"] = res["log"]["local_deriv_first_batch"]["mean"]
    if ok:
        dump_predictions(model, D, apply_condition, frozen["conds"], out_dir, device)
        P = np.load(os.path.join(out_dir, "pred_test_N.npy"))
        Y = D["Y"]["test"]
        cfg["test_nmse_N"] = float(np.mean(np.sum((P - Y) ** 2, 1) / Y.shape[1]))
        cfg["preds_finite"] = bool(np.isfinite(P).all())
    cfg["host"] = socket.gethostname(); cfg["torch"] = torch.__version__
    cfg["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    final = "config.json" if ok else "failed.json"
    with open(os.path.join(out_dir, final + ".tmp"), "w") as f:
        json.dump(cfg, f, indent=1)
    os.replace(os.path.join(out_dir, final + ".tmp"), os.path.join(out_dir, final))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--worker", default="0")
    ap.add_argument("--claims", default=os.path.join(HERE, "..", "logs", "e37_claims"))
    ap.add_argument("--fail_log", default=os.path.join(HERE, "..", "logs", "e37_failures.jsonl"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(args.claims, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda s: print(time.strftime("%m-%d %H:%M:%S"), f"w{args.worker}", s, flush=True)
    cache = {}
    done = 0
    while True:
        tasks = [json.loads(l) for l in open(args.tasks) if l.strip()]
        picked = None
        for t in tasks:
            key = f"{t['platform']}__{t['member_id']}"
            if os.path.exists(os.path.join(RUNS, t["platform"], t["member_id"], "config.json")):
                continue
            if os.path.exists(os.path.join(args.claims, key + ".failed")):
                continue
            try:
                fd = os.open(os.path.join(args.claims, key + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode()); os.close(fd)
            picked = (t, key)
            break
        if picked is None:
            log(f"queue empty, trained {done}")
            break
        t, key = picked
        t0 = time.time()
        log(f"START {key}")
        try:
            cfg = run_task(t, cache, device, log)
            if cfg["train_failed"]:
                raise RuntimeError(f"non-finite best_dev {cfg['best_dev']}")
            log(f"DONE {key} best_dev {cfg['best_dev']:.5f} ep {cfg['best_epoch']}/{cfg['epochs_run']} "
                f"testN {cfg.get('test_nmse_N', float('nan')):.5f} {time.time() - t0:.0f}s")
            done += 1
        except Exception as e:
            log(f"FAIL {key}: {e!r}")
            traceback.print_exc()
            with open(os.path.join(args.claims, key + ".failed"), "w") as f:
                f.write(repr(e) + "\n")
            with open(args.fail_log, "a") as f:
                f.write(json.dumps({"key": key, "error": repr(e), "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
