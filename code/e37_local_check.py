"""E37 step (a): local-derivative self-check, no training.

$PY e37_local_check.py [--out ../results]

For each platform, replicate the FIRST training batch of seed 0 (Generator seed 0, randperm,
first 512 rows), build the seed-0 model of every cell {STE, triangular HWHM 0.25} x theta3 in
{0.8, 1.0, 1.2} (+ the detach_reset variant as a reference) and, before any update, read

  * the effective layer-3 threshold (the raw parameter lif3.thr; no transform exists in
    common.models.LeakyLayer) and verify the forward path uses it: spikes recomputed by hand
    from membrane - thr equal the model's own layer-3 spikes;
  * the autograd derivative d(mem after reset)/d(mem before reset) of layer 3 through the
    actual spike_fn at every (sample, step, neuron), against the independent float64 value
    1 - thr * g(u - thr) (and 1 for the detached reset);
  * first-batch pre-clip gradient norms per group, firing rates at initialization.
-> <out>/<platform>/e37_local_deriv.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common.train import set_seed, _batches
from e16_models import SNNX
from e16_train import load_platform
import e37_train as E
from e37_tasks import task, THETAS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    allrows = []
    for plat in ("sim", "sarcos"):
        D, _ = load_platform(plat)
        Xtr = torch.as_tensor(D["X"]["train"], dtype=torch.float32, device=dev)
        Ytr = torch.as_tensor(D["Y"]["train"], dtype=torch.float32, device=dev)
        Xdev = torch.as_tensor(D["X"]["dev"], dtype=torch.float32, device=dev)
        gen = torch.Generator().manual_seed(0)
        idx = next(iter(_batches(len(Xtr), E.BATCH, gen)))
        xb, yb = Xtr[idx], Ytr[idx]
        rows = []
        for sur in ("ste", "tri"):
            for th in THETAS:
                for det in (False, True):
                    t = task(plat, sur, th, 0)
                    set_seed(0)
                    m = SNNX(D["n_in"], D["n_out"], t["layers"], detach_reset=det).to(dev)
                    with torch.no_grad():
                        m.lif3.thr.fill_(th)
                    # forward path really uses lif3.thr: recompute the layer-3 spikes by hand
                    pre = E.mem3_trace(m, xb)
                    _, spk = m(xb, return_spikes=True)
                    s3_model = spk[:, :, 2]                       # [T, B] spike counts of layer 3
                    s3_hand = ((pre - m.lif3.thr) > 0).float().sum(2)
                    fwd_ok = bool(torch.equal(s3_model, s3_hand))
                    st = E.local_derivative(m, xb, det)
                    m.train()
                    out = m(xb)
                    loss = torch.nn.functional.mse_loss(out, yb.unsqueeze(0).expand_as(out))
                    m.zero_grad(); loss.backward()
                    gn = dict(zip(E.GROUPS, E.grad_group_norms(E.group_params(m)).double().cpu().tolist()))
                    sn = E.snapshot(m, Xdev, [1.0, 1.0, th])
                    row = {"platform": plat, "surrogate": sur, "theta3": th, "detach_reset": det,
                           "thr3_effective_min": float(m.lif3.thr.min()), "thr3_effective_max": float(m.lif3.thr.max()),
                           "forward_uses_thr": fwd_ok, "first_batch_loss": float(loss),
                           **{f"dz_{k}": v for k, v in st.items()},
                           **{f"grad_{k}": v for k, v in gn.items()},
                           **{f"rate_l{i + 1}": sn["rate"][i] for i in range(3)}}
                    rows.append(row)
        df = pd.DataFrame(rows)
        os.makedirs(os.path.join(args.out, plat), exist_ok=True)
        df.to_csv(os.path.join(args.out, plat, "e37_local_deriv.csv"), index=False)
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
        print(plat, "first batch rows", len(idx))
        print(df[["surrogate", "theta3", "detach_reset", "forward_uses_thr", "dz_mean", "dz_min", "dz_max",
                  "dz_mean_spiking", "dz_mean_nonspiking", "dz_frac_spiking", "dz_max_abs_err_vs_analytic",
                  "grad_fc3", "grad_thr3", "rate_l1", "rate_l2", "rate_l3"]].round(5).to_string())
        allrows.append(df)
    bad = []
    for df in allrows:
        for _, r in df.iterrows():
            if not r.forward_uses_thr or r.dz_max_abs_err_vs_analytic > 1e-5:
                bad.append((r.platform, r.surrogate, r.theta3, r.detach_reset))
            if r.surrogate == "ste" and not r.detach_reset:
                if abs(r.dz_mean - (1 - r.theta3)) > 1e-5 or r.dz_max - r.dz_min > 1e-5:
                    bad.append(("ste-expected", r.platform, r.theta3))
            if r.detach_reset and abs(r.dz_min - 1) + abs(r.dz_max - 1) > 1e-5:
                bad.append(("detach-expected", r.platform, r.surrogate, r.theta3))
    print("LOCAL_CHECK", "OK" if not bad else f"FAILED {bad}")


if __name__ == "__main__":
    main()
