"""E33: which training seeds were used, and does one numeric seed give the same initial
tensors and batch order under every surrogate?

1. Reads config.json of every D-M (dm_<surr>_s<k>) and D-S (ds_<strong>_s<k>_m<i>) member.
2. Rebuilds the network exactly as run_train.train_snn does (set_seed(seed); SNN(...)) for
   every surrogate at its frozen width and hashes the initial state_dict (sha256 of the
   float32 bytes in key order); likewise the D-S seeds 1000+10k+i.
3. Hashes the first three epochs of the batch order of common.train._batches with the
   generator seeded as in train_model (torch.Generator().manual_seed(seed)), after building
   each model (the generator is separate from the global RNG).
4. Reads the E14 replay check of the original runs (../results/<p>/e14_curve.csv,
   replay_dev_gap: the same seed re-trained reproduces the development error per epoch).
CPU only. python e33_initcheck.py --out ../results   -> <out>/<p>/e33_initcheck.json
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.models import SNN  # noqa: E402
from common.train import set_seed, _batches  # noqa: E402
from e2x_common import SURR, STRONG  # noqa: E402

N_TRAIN = {"sim": 80000, "sarcos": 35588}


def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()[:16]


def batch_hash(seed, n, epochs=3, batch=512):
    gen = torch.Generator().manual_seed(seed)
    h = hashlib.sha256()
    for _ in range(epochs):
        for idx in _batches(n, batch, gen):
            h.update(idx.numpy().astype(np.int64).tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="../runs25")
    ap.add_argument("--old", default="../results")
    args = ap.parse_args()
    torch.set_num_threads(2)
    for P in ("sim", "sarcos"):
        frozen = json.load(open(os.path.join(args.runs, P, "frozen.json")))
        widths, st = frozen["widths"], STRONG[P]
        rep = {"platform": P, "widths": widths, "strong": st, "configs": {}, "init": {}, "batch": {}, "ds_init": {}}
        for k in range(5):
            for x in SURR:
                c = json.load(open(os.path.join(args.runs, P, f"dm_{x}_s{k}", "config.json")))
                rep["configs"][c["member_id"]] = {"seed": c["seed"], "width": c["width"], "epochs_run": c["epochs_run"], "best_epoch": c["best_epoch"]}
            for i in range(5):
                c = json.load(open(os.path.join(args.runs, P, f"ds_{st}_s{k}_m{i}", "config.json")))
                rep["configs"][c["member_id"]] = {"seed": c["seed"], "width": c["width"], "epochs_run": c["epochs_run"], "best_epoch": c["best_epoch"]}
            hs, bs = {}, {}
            for x in SURR:
                seed = rep["configs"][f"dm_{x}_s{k}"]["seed"]
                set_seed(seed)
                m = SNN(21, 7, surrogate=x, width=widths[x])
                hs[x] = state_hash(m)
                bs[x] = batch_hash(seed, N_TRAIN[P])
            rep["init"][f"s{k}"] = {"hash": hs, "identical_across_surrogates": len(set(hs.values())) == 1}
            rep["batch"][f"s{k}"] = {"hash": bs, "identical_across_surrogates": len(set(bs.values())) == 1}
            dh = {}
            for i in range(5):
                seed = rep["configs"][f"ds_{st}_s{k}_m{i}"]["seed"]
                set_seed(seed)
                dh[f"m{i}"] = state_hash(SNN(21, 7, surrogate=st, width=widths[st]))
            rep["ds_init"][f"s{k}"] = dh
        allh = [rep["init"][f"s{k}"]["hash"]["atan"] for k in range(5)] + [h for k in range(5) for h in rep["ds_init"][f"s{k}"].values()]
        rep["all_30_inits_distinct_between_seeds"] = len(set(allh)) == len(allh)
        rep["dm_seed_equals_outer_seed"] = all(rep["configs"][f"dm_{x}_s{k}"]["seed"] == k for x in SURR for k in range(5))
        rep["ds_seed_is_1000_10k_i"] = all(rep["configs"][f"ds_{st}_s{k}_m{i}"]["seed"] == 1000 + 10 * k + i for k in range(5) for i in range(5))
        f = os.path.join(args.old, P, "e14_curve.csv")
        if os.path.exists(f):
            import pandas as pd
            cv = pd.read_csv(f)
            tr = cv[cv["kind"] == "trajectory"] if "kind" in cv else cv
            if "replay_dev_gap" in tr:
                rep["e14_replay"] = {"n_epoch_states": int(len(tr)), "max_abs_replay_dev_gap": float(np.nanmax(np.abs(tr["replay_dev_gap"].values))),
                                     "surrogates": sorted(map(str, tr["surrogate"].unique()))}
        os.makedirs(os.path.join(args.out, P), exist_ok=True)
        json.dump(rep, open(os.path.join(args.out, P, "e33_initcheck.json"), "w"), indent=1)
        print(P, {k: rep[k] for k in ("dm_seed_equals_outer_seed", "ds_seed_is_1000_10k_i", "all_30_inits_distinct_between_seeds")},
              {k: (v["identical_across_surrogates"], rep["batch"][k]["identical_across_surrogates"]) for k, v in rep["init"].items()},
              rep.get("e14_replay"), flush=True)


if __name__ == "__main__":
    main()
