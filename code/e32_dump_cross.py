"""E32/E33: cross-library second moments from the stored frozen predictions.

The E21 moment files (e2x_dump_paired.py, mode orig) hold the products of members of the
SAME outer seed only. E32 (fifth member from another library: early checkpoint, reduced
capacity) and E33 (D-M members of different seeds in one ensemble) need products across
seeds and libraries. This script reads the stored predictions pred_<role>_<cond>.npy of the
original members (identical, element by element, to the predictions re-computed by
e2x_dump_paired.py for E21: same apply_condition noise realisation, the 'orig' source),
clips them to the torque limits on the arm exactly as e2x_dump_paired.py does, and writes
per-unit moment sums of ONE group holding every listed member:
  FF [U, d, M, M], FY [U, d, M], YY [U, d, d], n [U], parent [U], names [M]
with units = trajectories (sim; one unit per trajectory on every role) or 100-row blocks
(sarcos; last block partial), as in E21.

Members (--members): dm  dm_<surr>_s<0..4> (25), ds  ds_<strong>_s<0..4>_m<0..4> (25),
uf  uf_<strong>_s<0..4>_<a|b> (10), cap  cap<4|8|16>_<strong>_s<0..4> (15).

--verify <dir>: compare the pooled sums of the members that also sit in the E21 files
(dm and ds of one outer seed) with <dir>/moments_<role>_<cond>.npz (relative differences
are written to <out>/verify_<role>_<cond>.json).
--perm_test_seed K: also write test-role moments with the test labels permuted across rows
(rng seed K) for the E30.5 isolation check (file suffix __permY).

python e32_dump_cross.py --platform sim --data_dir ../data_sim --runs ../runs25/sim \
   --out ../results/sim/e32_cross --conds N,O1:0.7,O1:1.0 --verify ../results/sim/orig
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import SURR, STRONG, SEEDS, cname, unit_layout, compute_moments  # noqa: E402


def member_list(platform, which):
    s = STRONG[platform]
    out = []
    for w in which:
        if w == "dm":
            out += [f"dm_{x}_s{k}" for k in SEEDS for x in SURR]
        elif w == "ds":
            out += [f"ds_{s}_s{k}_m{i}" for k in SEEDS for i in range(5)]
        elif w == "uf":
            out += [f"uf_{s}_s{k}_{t}" for k in SEEDS for t in ("b", "a")]
        elif w == "cap":
            out += [f"cap{h}_{s}_s{k}" for k in SEEDS for h in (16, 8, 4)]
        else:
            raise ValueError(w)
    return out


def load_data(platform, data_dir):
    """Data without rewriting split_manifest.json (sarcos.load_sarcos writes it when given a path)."""
    if platform == "sarcos":
        from sarcos.data import load_sarcos
        return load_sarcos(data_dir, None)
    from sim.data import load_sim
    return load_sim(data_dir)


def clipper(platform, D):
    if platform != "sim":
        return lambda P: P
    from sim.panda_env import TORQUE_LIMIT
    lo = (-TORQUE_LIMIT - D["y_mean"]) / D["y_std"]
    hi = (TORQUE_LIMIT - D["y_mean"]) / D["y_std"]
    return lambda P: np.clip(P, lo, hi)


def save(path, arrs):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="N,O1:0.7,O1:1.0")
    ap.add_argument("--roles", default="cal,test")
    ap.add_argument("--members", default="dm,ds,uf,cap")
    ap.add_argument("--verify", default=None)
    ap.add_argument("--perm_test_seed", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    D = load_data(args.platform, args.data_dir)
    clip = clipper(args.platform, D)
    names = member_list(args.platform, args.members.split(","))
    os.makedirs(args.out, exist_ok=True)
    for role in args.roles.split(","):
        Y = D["Y"][role].astype(np.float64)
        sub, parent = unit_layout(args.platform, D, role, seg=1)
        for cond in args.conds.split(","):
            lab = cname(cond)
            P = np.empty((len(names), len(Y), Y.shape[1]), np.float64)
            for i, mid in enumerate(names):
                P[i] = clip(np.load(os.path.join(args.runs, mid, f"pred_{role}_{lab}.npy")).astype(np.float64))
            variants = [("", Y)]
            if role == "test" and args.perm_test_seed is not None:
                perm = np.random.default_rng(args.perm_test_seed).permutation(len(Y))
                variants.append(("__permY", Y[perm]))
            for suf, Yv in variants:
                mo = compute_moments(P, Yv, sub)
                meta = {"platform": args.platform, "role": role, "cond": cond, "source": "stored pred_<role>_<cond>.npy (orig noise)",
                        "clip": args.platform == "sim", "units": "sim trajectories" if args.platform == "sim" else "sarcos 100-row blocks",
                        "perm_test_seed": args.perm_test_seed if suf else None}
                fn = os.path.join(args.out, f"cross_{role}_{lab}{suf}.npz")
                save(fn, {"meta": np.array(json.dumps(meta)), "names": np.array(names), "FF": mo["FF"], "FY": mo["FY"],
                          "YY": mo["YY"], "n": mo["n"], "parent": parent})
                print(f"wrote {fn} ({os.path.getsize(fn) / 1e6:.1f} MB) {time.time() - t0:.0f}s", flush=True)
                if suf == "" and args.verify:
                    ref = os.path.join(args.verify, f"moments_{role}_{lab}.npz")
                    if os.path.exists(ref):
                        z = np.load(ref)
                        rep = {}
                        FFs, FYs = mo["FF"].sum(0), mo["FY"].sum(0)
                        for s in SEEDS:
                            rn = [str(x) for x in z[f"names_s{s}"]]
                            common = [m for m in names if m in rn]
                            ia = [names.index(m) for m in common]
                            ib = [rn.index(m) for m in common]
                            A = FFs[:, ia][:, :, ia]; B = z[f"FF_s{s}"].sum(0)[:, ib][:, :, ib]
                            a = FYs[:, ia]; b = z[f"FY_s{s}"].sum(0)[:, ib]
                            rep[f"s{s}"] = {"n_common": len(common),
                                            "FF_max_rel": float(np.max(np.abs(A - B)) / np.max(np.abs(B))),
                                            "FY_max_rel": float(np.max(np.abs(a - b)) / np.max(np.abs(b)))}
                        rep["n_equal"] = bool(np.isclose(mo["n"].sum(), z["n"].sum()))
                        rep["YY_max_rel"] = float(np.max(np.abs(mo["YY"].sum(0) - z["YY"].sum(0))) / np.max(np.abs(z["YY"].sum(0))))
                        json.dump(rep, open(os.path.join(args.out, f"verify_{role}_{lab}.json"), "w"), indent=1)
                        print("verify", role, lab, json.dumps(rep), flush=True)
                del mo
            del P
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
