"""E39-A holdout seed audit: the new start poses (first states of 30 references drawn with the new
reference seed by sim.panda_env.sample_reference) must not coincide with any previously used reference
(roles train/dev/cal/test/closed of gen_data.py, the E38 test references, seed 70001, and the
E39 open-loop test references of the other E39 part, seed 71001).
Also lists every occurrence of the new seeds in the server code trees.

python e39cl_seed_audit.py --xml_dir ../mujoco_menagerie/franka_emika_panda --ref_seed 85001 --noise_seed 85101 --out ../results/sim/e39cl_seed_audit.json
"""
import argparse
import hashlib
import json
import os
import subprocess

import numpy as np

from sim.panda_env import PandaSim, sample_reference
from sim.gen_data import ROLE_SEEDS, ROLE_SIZES

E38 = {"e38_test": (70001, 40), "e39_openloop_test": (71001, 40)}   # E38 test refs; E39 open-loop refs of the other E39 part


def ref_hash(r):
    h = hashlib.sha256()
    for k in ("A", "f", "ph", "c"):
        h.update(np.ascontiguousarray(r["params"][k], dtype=np.float64).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml_dir", required=True); ap.add_argument("--ref_seed", type=int, required=True)
    ap.add_argument("--noise_seed", type=int, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sim = PandaSim(a.xml_dir, 0.0)
    old = {}
    for role, sd in list(ROLE_SEEDS.items()) + [(k, v[0]) for k, v in E38.items()]:
        n = ROLE_SIZES.get(role, E38.get(role, (0, 0))[1])
        rng = np.random.default_rng(sd)
        for i in range(n):
            old[f"{role}:{i}"] = sample_reference(rng, lo=sim.lo, hi=sim.hi)
    rng = np.random.default_rng(a.ref_seed)
    new = [sample_reference(rng, lo=sim.lo, hi=sim.hi) for _ in range(30)]
    oh = {ref_hash(r) for r in old.values()}
    nh = [ref_hash(r) for r in new]
    q0_old = np.stack([r["q"][0] for r in old.values()]); q0_new = np.stack([r["q"][0] for r in new])
    dq0 = np.abs(q0_new[:, None, :] - q0_old[None, :, :]).max(2)
    closed = np.stack([old[f"closed:{i}"]["q"][0] for i in range(30)])
    grep = {}
    for s in (a.ref_seed, a.noise_seed):
        p = subprocess.run(["grep", "-rnw", str(s), "../code", "../code",
                            "--include=*.py", "--include=*.sh", "--include=*.json"], capture_output=True, text=True)
        grep[str(s)] = [l for l in p.stdout.splitlines() if "e39cl_" not in l]
    out = {"ref_seed": a.ref_seed, "noise_seed": a.noise_seed, "n_new": len(new), "new_param_sha256": nh,
           "n_old_references": len(old), "old_seeds": {**ROLE_SEEDS, **{k: v[0] for k, v in E38.items()}},
           "duplicates_with_old": sorted(set(nh) & oh), "n_unique_new": len(set(nh)),
           "min_supnorm_start_pose_new_vs_old_rad": float(dq0.min()),
           "min_supnorm_start_pose_new_vs_e28_closed_rad": float(np.abs(q0_new[:, None] - closed[None]).max(2).min()),
           "q0_new": q0_new.tolist(), "grep_hits_outside_e39cl": grep}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("new_param_sha256", "q0_new")}, indent=1))


if __name__ == "__main__":
    main()
