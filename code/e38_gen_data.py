"""E38 step 1: generate the 40 new Panda test trajectories (nominal and payload plant) and audit them.

$PY e38_gen_data.py --xml_dir ../mujoco_menagerie/franka_emika_panda

Exactly the machinery of sim/gen_data.py (same sampler sim.panda_env.sample_reference, same teacher
(exact inverse dynamics + PD, KP/KD of gen_data.py), same 10 s / 100 Hz / 1 kHz physics, same recorded
quantities), only with the new seed 70001. Outputs
  ../data_sim_e38/test_N.npz, test_P1.npz   (new test role; train/dev/cal/cal_P1 are symlinks to the frozen old files)
  ../data_e38/sim/e38_sim_traj_audit.json    parameter hashes, duplicate check, generator reproduction check
No label statistics are computed or printed.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim.panda_env import PandaSim, sample_reference, PAYLOAD_KG
from sim.gen_data import KP_TEACHER, KD_TEACHER, ROLE_SEEDS, ROLE_SIZES
from e38_data import SIM_TRAJ_SEED, N_SIM_TRAJ, DATA_SIM_OLD, DATA_SIM_E38, OUT_E38


def ref_hash(ref):
    p = ref["params"]
    h = hashlib.sha256()
    for k in ("A", "f", "ph", "c"):
        h.update(np.ascontiguousarray(p[k], dtype=np.float64).tobytes())
    return h.hexdigest()


def gen(sim, seed, n):
    rng = np.random.default_rng(seed)
    refs, recs = [], []
    for _ in range(n):
        ref = sample_reference(rng, lo=sim.lo, hi=sim.hi)
        refs.append(ref)
        recs.append(sim.rollout_teacher(ref, KP_TEACHER, KD_TEACHER))
    out = {k: np.stack([r[k] for r in recs]) for k in ["q", "qd", "qdd", "tau", "tau_req", "id_check", "ncon"]}
    out["ref_q"] = np.stack([r["q"] for r in refs]); out["ref_qd"] = np.stack([r["qd"] for r in refs])
    out["ref_qdd"] = np.stack([r["qdd"] for r in refs])
    return refs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml_dir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(DATA_SIM_E38, exist_ok=True)
    os.makedirs(os.path.join(OUT_E38, "sim"), exist_ok=True)
    sim = PandaSim(args.xml_dir, 0.0)
    # (1) generator reproduction check on the OLD test role (seed 400): references and first torques
    old = np.load(os.path.join(DATA_SIM_OLD, "test_N.npz"))
    refs_chk, rec_chk = gen(sim, ROLE_SEEDS["test"], 2)
    repro = {"ref_q_max_abs_diff_vs_old_test": float(np.abs(rec_chk["ref_q"] - old["ref_q"][:2]).max()),
             "tau_max_abs_diff_vs_old_test": float(np.abs(rec_chk["tau"] - old["tau"][:2]).max()),
             "q_max_abs_diff_vs_old_test": float(np.abs(rec_chk["q"] - old["q"][:2]).max())}
    # (2) old reference hashes (all role seeds; sampler only)
    old_hash = {}
    old_q = {}
    for role, sd in ROLE_SEEDS.items():
        rng = np.random.default_rng(sd)
        for i in range(ROLE_SIZES[role]):
            r = sample_reference(rng, lo=sim.lo, hi=sim.hi)
            old_hash[f"{role}:{i}"] = ref_hash(r)
            old_q[f"{role}:{i}"] = r["q"]
    # (3) new trajectories
    refs, rec = gen(sim, SIM_TRAJ_SEED, N_SIM_TRAJ)
    new_hash = [ref_hash(r) for r in refs]
    dup = sorted(set(new_hash) & set(old_hash.values()))
    # smallest sup-norm distance between a new and any old reference path (a duplicate would give 0)
    mind = min(float(np.abs(r["q"] - q).max()) for r in refs for q in old_q.values())
    np.savez_compressed(os.path.join(DATA_SIM_E38, "test_N.npz"), **rec)
    simP = PandaSim(args.xml_dir, PAYLOAD_KG)
    recsP = [simP.rollout_teacher(r, KP_TEACHER, KD_TEACHER) for r in refs]
    recP = {k: np.stack([r[k] for r in recsP]) for k in ["q", "qd", "qdd", "tau", "tau_req", "id_check", "ncon"]}
    recP["ref_q"] = rec["ref_q"]; recP["ref_qd"] = rec["ref_qd"]; recP["ref_qdd"] = rec["ref_qdd"]
    np.savez_compressed(os.path.join(DATA_SIM_E38, "test_P1.npz"), **recP)
    for f in ("train_N.npz", "dev_N.npz", "cal_N.npz", "cal_P1.npz"):
        dst = os.path.join(DATA_SIM_E38, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(DATA_SIM_OLD, f)), dst)
    audit = {"traj_seed": SIM_TRAJ_SEED, "n_traj": N_SIM_TRAJ, "new_param_sha256": new_hash,
             "n_old_references_checked": len(old_hash), "old_role_seeds": ROLE_SEEDS,
             "duplicates_with_old": dup, "min_sup_norm_distance_new_vs_old_q": mind,
             "id_identity_max_N": float(rec["id_check"].max()), "id_identity_max_P1": float(recP["id_check"].max()),
             "contact_steps_N": int((rec["ncon"] > 0).sum()), "generator_reproduction_old_test": repro,
             "shape_q": list(rec["q"].shape), "wall_s": time.time() - t0}
    json.dump(audit, open(os.path.join(OUT_E38, "sim", "e38_sim_traj_audit.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in audit.items() if k != "new_param_sha256"}, indent=1))


if __name__ == "__main__":
    main()
