"""E39 data: 40 new Panda test trajectories (nominal plant, test_N) and the same references on the payload plant
(test_P1, as the original and E38 P1 roles), generated with exactly the generator of E38 (e38_gen_data.gen:
sim.panda_env.sample_reference three-sine references, sim/gen_data.py computed-torque teacher with the same
KP/KD, 1 kHz physics, 100 Hz recording, 10 s), only with the fresh trajectory seed E39_TRAJ_SEED = 71001.

$PY e39_gen_data.py --xml_dir ../mujoco_menagerie/franka_emika_panda

Writes ../data_sim_e39/{test_N,test_P1}.npz (train/dev/cal/cal_P1 = symlinks to the frozen old files, so the
standardization and all calibration roles are unchanged) and ../data_sim_e39/e39_sim_traj_audit.json:
  * generator reproduction: the first 2 references/trajectories of the OLD test seed 400 vs old test_N.npz;
  * duplicate check of the 40 new references against every earlier reference: roles train/dev/cal/test/closed
    (seeds 100-500, 270 references), E38 test (seed 70001, 40; regenerated hashes compared with the E38 audit
    file), and the E39 closed-loop references of the other E39 part (seed 85001, 30): parameter sha256 (A, f, ph, c),
    path sha256 (reference q, float64 bytes) and the smallest sup-norm distance between reference paths;
  * inverse-dynamics identity and contact counts. No label statistics are computed or printed.
Refuses to overwrite existing E39 files.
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
from sim.panda_env import PandaSim, sample_reference, PAYLOAD_KG  # noqa: E402
from sim.gen_data import KP_TEACHER, KD_TEACHER, ROLE_SEEDS, ROLE_SIZES  # noqa: E402
from e38_gen_data import gen, ref_hash  # noqa: E402
from e38_data import SIM_TRAJ_SEED as E38_TRAJ_SEED, N_SIM_TRAJ as E38_N, DATA_SIM_OLD, OUT_E38  # noqa: E402
from e39_common import E39_TRAJ_SEED, N_E39_TRAJ, DATA_SIM_E39  # noqa: E402

E39CL_REF_SEED, E39CL_N = 85001, 30


def path_hash(ref):
    return hashlib.sha256(np.ascontiguousarray(ref["q"], dtype=np.float64).tobytes()).hexdigest()


def sampler_refs(sim, seed, n):
    rng = np.random.default_rng(seed)
    return [sample_reference(rng, lo=sim.lo, hi=sim.hi) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml_dir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(DATA_SIM_E39, exist_ok=True)
    for f in ("test_N.npz", "test_P1.npz"):
        if os.path.exists(os.path.join(DATA_SIM_E39, f)):
            raise SystemExit(f"{f} exists in {DATA_SIM_E39}; refusing to overwrite")
    sim = PandaSim(args.xml_dir, 0.0)
    old = np.load(os.path.join(DATA_SIM_OLD, "test_N.npz"))
    _, rec_chk = gen(sim, ROLE_SEEDS["test"], 2)
    repro = {"ref_q_max_abs_diff_vs_old_test": float(np.abs(rec_chk["ref_q"] - old["ref_q"][:2]).max()),
             "tau_max_abs_diff_vs_old_test": float(np.abs(rec_chk["tau"] - old["tau"][:2]).max()),
             "q_max_abs_diff_vs_old_test": float(np.abs(rec_chk["q"] - old["q"][:2]).max())}
    prev = {}
    for role, sd in ROLE_SEEDS.items():
        for i, r in enumerate(sampler_refs(sim, sd, ROLE_SIZES[role])):
            prev[f"{role}:{i}"] = r
    e38_refs = sampler_refs(sim, E38_TRAJ_SEED, E38_N)
    for i, r in enumerate(e38_refs):
        prev[f"e38_test:{i}"] = r
    e38_audit = json.load(open(os.path.join(OUT_E38, "sim", "e38_sim_traj_audit.json")))
    e38_hash_match = [ref_hash(r) for r in e38_refs] == e38_audit["new_param_sha256"]
    for i, r in enumerate(sampler_refs(sim, E39CL_REF_SEED, E39CL_N)):
        prev[f"e39cl_closed:{i}"] = r
    prev_param = {k: ref_hash(r) for k, r in prev.items()}
    prev_path = {k: path_hash(r) for k, r in prev.items()}
    refs, rec = gen(sim, E39_TRAJ_SEED, N_E39_TRAJ)
    new_param = [ref_hash(r) for r in refs]
    new_path = [path_hash(r) for r in refs]
    dup_param = sorted(set(new_param) & set(prev_param.values()))
    dup_path = sorted(set(new_path) & set(prev_path.values()))
    dup_within = len(set(new_param)) != len(new_param)
    mind = min(float(np.abs(r["q"] - q["q"]).max()) for r in refs for q in prev.values())
    np.savez_compressed(os.path.join(DATA_SIM_E39, "test_N.npz"), **rec)
    simP = PandaSim(args.xml_dir, PAYLOAD_KG)
    recsP = [simP.rollout_teacher(r, KP_TEACHER, KD_TEACHER) for r in refs]
    recP = {k: np.stack([r[k] for r in recsP]) for k in ["q", "qd", "qdd", "tau", "tau_req", "id_check", "ncon"]}
    recP["ref_q"] = rec["ref_q"]; recP["ref_qd"] = rec["ref_qd"]; recP["ref_qdd"] = rec["ref_qdd"]
    np.savez_compressed(os.path.join(DATA_SIM_E39, "test_P1.npz"), **recP)
    for f in ("train_N.npz", "dev_N.npz", "cal_N.npz", "cal_P1.npz"):
        dst = os.path.join(DATA_SIM_E39, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(os.path.join(DATA_SIM_OLD, f)), dst)
    audit = {"traj_seed": E39_TRAJ_SEED, "n_traj": N_E39_TRAJ, "new_param_sha256": new_param, "new_path_sha256": new_path,
             "n_previous_references_checked": len(prev),
             "previous_sources": {"roles": ROLE_SEEDS, "e38_test_seed": E38_TRAJ_SEED, "e39cl_ref_seed": E39CL_REF_SEED},
             "e38_regenerated_hashes_match_e38_audit": bool(e38_hash_match),
             "duplicates_param": dup_param, "duplicates_path": dup_path, "duplicates_within_new": bool(dup_within),
             "min_sup_norm_distance_new_vs_previous_q": mind,
             "id_identity_max_N": float(rec["id_check"].max()), "id_identity_max_P1": float(recP["id_check"].max()),
             "contact_steps_N": int((rec["ncon"] > 0).sum()), "contact_steps_P1": int((recP["ncon"] > 0).sum()),
             "generator_reproduction_old_test": repro, "shape_q": list(rec["q"].shape), "wall_s": time.time() - t0}
    json.dump(audit, open(os.path.join(DATA_SIM_E39, "e39_sim_traj_audit.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in audit.items() if k not in ("new_param_sha256", "new_path_sha256")}, indent=1))


if __name__ == "__main__":
    main()
