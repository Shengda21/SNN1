"""E38 shared definitions: fresh seeds, loaders and noise operators for the independent re-validation data.

Seeds (all new; none is used by any earlier code, see prereg/e38_lock.md for the audited list):
  SIM_TRAJ_SEED     70001   40 new Panda test references (sim.panda_env.sample_reference, same sampler as the
                            100/200/300/400/500 role seeds of sim/gen_data.py)
  SIM_NOISE_SEED    70101   test-noise stream of the new simulation test set
  SARCOS_NOISE_SEEDS 70201..70210   ten noise realizations on the fixed official SARCOS test rows
Noise streams are numpy SeedSequence lists [seed, rho*1e4, kind], so they cannot coincide with any scalar seed
used by sim/data.py or sarcos/data.py (role * 1000 + rho * 1e4 + 7 * [kind]).

Roles are unchanged except that sim role 'test' / 'test_P1' point at the NEW trajectories
(data_sim_e38/: train, dev, cal, cal_P1 are symlinks to the frozen old files, so the standardization fitted on the old
training set, the locked calibration records and every old noise stream of the calibration roles are untouched).
apply_condition_e38 replaces ONLY the test-role noise.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SIM_TRAJ_SEED = 70001
SIM_NOISE_SEED = 70101
SARCOS_NOISE_SEEDS = list(range(70201, 70211))
N_SIM_TRAJ = 40
DATA_SIM_OLD = os.path.join(HERE, "..", "data_sim")
DATA_SIM_E38 = os.path.join(HERE, "..", "data_sim_e38")
DATA_SARCOS = os.path.join(HERE, "..")
OUT_E38 = os.path.join(HERE, "..", "data_e38")
Q_QD = list(range(14))


def load_platform_e38(platform):
    """Same interface as run_train.load_platform: (D, old apply_condition). On sim the test roles are new."""
    if platform == "sim":
        from sim.data import load_sim, apply_condition
        return load_sim(DATA_SIM_E38), apply_condition
    from sarcos.data import load_sarcos, apply_condition
    return load_sarcos(DATA_SARCOS, None), apply_condition


def _rho_int(rho):
    return int(round(float(rho) * 10000))


def noise_e38(platform, X, cond, noise_seed, groups=None):
    """Additive noise (float32, standardized units) of condition `cond` on the new TEST role.
    sim: 'O1:<rho>' iid on q, qd (14 channels); 'O2B:<rho>' per-trajectory constant bias on q, qd (needs groups).
    sarcos: 'O1:<rho>' on all 21 channels; 'O1qqd:<rho>' on q, qd only."""
    if cond == "N":
        return np.zeros_like(X)
    kind, rho = cond.split(":")
    rho = float(rho)
    code = 1 if kind in ("O2B", "O1qqd") else 0
    rng = np.random.default_rng([int(noise_seed), _rho_int(rho), code])
    mask = np.zeros(X.shape[1], np.float32)
    if platform == "sim" or kind == "O1qqd":
        mask[Q_QD] = 1
    else:
        mask[:] = 1
    if platform == "sim" and kind == "O2B":
        g = np.asarray(groups)
        nb = rng.standard_normal((g.max() + 1, X.shape[1])).astype(np.float32) * rho * mask
        return nb[g]
    return rng.standard_normal(X.shape).astype(np.float32) * rho * mask


def apply_condition_e38(platform, X, role, cond, noise_seed, groups=None):
    """Noisy standardized inputs. Test roles get the new streams; any other role must keep using the original
    apply_condition (locked calibration)."""
    if role not in ("test", "test_P1"):
        raise ValueError("apply_condition_e38 is for the test role only; use the original apply_condition elsewhere")
    if cond == "N":
        return X
    if role == "test_P1":
        return None
    return X + noise_e38(platform, X, cond, noise_seed, groups)


def xi_test(platform, noise_seed, shape):
    """Paired-noise (E21 'grid' source) standard-normal array for the new test role, independent of rho."""
    return np.random.default_rng([int(noise_seed), 99999]).standard_normal(shape)


def wiener(Sig, v):
    return Sig @ np.linalg.inv(Sig + np.diag(v))
