"""Format adapter for the E38 hold-out data (test inputs only; no fitting or evaluation code).

E38 conventions (code/e38_data.py, prereg/e38_lock.md):
  * sim: the new 40 test trajectories (and the new test_P1 on the payload plant) come from
    e38_data.load_platform_e38('sim') (data_sim_e38: train/dev/cal/cal_P1 are symlinks to the frozen old files, so the
    standardization is unchanged); test noise seed 70101.
  * sarcos: the official 4,449 test rows; noise seeds 70201..70210.
  * condition noise of the test role: e38_data.apply_condition_e38(platform, X, 'test', cond, seed)
    (stream default_rng([seed, round(rho*1e4), kind]); O1 on q,qd (sim) / all 21 (sarcos), O1qqd on q,qd).
  * paired-noise conditions of E34 (one standard-normal array shared by all paired conditions):
    xi = e38_data.xi_test(platform, seed, shape) = default_rng([seed, 99999]).standard_normal(shape), applied as
    rho * xi * mask exactly as the original paired conditions (e34_common.add_noise).
Calibration roles are never touched here (the locked calibration of E34-E36 is read from the *_locked.npz files).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import e34_common as K  # noqa: E402
from e38_data import (load_platform_e38, apply_condition_e38, xi_test, SIM_NOISE_SEED,  # noqa: E402
                      SARCOS_NOISE_SEEDS)

_CACHE = {}


def test_role(platform, role="test"):
    """Clean standardized test inputs X0 (float32), labels Y (float64) and unit ids (sim: trajectory;
    sarcos: 100-row blocks) of the E38 test role."""
    if platform not in _CACHE:
        _CACHE[platform] = load_platform_e38(platform)[0]
    D = _CACHE[platform]
    X0 = np.asarray(D["X"][role], np.float32)
    Y = D["Y"][role].astype(np.float64)
    if platform == "sim":
        sub = np.asarray(D["groups"][role]).astype(np.int64)
    else:
        sub = K.blocks_sub(len(X0))
    return X0, Y, sub


def noise_seeds(platform):
    return [SIM_NOISE_SEED] if platform == "sim" else list(SARCOS_NOISE_SEEDS)


def noisy_test(platform, X0, spec, seed, groups=None):
    """spec: {'kind': 'orig', 'cond': 'O1:0.7' | 'O1qqd:0.5' | 'N'} or {'kind': 'paired', 'rho': r, 'n_ch': 14|21}."""
    if spec["kind"] == "paired":
        xi = xi_test(platform, seed, X0.shape)
        return K.add_noise(X0, spec["rho"], xi, K.channel_mask(spec["n_ch"]))
    if spec["cond"] == "N":
        return np.asarray(X0, np.float32)
    return np.asarray(apply_condition_e38(platform, X0, "test", spec["cond"], seed, groups), np.float32)
