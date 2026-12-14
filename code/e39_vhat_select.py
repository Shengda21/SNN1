"""E39 item C, step 1 (development data only): per-channel noise-variance estimates on the arm and the choice
of the difference order k. Inputs only (no labels, no model).

Roles and conditions (original calibration and original test roles; the E38/E39 roles are NOT read):
  clean     N (cal, test), P1 (cal_P1, test_P1)
  orig      O1-L 0.35, O1-M 0.7, O1-H 1.0 (sim.data.apply_condition, q/qd channels)
  paired    pr14_0.50, pr14_0.70, pr21_0.50, pr21_0.70 (e34_common.paired_xi of the role, channel mask)
  halves    O1-M and P1 calibration halves A (trajectories 0-49) / B (50-99) of E35
Estimators per channel: orig V = max(0, Var(x~) - Var_train(x)); diff_k (k = 1, 2, 3), e39_common.vhat_diff.
Truth: rho^2 on the perturbed channels, 0 elsewhere.

SELECTION RULE (written before running; development data only): score_k = max over every (role, condition,
channel) of the full-role rows above (cal and test roles; halves excluded) of |V_diff_k - V_true|; k* = argmin;
if two scores differ by less than 1e-3 the smaller k is taken. k* is written to results/sim/e39_k.json and frozen.

python e39_vhat_select.py --data_dir ../data_sim --res ../results/sim
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e34_common as K  # noqa: E402
import e39_common as E  # noqa: E402

KS = [1, 2, 3]


def role_inputs(D, apply_condition):
    out = []
    for role in ("cal", "test"):
        X = D["X"][role]; g = D["groups"][role]
        out.append(("N", role, X, g, np.zeros(21)))
        for rho in (0.35, 0.7, 1.0):
            out.append((f"orig_O1_{rho:.2f}", role, np.asarray(apply_condition(X, role, f"O1:{rho}"), np.float32), g,
                        rho ** 2 * K.channel_mask(14)))
        xi = K.paired_xi(role, len(X))
        for nch in (14, 21):
            for rho in (0.5, 0.7):
                out.append((f"pr{nch}_{rho:.2f}", role, K.add_noise(X, rho, xi, K.channel_mask(nch)), g,
                            rho ** 2 * K.channel_mask(nch)))
    for role in ("cal_P1", "test_P1"):
        out.append(("P1", role, D["X"][role], D["groups"][role], np.zeros(21)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--res", required=True)
    args = ap.parse_args()
    t0 = time.time()
    D, apply_condition = K.load_data("sim", args.data_dir)
    gtr = D["groups"]["train"]
    base = {k: E.diff_stat(D["X"]["train"], gtr, k) for k in KS}
    rows = []
    items = role_inputs(D, apply_condition)
    # E35 halves (O1-M calibration with the manuscript noise, cal_P1)
    for cond, role, X in (("orig_O1_0.70", "cal", np.asarray(apply_condition(D["X"]["cal"], "cal", "O1:0.7"), np.float32)),
                          ("P1", "cal_P1", D["X"]["cal_P1"])):
        g = np.asarray(D["groups"][role]); ids = np.unique(g); h = len(ids) // 2
        vt = 0.49 * K.channel_mask(14) if cond != "P1" else np.zeros(21)
        for H, sel in (("A", np.isin(g, ids[:h])), ("B", np.isin(g, ids[h:]))):
            items.append((cond, f"{role}:half{H}", X[sel], g[sel], vt))
    for cond, role, X, g, vt in items:
        est = {"orig": K.v_hat(X, D["v_train"])}
        for k in KS:
            est[f"diff{k}"] = E.vhat_diff(X, g, None, None, k, base=base[k])
            est[f"diff{k}_raw"] = E.diff_stat(X, g, k) - base[k]           # before truncation
        for j in range(21):
            r = {"cond": cond, "role": role, "channel": j, "block": ["q", "qd", "qdd"][j // 7], "v_true": vt[j],
                 "v_train": D["v_train"][j], "selection_set": ":half" not in role}
            for name, v in est.items():
                r[name] = v[j]
                if not name.endswith("_raw"):
                    r[f"err_{name}"] = v[j] - vt[j]
            for k in KS:
                r[f"train_diff{k}"] = base[k][j]
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(args.res, "e39_vhat_dev.csv"), index=False)
    sel = T[T.selection_set]
    scores = {k: float(sel[f"err_diff{k}"].abs().max()) for k in KS}
    score_orig = float(sel["err_orig"].abs().max())
    kmin = min(scores, key=scores.get)
    k_star = min(k for k in KS if scores[k] - scores[kmin] < 1e-3)
    # block summaries for the report
    blk = (T.assign(abs_orig=T.err_orig.abs(), **{f"abs_d{k}": T[f"err_diff{k}"].abs() for k in KS})
           .groupby(["cond", "role", "block"])[["v_true", "orig"] + [f"diff{k}" for k in KS]].mean().reset_index())
    blk.to_csv(os.path.join(args.res, "e39_vhat_dev_blocks.csv"), index=False)
    out = {"k": k_star, "scores_max_abs_err": scores, "score_orig_estimator": score_orig,
           "rule": "argmin_k max|V_diff_k - V_true| over cal+test roles of N, P1, orig O1 0.35/0.7/1.0, pr14/pr21 "
                   "0.5/0.7 (arm, original roles); ties < 1e-3 -> smaller k",
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "binom_2k_k": E.DIFF_GAIN,
           "train_diff_stat": {k: base[k].tolist() for k in KS}}
    json.dump(out, open(os.path.join(args.res, "e39_k.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(blk[blk.role.isin(["cal", "cal_P1"])].to_string())
    print(json.dumps({k: v for k, v in out.items() if k != "train_diff_stat"}, indent=1))
    print("E39_VHAT_DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
