"""E19 summary: STE layer-placement ablation -> results/<platform>/e19_placement.csv (+ e19_members.csv).

$PY e19_summary.py --platform sim

Rows (seeds 0-2): all-window  = w16_tri_h0.25 (E16 protocol), steL1 / steL23 = w19 (E16 protocol),
all-STE = runs25 dm_ste (original protocol, reset not detached).  Per-member quantities come from the E15
tables (suffix _new / _w19 / none) through e15_width_summary.member_table (same definitions as the E15
summaries); columns are mean and seed sd (ddof = 1) over the three seeds.
beta_frac_toward_ste = (beta_window - beta_cfg) / (beta_window - beta_ste), computed on the means
(O1-M); same for r.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e15_width_summary import member_table, read  # noqa: E402

CONFIGS = [("all-window (w16_tri_h0.25)", "_new", r"^w16_tri_h0\.25_s[0-2]$", False),
           ("steL1 (L1 STE, L2-3 tri 0.25)", "_w19", r"^w19_steL1_s[0-2]$", False),
           ("steL23 (L1 tri 0.25, L2-3 STE)", "_w19", r"^w19_steL23_s[0-2]$", False),
           ("all-STE (dm_ste, orig. protocol)", "", r"^dm_ste_s[0-2]$", True)]
METRICS = ["nmse_N", "nmse_M", "nmse_H", "beta", "nu2", "r", "r_top5", "r_bottom5", "bottom_over_top", "W1_fro",
           "W1_stable_rank", "best_epoch", "relchg_fc1", "relchg_fc2", "relchg_fc3", "relchg_fc4", "relchg_fc5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--results", default="../results")
    args = ap.parse_args()
    plat = args.platform
    d = os.path.join(args.results, plat)
    frames = []
    for name, suf, pat, ref in CONFIGS:
        M = member_table(args.results, plat, suf, ref)
        M = M[M.member.str.match(pat)].copy()
        mem = read(os.path.join(d, f"e15_members{suf}.csv")).drop_duplicates("member").set_index("member")
        M["best_epoch"] = M.member.map(mem["best_epoch"])
        w = read(os.path.join(d, f"e15_weights{suf}.csv"))
        w = w[w.layer.isin(["fc1", "fc2", "fc3", "fc4", "fc5"])].pivot_table(index="member", columns="layer", values="rel_change")
        for l in ["fc1", "fc2", "fc3", "fc4", "fc5"]:
            M[f"relchg_{l}"] = M.member.map(w[l])
        M.insert(0, "config", name)
        frames.append(M)
    A = pd.concat(frames, ignore_index=True)
    A.to_csv(os.path.join(d, "e19_members.csv"), index=False)
    rows = []
    for name, _, _, _ in CONFIGS:
        g = A[A.config == name]
        rec = {"platform": plat, "config": name, "n_seeds": len(g), "seeds": ",".join(map(str, sorted(g.seed.astype(int))))}
        for m in METRICS:
            rec[f"{m}_mean"] = g[m].mean(); rec[f"{m}_sd"] = g[m].std(ddof=1)
        rows.append(rec)
    S = pd.DataFrame(rows)
    win, ste = S.iloc[0], S.iloc[3]
    for q in ("beta", "r", "nu2"):
        S[f"{q}_frac_toward_ste"] = (win[f"{q}_mean"] - S[f"{q}_mean"]) / (win[f"{q}_mean"] - ste[f"{q}_mean"])
    S.to_csv(os.path.join(d, "e19_placement.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["config", "n_seeds", "nmse_N_mean", "nmse_M_mean", "nmse_H_mean", "beta_mean", "beta_sd", "nu2_mean", "r_mean",
            "bottom_over_top_mean", "W1_fro_mean", "W1_stable_rank_mean", "best_epoch_mean", "beta_frac_toward_ste", "r_frac_toward_ste"]
    print(S[show].round(4).to_string())
    print(S[["config"] + [f"relchg_fc{i}_mean" for i in range(1, 6)]].round(3).to_string())
    print(A[["config", "member", "nmse_N", "nmse_M", "beta", "nu2", "r", "best_epoch"]].round(4).to_string())


if __name__ == "__main__":
    main()
