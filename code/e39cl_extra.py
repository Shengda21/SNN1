"""E39-A exploratory add-on (NOT part of the locked analysis): drift difference against D-S restricted to the
(seed, episode) pairs in which both the candidate and D-S survive the 10 s (no failure), so that the
failure fill (drift >= 0.5) does not enter. Mean over valid pairs; interval by the same two-level cluster
bootstrap (10,000 resamples, seed 3901) with the ratio estimator sum(d * valid) / sum(valid) in each resample.

python e39cl_extra.py e28|dev|ho
  e28: results/sim/e28_episodes.csv (O1M free; settings main / true-fb / c50)
  dev, ho: results/sim/e39cl_<prefix>_episodes.csv
Output results/sim/e39cl_<prefix>_survivor_paired.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e39cl_stats as St  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "sim")
REF = "D-S:W-Q5"
CANDS = ["D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5", "B-N"]
NE = 30


def load(prefix):
    if prefix == "e28":
        E = pd.read_csv(os.path.join(RES, "e28_episodes.csv"))
        F = E[(E.cond == "O1M") & (E.episode_type == "free") & (E.seed >= 0)].copy()
        tfb = F.candidate.str.endswith("@true-fb")
        F["candidate"] = F.candidate.str.replace("@true-fb", "", regex=False)
        F["setting"] = np.where(tfb, "e28_c20_truefb", np.where(F.c_bd == 20, "e28_c20_shared", "e28_c50_shared"))
        return F
    D = pd.read_csv(os.path.join(RES, f"e39cl_{prefix}_episodes.csv"))
    return D[D.seed >= 0].copy()


def main():
    prefix = sys.argv[1]
    D = load(prefix)
    rows = []
    for st, S in D.groupby("setting", sort=False):
        b = S[S.candidate == REF].sort_values(["seed", "episode"])
        if len(b) == 0:
            continue
        idx = St.boot_indices(b.seed.nunique(), NE)
        si, ei = idx
        for cand in CANDS:
            a = S[S.candidate == cand].sort_values(["seed", "episode"])
            if len(a) != len(b):
                continue
            d = (a.drift_final_max.values - b.drift_final_max.values).reshape(-1, NE)
            v = ((~a.failed.values) & (~b.failed.values)).reshape(-1, NE).astype(float)
            dv = np.where(v > 0, d, 0.0)
            num = dv[si[:, :, None], ei[:, None, :]].sum((1, 2)); den = v[si[:, :, None], ei[:, None, :]].sum((1, 2))
            bm = num[den > 0] / den[den > 0]
            ps = [float(dv[s].sum() / v[s].sum()) if v[s].sum() > 0 else np.nan for s in range(d.shape[0])]
            rows.append({"setting": st, "a": cand, "b": REF, "metric": "drift_final_max_both_survive",
                         "diff": float(dv.sum() / v.sum()) if v.sum() > 0 else np.nan,
                         "ci_lo": float(np.percentile(bm, 2.5)) if len(bm) else np.nan,
                         "ci_hi": float(np.percentile(bm, 97.5)) if len(bm) else np.nan,
                         "n_pairs": int(v.sum()), "per_seed": str(np.round(ps, 6).tolist()),
                         "seeds_a_larger": int(np.nansum(np.array(ps) > 0)), "n_seeds": d.shape[0]})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, f"e39cl_{prefix}_survivor_paired.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.drop(columns=["b", "metric"]).round(4).to_string())


if __name__ == "__main__":
    main()
