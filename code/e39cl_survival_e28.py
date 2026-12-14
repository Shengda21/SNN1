"""E39-A task 1 (exploratory, no new simulation): survival analysis of the E28 free episodes.

Input  results/sim/e28_episodes.csv (cond O1M, episode_type free) in three settings:
  main  c_bd = 20, candidates without '@true-fb' (shared noisy feedback; the H11 setting)
  tfb   c_bd = 20, '@true-fb' candidates (true-state feedback diagnostic)
  c50   c_bd = 50 (shared noisy feedback)
Event = first failure (fail_step >= 0, time (fail_step + 1) x 0.01 s), administrative censoring at 10 s.
The per-step drift is not stored in e28_episodes.csv, so the composite event (first drift > 0.5 rad or
failure) and the early-window drift rate come from the step-logged replay of e39cl_closedloop.py
(e39cl_analyze.py, settings F0_c20 / TF_c20 / F0_c50).
Outputs: results/sim/e39cl_e28_survival.csv, e39cl_e28_km.csv, e39cl_e28_paired.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e39cl_stats as St  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "sim")
REF = "D-S:W-Q5"
ATT = ["D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5"]
FOCUS = ["ID-exact", "oracle", "B-N", REF] + ATT


def main():
    E = pd.read_csv(os.path.join(RES, "e28_episodes.csv"))
    F = E[(E.cond == "O1M") & (E.episode_type == "free")].copy()
    F["tfb"] = F.candidate.str.endswith("@true-fb")
    F["base"] = F.candidate.str.replace("@true-fb", "", regex=False)
    sets = {"main_c20_shared": F[(F.c_bd == 20) & ~F.tfb], "diag_c20_truefb": F[(F.c_bd == 20) & F.tfb],
            "diag_c50_shared": F[(F.c_bd == 50) & ~F.tfb]}
    grid = np.round(np.arange(0, 1001) * St.TS, 2)
    rows, kms, prs = [], [], []
    for sname, S in sets.items():
        seeds = sorted(S[S.seed >= 0].seed.unique()); ne = 30
        idx_se = St.boot_indices(len(seeds), ne)
        idx_e = St.boot_indices(1, ne)
        for cand in sorted(S.base.unique()):
            s = S[S.base == cand].sort_values(["seed", "episode"])
            t, ev = St.event_time(s.fail_step.values)
            comp = (s.failed.values) | (s.drift_final_max.values > 0.5)
            free_seed = (s.seed < 0).all()
            mat_t = np.minimum(t, St.T_MAX).reshape(-1, ne)
            mat_d = s.drift_final_max.values.reshape(-1, ne)
            idx = idx_e if free_seed else idx_se
            r_t = St.boot_mean(mat_t, idx); r_d = St.boot_mean(mat_d, idx)
            surv = ~s.failed.values
            rows.append({"setting": sname, "candidate": cand, "n": len(s), "n_fail": int(ev.sum()),
                         "fail_rate": float(ev.mean()), "n_composite_e28": int(comp.sum()), "composite_rate_e28": float(comp.mean()),
                         "n_drift_ever_gt_0p5_or_fail": int(((s.drift_max.values > 0.5) | s.failed.values).sum()),
                         "rmst_fail_s": r_t[0], "rmst_fail_lo": r_t[1], "rmst_fail_hi": r_t[2],
                         "rmst_fail_per_seed": str(np.round(r_t[3], 6).tolist()),
                         "median_fail_time_s_among_failed": float(np.median(t[ev])) if ev.any() else np.nan,
                         "fail_time_p10_s": float(np.percentile(t[ev], 10)) if ev.any() else np.nan,
                         "n_fail_before_2s": int((ev & (t <= 2.0)).sum()),
                         "drift_final_max_mean": r_d[0], "drift_final_max_lo": r_d[1], "drift_final_max_hi": r_d[2],
                         "drift_final_max_survivors_mean": float(s.drift_final_max.values[surv].mean()) if surv.any() else np.nan,
                         "n_survivors": int(surv.sum())})
            S_, nr, nev = St.km_curve(t, ev, grid)
            for g, sv, a, b in zip(grid[::10], S_[::10], nr[::10], nev[::10]):
                kms.append({"setting": sname, "candidate": cand, "event": "failure", "t_s": g, "S": sv, "n_at_risk": int(a), "n_events": int(b)})
        # paired differences against D-S (seed x episode)
        b = S[S.base == REF].sort_values(["seed", "episode"])
        tb, _ = St.event_time(b.fail_step.values)
        for cand in [c for c in sorted(S.base.unique()) if c != REF and not c.startswith(("oracle", "ID-exact"))]:
            a = S[S.base == cand].sort_values(["seed", "episode"])
            if len(a) != len(b) or not (a.seed.values == b.seed.values).all() or not (a.episode.values == b.episode.values).all():
                continue
            ta, _ = St.event_time(a.fail_step.values)
            for metric, va, vb in [("rmst_fail_s", np.minimum(ta, 10), np.minimum(tb, 10)),
                                   ("drift_final_max", a.drift_final_max.values, b.drift_final_max.values),
                                   ("failed", a.failed.values.astype(float), b.failed.values.astype(float))]:
                dm = (va - vb).reshape(-1, ne)
                m, lo, hi, ps = St.boot_mean(dm, idx_se)
                prs.append({"setting": sname, "a": cand, "b": REF, "metric": metric, "diff": m, "ci_lo": lo, "ci_hi": hi,
                            "per_seed": str(np.round(ps, 6).tolist()), "seeds_a_larger": int((np.array(ps) > 0).sum()),
                            "seeds_a_smaller": int((np.array(ps) < 0).sum()), "n_seeds": dm.shape[0], "n_boot": St.N_BOOT,
                            "boot_seed": St.BOOT_SEED, "attenuating": cand in ATT})
    R = pd.DataFrame(rows); K = pd.DataFrame(kms); P = pd.DataFrame(prs)
    R.to_csv(os.path.join(RES, "e39cl_e28_survival.csv"), index=False)
    K.to_csv(os.path.join(RES, "e39cl_e28_km.csv"), index=False)
    P.to_csv(os.path.join(RES, "e39cl_e28_paired.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(R[R.candidate.isin(FOCUS)][["setting", "candidate", "n", "n_fail", "fail_rate", "composite_rate_e28", "rmst_fail_s",
                                       "rmst_fail_lo", "rmst_fail_hi", "median_fail_time_s_among_failed", "n_fail_before_2s",
                                       "drift_final_max_mean", "drift_final_max_survivors_mean", "n_survivors"]].round(4).to_string())
    print(P[P.a.isin(FOCUS)][["setting", "a", "metric", "diff", "ci_lo", "ci_hi", "per_seed", "seeds_a_larger"]].round(4).to_string())


if __name__ == "__main__":
    main()
