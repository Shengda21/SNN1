"""E39-A task 2/3 analysis (exploratory): summaries, Kaplan-Meier curves, RMST and paired differences
of the decoupled-loop admittance runs of e39cl_closedloop.py.

python e39cl_analyze.py <parts_dir> <prefix>        prefix = dev | ho
Reads <parts_dir>/e39cl_<prefix>_*.csv and writes results/sim/e39cl_<prefix>_{episodes,summary,paired,km}.csv
(dev also e39cl_dev_checks.json: replay agreement with results/sim/e28_episodes.csv and the pilot criterion).

Events (time = (step + 1) x 0.01 s, censored at 10 s):
  failure    fail_step >= 0 (E28 rule: any joint |q - q_r| > 0.5 rad or a non-finite state)
  composite  first step with drift D(k) = max_j |q_r,j - q_0,j| > 0.5 rad, or failure, whichever first
Rates: fail_rate; composite_rate_e28 = failed or drift_final_max > 0.5 (E28 / V3 definition);
composite_rate_ever = failed or D(k) > 0.5 at any valid step.
Paired differences: candidate minus D-S:W-Q5, per (seed, episode), two-level cluster bootstrap with shared
indices (10,000 resamples, seed 3901); per-seed means and the number of seeds in which a > b.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e39cl_stats as St  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "sim")
REF = "D-S:W-Q5"
ATT = ["D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5"]
NE = 30


def add_events(D):
    D = D.copy()
    D["t_fail"], D["ev_fail"] = St.event_time(D.fail_step.values)
    cs = D.drift_cross_step.values; fs = D.fail_step.values
    comp_step = np.where((cs >= 0) & (fs >= 0), np.minimum(cs, fs), np.where(cs >= 0, cs, fs))
    D["t_comp"], D["ev_comp"] = St.event_time(comp_step)
    D["comp_e28"] = D.failed.values | (D.drift_final_max.values > 0.5)
    D["comp_ever"] = D.ev_comp.values
    return D


def mat(s, col):
    s = s.sort_values(["seed", "episode"])
    return s[col].values.astype(float).reshape(-1, NE)


def summarize(D, prefix):
    rows, prs, kms = [], [], []
    grid = np.round(np.arange(0, 1001) * St.TS, 2)
    for st, S in D.groupby("setting", sort=False):
        seeds = sorted(S[S.seed >= 0].seed.unique())
        idx_se = St.boot_indices(len(seeds), NE); idx_e = St.boot_indices(1, NE)
        meta = S.iloc[0]
        for cand, s in S.groupby("candidate", sort=False):
            idx = idx_e if (s.seed < 0).all() else idx_se
            r = {"setting": st, "filter_hz": meta.filter_hz, "c_bd": meta.c_bd, "fb": meta.fb, "candidate": cand,
                 "n": len(s), "n_seeds": int(s.seed.nunique()), "n_fail": int(s.ev_fail.sum()), "fail_rate": float(s.ev_fail.mean()),
                 "n_composite_e28": int(s.comp_e28.sum()), "composite_rate_e28": float(s.comp_e28.mean()),
                 "n_composite_ever": int(s.comp_ever.sum()), "composite_rate_ever": float(s.comp_ever.mean()),
                 "n_fail_before_2s": int((s.ev_fail & (s.t_fail <= 2.0)).sum()), "limit_hit_rate": float(s.limit_hit.mean())}
            for key, col in [("rmst_fail", "t_fail"), ("rmst_comp", "t_comp"), ("drift_final_max", "drift_final_max"),
                             ("early_rate", "early_rate"), ("trk_rmse", "trk_rmse"), ("tau_hat5_rms", "tau_hat5_rms")]:
                m = mat(s, col)
                if col.startswith("t_"):
                    m = np.minimum(m, St.T_MAX)
                mean, lo, hi, ps = St.boot_mean(m, idx)
                r[key] = mean; r[key + "_lo"] = lo; r[key + "_hi"] = hi; r[key + "_per_seed"] = str(np.round(ps, 6).tolist())
            r["D_2s_alive_mean"] = float(s["D_2s"].mean()); r["n_alive_2s"] = int(s["D_2s"].notna().sum())
            r["drift_final_max_survivors"] = float(s.drift_final_max[~s.failed].mean()) if (~s.failed).any() else np.nan
            rows.append(r)
            for ev in ["fail", "comp"]:
                Sv, nr, nev = St.km_curve(s[f"t_{ev}"].values, s[f"ev_{ev}"].values, grid)
                for g, sv, a, b in zip(grid[::10], Sv[::10], nr[::10], nev[::10]):
                    kms.append({"setting": st, "candidate": cand, "event": {"fail": "failure", "comp": "drift>0.5_or_failure"}[ev],
                                "t_s": g, "S": sv, "n_at_risk": int(a), "n_events": int(b)})
        b = S[S.candidate == REF]
        if len(b) == 0:
            continue
        for cand in [c for c in S.candidate.unique() if c != REF and not c.startswith(("oracle", "ID-exact"))]:
            a = S[S.candidate == cand]
            for metric, col in [("drift_final_max", "drift_final_max"), ("rmst_comp", "t_comp"), ("rmst_fail", "t_fail"),
                                ("early_rate", "early_rate"), ("failed", "ev_fail"), ("composite_e28", "comp_e28"),
                                ("tau_hat5_rms", "tau_hat5_rms")]:
                ma, mb = mat(a, col), mat(b, col)
                if col.startswith("t_"):
                    ma, mb = np.minimum(ma, St.T_MAX), np.minimum(mb, St.T_MAX)
                dm = ma - mb
                m, lo, hi, ps = St.boot_mean(dm, idx_se)
                ps = np.array(ps)
                prs.append({"setting": st, "filter_hz": meta.filter_hz, "c_bd": meta.c_bd, "fb": meta.fb, "a": cand, "b": REF,
                            "metric": metric, "diff": m, "ci_lo": lo, "ci_hi": hi, "per_seed": str(np.round(ps, 6).tolist()),
                            "seeds_a_larger": int((ps > 0).sum()), "seeds_a_smaller": int((ps < 0).sum()), "n_seeds": len(ps),
                            "attenuating": cand in ATT, "n_boot": St.N_BOOT, "boot_seed": St.BOOT_SEED})
    R, P, K = pd.DataFrame(rows), pd.DataFrame(prs), pd.DataFrame(kms)
    R.to_csv(os.path.join(RES, f"e39cl_{prefix}_summary.csv"), index=False)
    P.to_csv(os.path.join(RES, f"e39cl_{prefix}_paired.csv"), index=False)
    K.to_csv(os.path.join(RES, f"e39cl_{prefix}_km.csv"), index=False)
    return R, P


def checks(D):
    """Replay agreement with E28 (F0_c20 = main, TF_c20 = true-state diagnostic, F0_c50 = c=50) and pilot criterion."""
    E = pd.read_csv(os.path.join(RES, "e28_episodes.csv"))
    F = E[(E.cond == "O1M") & (E.episode_type == "free")]
    mp = {"F0_c20": (20.0, ""), "TF_c20": (20.0, "@true-fb"), "F0_c50": (50.0, "")}
    out = {"replay": []}
    for st, (c, suf) in mp.items():
        for cand in D[D.setting == st].candidate.unique():
            a = F[(F.c_bd == c) & (F.candidate == cand + suf)].sort_values(["seed", "episode"])
            b = D[(D.setting == st) & (D.candidate == cand)].sort_values(["seed", "episode"])
            a = a[a.seed.isin(b.seed.unique())]
            if len(a) == 0:
                continue
            assert len(a) == len(b) and (a.seed.values == b.seed.values).all() and (a.episode.values == b.episode.values).all()
            rec = {"setting": st, "candidate": cand, "n": len(b),
                   "same_fail_step_frac": float((a.fail_step.values == b.fail_step.values).mean()),
                   "max_abs_diff_drift_final_max": float(np.abs(a.drift_final_max.values - b.drift_final_max.values).max()),
                   "e28_fail_rate": float(a.failed.mean()), "replay_fail_rate": float(b.failed.mean()),
                   "e28_drift_mean": float(a.drift_final_max.mean()), "replay_drift_mean": float(b.drift_final_max.mean())}
            if "w" in b.columns and b.w.notna().any():
                rec["weights_equal"] = bool(all(json.loads(x) == json.loads(y) for x, y in
                                                zip(a.drop_duplicates("seed").w, b.drop_duplicates("seed").w)))
            out["replay"].append(rec)
    # pilot criterion: ID-exact composite (E28 definition) F15/F25 vs F0 at each c, exact one-sided McNemar
    idd = D[D.candidate == "ID-exact"]
    pil = []
    for c in sorted(idd.c_bd.unique()):
        base = idd[(idd.setting == f"F0_c{int(c)}")].sort_values("episode")
        for f in [15, 25]:
            t = idd[idd.setting == f"F{f}_c{int(c)}"].sort_values("episode")
            if len(base) == 0 or len(t) == 0:
                continue
            p, n10, n01 = St.mcnemar_one_sided(base.comp_e28.values, t.comp_e28.values)
            pil.append({"c_bd": c, "filter_hz": f, "base_fail": int(base.failed.sum()), "filt_fail": int(t.failed.sum()),
                        "base_comp_e28": int(base.comp_e28.sum()), "filt_comp_e28": int(t.comp_e28.sum()),
                        "base_drift_mean": float(base.drift_final_max.mean()), "filt_drift_mean": float(t.drift_final_max.mean()),
                        "mcnemar_n10": n10, "mcnemar_n01": n01, "p_one_sided": p,
                        "pass": bool(p < 0.05 and t.failed.sum() <= base.failed.sum())})
    out["pilot_ID_exact"] = pil
    return out


def main():
    parts, prefix = sys.argv[1], sys.argv[2]
    fs = sorted(f for f in glob.glob(os.path.join(parts, f"e39cl_{prefix}_*.csv")) if not f.endswith(("_meta.json",)))
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D = add_events(D)
    D.to_csv(os.path.join(RES, f"e39cl_{prefix}_episodes.csv"), index=False)
    R, P = summarize(D, prefix)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["setting", "candidate", "n", "n_fail", "fail_rate", "composite_rate_e28", "composite_rate_ever", "rmst_fail", "rmst_comp",
            "drift_final_max", "drift_final_max_lo", "drift_final_max_hi", "early_rate"]
    print(R[cols].round(4).to_string())
    print(P[P.metric.isin(["drift_final_max", "rmst_comp", "rmst_fail", "early_rate"])][
        ["setting", "a", "metric", "diff", "ci_lo", "ci_hi", "seeds_a_larger", "n_seeds"]].round(4).to_string())
    if prefix == "dev":
        ck = checks(D)
        json.dump(ck, open(os.path.join(RES, "e39cl_dev_checks.json"), "w"), indent=1)
        print(json.dumps(ck, indent=1))


if __name__ == "__main__":
    main()
