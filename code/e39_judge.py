"""E39: apply the locked decision rules of prereg/e39_lock.md (section 5) to the outputs of one test set.

python e39_judge.py --res ../results/sim --tag e39      (also runs on --tag orig / e38 for the development record)
Reads e39_lf_<tag>_summary.csv, e39_front_<tag>_e34.csv / _e31.csv / _e32.csv and e39_spec_<tag>.csv
(e39_spec_dev_<tag>.csv for orig / e38); writes e39_judgement_<tag>.csv. No statistic is recomputed here.
"""
import argparse
import os

import numpy as np
import pandas as pd


def row(S, **kw):
    m = np.ones(len(S), bool)
    for k, v in kw.items():
        m &= (S[k] == v).values
    r = S[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    t = a.tag
    out = []

    def add(rule, item, ok, value, detail, primary):
        out.append({"test": t, "rule": rule, "item": item, "primary": primary, "pass": bool(ok), "value": value,
                    "detail": detail})

    # ---------------- C: time-difference variance estimator
    LF = pd.read_csv(os.path.join(a.res, f"e39_lf_{t}_summary.csv"))
    c1 = []
    for d in ("D-S", "D-M"):
        s21 = row(LF, target="P1", dict=d, rule="W1", design="cross_mean", stat="S2d-S1")
        dd = row(LF, target="P1", dict=d, rule="W1", design="cross_mean", stat="S2d-S2")
        s01 = row(LF, target="P1", dict=d, rule="W1", design="cross_mean", stat="S0-S1")
        inc0 = s21.ci_lo <= 0 <= s21.ci_hi
        lower = dd.ci_hi < 0
        ok = inc0 or lower
        c1.append(ok)
        add("C-1", f"P1 S2d-S1 {d}", ok, s21.point,
            f"S2d-S1 {s21.point:.6f} [{s21.ci_lo:.6f},{s21.ci_hi:.6f}] contains0={inc0}; S2d-S2 {dd.point:.6f} "
            f"[{dd.ci_lo:.6f},{dd.ci_hi:.6f}] below0={lower}", True)
        ok_b = s21.point <= s01.point + 0.0005
        add("C-1b", f"P1 no harm beyond S0 {d}", ok_b, s21.point - s01.point,
            f"S2d-S1 {s21.point:.6f} vs S0-S1 {s01.point:.6f} (+0.0005 allowance)", False)
    add("C-1", "P1 both dictionaries", all(c1), np.nan, "pass if both D-S and D-M pass", True)
    F34 = pd.read_csv(os.path.join(a.res, f"e39_front_{t}_e34.csv"))
    c2 = []
    for d in ("D-S", "D-M"):
        x = row(F34, cond="orig_O1_0.70", stat="risk_diff", dict=d, rule="W1", front="full_diff", front_ref="full")
        y = row(F34, cond="orig_O1_0.70", stat="risk_diff", dict=d, rule="W1", front="full_diff", front_ref="oracle")
        z = row(F34, cond="orig_O1_0.70", stat="risk_diff", dict=d, rule="W1", front="full", front_ref="oracle")
        ok = (x.ci_hi < 0) and (abs(y.point) < 0.001)
        c2.append(ok)
        add("C-2", f"O1-M W5 {d}", ok, y.point,
            f"full_diff-full {x.point:.6f} [{x.ci_lo:.6f},{x.ci_hi:.6f}]; full_diff-oracle {y.point:.6f} "
            f"[{y.ci_lo:.6f},{y.ci_hi:.6f}]; full-oracle {z.point:.6f} [{z.ci_lo:.6f},{z.ci_hi:.6f}]", True)
    add("C-2", "O1-M W5 both dictionaries", all(c2), np.nan, "pass if both D-S and D-M pass", True)
    for d in ("D-S", "D-M"):
        s = row(LF, target="O1-M", dict=d, rule="W1", design="cross_mean", stat="S2d-S1")
        add("C-3", f"O1-M S2d-S1 {d}", s.ci_lo <= 0 <= s.ci_hi, s.point,
            f"{s.point:.6f} [{s.ci_lo:.6f},{s.ci_hi:.6f}]", False)
    # ---------------- B: spectral crossing prediction
    fn = f"e39_spec_{t}.csv" if t == "e39" else f"e39_spec_dev_{t}.csv"
    SP = pd.read_csv(os.path.join(a.res, fn))
    b1 = []
    for pair in ("main", "W1_vs_W0", "W5_vs_W1"):
        for m in ("phys", "nmse"):
            r = row(SP, pair=pair, metric=m, level="pooled")
            es, ec = r.err_f_spec, r.err_f_cont
            ok = bool(np.isfinite(es) and np.isfinite(ec) and abs(es) < abs(ec))
            inside = bool(np.isfinite(r.f_measured) and r.pred_spec_boot_lo <= r.f_measured <= r.pred_spec_boot_hi)
            if pair == "main":
                b1.append(ok)
            add("B-1" if pair == "main" else "B-2", f"{pair} {m}", ok, es,
                f"measured {r.f_measured:.3f} [{r.meas_boot_lo:.3f},{r.meas_boot_hi:.3f}]; spec {r.pred_f_spec:.3f} "
                f"(err {es:+.3f}; boot [{r.pred_spec_boot_lo:.3f},{r.pred_spec_boot_hi:.3f}], measured inside={inside}); "
                f"cont {r.pred_f_cont:.3f} (err {ec:+.3f}); disc err {r.err_f_disc:+.3f}; emp err {r.err_f_emp:+.3f}",
                pair == "main")
    add("B-1", "main pair both metrics", all(b1), np.nan, "pass if |err_spec| < |err_cont| in phys and nmse", True)
    r = row(SP, pair="main", metric="phys", level="pooled")
    add("B-3", "main 5/40 Hz sign reversal (phys)", (r.diff_5_lo > 0) and (r.diff_40_hi < 0), r.diff_5,
        f"5 Hz {r.diff_5:+.4f} [{r.diff_5_lo:+.4f},{r.diff_5_hi:+.4f}] ({int(r.diff_5_seeds_pos)}/5 pos); 40 Hz "
        f"{r.diff_40:+.4f} [{r.diff_40_lo:+.4f},{r.diff_40_hi:+.4f}] ({int(r.diff_40_seeds_pos)}/5 pos)", False)
    # ---------------- E: arm with all 21 channels noisy
    F32 = pd.read_csv(os.path.join(a.res, f"e39_front_{t}_e32.csv"))
    F31 = pd.read_csv(os.path.join(a.res, f"e39_front_{t}_e31.csv"))
    for cond in ("pr21_0.50", "pr21_0.70"):
        s = row(F32, cond=cond, quantity="J_W1(STE)-J_W1(new_m0)")
        add("E-1", f"{cond} J1(STE)-J1(new_m0) > 0", s.ci_lo > 0, s.point,
            f"{s.point:.6f} [{s.ci_lo:.6f},{s.ci_hi:.6f}] seeds_pos {s.n_seeds_pos}", True)
        d1 = row(F31, cond=cond, quantity="Delta_W1")
        add("E-2", f"{cond} Delta_W1 > 0 (SARCOS-like residual gap)", d1.ci_lo > 0, d1.point,
            f"{d1.point:.6f} [{d1.ci_lo:.6f},{d1.ci_hi:.6f}]", False)
        dd = row(F34, cond=cond, stat="Delta_diff", rule="W1", front="diag", front_ref="full")
        df_ = row(F34, cond=cond, stat="Delta", rule="W1", front="full")
        add("E-3", f"{cond} Delta_diag-Delta_full > 0 and Delta_full CI contains 0", (dd.ci_lo > 0) and
            (df_.ci_lo <= 0 <= df_.ci_hi), dd.point,
            f"Delta_diag-Delta_full {dd.point:.6f} [{dd.ci_lo:.6f},{dd.ci_hi:.6f}]; Delta_full {df_.point:.6f} "
            f"[{df_.ci_lo:.6f},{df_.ci_hi:.6f}]", False)
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(a.res, f"e39_judgement_{t}.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
    print(O[["rule", "item", "primary", "pass", "value", "detail"]].to_string(index=False))


if __name__ == "__main__":
    main()
