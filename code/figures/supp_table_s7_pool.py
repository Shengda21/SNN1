"""Supplementary table for S7.4: pools that add the noise-augmented network B-A to D-M or to D-S.

Reads   results/{sim,sarcos}/e21_pool_aug.csv   (written by code/e21_pool_aug.py; five seeds)
Writes  build/tables/s7_pool_aug.tex       (label tab:s7poolaug)
Prints  the numbers quoted in the text of S7.4.

One row = pool x weight space x condition. Columns: test nMSE (mean +- seed sd), mean weight of B-A, mean weight
of the null predictor (W1 only), paired difference to D-M alone on W1 and to B-A alone in the same space
(pool minus reference, negative = pool better; 95% cluster-bootstrap interval).

python code/figures/supp_table_s7_pool.py
"""
import math
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("SNN29_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "build" / "tables"
PNAME = {"sim": "Simulated arm", "sarcos": "SARCOS"}
CONDS = {"sim": ["N", "O1-L", "O1-M", "O1-H", "O2-B"], "sarcos": ["N", "O1-M", "O1-H"]}
POOLS = ["D-M+B-A", "D-S+B-A"]
SPACES = ["W0", "W1"]


def num(x, d=4, sign=False):
    if x is None or not math.isfinite(float(x)):
        return "--"
    x = float(x)
    if round(abs(x), d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if sign and x == 0:
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def diff(r, stem):
    return f"{num(r[stem], 4, True)} [{num(r[stem + '_lo'], 4, True)}, {num(r[stem + '_hi'], 4, True)}]"


def pretty_pool(p):
    return p.replace("+", " + ")


def main():
    body, facts = [], {}
    for pi, plat in enumerate(("sim", "sarcos")):
        df = pd.read_csv(ROOT / "results" / plat / "e21_pool_aug.csv")
        assert (df["n_seeds"] == 5).all()
        body.append(r"\multicolumn{8}{l}{\emph{" + PNAME[plat] + r"}} \\")
        for qi, pool in enumerate(POOLS):
            for si, sp in enumerate(SPACES):
                for ci, c in enumerate(CONDS[plat]):
                    sub = df[(df["pool"] == pool) & (df["space"] == sp) & (df["cond"] == c)]
                    assert len(sub) == 1, (plat, pool, sp, c)
                    r = sub.iloc[0]
                    facts[(plat, pool, sp, c)] = r
                    null = num(r["null_weight_mean"], 3) if sp == "W1" else "--"
                    body.append(" & ".join([
                        pretty_pool(pool) if (si == 0 and ci == 0) else "", sp if ci == 0 else "", c,
                        f"{num(r['nmse_mean'])}$\\pm${num(r['seed_sd'])}", num(r["w_ba_mean"], 3), null,
                        diff(r, "diff_DM_W1"), diff(r, "diff_BA_same")]) + r" \\")
                if not (si == len(SPACES) - 1):
                    body.append(r"\cmidrule{2-8}")
            if qi < len(POOLS) - 1:
                body.append(r"\cmidrule{1-8}")
        if pi == 0:
            body.append(r"\midrule")
    cap = (r"Pools of a clean dictionary and the noise-augmented network B-A (five seeds): test nMSE, mean weight of B-A and of the null predictor, "
           r"and paired difference of the pool to D-M on W1 and to B-A in the same space (pool minus reference; 95\% cluster-bootstrap interval).")
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{cap}}}", r"\label{tab:s7poolaug}", r"\scriptsize",
             r"\setlength{\tabcolsep}{3.5pt}", r"\renewcommand{\arraystretch}{0.92}", r"\begin{tabular}{lllcccll}", r"\toprule",
             r"Pool & Space & Cond. & nMSE & $w_{\mathrm{B\text{-}A}}$ & $w_0$ & $\Delta$ to D-M (W1) & $\Delta$ to B-A (same space) \\", r"\midrule"]
    lines += body + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s7_pool_aug.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "s7_pool_aug.tex")

    for plat in ("sim", "sarcos"):
        for pool in POOLS:
            for c in CONDS[plat]:
                a, b = facts[(plat, pool, "W1", c)], facts[(plat, pool, "W0", c)]
                print(f"[{plat}] {pool} {c}: W1 {a['nmse_mean']:.4f} (sd {a['seed_sd']:.4f}) wBA {a['w_ba_mean']:.3f} w0 {a['null_weight_mean']:.3f} "
                      f"dDM {a['diff_DM_W1']:+.4f} dBA {a['diff_BA_same']:+.4f} | W0 {b['nmse_mean']:.4f} (sd {b['seed_sd']:.4f}) wBA {b['w_ba_mean']:.3f}")


if __name__ == "__main__":
    main()
