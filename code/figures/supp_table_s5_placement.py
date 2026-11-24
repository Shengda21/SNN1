"""Supplementary table for S5.6: placement of the straight-through (STE) surrogate by layer.

Reads   results/{sim,sarcos}/e19_placement.csv   (written by code/e19_summary.py; mean and seed sd, n = 3)
Writes  build/tables/s5n_placement.tex      (label tab:s5placement)
Prints  the numbers quoted in the text of S5.6.

Rows are the four configurations (all window, STE in layer 1 only, STE in layers 2--3 only, STE in all layers),
in one panel per platform. Columns: signal gain beta and orthogonal-noise power ||nu||^2 at O1-M, nominal /
O1-M / O1-H nMSE, ||W_1||_F, stable rank of W_1, ratio of the response along the five lowest- to the five
highest-variance input directions, selected epoch. The all-STE row is the locked-protocol member (dm_ste).

python code/figures/supp_table_s5_placement.py
"""
import math
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("SNN29_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "build" / "tables"
PLATS = ("sim", "sarcos")
PNAME = {"sim": "Simulated arm", "sarcos": "SARCOS"}
ROWS = [("all-window", "All window"), ("steL1", "STE in layer 1 only"),
        ("steL23", "STE in layers 2--3 only"), ("all-STE", "STE in all layers")]
# (csv stem, decimals, header)
COLS = [("beta", 3, r"$\beta$"), ("nu2", 3, r"$\|\nu\|^2$"), ("nmse_N", 3, "nMSE N"), ("nmse_M", 3, "nMSE O1-M"),
        ("nmse_H", 3, "nMSE O1-H"), ("W1_fro", 1, r"$\|W_1\|_F$"), ("W1_stable_rank", 2, "Stable rank"),
        ("bottom_over_top", 2, "Low/high"), ("best_epoch", 0, "Epoch")]


def fmt(x, d):
    s = f"{x:.{d}f}"
    return s


def cell(row, stem, d):
    m, s = float(row[f"{stem}_mean"]), float(row[f"{stem}_sd"])
    return f"{fmt(m, d)}$\\pm${fmt(s, d)}"


def pick(df, key):
    sub = df[df["config"].str.startswith(key)]
    assert len(sub) == 1, (key, len(sub))
    return sub.iloc[0]


def main():
    body, facts = [], {}
    ncol = len(COLS) + 1
    for pi, plat in enumerate(PLATS):
        df = pd.read_csv(ROOT / "results" / plat / "e19_placement.csv")
        assert (df["n_seeds"] == 3).all()
        body.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{PNAME[plat]}}}}} \\")
        rec = {}
        for key, lab in ROWS:
            r = pick(df, key)
            rec[key] = r
            body.append(" & ".join([lab] + [cell(r, stem, d) for stem, d, _ in COLS]) + r" \\")
        if pi < len(PLATS) - 1:
            body.append(r"\midrule")
        w, s = rec["all-window"], rec["all-STE"]
        f = {"beta": {k: float(rec[k]["beta_mean"]) for k in rec}}
        for k in ("steL1", "steL23"):
            r = rec[k]
            f[k] = {
                "dbeta": float(w["beta_mean"] - r["beta_mean"]),
                "share_of_ste": float((w["beta_mean"] - r["beta_mean"]) / (w["beta_mean"] - s["beta_mean"])),
                "dir_share": float((w["bottom_over_top_mean"] - r["bottom_over_top_mean"])
                                   / (w["bottom_over_top_mean"] - s["bottom_over_top_mean"])),
                "W1_fro": float(r["W1_fro_mean"]), "best_epoch": float(r["best_epoch_mean"])}
        f["ste_dbeta"] = float(w["beta_mean"] - s["beta_mean"])
        facts[plat] = f

    cap = (r"STE placement by layer (three seeds, the other layers triangular at HWHM 0.25): signal gain and orthogonal noise at O1-M, nMSE, "
           r"first-layer weights, direction response, and selected epoch, mean $\pm$ seed standard deviation.")
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{cap}}}", r"\label{tab:s5placement}", r"\scriptsize",
             r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.95}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l" + "c" * len(COLS) + "}", r"\toprule",
             "Placement & " + " & ".join(h for _, _, h in COLS) + r" \\", r"\midrule"]
    lines += body + [r"\bottomrule", r"\end{tabular}}",
                     r"\par\smallskip",
                     r"{\footnotesize\raggedright\noindent $\beta$ and $\|\nu\|^2$ at O1-M; Low/high: response ratio along the five lowest- over the five highest-variance "
                     r"principal directions of the training inputs; the all-layers row is the member of the locked protocol (Table~\ref{tab:s5members}).\par}",
                     r"\end{table}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s5n_placement.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "s5n_placement.tex")
    for plat in PLATS:
        f = facts[plat]
        print(f"[{plat}] beta window/L1/L23/STE = " + "/".join(f"{f['beta'][k]:.3f}" for k in ("all-window", "steL1", "steL23", "all-STE"))
              + f"; STE drop {f['ste_dbeta']:.3f}")
        for k in ("steL1", "steL23"):
            g = f[k]
            print(f"   {k}: dbeta {g['dbeta']:+.4f} ({100 * g['share_of_ste']:.1f}% of all-STE), direction-ratio share {g['dir_share']:.2f}, "
                  f"||W1|| {g['W1_fro']:.1f}, best epoch mean {g['best_epoch']:.1f}")


if __name__ == "__main__":
    main()
