"""Main tables of the Neurocomputing version: build/tables/nc_table1.tex ... nc_table3.tex (booktabs).

Table 1 (tab:protocol)  protocol per platform x condition.
    Data: results/<p>/e30_inventory.csv (rows per role; trajectories = rows / 1000 for the arm),
    results/<p>/e30_unit_index.csv (test units per condition), results/<p>/e30_noise.csv (rho of the frozen
    conditions), results/<p>/e35_labels.csv (design = full: S1 target labels, S2 nominal labels and unlabelled
    target inputs), results/<p>/e30_meta.json (frozen noise levels). The matched conditions (pr14) reuse the same
    calibration and test records with the 14 position and velocity channels perturbed (results/<p>/e34_fig4.csv).
Table 2 (tab:shrink)    D-S, D-M and their difference per platform x condition (O1-M, O1-H).
    Data: results/<p>/e31_paired.csv (quantity R_S_W0/Wc/W1, A_S, B_S, R_M_*, A_M, B_M, Delta_W0/Wc/W1, G_c, G_w;
    point, ci_lo, ci_hi) and results/<p>/e31_seeds.csv (column c: fixed-direction scale, mean over the five seeds).
    Difference row: A column = G_c = A_S - A_M, B column = G_w = B_S - B_M (identity checked below).
Table 3 (tab:refs)      A: reference predictors at O1-M (results/<p>/e21_ladder.csv, nmse_mean, spaces W0/W1/W5);
    B: closed-loop settings that were run (results/sim/e28_summary.csv: free_drift_final_max, free_fail;
    results/sim/e29_tracking_summary.csv: rmse); other cells read "not run".
Run: python nc_tables.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("SNN29_SRC", str(Path(__file__).resolve().parent)))
import common_style as cs  # noqa: E402

MINUS = "$-$"


def num(x, nd=4, sign=False):
    s = f"{abs(x):.{nd}f}"
    if round(x, nd) < 0:
        return MINUS + s
    return ("+" + s) if sign and round(x, nd) > 0 else s


def write(name, text):
    cs.TAB_OUT.mkdir(parents=True, exist_ok=True)
    p = cs.TAB_OUT / name
    p.write_text(text, encoding="utf-8")
    print("wrote", p)


# ============================================================================= Table 1
def table1():
    inv = {p: cs.read(p, "e30_inventory.csv", ["role", "rows"]).set_index("role").rows for p in ("sim", "sarcos")}
    units = {p: cs.read(p, "e30_unit_index.csv", ["split", "condition", "n_rows"]) for p in ("sim", "sarcos")}
    noise = {p: cs.read(p, "e30_noise.csv", ["cond", "rho", "noisy_channels"]) for p in ("sim", "sarcos")}
    lab = {p: cs.read(p, "e35_labels.csv", ["target", "design", "S1_target_labels", "S2_nominal_labels",
                                             "S2_unlabeled_target_inputs", "unit"]) for p in ("sim", "sarcos")}

    def rho(p, c):
        return float(noise[p][noise[p].cond == c].rho.iloc[0])

    def nch(p, c):
        return len(json.loads(noise[p][noise[p].cond == c].noisy_channels.iloc[0]))

    # sanity: the E35 full-design counts equal the calibration role sizes of E30
    assert lab["sim"][(lab["sim"].target == "O1-M") & (lab["sim"].design == "full")].S1_target_labels.iloc[0] == \
        inv["sim"]["cal"]
    assert lab["sarcos"][(lab["sarcos"].target == "O1-M") & (lab["sarcos"].design == "full")].S1_target_labels.iloc[
        0] == inv["sarcos"]["cal"]
    arm_n = f"{inv['sim']['cal'] // 1000} traj."
    arm_p1 = f"{inv['sim']['cal_P1'] // 1000} traj."
    arm_test = f"{inv['sim']['test'] // 1000} traj."
    arm_testp1 = f"{inv['sim']['test_P1'] // 1000} traj."
    sar_n = f"{inv['sarcos']['cal']:,} rows".replace(",", "{,}")
    nb = units["sarcos"][(units["sarcos"].split == "test") & (units["sarcos"].condition == "O1-M")].shape[0]
    sar_test = f"{nb} blocks"
    qqd = r"14 ($q,\dot q$)"
    # (label, channels, rho, nominal, target, unlabelled, test unit)
    arm = [
        ("N", "none", "--", arm_n, r"$=$ nominal", "--", arm_test),
        ("O1-L", qqd, f"{rho('sim', 'O1-L'):.2f}", arm_n, arm_n, arm_n, arm_test),
        ("O1-M", qqd, f"{rho('sim', 'O1-M'):.2f}", arm_n, arm_n, arm_n, arm_test),
        ("O1-H", qqd, f"{rho('sim', 'O1-H'):.2f}", arm_n, arm_n, arm_n, arm_test),
        ("O2-B (trajectory bias)", qqd, f"{rho('sim', 'O2B'):.2f}", arm_n, arm_n, arm_n, arm_test),
        ("P1 (payload change)", "none", "--", arm_n, arm_p1, arm_p1, arm_testp1),
        (r"Matched, $\rho=0.5$", qqd, "0.50", arm_n, arm_n, arm_n, arm_test),
        (r"Matched, $\rho=0.7$", qqd, "0.70", arm_n, arm_n, arm_n, arm_test),
    ]
    all21 = r"21 ($q,\dot q,\ddot q$)"
    sar = [
        ("N", "none", "--", sar_n, r"$=$ nominal", "--", sar_test),
        ("O1-L", all21, f"{rho('sarcos', 'O1-L'):.2f}", sar_n, sar_n, sar_n, sar_test),
        ("O1-M", all21, f"{rho('sarcos', 'O1-M'):.2f}", sar_n, sar_n, sar_n, sar_test),
        ("O1-H", all21, f"{rho('sarcos', 'O1-H'):.2f}", sar_n, sar_n, sar_n, sar_test),
        ("Position and velocity only", qqd, f"{rho('sarcos', 'O1qqd'):.2f}", sar_n, sar_n, sar_n, sar_test),
        (r"Matched, $\rho=0.5$", qqd, "0.50", sar_n, sar_n, sar_n, sar_test),
        (r"Matched, $\rho=0.7$", qqd, "0.70", sar_n, sar_n, sar_n, sar_test),
    ]
    # channel counts of the E30 noise table must agree with the strings above
    assert nch("sim", "O1-M") == 14 and nch("sarcos", "O1-M") == 21 and nch("sarcos", "O1qqd") == 14

    def block(name, rows):
        out = [r"\multicolumn{9}{@{}l}{\textit{" + name + r"}} \\"]
        for lab_, ch, r, nom, tgt, unl, tu in rows:
            noisy = "No" if lab_ != "N" else "No"
            out.append(f"\\quad {lab_} & {ch} & {r} & {nom} & {tgt} & {unl} & {tu} & 5 & {noisy} \\\\")
        return "\n".join(out)

    body = (block("Simulated arm", arm) + "\n\\midrule\n" + block("SARCOS", sar))
    tex = r"""\begin{table}[t]
\centering
\caption{Data roles, perturbed channels, label budgets, and test units per platform and condition (traj.: 1000-row trajectories; blocks: 100 rows; only B-A sees noise in training).}
\label{tab:protocol}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\renewcommand{\arraystretch}{1.05}
\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Condition & Perturbed channels & $\rho$ & Nominal labels & Target labels & Unlabelled inputs & Test units & Outer seeds & Noise in training \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write("nc_table1.tex", tex)


# ============================================================================= Table 2
def table2():
    rows = []
    blocks = []
    for p, pname in (("sim", "Arm"), ("sarcos", "SARCOS")):
        pr = cs.read(p, "e31_paired.csv", ["cond", "quantity", "point", "ci_lo", "ci_hi"])
        sd = cs.read(p, "e31_seeds.csv", ["cond", "dict", "c"])
        for ci, cond in enumerate(("O1-M", "O1-H")):
            q = pr[pr.cond == cond].set_index("quantity")

            def v(k):
                return float(q.loc[k, "point"])

            def ci(k):
                return float(q.loc[k, "ci_lo"]), float(q.loc[k, "ci_hi"])

            # identity checks: G_c = A_S - A_M, G_w = B_S - B_M, Delta_0 - Delta_1 = G_c + G_w
            assert abs(v("G_c") - (v("A_S") - v("A_M"))) < 1e-9, (p, cond)
            assert abs(v("G_w") - (v("B_S") - v("B_M"))) < 1e-9, (p, cond)
            assert abs((v("Delta_W0") - v("Delta_W1")) - (v("G_c") + v("G_w"))) < 1e-9, (p, cond)
            cS = sd[(sd.cond == cond) & (sd.dict == "D-S")].c.mean()
            cM = sd[(sd.cond == cond) & (sd.dict == "D-M")].c.mean()
            lines = []
            first = f"\\multirow{{3}}{{*}}{{{cond}}}"
            lines.append(f"{first} & D-S & {num(v('R_S_W0'))} & {num(v('R_S_Wc'))} & {num(v('R_S_W1'))} & "
                         f"{num(v('A_S'))} & {num(v('B_S'))} & {cS:.3f} \\\\")
            lines.append(f" & D-M & {num(v('R_M_W0'))} & {num(v('R_M_Wc'))} & {num(v('R_M_W1'))} & "
                         f"{num(v('A_M'))} & {num(v('B_M'))} & {cM:.3f} \\\\")

            def cell(k):
                lo, hi = ci(k)
                return (f"\\shortstack{{{num(v(k))}\\\\{{\\scriptsize[{num(lo)}, {num(hi)}]}}}}")

            lines.append(f" & D-S $-$ D-M & {cell('Delta_W0')} & {cell('Delta_Wc')} & {cell('Delta_W1')} & "
                         f"{cell('G_c')} & {cell('G_w')} & \\\\")
            blocks.append((pname, ci, lines))
    out = []
    for pname in ("Arm", "SARCOS"):
        sub = [b for b in blocks if b[0] == pname]
        out.append(r"\multicolumn{8}{@{}l}{\textit{" + ("Simulated arm" if pname == "Arm" else "SARCOS") + r"}} \\")
        for k, (_, _, lines) in enumerate(sub):
            out.extend(lines)
            if k == 0:
                out.append(r"\cmidrule(lr){1-8}")
        if pname == "Arm":
            out.append(r"\midrule")
    tex = r"""\begin{table}[t]
\centering
\caption{Test nMSE under W0 ($R_0$), Wc ($R_c$), and W1 ($R_1$), the gains $A=R_0-R_c$ and $B=R_c-R_1$, and the mean scale $\hat c$, with paired 95\% intervals.}
\label{tab:shrink}
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.1}
\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%
\begin{tabular}{@{}llccccccc@{}}
\toprule
 & & $R_0$ & $R_c$ & $R_1$ & $A$ & $B$ & $\hat c$ \\
\midrule
""".replace(r"\begin{tabular}{@{}llccccccc@{}}", r"\begin{tabular}{@{}llcccccc@{}}") + "\n".join(out) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write("nc_table2.tex", tex)


# ============================================================================= Table 3
def table3():
    # ---- part A
    names = [("B-F", "Single SNN (selected on development data)"), ("B-N", "MLP"),
             ("B-A", "Noise-augmented SNN (B-A)"), ("D-S", "Seed average (D-S)"),
             ("D-M", "Surrogate average (D-M)")]
    L = {p: cs.read(p, "e21_ladder.csv", ["cond", "method", "space", "nmse_mean"]) for p in ("sim", "sarcos")}
    vals = {}
    for p in L:
        l = L[p][L[p].cond == "O1-M"]
        for m, _ in names:
            for sp in ("W0", "W1", "W5"):
                vals[(p, m, sp)] = float(l[(l.method == m) & (l.space == sp)].nmse_mean.iloc[0])
    best = {(p, sp): min(vals[(p, m, sp)] for m, _ in names) for p in L for sp in ("W0", "W1", "W5")}
    A = []
    for m, lab in names:
        cells = []
        for p in ("sim", "sarcos"):
            for sp in ("W0", "W1", "W5"):
                x = vals[(p, m, sp)]
                s = f"{x:.3f}"
                cells.append(f"\\textbf{{{s}}}" if abs(x - best[(p, sp)]) < 1e-12 else s)
        A.append(f"{lab} & " + " & ".join(cells) + r" \\")
    # ---- part B
    e28 = cs.read("sim", "e28_summary.csv", ["c_bd", "cond", "candidate", "free_drift_final_max", "free_fail"])
    e29 = cs.read("sim", "e29_tracking_summary.csv", ["cond", "controller", "rmse"])
    rowsB = [
        ("D-S", "D-S:W-Q5", "D-S:W-Q5", "D-S:W-Q5@true-fb"),
        ("D-M", "D-M:W-Q5", "D-M:W-Q5", "D-M:W-Q5@true-fb"),
        ("MLP", "B-N", "B-N", "B-N@true-fb"),
        ("Noise-augmented SNN (B-A)", "B-A", None, "B-A@true-fb"),
        ("D-S + estimator", "D-S|est:W-Q5", None, "D-S|est:W-Q5@true-fb"),
        ("MLP + estimator", "B-N|est", None, "B-N|est@true-fb"),
        ("Exact inverse dynamics", "ID-exact", None, None),
    ]
    NR = r"\textit{not run}"

    def adm(cand, cond, c):
        r = e28[(e28.candidate == cand) & (e28.cond == cond) & (e28.c_bd == c)]
        if cand is None or r.empty:
            return NR
        d, f = float(r.free_drift_final_max.iloc[0]), float(r.free_fail.iloc[0])
        s = f"{d:.2f}"
        return s + (f" ({100 * f:.0f}\\%)" if f > 0.005 else "")

    def adm_tfb(cand, cond="O1M", c=20.0):
        # true-state feedback: candidate id + '@true-fb' (O1-M, c = 20 only)
        base = cand
        r = e28[(e28.candidate == base + "@true-fb") & (e28.cond == cond) & (e28.c_bd == c)]
        if r.empty:
            return NR
        d, f = float(r.free_drift_final_max.iloc[0]), float(r.free_fail.iloc[0])
        return f"{d:.2f}" + (f" ({100 * f:.0f}\\%)" if f > 0.005 else "")

    def trk(ctrl, cond):
        if ctrl is None:
            return NR
        r = e29[(e29.controller == ctrl) & (e29.cond == cond)]
        return f"{1e3 * float(r.rmse.iloc[0]):.1f}" if len(r) else NR

    B = []
    for lab, cand28, cand29, cand29tfb in rowsB:
        cells = [adm(cand28, "O1M", 20.0), adm_tfb(cand28), adm(cand28, "O1M", 50.0), adm(cand28, "P1", 20.0)]
        t = [trk(cand29, "N"), trk(cand29, "O1M"), (trk(cand29tfb, "O1M") if cand29tfb else NR),
             trk(cand29, "P1")]
        B.append(f"{lab} & " + " & ".join(cells + t) + r" \\")
    tex = r"""\begin{table}[t]
\centering
\caption{Reference predictors at medium noise (A, nMSE) and the closed-loop settings that were run (B; drift in rad with the share of failed episodes, tracking RMSE in mrad).}
\label{tab:refs}
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.05}
\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\multicolumn{7}{@{}l}{\textit{A. Test nMSE at O1-M, rules W0, W1 and W5 (W5 adds the input estimator)}} \\
\toprule
 & \multicolumn{3}{c}{Simulated arm} & \multicolumn{3}{c}{SARCOS} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Predictor & W0 & W1 & W5 & W0 & W1 & W5 \\
\midrule
""" + "\n".join(A) + r"""
\bottomrule
\end{tabular}}

\medskip
\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\multicolumn{9}{@{}l}{\textit{B. Simulated arm, O1-M unless stated; admittance loop (E28) and tracking loop (E29)}} \\
\toprule
 & \multicolumn{4}{c}{Admittance drift (failed)} & \multicolumn{4}{c}{Tracking RMSE} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Predictor & $c{=}20$ & \shortstack{$c{=}20$,\\true state} & $c{=}50$ & \shortstack{P1,\\$c{=}20$} & N & O1-M & \shortstack{O1-M,\\true state} & P1 \\
\midrule
""" + "\n".join(B) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    write("nc_table3.tex", tex)


if __name__ == "__main__":
    table1()
    table2()
    table3()
