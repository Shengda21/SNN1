"""Fig. 4 (fig:ladder): what the weight space can reach. Three panels, 7.16 x 2.2 in.

(a) Where the margin of the surrogate average (D-M) over the seed average (D-S) comes from (e21_attribution.csv,
    both platforms): bar = simplex (W0) margin D-S minus D-M in test nMSE, split into the scale part (removed by
    allowing the null member, W1) and the angle part (= the W1 margin); markers = margin left after per-joint +
    null (W3), full stacking (W4) and the input estimator (W5); bars with 95 % cluster-bootstrap intervals.
(b) Calibration budget (e21_mslice.csv, simulated arm, O1-M, D-M): test nMSE in each weight space when the
    weights are fitted on m calibration trajectories (m = 100 = full set), mean over seeds +- seed SD.
(c) Calibration without target labels (e23_labelfree.csv, simulated arm, D-M, W1): test-nMSE difference to
    calibration on labelled target data for five noise-variance sources (no recalibration S0, estimated from
    unlabelled inputs S2, true variance S3, static recording S5, weight table TAB), 95 % paired cluster-bootstrap
    intervals; grey band = +-1 seed SD of the labelled calibration; off-scale values as arrows with the value.
Condition codes: O1-L/M/H = low/medium/high observation noise, O2B = per-trajectory bias, P1 = payload.
Run:  python fig4_ladder.py      (writes build/fig/fig4.pdf)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common_style as cs

cs.FS = cs.FS_SMALL = 6.5  # compact version for the 12-page budget (never below 6.5 pt)
cs.FS_PANEL = 7.5

# (a)
B_CONDS = [("sarcos", "O1-M"), ("sarcos", "O1-H"), ("sim", "O1-M"), ("sim", "O1-H"), ("sim", "O2B")]
COND_WORD = {"O1-L": "low", "O1-M": "medium", "O1-H": "high", "O2B": "bias", "P1": "payload"}
B_REM = [("rem_perjoint_W3", "W3", "after per-joint + null"),
         ("rem_stack_W4", "W4", "after full stacking"),
         ("rem_est_W1", "W5", "after input estimator")]
# (b)
C_PLATFORM, C_COND, C_METHOD = "sim", "O1-M", "D-M"
C_SPACES = ["W0", "W1", "W3", "W4", "W5"]  # W2 (per-joint, no null) is in Table II only
C_LABEL = {"W0": "simplex (W0)", "W1": "+ null, Σw ≤ 1 (W1)", "W2": "per-joint (W2)",
           "W3": "per-joint + null (W3)", "W4": "full stacking (W4)", "W5": "+ input estimator (W5)"}
C_M = [1, 2, 5, 10, 100]
C_GREY = {"W0": "#1a1a1a", "W1": "#3f3e3b", "W2": "#8a8882", "W3": "#5f5d58", "W4": "#a9a7a0", "W5": "#000000"}
C_LS = {"W0": "-", "W1": "-", "W2": (0, (1.2, 1.2)), "W3": (0, (3, 1.5)), "W4": (0, (5, 1.5, 1, 1.5)), "W5": "-"}
# (c)
L_CONDS = ["O1-L", "O1-M", "O1-H", "O2B", "P1"]
L_METHOD, L_SPACE = "D-M", "W1"
L_SOURCES = [("S0", "x", cs.INK, True, "no recalibration"),
             ("S2", "o", cs.INK, True, "estimated noise variance"),
             ("S3", "o", cs.INK, False, "true noise variance"),
             ("S5", "^", cs.INK2, False, "static recording"),
             ("TAB", "s", cs.INK2, False, "weight table")]
L_YLIM = (-0.0062, 0.0082)

FIG_H = 2.2  # in


def ax_in(fig, l, b, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, b / H, w / W, h / H])


def panel_a(ax, att, brk_y):
    xs = np.arange(len(B_CONDS))
    wbar = 0.32
    for i, (p, c) in enumerate(B_CONDS):
        r = att[p].set_index("cond").loc[c]
        sc, an = r["scale_part"], r["angle_part"]
        x0 = xs[i] - 0.22
        ax.bar(x0, sc, width=wbar, color=cs.INK2, edgecolor="white", linewidth=0.5, zorder=2)
        ax.bar(x0, an, width=wbar, bottom=sc if an >= 0 else 0.0, color="#d9d7d0", edgecolor=cs.INK2,
               linewidth=0.4, hatch="////", zorder=2)
        ax.errorbar([x0], [r["margin_W0"]], yerr=[[r["margin_W0"] - r["margin_W0_lo"]],
                                                 [r["margin_W0_hi"] - r["margin_W0"]]],
                    fmt="none", ecolor=cs.INK, elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)
        for k, (col, sp, _) in enumerate(B_REM):
            xr = xs[i] + 0.06 + 0.13 * k
            v = r[col]
            ax.errorbar([xr], [v], yerr=[[v - r[col + "_lo"]], [r[col + "_hi"] - v]], fmt="none", ecolor=cs.INK,
                        elinewidth=0.6, capsize=0, zorder=3)
            ax.scatter([xr], [v], marker=cs.MK_SPACE[sp], s=16 if sp != "W5" else 30, facecolors="white",
                       edgecolors=cs.INK, linewidths=0.7, zorder=4)
    ax.axhline(0, color=cs.AXIS, lw=0.5, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c}\n{COND_WORD[c]}" for p, c in B_CONDS], linespacing=0.95)
    ax.set_xlim(-0.55, len(B_CONDS) - 0.45)
    tr = ax.get_xaxis_transform()
    for p in dict.fromkeys(q for q, _ in B_CONDS):
        idx = [i for i, (q, _) in enumerate(B_CONDS) if q == p]
        x0, x1 = xs[idx[0]] - 0.42, xs[idx[-1]] + 0.42
        ax.plot([x0, x1], [brk_y, brk_y], transform=tr, color=cs.AXIS, lw=0.5, clip_on=False)
        ax.text((x0 + x1) / 2, brk_y - 0.025, cs.PLATFORM_NAME[p], transform=tr, ha="center", va="top",
                fontsize=cs.FS, color=cs.INK2)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("nMSE difference", labelpad=1.5)


def panel_b(ax, ms):
    sub = ms[(ms.cond == C_COND) & (ms.method == C_METHOD)]
    ends = []
    for sp in C_SPACES:
        r = sub[sub.space == sp].set_index("m").reindex(C_M)
        y = r["nmse"].values
        col = C_GREY[sp]
        ax.errorbar(C_M, y, yerr=r["seed_sd"].values, color=col, lw=0.8, ls=C_LS[sp], elinewidth=0.5, capsize=0,
                    marker=cs.MK_SPACE[sp], ms=3.2 if sp != "W5" else 5, mfc="white", mec=col, mew=0.7, zorder=3)
        ends.append((y[-1], sp))
    ys = sorted(ends)
    lo, hi = ax.get_ylim()
    gap = 0.085 * (hi - lo)
    pos = cs.repel([yv for yv, _ in ys], gap)
    for (yv, sp), yp in zip(ys, pos):
        ax.text(C_M[-1] * 1.35, yp, C_LABEL[sp], fontsize=cs.FS_SMALL, color=cs.INK, va="center", ha="left")
        ax.plot([C_M[-1] * 1.08, C_M[-1] * 1.30], [yv, yp], color=cs.MUTED, lw=0.4, clip_on=False)
    ax.set_xscale("log")
    ax.set_xticks(C_M)
    ax.set_xticklabels([str(m) for m in C_M])
    ax.minorticks_off()
    ax.set_xlim(0.8, C_M[-1] * 1.1)
    ax.set_xlabel("Calibration trajectories $m$")
    ax.set_ylabel("Test nMSE (surrogate avg.)", labelpad=1.5)


def panel_c(ax, lf):
    sub = lf[(lf.method == L_METHOD) & (lf.space == L_SPACE)]
    offs = np.linspace(-0.30, 0.30, len(L_SOURCES))
    y0, y1 = L_YLIM
    for i, c in enumerate(L_CONDS):
        sc = sub[sub.cond == c]
        if sc.empty:
            continue
        sd = float(sc.seed_sd_S1.iloc[0])
        ax.fill_between([i - 0.42, i + 0.42], [-sd, -sd], [sd, sd], color="#ecebe6", lw=0, zorder=1)
        for k, (src, mk, col, filled, _) in enumerate(L_SOURCES):
            r = sc[sc.source == src]
            if r.empty:
                continue
            v, lo, hi = float(r.diff_vs_S1.iloc[0]), float(r.diff_ci_lo.iloc[0]), float(r.diff_ci_hi.iloc[0])
            x = i + offs[k]
            if v > y1:  # off scale: arrow at the top edge with the value
                ax.annotate("", xy=(x, y1), xytext=(x, y1 - 0.12 * (y1 - y0)),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5), zorder=5)
                ax.text(x, y1 - 0.135 * (y1 - y0), f"{v:+.3f}".replace("+0.", "+."), rotation=90, ha="center",
                        va="top", fontsize=cs.FS_SMALL, color=cs.INK)
                continue
            ax.vlines(x, max(lo, y0), min(hi, y1), color=col, lw=0.6, zorder=3)
            if mk == "x":
                ax.scatter([x], [v], marker="x", s=14, color=col, linewidths=0.9, zorder=4)
            else:
                ax.scatter([x], [v], marker=mk, s=14, facecolors=col if filled else "white", edgecolors=col,
                           linewidths=0.7, zorder=4)
    ax.axhline(0, color=cs.AXIS, lw=0.5, zorder=2)
    ax.set_xticks(range(len(L_CONDS)))
    ax.set_xticklabels([f"{c}\n{COND_WORD[c]}" for c in L_CONDS], linespacing=0.95)
    ax.set_xlim(-0.55, len(L_CONDS) - 0.45)
    ax.set_ylim(y0, y1)
    ax.set_yticks([-0.004, 0, 0.004, 0.008])
    ax.set_yticklabels(["−0.004", "0", "0.004", "0.008"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("nMSE minus labelled", labelpad=1.5)


def make():
    cs.apply_style()
    need_b = ["cond", "margin_W0", "margin_W0_lo", "margin_W0_hi", "scale_part", "angle_part"] + \
        sum([[c, c + "_lo", c + "_hi"] for c, _, _ in B_REM], [])
    att = {p: cs.read(p, "e21_attribution.csv", need_b) for p in cs.PLATFORMS}
    ms = cs.read(C_PLATFORM, "e21_mslice.csv", ["cond", "method", "space", "m", "nmse", "seed_sd"])
    lf = cs.read("sim", "e23_labelfree.csv", ["cond", "method", "space", "source", "diff_vs_S1", "diff_ci_lo",
                                              "diff_ci_hi", "seed_sd_S1"])

    fig = plt.figure(figsize=(cs.DOUBLE_COL, FIG_H))
    bot, h = 0.74, 1.18          # axes bottom (in) and height; legends below
    ax_a = ax_in(fig, 0.50, bot, 1.95, h)
    brk_y = -(0.29 / h)          # platform brackets 0.20 in under the axes
    panel_a(ax_a, att, brk_y)
    ax_b = ax_in(fig, 3.12, bot, 0.80, h)
    panel_b(ax_b, ms)
    ax_c = ax_in(fig, 5.42, bot, 1.68, h)
    panel_c(ax_c, lf)
    ymax = max(att[p].set_index("cond").loc[c, "margin_W0_hi"] for p, c in B_CONDS)
    ax_a.set_ylim(min(-0.012, ax_a.get_ylim()[0]), ymax * 1.08)

    top = (bot + h + 0.19) / FIG_H
    ax_a.set_title("Seed avg. (D-S) minus surrogate avg. (D-M)", loc="left", pad=3, fontsize=cs.FS)
    ax_b.set_title("Calibration budget, arm, O1-M", loc="left", pad=3, fontsize=cs.FS)
    ax_c.set_title("No target labels, arm", loc="left", pad=3, fontsize=cs.FS)
    cs.fig_label(fig, "a", 0.0, top)
    cs.fig_label(fig, "b", 2.58 / cs.DOUBLE_COL, top)
    cs.fig_label(fig, "c", 4.96 / cs.DOUBLE_COL, top)

    # legends below
    ha = [Patch(facecolor=cs.INK2, edgecolor="white", label="scale part"),
          Patch(facecolor="#d9d7d0", edgecolor=cs.INK2, hatch="////", label="angle part")]
    ha += [Line2D([], [], ls="none", marker=cs.MK_SPACE[sp], ms=4 if sp != "W5" else 6, mfc="white", mec=cs.INK,
                  mew=0.7, label=lab) for _, sp, lab in B_REM]
    fig.legend(handles=ha, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3, frameon=False, columnspacing=0.9,
               handletextpad=0.3, handlelength=1.3, labelspacing=0.2, borderaxespad=0.0, borderpad=0.0)
    hb = []
    for src, mk, col, filled, lab in L_SOURCES:
        if mk == "x":
            hb.append(Line2D([], [], ls="none", marker="x", ms=4, color=col, mew=0.9, label=lab))
        else:
            hb.append(Line2D([], [], ls="none", marker=mk, ms=4, mfc=col if filled else "white", mec=col, mew=0.7,
                             label=lab))
    hb.append(Patch(facecolor="#ecebe6", edgecolor="none", label=r"$\pm$1 SD, labelled"))
    fig.legend(handles=hb, loc="lower left", bbox_to_anchor=(3.30 / cs.DOUBLE_COL, 0.0), ncol=3, frameon=False,
               columnspacing=0.6, handletextpad=0.25, handlelength=1.0, labelspacing=0.2, borderaxespad=0.0,
               borderpad=0.0)
    cs.savefig(fig, "fig4")
    return fig


if __name__ == "__main__":
    make()
