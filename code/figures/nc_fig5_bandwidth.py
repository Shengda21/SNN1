"""Fig. 5 (fig:bandwidth), Neurocomputing version: task bandwidth reverses the ranking of one pair of predictors.

The pair: D-S + input estimator (full covariance front-end, W1; "a") against D-S (W0; "b"), simulated arm, O1-M,
independent trajectory design of E36 (fitting groups, prediction set and test set separated).
Layout: 5.40 in x 3.0 in. (a) left, (b) right with two stacked axes.
(a) Pseudo-torque RMS (N m) of both predictors with no filter ("raw"), after a 5 Hz and after a 40 Hz low-pass
    filter. Data: results/sim/e36_test.csv (pair = main, metric = phys, f = raw / 5 / 40; value_a, value_b; diff).
(b) Risk difference (a minus b) against the low-pass cutoff: physical RMS (N m, top) and nMSE (bottom).
    Data: results/sim/e36_fig5.csv (pair = main; kind = curve: f, diff_value; kind = measured_crossing,
    predicted_f_cont, predicted_f_disc, predicted_f_emp: f = crossing frequency in Hz) and results/sim/e36_crossings.csv
    (level = seed0..seed4, f_measured: range of the measured crossing over the five outer seeds). The three
    predictions come from results/sim/e36_predictions.csv (written before any test evaluation): continuous and
    discrete conversion of the calibrated slow/white decomposition, and the empirical scan on the prediction set.
    Positive difference: D-S + estimator is worse.
Run: python nc_fig5_bandwidth.py   (writes build/fig/nc_fig5.pdf and a 600-dpi PNG in NC_PNG)
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.environ.get("SNN29_SRC", str(Path(__file__).resolve().parent)))
import common_style as cs  # noqa: E402

H = 3.0
COL_A = cs.C["D-S"]
PRED = [  # kind, label, colour, marker, hollow, marker size (the discrete and scan predictions nearly coincide)
    ("predicted_f_cont", "continuous", cs.C["D-M"], "^", False, 4.6),
    ("predicted_f_disc", "discrete", cs.C["STE"], "s", True, 6.4),
    ("predicted_f_emp", "scan", cs.C["B-A"], "D", False, 3.6),
]


def load():
    t = cs.read("sim", "e36_test.csv", ["pair", "metric", "f", "value_a", "value_b", "diff"])
    t = t[(t.pair == "main") & (t.metric == "phys")].copy()
    t["f"] = t["f"].astype(str)
    f5 = cs.read("sim", "e36_fig5.csv", ["pair", "metric", "kind", "f", "diff_value"])
    f5 = f5[f5.pair == "main"]
    cr = cs.read("sim", "e36_crossings.csv", ["pair", "metric", "level", "f_measured"])
    cr = cr[(cr.pair == "main") & cr.level.astype(str).str.match(r"seed\d$")]
    return t, f5, cr


def panel_a(ax, t):
    xs = {"raw": 0, "5": 1, "40": 2}
    for k, x in xs.items():
        r = t[t.f == k].iloc[0]
        ax.plot([x, x], [r.value_b, r.value_a], color=cs.MUTED, lw=1.0, zorder=2)
        ax.plot([x - 0.0], [r.value_b], marker="o", ms=5.0, color=COL_A, mec="white", mew=0.5, zorder=4)
        ax.plot([x], [r.value_a], marker="*", ms=8.0, color=COL_A, mec="white", mew=0.4, zorder=4)
        d = r.value_a - r.value_b
        ax.annotate(f"{d:+.2f}".replace("-", "−"), (x, 0.5 * (r.value_a + r.value_b)), xytext=(7, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=cs.NC_FS_TICK, color=cs.INK)
    ax.set_xlim(-0.5, 2.9)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["no filter", "5 Hz", "40 Hz"])
    ax.set_xlabel("low-pass filter", labelpad=2)
    ax.set_ylabel("spurious torque RMS (N·m)")
    ax.set_ylim(0.9, 2.6)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    h = [Line2D([], [], ls="none", marker="o", ms=5, color=COL_A, mec="white", mew=0.5),
         Line2D([], [], ls="none", marker="*", ms=8, color=COL_A, mec="white", mew=0.4)]
    ax.legend(h, ["D-S", "D-S + input estimator"], loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False,
              handletextpad=0.2, borderaxespad=0.0, fontsize=cs.NC_FS_TICK, labelspacing=0.2)


def panel_b(ax, f5, cr, metric, ylab, last):
    c = f5[(f5.metric == metric) & (f5.kind == "curve")].sort_values("f")
    ax.plot(c.f, c.diff_value, color=COL_A, lw=1.3, zorder=3)
    ax.axhline(0, color=cs.INK2, lw=0.7, zorder=2)
    lo, hi = c.diff_value.min(), c.diff_value.max()
    r = hi - lo
    ax.set_ylim(lo - 0.10 * r, hi + 0.12 * r)
    step = 0.075 * r
    # measured crossing with the range over the five outer seeds
    m = f5[(f5.metric == metric) & (f5.kind == "measured_crossing")].iloc[0].f
    s = cr[cr.metric == metric].f_measured
    ax.errorbar([m], [0], xerr=[[m - s.min()], [s.max() - m]], fmt="none", ecolor=cs.INK, elinewidth=1.0, capsize=3.0,
                capthick=1.0, zorder=5)
    ax.plot([m], [0], marker="o", ms=3.2, color=cs.INK, mec="white", mew=0.5, zorder=6)
    for kind, lab, col, mk, hollow, ms in PRED:  # all three predictions sit on the zero line
        pf = f5[(f5.metric == metric) & (f5.kind == kind)].iloc[0].f
        ax.plot([pf], [0], marker=mk, ms=ms, mfc="white" if hollow else col, mec=col if hollow else "white",
                mew=1.1 if hollow else 0.5, zorder=7 if not hollow else 6, ls="none")
    ax.set_xlim(0, 42)
    ax.set_ylabel(ylab)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.grid(axis="x", visible=False)
    if last:
        ax.set_xlabel("low-pass cutoff (Hz)", labelpad=2)
    else:
        ax.set_xticklabels([])
    return m


def make():
    cs.apply_style_nc()
    W = cs.NC_W
    t, f5, cr = load()
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.62 / W, 0.55 / H, 1.62 / W, 1.95 / H])
    panel_a(ax_a, t)
    xb, wb = 3.62, 1.70
    ax1 = fig.add_axes([xb / W, 1.62 / H, wb / W, 0.88 / H])
    ax2 = fig.add_axes([xb / W, 0.55 / H, wb / W, 0.88 / H])
    m1 = panel_b(ax1, f5, cr, "phys", "estimator − D-S,\nRMS (N·m)", last=False)
    m2 = panel_b(ax2, f5, cr, "nmse", "estimator − D-S,\nnMSE", last=True)
    ax1.text(0.99, 0.93, "estimator worse", transform=ax1.transAxes, ha="right", va="top", fontsize=cs.NC_FS_TICK,
             color=cs.INK2)
    ax1.text(0.02, 0.07, "estimator better", transform=ax1.transAxes, ha="left", va="bottom", fontsize=cs.NC_FS_TICK,
             color=cs.INK2)
    hl = [Line2D([], [], ls="none", marker="o", ms=4.6, color=cs.INK, mec="white", mew=0.7)]
    hl += [Line2D([], [], ls="none", marker=mk, ms=min(ms, 5.0), mfc="white" if h else c, mec=c if h else "white",
                  mew=1.1 if h else 0.5) for _, _, c, mk, h, ms in PRED]
    fig.legend(hl, ["measured"] + [l for _, l, _, _, _, _ in PRED], ncol=2,
               frameon=False, loc="upper left", bbox_to_anchor=(3.78 / W, 1.0), handlelength=1.0,
               columnspacing=0.9, handletextpad=0.3, fontsize=cs.NC_FS_TICK - 0.5, borderaxespad=0.0,
               labelspacing=0.25)
    fig.text(3.26 / W, (H - 0.22) / H, "crossing:", ha="left", va="center", fontsize=cs.NC_FS_TICK - 0.5,
             color=cs.INK2, transform=fig.transFigure)
    cs.panel_letter_nc(fig, "a", 0.0, H - 0.03, W, H)
    cs.panel_letter_nc(fig, "b", xb - 0.84, H - 0.03, W, H)
    cs.savefig_nc(fig, "nc_fig5")
    print(f"measured crossing: phys {m1:.2f} Hz, nMSE {m2:.2f} Hz")
    return fig


if __name__ == "__main__":
    make()
