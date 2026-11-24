"""Fig. 5 (fig:task; file fig5.pdf, formerly Fig. 6): the task layer of the simulated arm at O1-M (E27-E29).

One row of three panels, 7.16 x 2.6 in.
(a) Spurious interaction torque after a causal first-order low-pass at cutoff fc (E27, zero-cost part,
    40 test trajectories without interaction): filtered nMSE (mean over joints of the per-joint normalized
    MSE, e27_filtered_fine.csv) minus that of the seed average D-S (zero line), against fc (log axis, 2-40 Hz).
    Curves: MLP, surrogate average D-M, D-S + null, D-S + input estimator. Per seed the mean over the
    calibration groups, then the mean over five seeds.
    Filled marker = measured crossing with D-S ('nmse' rows of e27_crossing.csv, seed == 'mean',
    fc_cross_measured); black filled circle = measured point where D-S + estimator falls below the MLP
    (pair D-S|est:W-Q5 vs B-N). Hollow tick = cutoff predicted from the slow and white parts of the residual
    through L_eq (fc_cross_pred_cont of the same e27_crossing.csv rows, nmse, cond O1M, seed 'mean':
    null 21.3, D-M 20.9, D-S + estimator 13.2, estimator against the MLP 12.2 Hz; computed from the measured
    slow and white parts, i.e. not a pre-run value). Light vertical band = interval 12-21 Hz of the preregistered
    hypothesis H12 (prereg/hypotheses.md; the preregistration records only this interval).
(b) Six candidates in rows (grey band: reference group = not attenuating, e27_candidates.json: exact inverse
    dynamics, MLP, seed average D-S; attenuating = the other three).  Left, interaction-torque estimation
    with external torques (E27 new simulation, e27_ext_summary.csv, cond O1M, filter 5Hz, joint 'all',
    seed 'mean'): estimation-error RMSE (rmse_err, N m) and sample-level AUC, bars = min-max over seeds;
    filled, true acceleration; open, acceleration from noisy velocity.
    Right, admittance drift (E28, e28_paired.csv, drift_final_max, free episodes): candidate minus D-S with the
    95% two-way bootstrap interval; filled, c_bd 50 with noisy feedback; open, c_bd 20 with true-state
    feedback ('@true-fb'); off-scale values as arrows.
(c) Task-weighted prediction of the tracking RMSE against the measured RMSE (E29, e29_taskweighted.csv,
    cond O1M, seed 'mean', true-state feedback): pred_joint (filled) and pred_cg (open) joined per model;
    Spearman correlations from e29_taskweighted_meta.json; grey, the other E13 models.
One legend below the row names the candidates (colours, line styles and markers from common_style.TASK).
Run:  python fig6_task.py      (writes build/fig/fig5.pdf; SNN29_PNG=<dir> also writes a PNG)
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Rectangle

import common_style as cs

cs.FS = cs.FS_SMALL = 6.5  # compact version for the 12-page budget (never below 6.5 pt)
cs.FS_PANEL = 7.5

REF = "D-S:W-Q5"
COND = "O1M"
FC_RANGE = (2.0, 40.0)
FIG_H = 2.6
GREY_BAND = "#efeee9"

NAME = {"ID-exact": "exact inverse dynamics", "B-N": "MLP", "D-S:W-Q5": "seed average",
        "D-M:W-Q5": "surrogate average", "D-S+null:W-Q5": "D-S + null", "D-S|est:W-Q5": "D-S + input estimator"}

# (a) curves (reference D-S = zero line); crossing partner of the estimator
A_CANDS = ["B-N", "D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5"]
A_EXTRA = ("D-S|est:W-Q5", "B-N")
A_BANDS = [((2.0, 5.0), "intention"), ((20.0, 40.0), "contact")]
C_PREREG = "#dbe5f1"  # pale blue-grey band (darker than the context bands in greyscale)
PREREG = (12.0, 21.0)  # preregistered interval of H12 (Hz), prereg/hypotheses.md
# vertical placement of the hollow predicted tick relative to the measured marker (data units of the y axis);
# staggered so that the neighbouring ~21/21 Hz and ~13/12 Hz ticks do not collide
TICK_DY = {("D-S+null:W-Q5", REF): +0.011, ("D-M:W-Q5", REF): -0.011, ("D-S|est:W-Q5", REF): +0.011,
           ("D-S|est:W-Q5", "B-N"): -0.011}
TICK_H = 0.018
# (b) rows from top to bottom; reference group (grey band) first, then attenuating candidates
B_CANDS = ["ID-exact", "B-N", "D-S:W-Q5", "D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5"]
B_REFERENCE = 3  # number of reference rows
B_DRIFT = [(50.0, "", True, "drift, noisy feedback"), (20.0, "@true-fb", False, "drift, true-state feedback")]
B_XMAX = 0.85
# (c) coloured models (the other E13 models in grey)
C_KEY = ["B-N", "D-S:W-Q5", "D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5"]
# shared legend (column-major, two rows)
LEG = ["D-S:W-Q5", "B-N", "D-M:W-Q5", "D-S+null:W-Q5", "D-S|est:W-Q5"]
LEG_LABEL = {"D-S:W-Q5": "seed average (D-S), zero line", "B-N": "MLP", "D-M:W-Q5": "surrogate average (D-M)",
             "D-S+null:W-Q5": "D-S + null", "D-S|est:W-Q5": "D-S + input estimator"}


def ax_in(fig, l, b, w, h):
    """Axes placed in inches from the lower-left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, b / H, w / W, h / H])


def mstyle(st, filled=None, ms=3.8):
    f = st["filled"] if filled is None else filled
    star = st["marker"] == "*"
    return dict(marker=st["marker"], ms=ms * (1.35 if star else 1.0), mec=st["color"],
                mfc=st["color"] if f else "white", mew=0.8)


# ----------------------------------------------------------------------------- data
def load_a():
    fi = cs.read("sim", "e27_filtered_fine.csv", ["seed", "cond", "group", "candidate", "fc", "nmse"])
    fi = fi[fi.cond == COND]
    per_seed = fi.groupby(["candidate", "seed", "fc"], as_index=False)["nmse"].mean()
    curve = per_seed.groupby(["candidate", "fc"])["nmse"].mean().unstack("fc")
    cr = cs.read("sim", "e27_crossing.csv", ["cond", "a", "b", "metric", "seed", "fc_cross_measured",
                                              "fc_cross_pred_cont"])
    cr = cr[(cr.cond == COND) & (cr.metric == "nmse") & (cr.seed.astype(str) == "mean")]
    cross = {(r.a, r.b): float(r.fc_cross_measured) for _, r in cr.iterrows()}
    pred = {(r.a, r.b): float(r.fc_cross_pred_cont) for _, r in cr.iterrows()}
    return curve, cross, pred


def load_b():
    ex = cs.read("sim", "e27_ext_summary.csv", ["cond", "setting", "candidate", "filter", "joint", "seed", "rmse_err",
                                                 "auc", "rmse_err_min", "rmse_err_max", "auc_min", "auc_max"])
    ex = ex[(ex.cond == COND) & (ex["filter"] == "5Hz") & (ex.joint.astype(str) == "all")
            & (ex.seed.astype(str) == "mean")]
    pr = cs.read("sim", "e28_paired.csv", ["c_bd", "cond", "a", "b", "episode_type", "metric", "diff", "ci_lo", "ci_hi"])
    pr = pr[(pr.cond == COND) & (pr.metric == "drift_final_max") & (pr.episode_type == "free")]
    return ex, pr


def load_c():
    tw = cs.read("sim", "e29_taskweighted.csv", ["cond", "candidate", "seed", "pred_joint", "pred_cg", "meas_rmse_mean"])
    tw = tw[(tw.cond == COND) & (tw.seed.astype(str) == "mean")].copy()
    meta = json.load(open(cs.RES / "sim" / "e29_taskweighted_meta.json"))
    return tw, meta["spearman_pred_vs_meas"][COND]


# ----------------------------------------------------------------------------- (a)
def tick(ax, fc, yc, color):
    """Hollow tick: a narrow open rectangle centred at (fc, yc) -- cutoff predicted before the run."""
    w = 0.018  # half width in ln(fc)
    ax.add_patch(Rectangle((fc * np.exp(-w), yc - TICK_H / 2), fc * (np.exp(w) - np.exp(-w)), TICK_H,
                           facecolor="white", edgecolor=color, lw=0.8, zorder=5))


def panel_a(ax, curve, cross, pred):
    fc_all = curve.columns.values.astype(float)
    sel = (fc_all >= FC_RANGE[0] * 0.999) & (fc_all <= FC_RANGE[1] * 1.001)
    fc = fc_all[sel]
    ref = curve.loc[REF].values[sel]
    for (lo, hi), name in A_BANDS:
        ax.axvspan(lo, hi, color="#f1f0eb", lw=0, zorder=0)
        ax.text(np.sqrt(lo * hi), 0.975, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=cs.FS_SMALL, color=cs.INK2)
    ax.axvspan(*PREREG, color=C_PREREG, lw=0, zorder=0.5)
    ax.axhline(0, color=cs.TASK[REF]["color"], lw=1.3, zorder=1)
    diffs = {}
    for cand in A_CANDS:
        st = cs.task_style(cand)
        diffs[cand] = curve.loc[cand].values[sel] - ref
        ax.plot(fc, diffs[cand], color=st["color"], ls=st["ls"], lw=1.0, zorder=3)
        if (cand, REF) in cross and cand != "B-N":
            ax.plot([cross[(cand, REF)]], [0.0], ls="none", zorder=6, **mstyle(st, filled=True, ms=4.2))
            tick(ax, pred[(cand, REF)], TICK_DY[(cand, REF)], st["color"])
    a, b = A_EXTRA
    if (a, b) in cross:
        fx = cross[(a, b)]
        yx = np.interp(np.log(fx), np.log(fc), diffs[b])
        ax.plot([fx], [yx], ls="none", marker="o", ms=4.0, mfc=cs.INK, mec="white", mew=0.5, zorder=7)
        tick(ax, pred[(a, b)], yx + TICK_DY[(a, b)], cs.INK)
        ax.annotate("D-S + est. vs MLP", (fx, yx), xytext=(fx * 1.02, -0.058), textcoords="data", ha="right",
                    va="center", fontsize=cs.FS_SMALL, color=cs.INK, zorder=8,
                    arrowprops=dict(arrowstyle="-", color=cs.MUTED, lw=0.5, shrinkA=1, shrinkB=3))
    ax.set_xscale("log")
    ax.set_xlim(*FC_RANGE)
    ax.set_xticks([2, 5, 10, 20, 40])
    ax.set_xticklabels(["2", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_ylim(-0.095, 0.088)
    ax.set_yticks([-0.08, -0.04, 0.0, 0.04, 0.08])
    ax.set_yticklabels(["−0.08", "−0.04", "0", "0.04", "0.08"])
    ax.set_xlabel("Low-pass cutoff $f_c$ (Hz)")
    ax.set_ylabel("Spurious torque, nMSE minus seed avg.", labelpad=1.5)


# ----------------------------------------------------------------------------- (b)
def dot_row(ax, y, x, lo, hi, st, filled):
    if np.isfinite(lo) and np.isfinite(hi):
        ax.plot([lo, hi], [y, y], color=st["color"], lw=0.9, solid_capstyle="butt", zorder=3)
    ax.plot([x], [y], ls="none", zorder=5, **mstyle(st, filled=filled))


def panel_b(ax_e, ax_auc, ax_d, ex, pr):
    rows = list(B_CANDS)
    n = len(rows)
    ypos = {c: n - 1 - i for i, c in enumerate(rows)}
    off = 0.2
    for set_, dy, filled in [("a", off, True), ("b", -off, False)]:
        s = ex[ex.setting == set_].set_index("candidate")
        for c in rows:
            if c in s.index:
                r = s.loc[c]
                st = cs.task_style(c)
                dot_row(ax_e, ypos[c] + dy, r.rmse_err, r.rmse_err_min, r.rmse_err_max, st, filled)
                dot_row(ax_auc, ypos[c] + dy, r.auc, r.auc_min, r.auc_max, st, filled)
    for (cbd, sfx, filled, _), dy in zip(B_DRIFT, (off, -off)):
        s = pr[pr.c_bd == cbd].set_index("a")
        for c in rows:
            if c + sfx not in s.index:
                continue
            r = s.loc[c + sfx]
            st = cs.task_style(c)
            if r["diff"] > B_XMAX:   # off scale: arrow at the right edge with the value
                ax_d.annotate("", xy=(B_XMAX, ypos[c] + dy), xytext=(B_XMAX - 0.2, ypos[c] + dy),
                              arrowprops=dict(arrowstyle="-|>", color=st["color"], lw=0.9, mutation_scale=6))
                ax_d.text(B_XMAX - 0.22, ypos[c] + dy, f"+{r['diff']:.2f}", ha="right", va="center",
                          fontsize=cs.FS_SMALL, color=cs.INK)
                continue
            dot_row(ax_d, ypos[c] + dy, r["diff"], r.ci_lo, r.ci_hi, st, filled)
    ax_d.axvline(0, color=cs.MUTED, lw=0.8, zorder=1)
    top_ref, bot_ref = n - 0.4, n - B_REFERENCE - 0.5  # grey band: reference rows
    for ax in (ax_e, ax_auc, ax_d):
        ax.axhspan(bot_ref, top_ref, color=GREY_BAND, lw=0, zorder=0)
        ax.axhline(bot_ref, color=cs.GRID, lw=0.6, zorder=0)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([ypos[c] for c in rows])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    ax_e.set_yticklabels([NAME[c] for c in rows])
    for ax in (ax_auc, ax_d):
        ax.set_yticklabels([])
    # group captions at the right edge of the drift panel
    tr = ax_d.get_yaxis_transform()
    ax_d.text(1.07, (n - 0.4 + bot_ref) / 2, "reference", transform=ax_d.transAxes if False else tr, rotation=270,
              ha="left", va="center", fontsize=cs.FS_SMALL, color=cs.INK2, clip_on=False)
    ax_d.text(1.07, (bot_ref - 0.6) / 2, "attenuating", transform=tr, rotation=270, ha="left", va="center",
              fontsize=cs.FS_SMALL, color=cs.INK2, clip_on=False)
    ax_e.set_xlabel("Torque error\n(N$\\cdot$m, 5 Hz)", labelpad=1.5, linespacing=0.95)
    ax_auc.set_xlabel("AUC\n ", labelpad=1.5, linespacing=0.95)
    ax_d.set_xlabel("Drift minus\nseed avg. (rad)", labelpad=1.5, linespacing=0.95)
    ax_e.set_xlim(1.0, 2.45)
    ax_e.set_xticks([1.0, 1.5, 2.0])
    ax_auc.set_xlim(0.785, 0.89)
    ax_auc.set_xticks([0.80, 0.86])
    ax_d.set_xlim(-0.3, B_XMAX)
    ax_d.set_xticks([0, 0.4, 0.8])
    g = dict(color=cs.INK2, ls="none", marker="o", ms=3.8, mec=cs.INK2, mew=0.8)
    hs = [Line2D([], [], mfc=cs.INK2, label="true acceleration", **g),
          Line2D([], [], mfc="white", label="accel. from noisy velocity", **g)]
    ax_e.legend(handles=hs, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, frameon=False, borderaxespad=0.1,
                handletextpad=0.2, labelspacing=0.15)
    hd = [Line2D([], [], mfc=cs.INK2 if f else "white", label=lab, **g) for (_, _, f, lab) in B_DRIFT]
    ax_d.legend(handles=hd, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, frameon=False, borderaxespad=0.1,
                handletextpad=0.2, labelspacing=0.15)


# ----------------------------------------------------------------------------- (c)
def panel_c(ax, tw, rho):
    tw = tw.set_index("candidate")
    xl, yl = (6.0, 18.0), (6.0, 23.0)
    ax.plot([6, 23], [6, 23], color=cs.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for c in [c for c in tw.index if c not in C_KEY]:
        r = tw.loc[c]
        x1, x2, y = 1e3 * r.pred_joint, 1e3 * r.pred_cg, 1e3 * r.meas_rmse_mean
        ax.plot([x1, x2], [y, y], color=cs.MUTED, lw=0.6, zorder=2)
        ax.plot([x1], [y], ls="none", marker="o", ms=2.8, mfc=cs.MUTED, mec=cs.MUTED, zorder=3)
        ax.plot([x2], [y], ls="none", marker="o", ms=2.8, mfc="white", mec=cs.MUTED, mew=0.7, zorder=3)
    for c in C_KEY:
        r = tw.loc[c]
        st = cs.task_style(c)
        x1, x2, y = 1e3 * r.pred_joint, 1e3 * r.pred_cg, 1e3 * r.meas_rmse_mean
        ax.plot([x1, x2], [y, y], color=st["color"], lw=0.8, zorder=4)
        ax.plot([x1], [y], ls="none", zorder=5, **mstyle(st, filled=True))
        ax.plot([x2], [y], ls="none", zorder=5, **mstyle(st, filled=False))
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xticks([10, 15])
    ax.set_yticks([10, 15, 20])
    ax.set_xlabel("Predicted RMSE (mrad)")
    ax.set_ylabel("Measured RMSE (mrad)")
    g = dict(color=cs.INK2, ls="none", marker="o", ms=3.8, mec=cs.INK2, mew=0.8)
    hs = [Line2D([], [], mfc=cs.INK2, label=f"per joint, {rho['joint']:+.2f}", **g),
          Line2D([], [], mfc="white", label=f"joint loop, {rho['cg']:+.2f}", **g),
          Line2D([], [], color=cs.MUTED, ls="none", marker="o", ms=3.0, mfc=cs.MUTED, mec=cs.MUTED,
                 label="other models")]
    ax.legend(handles=hs, loc="lower right", frameon=False, borderaxespad=0.1, handletextpad=0.2,
              title=r"Spearman $\rho_s$", title_fontsize=cs.FS, alignment="left", labelspacing=0.15)


def shared_legend(fig):
    hs, labs = [], []
    for c in LEG:
        st = cs.task_style(c)
        hs.append(Line2D([], [], color=st["color"], ls=st["ls"], lw=1.4 if c == REF else 1.0,
                         **mstyle(st, filled=True, ms=4.0)))
        labs.append(LEG_LABEL[c])
    meas = Line2D([], [], ls="none", marker="o", ms=4.0, mfc=cs.INK2, mec=cs.INK2, mew=0.8)
    pred = Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=cs.INK2, lw=0.8)
    hs.append((meas, pred))
    labs.append("measured / predicted from slow and white parts")
    hs.append(Rectangle((0, 0), 1, 1, facecolor=C_PREREG, edgecolor="none"))
    labs.append("preregistered interval")
    fig.legend(hs, labs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, handlelength=2.6,
               columnspacing=1.3, handletextpad=0.4, labelspacing=0.15, borderaxespad=0.0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})


def main():
    cs.apply_style()
    curve, cross, pred = load_a()
    ex, pr = load_b()
    tw, rho = load_c()
    fig = plt.figure(figsize=(cs.DOUBLE_COL, FIG_H))
    yb, h = 0.66, 1.52
    ax_a = ax_in(fig, 0.52, yb, 1.62, h)
    panel_a(ax_a, curve, cross, pred)
    ax_e = ax_in(fig, 3.30, yb, 0.62, h)
    ax_auc = ax_in(fig, 3.99, yb, 0.46, h)
    ax_d = ax_in(fig, 4.52, yb, 0.72, h)
    panel_b(ax_e, ax_auc, ax_d, ex, pr)
    ax_c = ax_in(fig, 5.85, yb, 1.25, h)
    panel_c(ax_c, tw, rho)
    shared_legend(fig)
    top = (yb + h + 0.40) / FIG_H
    cs.fig_label(fig, "a", 0.01 / cs.DOUBLE_COL, top)
    cs.fig_label(fig, "b", 2.38 / cs.DOUBLE_COL, top)
    cs.fig_label(fig, "c", 5.40 / cs.DOUBLE_COL, top)
    ax_a.set_title("Spurious torque after a low-pass filter", loc="left", fontsize=cs.FS, pad=3)
    cs.savefig(fig, "fig5")


if __name__ == "__main__":
    main()
