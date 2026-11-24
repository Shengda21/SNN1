"""Supplementary figures that moved out of the main text (position step, S5).

figS6.pdf  The signal-gain plane at the nominal condition N, both platforms (SARCOS, simulated arm): members,
           width sweep, scalar-scaling path and weight-space optima, as in main Fig. 2 but without the L_eq = 16
           curve; the zoom box marks the dense cluster near (1, 0) (inset, no connector lines).
           Data: e15_members.csv, e15_members_w16.csv, e21_ladder.csv (via fig2_plane.load / panel_data / draw).
figS7.pdf  Three panels.
           (a) Predicted against measured first-layer spike-flip rate at O1-M (prediction of Lemma 2: threshold at
               the mean, W1 and the input covariance only) for the E16 members (filled; detached reset hollow) and the
               original D-M members (dark edge); Spearman rank correlation in the titles; inset: first-layer unit SNR
               at O1-M of the window members and of the STE members.  (fig3_width.panel_c / inset_snr)
           (b) Layer-wise ablation (E17): change in the forward response r and in O1-M nMSE relative to the narrow
               triangular surrogate (HWHM 1/4) when HWHM 1 or 4 is used in layer 1 only, layers 2-3 only, or all
               layers; paired by training seed, mean +- SD over three seeds.  (fig3_width.panel_d_e17)
           (c) E18 knobs in the (beta, ||nu||^2) plane at O1-M, both platforms: first-layer membrane noise, input
               augmentation, the triangular width sweep, MLPs with bounded activation, the window members, STE
               (original and detached reset) and the noise-augmented net.  (fig3_width.panel_d_e18, values from
               e15_width_summary.csv)
All data loaders and panel functions are imported from fig2_plane.py and fig3_width.py.
Run:  python figS_position_extra.py     (writes build/fig/figS6.pdf and figS7.pdf; SNN29_PNG=<dir> for PNGs)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common_style as cs
import fig2_plane as f2
import fig3_width as f3

cs.FS = cs.FS_SMALL = 6.5
cs.FS_PANEL = 7.5

PLATS = ["sarcos", "sim"]
LAB = {"sarcos": "SARCOS", "sim": "Simulated arm"}
INSET_N = {"sarcos": [0.15, 0.33, 0.40, 0.62], "sim": [0.13, 0.30, 0.40, 0.44]}
DIRECT_N = {"STE": "STE", "B-A": "B-A", "MLP": "MLP"}


# ----------------------------------------------------------------------------- Fig. S6
def fig_s6():
    cs.apply_style()
    W, H = cs.DOUBLE_COL, 3.35
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(1, 2, left=0.068, right=0.988, top=0.925, bottom=0.30, wspace=0.14)
    for i, p in enumerate(PLATS):
        m15, w16, lad = f2.load(p)
        d = f2.panel_data(p, "N", m15, w16, lad)
        ax = fig.add_subplot(gs[0, i])
        pts = f2.all_points(d)
        xlim = (np.floor((min(pts[:, 0].min(), 1.0) - 0.03) * 20) / 20, 1.03)
        ylim = (0.0, pts[:, 1].max() * 1.08)
        f2.draw(ax, d, xlim, ylim, main_cond_o1m=False)
        box = f2.cluster_box(d)
        f2.label_families(ax, d, xlim, ylim, avoid=box, keys=DIRECT_N)
        ax.set_title(f"{LAB[p]}, nominal (N)", loc="left", fontsize=cs.FS, pad=2)
        cs.panel_label(ax, "ab"[i], x=-0.10, y=1.03, ha="left")
        ax.set_xlabel(r"Signal gain $\beta$", labelpad=1)
        if i == 0:
            ax.set_ylabel(r"Orthogonal noise $\|\nu\|^2$", labelpad=1)
        ins = ax.inset_axes(INSET_N[p])
        f2.draw(ins, d, box[:2], box[2:], main=False, main_cond_o1m=False)
        ins.set_xticks([])
        ins.set_yticks([])
        ins.grid(False)
        ins.set_facecolor("white")
        ind = ax.indicate_inset_zoom(ins, edgecolor=cs.INK2, lw=0.6, alpha=1.0)
        ind.rectangle.set_zorder(10)
        for cn in ind.connectors:  # box only: connector lines read as data curves
            cn.set_visible(False)
        for sp_ in ins.spines.values():
            sp_.set_visible(True)
            sp_.set_color(cs.INK2)
            sp_.set_linewidth(0.6)

    leg_kw = dict(frameon=False, fontsize=cs.FS, handletextpad=0.3, columnspacing=0.9, handlelength=1.5,
                  borderaxespad=0.0, borderpad=0.0)

    def mh(key):
        mk = cs.MK[key]
        return Line2D([], [], ls="none", marker=mk, ms=4.6, color=cs.C[key], mec="white", mew=0.5)
    h1 = [mh(k) for k, _, _ in f2.FAMILIES]
    l1 = [lab for _, _, lab in f2.FAMILIES]
    h2 = [Line2D([], [], ls="none", marker=cs.MK_SPACE[sp], ms=4.6 if sp != "W5" else 6.4, mfc="white", mec=cs.INK,
                 mew=0.9) for sp, _ in f2.SPACES]
    l2 = [lab for _, lab in f2.SPACES]
    h3 = [Line2D([0, 0.5, 1], [0, 0, 0], color=cs.C["D-S"], lw=0.9, marker="|", ms=4.5, mew=1.0, markevery=[1]),
          Line2D([], [], color=cs.C["width"], lw=1.0, marker="o", ms=2.0, mew=0),
          Line2D([], [], color=cs.C["width"], lw=0.7, ls=f2.W2STE_LS),
          Line2D([], [], color=cs.MUTED, lw=0.8),
          Line2D([], [], color=cs.INK2, lw=0.7, ls=f2.LEQ_LS[1])]
    l3 = ["scaling of one D-S member", "width sweep", "widest window to STE", "conditional-mean curve",
          "equal-risk curve through D-S (W0)"]
    lg1 = fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, 0.092), ncol=len(h1), **leg_kw)
    lg2 = fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.5, 0.046), ncol=len(h2), **leg_kw)
    fig.legend(h3, l3, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(h3), **leg_kw)
    fig.add_artist(lg1)
    fig.add_artist(lg2)
    cs.savefig(fig, "figS6")


# ----------------------------------------------------------------------------- Fig. S7
def fig_s7():
    cs.apply_style()
    W, H = cs.DOUBLE_COL, 4.55
    fig = plt.figure(figsize=(W, H))

    def axr(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    data = {}
    for p in PLATS:
        M = f3.members(p)
        data[p] = dict(M=M, S=f3.summary(p), F=f3.flips(p, M), snr=f3.snr_pooled(p), E17=f3.e17_values(M, p))

    b1, h1 = 2.88, 1.18                     # row 1 (a, b)
    # (a) flip prediction
    xa, wa = [0.50, 2.22], 1.30
    for j, p in enumerate(PLATS):
        ax = axr(xa[j], b1, wa, h1)
        rh = f3.panel_c(ax, data[p]["F"], p)
        ax.set_title(f"{LAB[p]}: " + rf"$\rho_s$ = {rh[0]:.2f} all, {rh[1]:.2f} window", fontsize=cs.FS,
                     color=cs.INK, pad=2)
        ax.set_xlabel("Predicted flip rate (Lemma 2)", labelpad=0.5)
        if j == 0:
            ax.set_ylabel("Measured flip rate", labelpad=2)
        l, b, w, h = f3.INSET_C[p]
        ins = axr(xa[j] + l * wa, b1 + b * h1, w * wa, h * h1)
        f3.inset_snr(ins, data[p]["snr"])
    cs.fig_label(fig, "a", 0.0 / W, (b1 + h1 + 0.24) / H)
    # (b) layer-wise ablation
    x17, w17, h17, g17 = 4.30, 2.30, 0.50, 0.12
    ax_r = axr(x17, b1 + h1 - h17, w17, h17)
    ax_R = axr(x17, b1 + h1 - 2 * h17 - g17, w17, h17)
    f3.panel_d_e17(ax_r, ax_R, {p: data[p]["E17"] for p in PLATS})
    hl = [Patch(facecolor=cs.C_PLACE[k], edgecolor="none") for k in ["L1", "L23", "all"]]
    ax_r.legend(hl, ["layer 1 only", "layers 2–3 only", "all layers"], ncol=3, frameon=False,
                loc="lower right", bbox_to_anchor=(1.0, 1.02), handlelength=0.8, handleheight=0.7,
                columnspacing=0.7, handletextpad=0.25, fontsize=cs.FS, borderaxespad=0)
    cs.fig_label(fig, "b", (x17 - 0.62) / W, (b1 + h1 + 0.24) / H)
    # (c) E18 knobs
    b2, h2 = 0.50, 1.72
    xc, wc = [0.55, 4.05], 2.95
    for j, p in enumerate(PLATS):
        ax = axr(xc[j], b2, wc, h2)
        f3.panel_d_e18(ax, data[p]["M"], data[p]["S"], p)
        f3.corner(ax, f"E18, {LAB[p].lower() if p == 'sim' else LAB[p]}, O1-M", loc="ul")
        ax.set_xlabel(r"Signal gain $\beta$", labelpad=0.5)
        ax.set_ylabel(r"$\|\nu\|^2$", labelpad=1)
        f3.legend_mlp(fig, W, H, xc[j] + wc + 0.02, b2 + h2 + 0.04)
    cs.fig_label(fig, "c", 0.0 / W, (b2 + h2 + 0.24) / H)

    # top legend: families and reset variants of (a)
    def fam_h(f):
        return Line2D([], [], ls="none", color=cs.C_FAM[f], marker=cs.MK_FAM[f], ms=cs.MS_FAM[f], mec="white", mew=0.35)
    h = [fam_h(f) for f in cs.FAMS]
    h += [Line2D([], [], ls="none", color=cs.C_FAM["ste"], marker="^", ms=cs.MS_FAM["ste"], mec="white", mew=0.35),
          Line2D([], [], ls="none", marker="o", ms=4.0, mfc=cs.MUTED, mec=cs.INK, mew=0.6),
          Line2D([], [], ls="none", marker="o", ms=4.0, mfc="white", mec=cs.INK2, mew=0.7)]
    lab = [f3.FAM_LAB3[f] for f in cs.FAMS] + ["STE", "original D-M members (dark edge)", "detached reset (hollow)"]
    fig.legend(h, lab, ncol=len(h), frameon=False, handlelength=1.0, columnspacing=0.8, handletextpad=0.3,
               fontsize=cs.FS, loc="center left", bbox_to_anchor=(0.0 / W, (H - 0.12) / H), borderaxespad=0)
    cs.savefig(fig, "figS7")


if __name__ == "__main__":
    fig_s6()
    fig_s7()
