"""Fig. 4 (fig:calib), Neurocomputing version: input correlation and label source decide whether the gap can be removed.

Layout: 5.40 in x 3.85 in, 2 x 2 panels.
Top row (E34, rule W1): Delta = R_{D-S} - R_{D-M} (positive: D-M better) after the input front-ends none / diagonal
  covariance / full covariance / known noise variance for the original O1-M condition and the matched conditions (the
  same 14 position and velocity channels perturbed, rho = 0.5 and 0.7); one panel per platform. In the arm panel the
  front-end "full + difference-based V" (E39: noise variance estimated from the first differences along each
  trajectory) sits between full and known variance.
  Data: results/<p>/e34_fig4.csv (quantity = Delta, dict = DS-DM, rule = W1, front = none / diag / full / oracle;
  point, ci_lo, ci_hi = paired two-level 95% interval; quantity = input_removed_fraction gives the share of the input
  perturbation removed in the original O1-M condition). cond: arm orig_O1_0.70 / pr14_0.50 / pr14_0.70, SARCOS
  orig_O1_0.50 / pr14_0.50 / pr14_0.70.
  Difference-based front (arm only): results/sim/e39_front_orig_e34.csv (test = orig, original test set: filled
  markers with interval) and results/sim/e39_front_e39_e34.csv (test = e39, new E39 trajectories: hollow ring, no
  interval); columns stat = Delta, dict = DS-DM, rule = W1, front = full_diff, cond as above.
Bottom row (E35, rule W1): R_{S2} - R_{S1} (nMSE; positive: calibration without target labels is worse) for the four
  designs dir1, dir2, mean of both directions (cross_mean) and same-source equal budget (same_mean).
  Data: results/<p>/e35_fig4.csv (stat = S2-S1, rule = W1, dict = D-S / D-M, design). (c) O1-M, both platforms;
  (d) payload change P1 (arm only), where S2 with the difference-based variance (stat = S2d-S1, squares -> diamonds)
  is added from results/sim/e39_lf_orig_summary.csv (filled) and results/sim/e39_lf_e39_summary.csv (hollow = E39
  data), columns target = P1, rule = W1, dict, design, stat = S2d-S1.
Run: python nc_fig4_calib.py   (writes build/fig/nc_fig4.pdf and a 600-dpi PNG in NC_PNG)
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.environ.get("SNN29_SRC", str(Path(__file__).resolve().parent)))
import common_style as cs  # noqa: E402

TITLE = {"sim": "Simulated arm", "sarcos": "SARCOS"}
FRONTS = {
    "sim": [("none", "none"), ("diag", "diagonal"), ("full", "full"), ("full_diff", "full +\ndiff. $\hat{V}$"),
            ("oracle", "known\nvariance")],
    "sarcos": [("none", "none"), ("diag", "diagonal"), ("full", "full"), ("oracle", "known\nvariance")],
}
CONDS = [("pr_orig", "original O1-M", cs.INK, "o", -0.24),
         ("pr14_0.50", "matched, ρ = 0.5", cs.MUTED, "s", 0.0),
         ("pr14_0.70", "matched, ρ = 0.7", cs.INK2, "v", 0.24)]
ORIG = {"sim": "orig_O1_0.70", "sarcos": "orig_O1_0.50"}
DESIGNS = [("dir1", "direction\n1"), ("dir2", "direction\n2"), ("cross_mean", "mean of\ndirections"),
           ("same_mean", "same\nsource")]
H = 3.85


def cond_name(p, c):
    return ORIG[p] if c == "pr_orig" else c


def e34(p):
    return cs.read(p, "e34_fig4.csv", ["cond", "quantity", "dict", "rule", "front", "point", "ci_lo", "ci_hi"])


def e39_front(test):
    """Delta (W1, D-S minus D-M) of the difference-based front: {cond: (point, ci_lo, ci_hi)}."""
    d = cs.read("sim", f"e39_front_{test}_e34.csv", ["test", "cond", "stat", "dict", "rule", "front", "point", "ci_lo",
                                                     "ci_hi"])
    d = d[(d.stat == "Delta") & (d.dict == "DS-DM") & (d.rule == "W1") & (d.front == "full_diff")]
    return {r.cond: (float(r.point), float(r.ci_lo), float(r.ci_hi)) for r in d.itertuples()}


def panel_delta(ax, p, d, first):
    fronts = FRONTS[p]
    new_orig = e39_front("orig") if p == "sim" else {}
    new_e39 = e39_front("e39") if p == "sim" else {}
    for key, lab, col, mk, dx in CONDS:
        cond = cond_name(p, key)
        xs, ys = [], []
        for i, (f, _) in enumerate(fronts):
            if f == "full_diff":
                pt, lo, hi = new_orig[cond]
            else:
                r = d[(d.quantity == "Delta") & (d.rule == "W1") & (d.cond == cond) & (d.front == f)].iloc[0]
                pt, lo, hi = float(r.point), float(r.ci_lo), float(r.ci_hi)
            x = i + dx
            ax.plot([x, x], [lo, hi], color=col, lw=1.1, solid_capstyle="butt", zorder=3)
            xs.append(x)
            ys.append(pt)
            if f == "full_diff":  # E39 new data: hollow ring around the same position
                ax.plot([x], [new_e39[cond][0]], ls="none", marker=mk, ms=7.2, mfc="none", mec=col, mew=0.9,
                        zorder=6)
        ax.plot(xs, ys, color=col, lw=0.7, alpha=0.7, zorder=2)
        ax.plot(xs, ys, ls="none", marker=mk, ms=4.2, color=col, mec="white", mew=0.5, zorder=5)
    ax.axhline(0, color=cs.INK2, lw=0.7, zorder=1)
    frac = {}
    for f, _ in fronts:
        if f == "full_diff":
            continue
        r = d[(d.quantity == "input_removed_fraction") & (d.cond == ORIG[p]) & (d.front == f)].iloc[0]
        frac[f] = r.point
    labs = []
    for f, name in fronts:
        if f == "none":
            labs.append("none\n0%")
        elif f == "full_diff":
            labs.append(name)
        elif f == "oracle":
            labs.append(f"known\nvar.\n{100 * frac[f]:.0f}%")
        else:
            labs.append(f"{name}\n{100 * frac[f]:.0f}%")
    ax.set_xticks(range(len(fronts)))
    ax.set_xticklabels(labs, linespacing=1.0, fontsize=7.5)
    ax.set_xlim(-0.55, len(fronts) - 0.45)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_title(TITLE[p], fontsize=cs.NC_FS, fontweight="bold", pad=2)
    if first:
        ax.set_ylabel(r"$\Delta = R_{\mathrm{D\text{-}S}} - R_{\mathrm{D\text{-}M}}$")


def e35_vals(p, tgt, dict_, design):
    d = cs.read(p, "e35_fig4.csv", ["target", "dict", "rule", "design", "stat", "point", "ci_lo", "ci_hi"])
    r = d[(d.target == tgt) & (d.dict == dict_) & (d.rule == "W1") & (d.design == design) & (d.stat == "S2-S1")]
    return r.iloc[0]


def lf_vals(test, dict_, design):
    d = cs.read("sim", f"e39_lf_{test}_summary.csv", ["target", "dict", "rule", "design", "stat", "point", "ci_lo",
                                                      "ci_hi"])
    r = d[(d.target == "P1") & (d.dict == dict_) & (d.rule == "W1") & (d.design == design) & (d.stat == "S2d-S1")]
    return r.iloc[0]


def draw_series(ax, getter, dx, col, mk, hollow=False, ms=4.0):
    for i, (des, _) in enumerate(DESIGNS):
        r = getter(des)
        x = i + dx
        ax.plot([x, x], [r.ci_lo, r.ci_hi], color=col, lw=0.9 if hollow else 1.1, solid_capstyle="butt", zorder=3)
        ax.plot([x], [r.point], ls="none", marker=mk, ms=ms, mfc="white" if hollow else col,
                mec=col if hollow else "white", mew=1.0 if hollow else 0.5, zorder=5)


def style_e35(ax, ylab):
    ax.axhline(0, color=cs.INK2, lw=0.7, zorder=1)
    ax.set_xticks(range(len(DESIGNS)))
    ax.set_xticklabels([l for _, l in DESIGNS], linespacing=1.0)
    ax.set_xlim(-0.55, len(DESIGNS) - 0.45)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    if ylab:
        ax.set_ylabel(r"$R_{S2} - R_{S1}$")


def make():
    cs.apply_style_nc()
    W = cs.NC_W
    fig = plt.figure(figsize=(W, H))
    xa, xb, w = 0.66, 3.22, 2.12
    h = 0.80
    y_top = H - 0.68 - h
    y_bot = 0.62
    D = {p: e34(p) for p in ("sim", "sarcos")}
    for k, p in enumerate(("sim", "sarcos")):
        ax = fig.add_axes([(xa, xb)[k] / W, y_top / H, w / W, h / H])
        panel_delta(ax, p, D[p], first=(k == 0))
        ax.set_xlabel("input front end (share of input perturbation\nremoved, original O1-M)", fontsize=7.5,
                      labelpad=6, linespacing=1.0)
    col = {"D-S": cs.C["D-S"], "D-M": cs.C["D-M"]}
    # (c) O1-M, both platforms
    axc = fig.add_axes([xa / W, y_bot / H, w / W, h / H])
    for p, mk_, offs in (("sim", "s", (-0.24, -0.08)), ("sarcos", "o", (0.08, 0.24))):
        for dn, dx0 in zip(("D-S", "D-M"), offs):
            draw_series(axc, lambda des, p=p, dn=dn: e35_vals(p, "O1-M", dn, des), dx0, col[dn], mk_, ms=4.2)
    style_e35(axc, True)
    # (d) P1 (arm): S2 (squares), S2 with the difference-based variance (diamonds; hollow = E39 data)
    axd = fig.add_axes([xb / W, y_bot / H, w / W, h / H])
    for dn, dx_s, dx_d, dx_h in (("D-S", -0.38, -0.04, 0.26), ("D-M", -0.24, 0.10, 0.40)):
        draw_series(axd, lambda des, dn=dn: e35_vals("sim", "P1", dn, des), dx_s, col[dn], "s", ms=3.8)
        draw_series(axd, lambda des, dn=dn: lf_vals("orig", dn, des), dx_d, col[dn], "D", ms=3.6)
        draw_series(axd, lambda des, dn=dn: lf_vals("e39", dn, des), dx_h, col[dn], "D", hollow=True, ms=3.8)
    style_e35(axd, False)
    axc.set_title("O1-M", fontsize=cs.NC_FS, fontweight="bold", pad=2)
    axd.set_title("payload change P1 (arm)", fontsize=cs.NC_FS, fontweight="bold", pad=2)
    # legends
    hc = [Line2D([], [], ls="none", marker=m, ms=4.2, color=c, mec="white", mew=0.4) for _, _, c, m, _ in CONDS]
    hc.append(Line2D([], [], ls="none", marker="o", ms=7.0, mfc="none", mec=cs.INK, mew=0.9))
    fig.legend(hc, [l for _, l, _, _, _ in CONDS] + ["new data (E39)"], ncol=4, frameon=False, loc="upper left",
               bbox_to_anchor=(0.0, 1.0), handlelength=1.0, columnspacing=0.9, handletextpad=0.3, fontsize=7.5,
               borderaxespad=0.0)
    hd = [Line2D([], [], ls="none", marker="s", ms=4.2, color=col["D-S"], mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="s", ms=4.2, color=col["D-M"], mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="s", ms=4.2, color=cs.INK2, mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="o", ms=4.2, color=cs.INK2, mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="D", ms=4.0, color=cs.INK2, mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="D", ms=4.0, mfc="white", mec=cs.INK2, mew=1.0)]
    fig.legend(hd, ["D-S", "D-M", "arm", "SARCOS", "(d) difference-based $\hat{V}$", "new data (E39)"], ncol=3,
               frameon=False, loc="lower center", bbox_to_anchor=(0.5 + 0.02, 0.0), handlelength=1.0,
               columnspacing=1.0, handletextpad=0.3, fontsize=7.5, borderaxespad=0.0, labelspacing=0.2)
    cs.panel_letter_nc(fig, "a", 0.0, y_top + h + 0.30, W, H)
    cs.panel_letter_nc(fig, "b", xb - 0.5, y_top + h + 0.30, W, H)
    cs.panel_letter_nc(fig, "c", 0.0, y_bot + h + 0.30, W, H)
    cs.panel_letter_nc(fig, "d", xb - 0.5, y_bot + h + 0.30, W, H)
    cs.savefig_nc(fig, "nc_fig4")
    return fig


if __name__ == "__main__":
    make()
