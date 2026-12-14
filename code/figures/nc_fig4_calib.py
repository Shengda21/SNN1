"""Fig. 4 (fig:calib), Neurocomputing version: input correlation and label source decide whether the gap can be removed.

Layout: 5.40 in x 3.4 in, 2 x 2 panels.
Top row (E34, rule W1): Delta = R_{D-S} - R_{D-M} (positive: D-M better) after four input front-ends
  (none / diagonal covariance / full covariance / known noise variance) for the original O1-M condition and the
  matched conditions (the same 14 position and velocity channels perturbed, rho = 0.5 and 0.7); one panel per platform.
  Data: results/<p>/e34_fig4.csv (quantity = Delta, dict = DS-DM, rule = W1, front = none/diag/full/oracle;
  point, ci_lo, ci_hi = paired two-level 95% interval). cond: arm orig_O1_0.70 / pr14_0.50 / pr14_0.70, SARCOS
  orig_O1_0.50 / pr14_0.50 / pr14_0.70. The second tick line is the share of the input perturbation power removed
  by the front-end in the original O1-M condition (quantity = input_removed_fraction, front_ref = raw).
Bottom row (E35, rule W1): R_{S2} - R_{S1} (nMSE; positive: calibration without target labels is worse), for the
  four designs dir1, dir2, mean of both directions (cross_mean) and same-source equal budget (same_mean).
  Data: results/<p>/e35_fig4.csv (stat = S2-S1, rule = W1, dict = D-S / D-M, design; point, ci_lo, ci_hi paired
  95% interval). (c) O1-M, both platforms; (d) payload change P1 (arm only).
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
FRONTS = [("none", "none"), ("diag", "diagonal"), ("full", "full"), ("oracle", "known\nvariance")]
CONDS = {  # platform -> list of (e34 cond, label, colour, marker, dodge)
    "sim": [("orig_O1_0.70", "original O1-M", cs.INK, "o", -0.22),
            ("pr14_0.50", "matched, ρ = 0.5", cs.MUTED, "s", 0.0),
            ("pr14_0.70", "matched, ρ = 0.7", cs.INK, "D", 0.22)],
    "sarcos": [("orig_O1_0.50", "original O1-M", cs.INK, "o", -0.22),
               ("pr14_0.50", "matched, ρ = 0.5", cs.MUTED, "s", 0.0),
               ("pr14_0.70", "matched, ρ = 0.7", cs.INK, "D", 0.22)],
}
ORIG = {"sim": "orig_O1_0.70", "sarcos": "orig_O1_0.50"}
DESIGNS = [("dir1", "direction\n1"), ("dir2", "direction\n2"), ("cross_mean", "mean of\ndirections"),
           ("same_mean", "same\nsource")]
H = 3.65


def e34(p):
    d = cs.read(p, "e34_fig4.csv", ["cond", "quantity", "dict", "rule", "front", "point", "ci_lo", "ci_hi"])
    return d


def panel_delta(ax, p, d, first):
    for cond, lab, col, mk, dx in CONDS[p]:
        xs, ys = [], []
        for i, (f, _) in enumerate(FRONTS):
            r = d[(d.quantity == "Delta") & (d.rule == "W1") & (d.cond == cond) & (d.front == f)].iloc[0]
            x = i + dx
            ax.plot([x, x], [r.ci_lo, r.ci_hi], color=col, lw=1.1, solid_capstyle="butt", zorder=3)
            xs.append(x)
            ys.append(r.point)
        ax.plot(xs, ys, color=col, lw=0.7, alpha=0.7, zorder=2)
        hollow = (mk == "D")
        ax.plot(xs, ys, ls="none", marker=mk, ms=4.2, mfc="white" if hollow else col,
                mec=col if hollow else "white", mew=1.0 if hollow else 0.5, zorder=5)
    ax.axhline(0, color=cs.INK2, lw=0.7, zorder=1)
    # share of the input perturbation removed (original condition)
    frac = {}
    for f, _ in FRONTS:
        r = d[(d.quantity == "input_removed_fraction") & (d.cond == ORIG[p]) & (d.front == f)].iloc[0]
        frac[f] = r.point
    labs = []
    for f, name in FRONTS:
        pct = "" if f == "none" else f"{100 * frac[f]:.0f}%"
        if f == "oracle":
            labs.append(f"known var.\n{pct}")
        elif f == "none":
            labs.append(f"none\n0%")
        else:
            labs.append(f"{name}\n{pct}")
    ax.set_xticks(range(len(FRONTS)))
    ax.set_xticklabels(labs, linespacing=1.0)
    ax.set_xlim(-0.55, len(FRONTS) - 0.45)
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


def panel_e35(ax, series, ylab):
    """series: list of (platform, target, dict, colour, marker, dodge)."""
    for p, tgt, dn, col, mk, dx in series:
        xs, ys = [], []
        for i, (des, _) in enumerate(DESIGNS):
            r = e35_vals(p, tgt, dn, des)
            x = i + dx
            ax.plot([x, x], [r.ci_lo, r.ci_hi], color=col, lw=1.1, solid_capstyle="butt", zorder=3)
            ax.plot([x], [r.point], marker=mk, ms=4.2, color=col, mec="white", mew=0.5, zorder=5)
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
    y_bot = 0.50
    D = {p: e34(p) for p in ("sim", "sarcos")}
    axs = {}
    for k, p in enumerate(("sim", "sarcos")):
        ax = fig.add_axes([(xa, xb)[k] / W, y_top / H, w / W, h / H])
        panel_delta(ax, p, D[p], first=(k == 0))
        ax.set_xlabel("input front end (share of input perturbation\nremoved, original O1-M)", fontsize=7.5, labelpad=2, linespacing=1.0)
        axs[p] = ax
    # bottom row
    col = {"D-S": cs.C["D-S"], "D-M": cs.C["D-M"]}
    mk = {"sim": "s", "sarcos": "o"}
    axc = fig.add_axes([xa / W, y_bot / H, w / W, h / H])
    ser = []
    for dn, dx0 in (("D-S", -0.24), ("D-M", -0.08)):
        ser.append(("sim", "O1-M", dn, col[dn], "s", dx0))
    for dn, dx0 in (("D-S", 0.08), ("D-M", 0.24)):
        ser.append(("sarcos", "O1-M", dn, col[dn], "o", dx0))
    panel_e35(axc, ser, True)
    axd = fig.add_axes([xb / W, y_bot / H, w / W, h / H])
    ser = [("sim", "P1", "D-S", col["D-S"], "s", -0.12), ("sim", "P1", "D-M", col["D-M"], "s", 0.12)]
    panel_e35(axd, ser, False)
    axc.set_title("O1-M", fontsize=cs.NC_FS, fontweight="bold", pad=2)
    axd.set_title("payload change P1 (arm)", fontsize=cs.NC_FS, fontweight="bold", pad=2)
    # legends
    hc = [Line2D([], [], ls="none", marker=m, ms=4.2, mfc="white" if m == "D" else c, mec=c if m == "D" else "white",
                 mew=1.0 if m == "D" else 0.4) for _, _, c, m, _ in CONDS["sim"]]
    fig.legend(hc, [l for _, l, _, _, _ in CONDS["sim"]], ncol=3, frameon=False, loc="upper left",
               bbox_to_anchor=(0.0, 1.0), handlelength=1.0, columnspacing=1.2, handletextpad=0.3, fontsize=7.5,
               borderaxespad=0.0)
    hd = [Line2D([], [], ls="none", marker="s", ms=4.2, color=col["D-S"], mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="s", ms=4.2, color=col["D-M"], mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="s", ms=4.2, color=cs.INK2, mec="white", mew=0.4),
          Line2D([], [], ls="none", marker="o", ms=4.2, color=cs.INK2, mec="white", mew=0.4)]
    fig.legend(hd, ["D-S", "D-M", "arm", "SARCOS"], ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5 + 0.02, 0.0), handlelength=1.0, columnspacing=1.2, handletextpad=0.3,
               fontsize=7.5, borderaxespad=0.0)
    cs.panel_letter_nc(fig, "a", 0.0, y_top + h + 0.30, W, H)
    cs.panel_letter_nc(fig, "b", xb - 0.5, y_top + h + 0.30, W, H)
    cs.panel_letter_nc(fig, "c", 0.0, y_bot + h + 0.30, W, H)
    cs.panel_letter_nc(fig, "d", xb - 0.5, y_bot + h + 0.30, W, H)
    cs.savefig_nc(fig, "nc_fig4")
    return fig


if __name__ == "__main__":
    make()
