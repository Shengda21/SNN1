"""Fig. 2 (fig:ste), Neurocomputing version: where the STE member sits and what it adds after rescaling.

Layout: 5.40 in x 3.4 in, 2 x 2 panels. Rows = platforms (arm = Panda in MuJoCo, SARCOS), columns = (a), (b).
(a) Signal gain beta and orthogonal residual power ||nu||^2 of the members at medium noise (O1-M), test role.
    Data: results/<p>/e15_members.csv (role = test, cond = O1:0.7 arm / O1:0.5 SARCOS; groups D-S, D-M window,
    D-M STE, MLP; one small marker per member, large marker = group mean), and the D-S / D-M ensembles in W0 and
    W1 from results/<p>/e21_ladder.csv (columns beta, nu2; cond = O1-M). Grey curves: equal nMSE,
    R = (1 - beta)^2 P_y + ||nu||^2 (P_y from e15_members.csv).
(b) E32: increment J = R_H - R_{H+X} of the fifth member X on the four window members H (the D-M windows) under
    three rules: no shrinkage (W0), fixed-direction scaling (Wc), joint reweighting (W1).
    Data: results/<p>/e32_fig2.csv (variant STE, new_mean, cap4, uf_b; quantity J_W0, J_Wc, J_W1; point, ci_lo,
    ci_hi = paired two-level 95% interval) and results/<p>/e32_summary.csv (variant new_m0..4, quantity
    J_<rule>_range: point = mean over the five new windows, ci_lo / ci_hi = minimum / maximum over them).
    X = STE member; new window of the same capacity (m0-m4 mean, bar = range); 4-unit narrow net (cap4);
    early-stopped member (uf_b: first epoch whose development error is <= the STE's).
Run: python nc_fig2_ste.py   (writes build/fig/nc_fig2.pdf and a 600-dpi PNG in NC_PNG)
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.environ.get("SNN29_SRC", str(Path(__file__).resolve().parent)))
import common_style as cs  # noqa: E402

PLATS = ["sim", "sarcos"]
TITLE = {"sim": "Simulated arm", "sarcos": "SARCOS"}
COND15 = {"sim": "O1:0.7", "sarcos": "O1:0.5"}
GROUPS = [("D-S", "D-S", "o"), ("D-M window", "D-M window", "s"), ("STE", "D-M STE", "^"), ("MLP", "MLP", "X")]
XLIM = {"sim": (0.58, 1.0), "sarcos": (0.72, 0.97)}
YLIM = {"sim": (0.18, 0.52), "sarcos": (0.15, 0.56)}
LEVELS = {"sim": [0.30, 0.35, 0.40, 0.45], "sarcos": [0.20, 0.30, 0.40]}
RULES = [("W0", "J_W0"), ("Wc", "J_Wc"), ("W1", "J_W1")]
OFF = {  # label offsets (points) of the ensemble points: (dictionary, rule)
    "sim": {("D-S", "W0"): (5, 3), ("D-S", "W1"): (-14, 5), ("D-M", "W0"): (-3, -11), ("D-M", "W1"): (5, -10)},
    "sarcos": {("D-S", "W0"): (5, 3), ("D-S", "W1"): (-2, 6), ("D-M", "W0"): (-3, -11), ("D-M", "W1"): (6, -4)},
}
XV = [  # (b) variants: key, label, colour, marker, dodge
    ("STE", "STE", cs.C["STE"], "^", -0.27),
    ("new", "new window", cs.C["D-S"], "o", -0.09),
    ("cap4", "narrow net", "#7a7872", "s", 0.09),
    ("uf_b", "early-stop", cs.C["D-T"], "D", 0.27),
]
H = 3.55


def members(p):
    m = cs.read(p, "e15_members.csv", ["member", "group", "role", "cond", "beta", "nu2", "Py"])
    m = m[(m.role == "test") & (m.cond == COND15[p])]
    return m, float(m.Py.iloc[0])


def ensembles(p):
    l = cs.read(p, "e21_ladder.csv", ["cond", "method", "space", "beta", "nu2"])
    l = l[l.cond == "O1-M"]
    return {(r.method, r.space): (float(r.beta), float(r.nu2)) for r in l.itertuples() if
            r.method in ("D-S", "D-M") and r.space in ("W0", "W1")}


def draw_plane(ax, p):
    m, py = members(p)
    E = ensembles(p)
    xlim, ylim = XLIM[p], YLIM[p]
    BB, NN = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    ax.contour(BB, NN, (1 - BB) ** 2 * py + NN, levels=LEVELS[p], colors=cs.GRID, linewidths=0.9, zorder=1)
    for key, grp, mk in GROUPS:
        g = m[m.group == grp]
        col = cs.C[key]
        ax.scatter(g.beta, g.nu2, s=7, marker=mk, color=col, alpha=0.45, linewidths=0, zorder=3)
        ax.scatter([g.beta.mean()], [g.nu2.mean()], s=30, marker=mk, color=col, edgecolors="white", linewidths=0.6,
                   zorder=5)
    for dn, mk in (("D-S", "o"), ("D-M", "s")):
        pts = np.array([E[(dn, "W0")], E[(dn, "W1")]])
        ax.plot(pts[:, 0], pts[:, 1], color=cs.C[dn], lw=0.7, ls=(0, (2.5, 1.2)), zorder=4)
        ax.scatter(pts[:, 0], pts[:, 1], s=26, marker=mk, facecolors="white", edgecolors=cs.C[dn], linewidths=1.1,
                   zorder=6)
        for sp, pt in zip(("W0", "W1"), pts):
            ax.annotate(sp, pt, xytext=OFF[p][(dn, sp)], textcoords="offset points", fontsize=7.5,
                        color=cs.shade(cs.C[dn], 0.2), zorder=7)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_ylabel(r"orth. residual $\|\nu\|^2$")
    ax.text(0.02, 0.96, TITLE[p], transform=ax.transAxes, ha="left", va="top", fontsize=cs.NC_FS, color=cs.INK,
            fontweight="bold")
    if p == "sim":
        ax.text(0.985, 0.04, "grey curves: equal nMSE", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=cs.MUTED)


def j_data(p):
    f = cs.read(p, "e32_fig2.csv", ["cond", "variant", "quantity", "point", "ci_lo", "ci_hi"])
    f = f[f.cond == "O1-M"]
    s = cs.read(p, "e32_summary.csv", ["cond", "variant", "quantity", "point", "ci_lo", "ci_hi"])
    s = s[(s.cond == "O1-M") & (s.variant == "new_m0..4")]
    out = {}
    for _, q in RULES:
        for key in ("STE", "cap4", "uf_b"):
            r = f[(f.variant == key) & (f.quantity == q)].iloc[0]
            out[(key, q)] = (r.point, r.ci_lo, r.ci_hi)
        r = f[(f.variant == "new_mean") & (f.quantity == q)].iloc[0]
        rg = s[s.quantity == q + "_range"].iloc[0]
        out[("new", q)] = (r.point, rg.ci_lo, rg.ci_hi)  # mean of the five windows, minimum, maximum
    return out


def draw_j(ax, p):
    d = j_data(p)
    for i, (_, q) in enumerate(RULES):
        for key, lab, col, mk, dx in XV:
            pt, lo, hi = d[(key, q)]
            x = i + dx
            if key == "new":  # range over the five new windows: wide pale bar
                ax.plot([x, x], [lo, hi], color=col, lw=3.0, solid_capstyle="butt", zorder=3, alpha=0.5)
            else:
                ax.plot([x, x], [lo, hi], color=col, lw=1.1, solid_capstyle="butt", zorder=3)
            ax.plot([x], [pt], marker=mk, ms=4.2, color=col, mec="white", mew=0.5, zorder=5)
    ax.axhline(0, color=cs.INK2, lw=0.7, zorder=2)
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(range(3))
    ax.set_xticklabels([r for r, _ in RULES])
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(r"$J = R_H - R_{H+X}$")
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.text(0.98, 0.96, TITLE[p], transform=ax.transAxes, ha="right", va="top", fontsize=cs.NC_FS, color=cs.INK,
            fontweight="bold")


def make():
    cs.apply_style_nc()
    W = cs.NC_W
    fig = plt.figure(figsize=(W, H))
    xa, wa = 0.62, 2.18
    xb, wb = 3.38, 1.97
    top = H - 0.50
    hh, gap = 1.05, 0.34
    for i, p in enumerate(PLATS):
        y0 = top - (i + 1) * hh - i * gap
        axa = fig.add_axes([xa / W, y0 / H, wa / W, hh / H])
        axb = fig.add_axes([xb / W, y0 / H, wb / W, hh / H])
        draw_plane(axa, p)
        draw_j(axb, p)
        axa.set_xlabel(r"signal gain $\beta$", labelpad=1)  # each plane keeps its own x tick labels
        if i == 0:
            axb.set_xticklabels([])
    fig.text(4.0 / W, 0.03, "W0: sum to one,  Wc: one output scale,\nW1: sum \u2264 1",
             ha="center", va="bottom", fontsize=7.5, color=cs.INK2, linespacing=1.0)
    ha = [Line2D([], [], ls="none", marker=mk, ms=4.2, color=cs.C[k], mec="white", mew=0.4) for k, _, mk in GROUPS]
    la = ["D-S members", "D-M windows", "STE", "MLP"]
    ha += [Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=cs.C["D-S"], mew=1.1),
           Line2D([], [], ls="none", marker="s", ms=5, mfc="white", mec=cs.C["D-M"], mew=1.1)]
    la += ["D-S ensemble", "D-M ensemble"]
    fig.legend(ha, la, ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.36 / W, 1.0), handlelength=1.0,
               columnspacing=0.9, handletextpad=0.3, fontsize=7.5, borderaxespad=0.0, labelspacing=0.25)
    hb = [Line2D([], [], color=c, lw=1.1, marker=mk, ms=4.2, mec="white", mew=0.4) for _, _, c, mk, _ in XV]
    lb = [lab for _, lab, _, _, _ in XV]
    fig.legend(hb, lb, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=((xb + 0.15) / W, 1.0),
               handlelength=1.0, columnspacing=0.9, handletextpad=0.3, fontsize=7.5, borderaxespad=0.0,
               labelspacing=0.25)
    cs.panel_letter_nc(fig, "a", 0.0, H - 0.03, W, H)
    cs.panel_letter_nc(fig, "b", xb - 0.10, H - 0.03, W, H)
    cs.savefig_nc(fig, "nc_fig2")
    return fig


if __name__ == "__main__":
    make()
