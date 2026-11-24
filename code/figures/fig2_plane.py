"""Fig. 2 (fig:plane): the signal-gain / orthogonal-noise plane at medium noise (O1-M), one row, 7.16 x 2.6 in.

Panels: SARCOS and simulated arm, both at O1-M. Each panel shows
  * member families at (beta, ||nu||^2) on the test role (e15_members.csv, role = test):
    large marker = family mean of the per-seed means, small markers = per-seed means
    (D-S seed = outer_seed with five members; D-M window = the four window members of a seed);
  * the scalar-scaling path (c*beta, c^2*||nu||^2), c in [0.5, 1.1], of one seed member (tick at c = 1);
  * the E16 width sweep (e15_members_w16.csv, HWHM 1/16-4): thin lines = per-family (tri/sig/atan/sre)
    means per HWHM, thick line = mean of the four families, dashed = widest window to the STE family mean;
  * weight-space optima of D-S and D-M in W0, W1, W3 and W5 (input estimator + W1), e21_ladder.csv columns
    beta, nu2; arrows: D-S W0 -> W1 ("rescaling") and D-S W1 -> W5 ("input-side attenuation");
  * the conditional-mean curve ||nu||^2 = beta (1 - beta) P_y (P_y from e15 column Py) and the iso-risk curves
    through the D-S W0 optimum for L_eq = 1, (1-beta)^2 P_y + ||nu||^2 = R, and L_eq = 16,
    (1-beta)^2 P_y + ||nu||^2/16 = const (1/L_eq power reduction of a task filter for white observation noise).
The nominal-condition panels (with the zoom inset) and the E18 knobs are in Figs. S6 and S7
(figS_position_extra.py), which import load / panel_data / draw / cluster_box / label_families from here.
Run:  python fig2_plane.py      (writes build/fig/fig2.pdf)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common_style as cs

cs.FS = cs.FS_SMALL = 6.5  # compact version for the 12-page budget (never below 6.5 pt)
cs.FS_PANEL = 7.5

COND_COLS = ["O1-M"]
ROWS = ["sarcos", "sim"]
INCLUDE_CAP4 = False  # E14 cap4 members (optional)
# (key, e15 group, legend label)
FAMILIES = [
    ("D-S", "D-S", "seed members (D-S)"),
    ("D-M window", "D-M window", "window-surrogate members (D-M)"),
    ("STE", "D-M STE", "STE member"),
    ("B-L", "B-L", "learned-width net (B-L)"),
    ("B-A", "B-A", "noise-augmented net (B-A)"),
    ("MLP", "MLP", "MLP"),
] + ([("cap4", "E14 cap4", "E14 cap4")] if INCLUDE_CAP4 else [])
SPACES = [("W0", "simplex (W0)"), ("W1", "+ null, Σw ≤ 1 (W1)"), ("W3", "per-joint + null (W3)"),
          ("W5", "+ input estimator (W5)")]
SCALE_C = np.linspace(0.5, 1.1, 61)
LEQ = (1, 16)
LEQ_LS = {1: (0, (4, 2)), 16: (0, (1, 1.3))}
W2STE_LS = (0, (3, 1.2, 1, 1.2))  # widest window -> STE (dash-dot)
OPT_LS = {"D-S": "-", "D-M": (0, (2, 1))}  # ladder lines joining the optima
W16_FAMS = ["tri", "sig", "atan", "sre"]
W16_HWHM = (0.0625, 4.0)  # HWHM range of the width sweep drawn in the plane
DIRECT = {"STE": "STE"}  # direct labels (outside insets)
FIG_H = 2.6  # in
INSET = {}  # no inset in the main figure (the nominal panels with the zoom inset are Fig. S6)
# arrow annotations (D-S): text anchor (axes fraction) and alignment, per platform; thin leader to the arrow midpoint
ARROWS = {
    "sarcos": {"rescale": ((0.12, 0.575), "left"), "attenuate": ((0.69, 0.30), "left")},
    "sim": {"rescale": ((0.07, 0.68), "left"), "attenuate": ((0.22, 0.12), "left")},
}
# label of the width sweep: text position (axes fraction) and anchor index of the sweep point it points to
WIDTH_LABEL = {"sarcos": ((0.60, 0.82), -3), "sim": ((0.50, 0.82), -3)}
CURVE_LABEL = {"sarcos": {"leq16": ((0.80, 0.56), "L_eq = 16")}, "sim": {"leq16": ((0.80, 0.56), "L_eq = 16")}}


def load(platform):
    m15 = cs.read(platform, "e15_members.csv", ["member", "group", "role", "cond", "beta", "nu2", "Py", "seed",
                                                  "outer_seed"])
    w16 = cs.read(platform, "e15_members_w16.csv", ["member", "role", "cond", "beta", "nu2"])
    lad = cs.read(platform, "e21_ladder.csv", ["cond", "method", "space", "beta", "nu2", "Py"])
    m15 = m15[m15.role == "test"]
    w16 = w16[w16.role == "test"].copy()
    parsed = w16["member"].apply(cs.parse_w16)
    w16["fam"] = [p[0] for p in parsed]
    w16["H"] = w16["hwhm"] if "hwhm" in w16.columns else [p[1] for p in parsed]
    return m15, w16, lad


def panel_data(platform, cond, m15, w16, lad):
    c15 = cs.E15_COND[platform][cond]
    mc = m15[m15.cond == c15]
    d = {"Py": float(mc["Py"].iloc[0]), "fam": {}, "sol": {}, "width": {}}
    for key, grp, _ in FAMILIES:
        sub = mc[mc.group == grp]
        if sub.empty:
            continue
        scol = "outer_seed" if grp == "D-S" else "seed"
        per = sub.groupby(scol)[["beta", "nu2"]].mean()
        d["fam"][key] = (per, per.mean())
    mem = mc[mc.member == f"ds_{cs.STRONG[platform]}_s0_m0"].iloc[0]
    d["scale_member"] = (float(mem.beta), float(mem.nu2))
    wc = w16[(w16.cond == c15) & (w16.H >= W16_HWHM[0] - 1e-9) & (w16.H <= W16_HWHM[1] + 1e-9)]
    for f in W16_FAMS:
        g = wc[wc.fam == f].groupby("H")[["beta", "nu2"]].mean().sort_index()
        if len(g):
            d["width"][f] = g
    if d["width"]:
        allw = wc[wc.fam.isin(W16_FAMS)].groupby(["fam", "H"])[["beta", "nu2"]].mean()
        d["width_mean"] = allw.groupby("H").mean().sort_index()
    lc = lad[lad.cond == cond]
    for dn in ("D-S", "D-M"):
        for sp, _ in SPACES:
            r = lc[(lc.method == dn) & (lc.space == sp)]
            if len(r):
                d["sol"][(dn, sp)] = (float(r.beta.iloc[0]), float(r.nu2.iloc[0]))
    r0 = lc[(lc.method == "D-S") & (lc.space == "W0")].iloc[0]
    d["iso_anchor"] = (float(r0.beta), float(r0.nu2))
    return d


def all_points(d):
    pts = []
    for per, _ in d["fam"].values():
        pts += list(zip(per.beta, per.nu2))
    pts += list(d["sol"].values())
    b, n = d["scale_member"]
    pts += [(SCALE_C[0] * b, SCALE_C[0] ** 2 * n), (SCALE_C[-1] * b, SCALE_C[-1] ** 2 * n)]
    for g in d["width"].values():
        pts += list(zip(g.beta, g.nu2))
    return np.array(pts)


def cluster_box(d):
    """Bounding box of the dense cluster near (1, 0): window-like members and the optima."""
    pts = []
    for k in ("D-S", "D-M window", "B-L", "MLP"):
        if k in d["fam"]:
            pts += list(zip(d["fam"][k][0].beta, d["fam"][k][0].nu2))
    pts += list(d["sol"].values())
    pts = np.array(pts)
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    px, py = 0.25 * (x1 - x0), 0.30 * (y1 - y0)  # margin keeps the zoom box visible around the markers
    return x0 - px, x1 + px, max(0.0, y0 - py), y1 + py


def draw(ax, d, xlim, ylim, main=True, main_cond_o1m=True):
    Py = d["Py"]
    bb = np.linspace(0.0, 1.0, 600)
    ax.plot(bb, bb * (1 - bb) * Py, color=cs.MUTED, lw=0.8, zorder=1)
    b0, n0 = d["iso_anchor"]
    xx = np.linspace(min(xlim[0], 0.0), 1.0 + 0.6, 1200)
    for L in LEQ:
        if L > 1 and not main_cond_o1m:  # L_eq > 1 (white-noise filter gain) only where observation noise exists
            continue
        RL = (1 - b0) ** 2 * Py + n0 / L
        yy = L * (RL - (1 - xx) ** 2 * Py)
        yy[yy < 0] = np.nan
        ax.plot(xx, yy, color=cs.INK2, lw=0.7, ls=LEQ_LS[L], zorder=1)
    # scalar-scaling path
    b, n = d["scale_member"]
    ax.plot(SCALE_C * b, SCALE_C ** 2 * n, color=cs.C["D-S"], lw=0.9, zorder=2, solid_capstyle="round")
    ax.plot([b], [n], marker="|", color=cs.C["D-S"], ms=4.5, mew=1.0, zorder=2)
    # width sweep
    for g in d["width"].values():
        ax.plot(g.beta, g.nu2, color=cs.C["width"], lw=0.4, alpha=0.55, zorder=3)
    ste = d["fam"].get("STE", (None, None))[1]
    if "width_mean" in d:
        g = d["width_mean"]
        ax.plot(g.beta, g.nu2, color=cs.C["width"], lw=1.0, marker="o", ms=2.0, mew=0, zorder=3)
        if ste is not None:
            ax.plot([g.beta.iloc[-1], ste.beta], [g.nu2.iloc[-1], ste.nu2], color=cs.C["width"], lw=0.7,
                    ls=W2STE_LS, zorder=2)
    # member families
    for key, _, _ in FAMILIES:
        if key not in d["fam"]:
            continue
        per, mean = d["fam"][key]
        col, mk = cs.C[key], cs.MK[key]
        unfilled = mk in ("x", "+")
        ax.scatter(per.beta, per.nu2, s=5 if main else 8, marker=mk, color=col, alpha=0.45,
                   linewidths=0.8 if unfilled else 0.0, zorder=4)
        kw = dict(color=col, linewidths=1.2) if unfilled else dict(color=col, edgecolors="white", linewidths=0.5)
        ax.scatter([mean.beta], [mean.nu2], s=24 if main else 28, marker=mk, zorder=6, **kw)
    # weight-space optima
    for dn in ("D-S", "D-M"):
        pts = [d["sol"][(dn, sp)] for sp, _ in SPACES if (dn, sp) in d["sol"]]
        if pts:
            p = np.array(pts)
            ax.plot(p[:, 0], p[:, 1], color=cs.C[dn], lw=0.6, alpha=0.8, ls=OPT_LS[dn], zorder=5)
        for sp, _ in SPACES:
            if (dn, sp) in d["sol"]:
                x, y = d["sol"][(dn, sp)]
                ax.scatter([x], [y], s=22 if sp != "W5" else 42, marker=cs.MK_SPACE[sp], facecolors="white",
                           edgecolors=cs.C[dn], linewidths=0.9, zorder=7)
                if dn == "D-M":  # centre dot: dictionary identity survives greyscale printing
                    ax.scatter([x], [y], s=2.5, marker="o", color=cs.shade(cs.C[dn], 0.25), linewidths=0, zorder=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def label_families(ax, d, xlim, ylim, avoid=None, right=(), below_right=(), keys=None):
    dx = 0.012 * (xlim[1] - xlim[0])
    dy = 0.02 * (ylim[1] - ylim[0])
    for key, txt in (keys or DIRECT).items():
        if key not in d["fam"]:
            continue
        m = d["fam"][key][1]
        if not (xlim[0] < m.beta < xlim[1] and ylim[0] < m.nu2 < ylim[1]):
            continue
        if avoid is not None and avoid[0] <= m.beta <= avoid[1] and avoid[2] <= m.nu2 <= avoid[3]:
            continue
        if key in below_right:
            ax.text(m.beta + 1.0 * dx, m.nu2 - 1.5 * dy, txt, fontsize=cs.FS_SMALL, color=cs.INK, ha="left",
                    va="top", zorder=8)
        elif key in right:
            ax.text(m.beta + 1.2 * dx, m.nu2, txt, fontsize=cs.FS_SMALL, color=cs.INK, ha="left", va="center",
                    zorder=8)
        else:
            ax.text(m.beta - dx, m.nu2 + dy, txt, fontsize=cs.FS_SMALL, color=cs.INK, ha="right", va="bottom",
                    zorder=8)


def annotate_steps(ax, d, plat):
    """Arrows D-S W0 -> W1 (rescaling) and W1 -> W5 (input-side attenuation) with direct text labels."""
    s = d["sol"]
    for key, (a, b), txt, sb in (("rescale", (("D-S", "W0"), ("D-S", "W1")), "rescaling (Σw ≤ 1)", 4.5),
                                 ("attenuate", (("D-S", "W1"), ("D-S", "W5")), "input-side attenuation", 6.5)):
        p0, p1 = s[a], s[b]
        ax.annotate("", xy=p1, xytext=p0, zorder=9,
                    arrowprops=dict(arrowstyle="-|>", color=cs.INK, lw=0.9, shrinkA=4.5, shrinkB=sb,
                                    mutation_scale=7))
        pos, ha = ARROWS[plat][key]
        mid = (p0[0] + 0.6 * (p1[0] - p0[0]), p0[1] + 0.6 * (p1[1] - p0[1]))
        ax.annotate(txt, mid, xytext=pos, textcoords="axes fraction", ha=ha, va="center", fontsize=cs.FS_SMALL,
                    color=cs.INK, zorder=9, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=cs.MUTED, lw=0.5, shrinkA=1, shrinkB=1))


def label_scaling(ax, d):
    """Direct label of the scalar-scaling path c*(beta, ||nu||^2), at its c = 0.6 end."""
    b, n = d["scale_member"]
    c = SCALE_C[3]
    ax.annotate(r"scaling $cF$", (c * b, c ** 2 * n), xytext=(-1, 4), textcoords="offset points", ha="left",
                va="bottom", fontsize=cs.FS_SMALL, color=cs.INK, zorder=9,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))


def label_width(ax, d, plat):
    pos, idx = WIDTH_LABEL[plat]
    g = d["width_mean"]
    ax.annotate("width 1/16–4", (g.beta.iloc[idx], g.nu2.iloc[idx]), xytext=pos, textcoords="axes fraction",
                ha="center", va="center", fontsize=cs.FS_SMALL, color=cs.INK, zorder=9,
                arrowprops=dict(arrowstyle="-", color=cs.MUTED, lw=0.5, shrinkA=1, shrinkB=2))


def make():
    cs.apply_style()
    data = {}
    for p in ROWS:
        m15, w16, lad = load(p)
        for c in COND_COLS:
            data[(p, c)] = panel_data(p, c, m15, w16, lad)

    fig = plt.figure(figsize=(cs.DOUBLE_COL, FIG_H))
    gs = fig.add_gridspec(1, 2, left=0.062, right=0.988, top=0.915, bottom=0.265, wspace=0.13)
    letters = iter("ab")
    titles = {"sarcos": "SARCOS, medium noise (O1-M)", "sim": "Simulated arm, O1-M"}
    for i, p in enumerate(ROWS):
        ax = fig.add_subplot(gs[0, i])
        d = data[(p, "O1-M")]
        pts = all_points(d)
        xlim = (np.floor((min(pts[:, 0].min(), 1.0) - 0.03) * 20) / 20, 1.03)
        ylim = (0.0, pts[:, 1].max() * 1.08)
        draw(ax, d, xlim, ylim)
        label_families(ax, d, xlim, ylim)
        annotate_steps(ax, d, p)
        label_width(ax, d, p)
        label_scaling(ax, d)
        ax.set_title(titles[p], loc="left", fontsize=cs.FS, pad=2)
        cs.panel_label(ax, next(letters), x=-0.085 if i == 0 else -0.09, y=1.03, ha="left")
        ax.set_xlabel(r"Signal gain $\beta$", labelpad=1)
        ax.set_ylabel(r"Orthogonal noise $\|\nu\|^2$", labelpad=1)

    # legend: two rows below the panels (members and the first weight spaces; remaining spaces, scaling, curves)
    def mh(key):
        mk = cs.MK[key]
        unf = mk in ("x", "+")
        return Line2D([], [], ls="none", marker=mk, ms=4.6, color=cs.C[key], mec=cs.C[key] if unf else "white",
                      mew=1.1 if unf else 0.5)
    leg_kw = dict(frameon=False, fontsize=cs.FS, handletextpad=0.25, columnspacing=0.6, handlelength=1.2,
                  borderaxespad=0.0, borderpad=0.0)
    hs = {sp: Line2D([], [], ls="none", marker=cs.MK_SPACE[sp], ms=4.6 if sp != "W5" else 6.4, mfc="white",
                     mec=cs.INK, mew=0.9) for sp, _ in SPACES}
    ls_ = dict(SPACES)
    h1 = [mh(k) for k, _, _ in FAMILIES] + [hs["W0"]]
    l1 = [lab for _, _, lab in FAMILIES] + [ls_["W0"]]
    h2 = [hs[sp] for sp, _ in SPACES[1:]] + [
          Line2D([], [], color=cs.MUTED, lw=0.8),
          Line2D([], [], color=cs.INK2, lw=0.7, ls=LEQ_LS[1]),
          Line2D([], [], color=cs.INK2, lw=0.7, ls=LEQ_LS[16])]
    l2 = [lab for _, lab in SPACES[1:]] + ["conditional mean ($s$ = 1)",
          r"iso-risk, unfiltered ($L_{\mathrm{eq}}$ = 1)", r"iso-risk, slow task filter ($L_{\mathrm{eq}}$ = 16)"]
    lg1 = fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, 0.047), ncol=len(h1), **leg_kw)
    lg2 = fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(h2), **leg_kw)
    fig.add_artist(lg1)
    cs.savefig(fig, "fig2")
    return fig, data


if __name__ == "__main__":
    make()
