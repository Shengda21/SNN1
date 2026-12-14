"""Fig. 1 (fig:diversity), Neurocomputing version: what is left of the D-S / D-M gap after the output is rescaled.

Data: results/{sim,sarcos}/e31_fig1.csv (E31). Columns: platform, cond, rule, seed, delta, ci_lo, ci_hi, ci_type.
  seed = all : delta = mean over the five outer seeds of Delta = R_{D-S} - R_{D-M}; [ci_lo, ci_hi] = paired two-level
               (seed x test unit) 95% percentile interval (10,000 resamples).
  seed = 0..4: Delta of one outer seed (the five dots); its interval is not drawn.
Layout: 5.40 in x 3.2 in. Columns = platforms (arm = Panda in MuJoCo, SARCOS); rows = O1-M (top) and O1-H (bottom),
the y axis is shared within a row. x = the four weight rules W0, Wc, W1, W5; W5 (violet) also changes the input.
Positive values: the multi-surrogate ensemble D-M is better.
Run: python nc_fig1_diversity.py   (writes build/fig/nc_fig1.pdf and a 600-dpi PNG in NC_PNG)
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
TITLE = {"sim": "Simulated arm (Panda)", "sarcos": "SARCOS"}
CONDS = ["O1-M", "O1-H"]
RULES = ["W0", "Wc", "W1", "W5"]
YLIM = {"O1-M": (-0.010, 0.050), "O1-H": (-0.012, 0.118)}
YTICKS = {"O1-M": [0, 0.02, 0.04], "O1-H": [0, 0.04, 0.08]}
XTICK = {
    "W0": "W0\nsum to\none",
    "Wc": "Wc\none output\nscale",
    "W1": "W1\nsum ≤ 1",
    "W5": "W5\nsum ≤ 1\n+ input\nestimator",
}
COL = {"W0": cs.C["D-S"], "Wc": cs.C["D-S"], "W1": cs.C["D-S"], "W5": cs.C_W5}
H = 3.2


def load(p):
    d = cs.read(p, "e31_fig1.csv", ["cond", "rule", "seed", "delta", "ci_lo", "ci_hi"])
    d["seed"] = d["seed"].astype(str)
    return d


def load_e38(p):
    """E38 (new holdout) Delta: {(cond, rule): (point, ci_lo, ci_hi)}. W0, Wc, W1 from results/<p>/e38_e31_paired.csv
    (noise = mean: the arm has one noise draw, SARCOS the mean over 10 noise seeds; quantity Delta_<rule>); W5 only at
    O1-M, from results/<p>/e34_fig4_e38.csv (quantity = Delta, dict = DS-DM, rule = W1, front = full; arm test
    noise70101, SARCOS test noise_mean, cond orig_O1_0.70 / orig_O1_0.50)."""
    out = {}
    f = cs.RES / p / "e38_e31_paired.csv"
    if f.exists():
        d = cs.read(p, "e38_e31_paired.csv", ["cond", "quantity", "point", "ci_lo", "ci_hi", "noise"])
        d = d[d.noise == "mean"]
        for cond in CONDS:
            for r in ("W0", "Wc", "W1"):
                x = d[(d.cond == cond) & (d.quantity == f"Delta_{r}")]
                if len(x):
                    out[(cond, r)] = (float(x.point.iloc[0]), float(x.ci_lo.iloc[0]), float(x.ci_hi.iloc[0]))
    g = cs.RES / p / "e34_fig4_e38.csv"
    if g.exists():
        d = cs.read(p, "e34_fig4_e38.csv", ["test", "cond", "quantity", "dict", "rule", "front", "point", "ci_lo", "ci_hi"])
        test, cond = ("noise70101", "orig_O1_0.70") if p == "sim" else ("noise_mean", "orig_O1_0.50")
        x = d[(d.test == test) & (d.cond == cond) & (d.quantity == "Delta") & (d.dict == "DS-DM") & (d.rule == "W1")
              & (d.front == "full")]
        if len(x):
            out[("O1-M", "W5")] = (float(x.point.iloc[0]), float(x.ci_lo.iloc[0]), float(x.ci_hi.iloc[0]))
    return out


def draw(ax, d, cond, show_xlabels, e38=None):
    for i, r in enumerate(RULES):
        s = d[(d.cond == cond) & (d.rule == r)]
        allr = s[s.seed == "all"].iloc[0]
        pts = s[s.seed != "all"].sort_values("seed")
        col = COL[r]
        jit = np.linspace(-0.17, 0.17, len(pts))
        ax.scatter(i + jit - 0.08, pts.delta, s=9, color=col, alpha=0.55, linewidths=0, zorder=3)
        ax.plot([i + 0.17, i + 0.17], [allr.ci_lo, allr.ci_hi], color=cs.INK, lw=1.1, solid_capstyle="butt", zorder=4)
        ax.plot([i + 0.17], [allr.delta], marker="D" if r != "W5" else "s", ms=4.3, color=col, mec=cs.INK,
                mew=0.8, zorder=5)
        if e38 and (cond, r) in e38:  # new holdout: hollow diamond with its interval, right of the original test set
            pt, lo, hi = e38[(cond, r)]
            ax.plot([i + 0.38, i + 0.38], [lo, hi], color=cs.INK, lw=0.9, solid_capstyle="butt", zorder=4)
            ax.plot([i + 0.38], [pt], marker="D", ms=4.3, mfc="white", mec=cs.INK, mew=0.9, zorder=5)
    ax.axhline(0, color=cs.INK2, lw=0.7, zorder=2)
    ax.axvspan(2.5, 3.5, color=cs.tint(cs.C_W5, 0.88), lw=0, zorder=0)
    ax.set_xlim(-0.55, 3.5)
    ax.set_ylim(*YLIM[cond])
    ax.set_yticks(YTICKS[cond])
    ax.set_yticklabels([f"{v:g}" for v in YTICKS[cond]])
    ax.set_xticks(range(len(RULES)))
    ax.set_xticklabels([XTICK[r] if show_xlabels else r for r in RULES], linespacing=0.95)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, pad=2)


def make():
    cs.apply_style_nc()
    W = cs.NC_W
    fig = plt.figure(figsize=(W, H))
    left, right, gap = 0.82, 0.06, 0.22
    wp = (W - left - right - gap) / 2
    top, bot = H - 0.32, 0.92
    hh = (top - bot - 0.14) / 2
    data = {p: load(p) for p in PLATS}
    e38 = {p: load_e38(p) for p in PLATS}
    axes = {}
    for j, p in enumerate(PLATS):
        for i, cond in enumerate(CONDS):
            y0 = top - (i + 1) * hh - i * 0.14
            ax = fig.add_axes([(left + j * (wp + gap)) / W, y0 / H, wp / W, hh / H])
            draw(ax, data[p], cond, show_xlabels=(i == 1), e38=e38[p])
            axes[(p, cond)] = ax
            if j == 1:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(TITLE[p], fontsize=cs.NC_FS, pad=3)
                ax.text(3.45, YLIM[cond][1] * 0.97, "also changes\nthe input", ha="right", va="top",
                        fontsize=cs.NC_FS_TICK, color=cs.shade(cs.C_W5, 0.1), linespacing=0.95)
            if j == 0:
                ax.set_ylabel(cond, fontsize=cs.NC_FS, fontweight="bold", labelpad=2)
    # shared y label (the rows carry the condition names)
    fig.text(0.10 / W, (top + bot) / 2 / H, r"$\Delta = R_{\mathrm{D\text{-}S}} - R_{\mathrm{D\text{-}M}}$  (nMSE)",
             rotation=90, ha="center", va="center", fontsize=cs.NC_FS, color=cs.INK)
    axes[("sim", "O1-M")].annotate("D-M better", xy=(-0.5, YLIM["O1-M"][1] * 0.86), fontsize=cs.NC_FS_TICK,
                                   color=cs.INK2, ha="left", va="center")
    hdl = [Line2D([], [], ls="none", marker="o", ms=3.4, color=cs.C["D-S"], alpha=0.6, mew=0),
           Line2D([], [], ls="none", marker="D", ms=4.3, color=cs.C["D-S"], mec=cs.INK, mew=0.8),
           Line2D([], [], color=cs.INK, lw=1.1),
           Line2D([], [], ls="none", marker="D", ms=4.3, mfc="white", mec=cs.INK, mew=0.9)]
    fig.legend(hdl, ["one outer seed", "mean of five seeds", "paired 95% interval", "new holdout (E38)"], ncol=4, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5 + 0.03, 0.0), handlelength=1.4, columnspacing=0.9,
               handletextpad=0.4, fontsize=cs.NC_FS_TICK, borderaxespad=0.1)
    cs.panel_letter_nc(fig, "a", 0.0, H - 0.03, W, H)
    cs.panel_letter_nc(fig, "b", left + wp + gap - 0.02, H - 0.03, W, H)
    cs.savefig_nc(fig, "nc_fig1")
    return fig


if __name__ == "__main__":
    make()
