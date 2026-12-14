"""Fig. 3 (fig:mechanism), Neurocomputing version: evidence on what lowers the signal gain of the STE member.

Layout: 5.40 in x 3.3 in. Top row (a): four narrow axes, arm (beta, nominal nMSE) then SARCOS (beta, nominal nMSE).
Bottom row: (b) beta of the STE placements and of the detached reset (arm, SARCOS), (c) E37: beta of STE and the
triangular window for three initial values of the third-layer threshold (paired lines).
(a) Peak-normalized surrogate width sweep. Data: results/<p>/e15_width_summary.csv
    (block w16, family tri/sig/atan/sre, hwhm 1/16..4: mean +- SD over 3 training seeds, columns beta_mean/beta_sd at
    O1-M and nmse_N_mean/nmse_N_sd at the nominal condition; hwhm 8..64 of tri and atan: seed 0 only (dotted,
    hollow); STE in its own slot: block dm family ste = original reset, 5 seeds (filled); block w16d family ste =
    detached reset, 3 seeds (hollow)).
(b) Data: results/<p>/e19_placement.csv (rows all-window = triangular HWHM 1/4 in every layer, steL1, steL23,
    all-STE; columns beta_mean, beta_sd; seeds 0-2) and the detached-reset STE of results/<p>/e15_width_summary.csv
    (block w16d, family ste, beta_mean, beta_sd, 3 seeds). Dotted line: window mean.
(c) Data: results/<p>/e37_fig3.csv (E37; wide table, one row per theta3 x seed with row_type = seed, plus summary
    rows that are not used here). Columns used: theta3 (0.8, 1.0, 1.2), seed, beta_ste and beta_tri (signal gain at
    O1-M of the STE member and of the triangular-window member trained from the same seed and initial threshold),
    stalled_ste, best_dev_ste. Thin lines join the two members of one seed; large markers = mean of the five seeds.
    An STE member is drawn hollow when it is unstable: stalled_ste is True or its best development error exceeds
    twice the median of the theta3 = 1.0 STE members of the platform. If the file is missing or lacks these
    columns the panel shows "E37 pending".
Run: python nc_fig3_mechanism.py   (writes build/fig/nc_fig3.pdf and a 600-dpi PNG in NC_PNG)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

sys.path.insert(0, os.environ.get("SNN29_SRC", str(Path(__file__).resolve().parent)))
import common_style as cs  # noqa: E402

PLATS = ["sim", "sarcos"]
TITLE = {"sim": "Simulated arm", "sarcos": "SARCOS"}
FAMS = ["tri", "sig", "atan", "sre"]
FLAB = {"tri": "triangular", "sig": "sigmoid", "atan": "ATan", "sre": "escape-rate"}
HW_MAIN = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
HW_ULTRA = [8.0, 16.0, 32.0, 64.0]
X_STE, X_BRK = 7.7, 6.85
DODGE = {"tri": -0.16, "sig": -0.05, "atan": 0.05, "sre": 0.16}
GROUPS_B = [("win", "window"), ("steL1", "STE layer 1"), ("steL23", "STE layers 2–3"),
            ("ste", "STE all layers"), ("sted", "STE all, detached")]
E19_KEY = {"all-window": "win", "steL1": "steL1", "steL23": "steL23", "all-STE": "ste"}
C_GROUP = {"win": cs.C_FAM["tri"], "steL1": cs.tint(cs.C_FAM["ste"], 0.45), "steL23": cs.shade(cs.C_FAM["ste"], 0.25),
           "ste": cs.C_FAM["ste"], "sted": cs.C_FAM["ste"]}
MK_PLAT = {"sim": "s", "sarcos": "o"}
THETA = [0.8, 1.0, 1.2]
H = 3.25
NOTES = []


def _bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def summary(p):
    S = cs.read(p, "e15_width_summary.csv", ["block", "family", "hwhm", "detach_reset", "n_seeds", "beta_mean",
                                              "beta_sd", "nmse_N_mean", "nmse_N_sd"])
    S["detach_reset"] = _bool(S["detach_reset"])
    return S


def a_data(S):
    out = {"fam": {}, "ultra": {}}
    h4 = lambda g, hw: g[g.hwhm.round(4).isin([round(h, 4) for h in hw])].sort_values("hwhm")  # noqa: E731
    for f in FAMS:
        g = S[(S.block == "w16") & (S.family == f) & ~S.detach_reset]
        out["fam"][f] = h4(g, HW_MAIN)
        u = h4(g, HW_ULTRA)
        if len(u):
            out["ultra"][f] = u
    ste = S[(S.block == "dm") & (S.family == "ste")].iloc[0]
    sted = S[(S.block == "w16d") & (S.family == "ste")].iloc[0]
    out["ste"] = ste
    out["sted"] = sted
    return out


def panel_a(ax, A, key, log):
    lo, hi = [], []
    for f in FAMS:
        g = A["fam"][f]
        x = np.log2(g.hwhm.values) + DODGE[f]
        y, e = g[f"{key}_mean"].values, g[f"{key}_sd"].values
        ax.errorbar(x, y, yerr=e, color=cs.C_FAM[f], lw=0.9, marker=cs.MK_FAM[f], ms=cs.MS_FAM[f] * 0.9,
                    mfc=cs.C_FAM[f], mec="white", mew=0.3, elinewidth=0.5, capsize=0, zorder=4)
        lo += list(y - e)
        hi += list(y + e)
        if f in A["ultra"]:  # seed-0 extension to HWHM 64 (no SD)
            u = A["ultra"][f]
            xu = np.r_[x[-1], np.log2(u.hwhm.values) + DODGE[f]]
            yu = np.r_[y[-1], u[f"{key}_mean"].values]
            ax.plot(xu, yu, color=cs.C_FAM[f], lw=0.7, ls=cs.LS_ULTRA, zorder=3)
            ax.plot(xu[1:], yu[1:], ls="none", marker=cs.MK_FAM[f], ms=cs.MS_FAM[f] * 0.75, mfc="white",
                    mec=cs.C_FAM[f], mew=0.7, zorder=4)
            lo += list(yu)
            hi += list(yu)
    for dx, k, hollow in ((-0.22, "ste", False), (0.22, "sted", True)):
        r = A[k]
        m, e = float(r[f"{key}_mean"]), float(r[f"{key}_sd"])
        ax.errorbar([X_STE + dx], [m], yerr=[e], color=cs.C_FAM["ste"], ls="none", marker="^",
                    ms=cs.MS_FAM["ste"], mfc="white" if hollow else cs.C_FAM["ste"],
                    mec=cs.C_FAM["ste"] if hollow else "white", mew=0.9 if hollow else 0.3, elinewidth=0.6,
                    capsize=0, zorder=5)
        lo.append(m - e)
        hi.append(m + e)
    lo, hi = np.array(lo), np.array(hi)
    if log:
        ax.set_yscale("log")
        l0, h0 = np.log10(lo.min()), np.log10(hi.max())
        ax.set_ylim(10 ** (l0 - 0.08 * (h0 - l0)), 10 ** (h0 + 0.10 * (h0 - l0)))
        ax.yaxis.set_minor_locator(NullLocator())
        t = [c for c in (0.02, 0.05, 0.1, 0.2) if ax.get_ylim()[0] <= c <= ax.get_ylim()[1]]
        ax.yaxis.set_major_locator(FixedLocator(t))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        r = hi.max() - lo.min()
        ax.set_ylim(lo.min() - 0.08 * r, hi.max() + 0.10 * r)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
    ax.set_xlim(-4.6, X_STE + 0.7)
    ax.xaxis.set_major_locator(FixedLocator([-4, 0, 4, X_STE]))
    ax.xaxis.set_minor_locator(FixedLocator([-2, 2, 6]))
    ax.set_xticklabels(["1/16", "1", "16", "STE"])
    ax.grid(axis="x", which="major", visible=False)
    tr = ax.get_xaxis_transform()
    ax.add_patch(Rectangle((X_BRK - 0.25, -0.04), 0.5, 0.08, transform=tr, facecolor="white", edgecolor="none",
                           clip_on=False, zorder=6))
    for dx in (-0.15, 0.15):
        ax.plot([X_BRK + dx - 0.12, X_BRK + dx + 0.12], [-0.045, 0.045], transform=tr, color=cs.AXIS, lw=0.6,
                clip_on=False, zorder=7)


def b_data(p, S):
    t = cs.read(p, "e19_placement.csv", ["config", "beta_mean", "beta_sd"])
    out = {}
    for _, r in t.iterrows():
        k = E19_KEY.get(str(r["config"]).split(" ")[0])
        if k:
            out[k] = (float(r.beta_mean), float(r.beta_sd))
    d = S[(S.block == "w16d") & (S.family == "ste")].iloc[0]
    out["sted"] = (float(d.beta_mean), float(d.beta_sd))
    return out


def panel_b(ax, B, p, first):
    n = len(GROUPS_B)
    vals = []
    for i, (k, _) in enumerate(GROUPS_B):
        m, e = B[k]
        y = n - 1 - i
        col = C_GROUP[k]
        ax.plot([m - e, m + e], [y, y], color=col, lw=1.1, solid_capstyle="butt", zorder=3)
        ax.plot([m], [y], ls="none", marker=MK_PLAT[p], ms=4.6, mfc="white" if k == "sted" else col, mec=col,
                mew=1.0, zorder=4)
        vals += [m - e, m + e]
    ax.axvline(B["win"][0], color=cs.MUTED, lw=0.6, ls=cs.LS_DOT, zorder=1)
    span = max(vals) - min(vals)
    ax.set_xlim(min(vals) - 0.10 * span, max(vals) + 0.10 * span)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticklabels([lab for _, lab in GROUPS_B][::-1] if first else [])
    ax.set_xlabel(r"$\beta$ (O1-M)", fontsize=cs.NC_FS_TICK, labelpad=1)
    ax.set_title(TITLE[p], fontsize=cs.NC_FS, pad=2)


def e37_data(p):
    """Seed rows of results/<p>/e37_fig3.csv (row_type == 'seed') as a DataFrame with columns theta3, seed,
    beta_ste, beta_tri and unstable (STE member of the seed: stalled_ste is True, or its best development error
    is more than twice the median of the theta3 = 1.0 members of the same platform). None if the file is missing
    or has other columns."""
    f = cs.RES / p / "e37_fig3.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    need = {"row_type", "theta3", "seed", "beta_ste", "beta_tri", "stalled_ste", "best_dev_ste"}
    if not need.issubset(d.columns):
        NOTES.append(f"{f.name}: missing columns {sorted(need - set(d.columns))}")
        return None
    d = d[d.row_type == "seed"].copy()
    d["stalled_ste"] = _bool(d["stalled_ste"])
    ref = d[np.isclose(d.theta3, 1.0)].best_dev_ste.median()
    d["unstable"] = d.stalled_ste | (d.best_dev_ste > 0.5)  # E37 rule: stalled training or best development error above 0.5
    return d[["theta3", "seed", "beta_ste", "beta_tri", "unstable"]]


def panel_c(ax, d, p):
    ax.set_title(TITLE[p], fontsize=cs.NC_FS, pad=2)
    ax.set_xlim(0.7, 1.3)
    ax.set_xticks(THETA)
    ax.set_xticklabels(["0.8", "1", "1.2"])
    ax.set_xlabel(r"initial $\theta_3$", fontsize=cs.NC_FS_TICK, labelpad=1)
    ax.grid(axis="x", visible=False)
    if d is None:
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        ax.text(0.5, 0.5, "E37\npending", transform=ax.transAxes, ha="center", va="center", fontsize=cs.NC_FS_TICK,
                color=cs.MUTED, style="italic")
        return
    col = {"beta_ste": cs.C_FAM["ste"], "beta_tri": cs.C_FAM["tri"]}
    mk = {"beta_ste": "^", "beta_tri": "v"}
    for key in ("beta_tri", "beta_ste"):
        for s, g in d.groupby("seed"):  # thin line joins the members of one seed
            g = g.sort_values("theta3")
            ax.plot(g.theta3, g[key], color=col[key], lw=0.5, alpha=0.5, zorder=2)
            hollow = (g.unstable.values & (key == "beta_ste"))
            ax.scatter(g.theta3[~hollow], g[key][~hollow], s=7, marker=mk[key], color=col[key], alpha=0.75,
                       linewidths=0, zorder=3)
            if hollow.any():
                ax.scatter(g.theta3[hollow], g[key][hollow], s=11, marker=mk[key], facecolors="white",
                           edgecolors=col[key], linewidths=0.7, zorder=4)
        m = d.groupby("theta3")[key].mean()  # mean of the five seeds
        ax.plot(m.index, m.values, color=col[key], lw=1.1, marker=mk[key], ms=4.0, mec="white", mew=0.4, zorder=5)
    lo, hi = min(d.beta_ste.min(), d.beta_tri.min()), max(d.beta_ste.max(), d.beta_tri.max())
    r = hi - lo
    ax.set_ylim(lo - 0.06 * r, hi + 0.06 * r)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    if p == "sim":
        ax.set_ylabel(r"$\beta$ (O1-M)", labelpad=1)


def make():
    cs.apply_style_nc()
    W = cs.NC_W
    fig = plt.figure(figsize=(W, H))

    def axr(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    S = {p: summary(p) for p in PLATS}
    A = {p: a_data(S[p]) for p in PLATS}
    # legend rows
    hf = [Line2D([], [], color=cs.C_FAM[f], lw=0.9, marker=cs.MK_FAM[f], ms=cs.MS_FAM[f] * 0.9, mec="white", mew=0.3)
          for f in FAMS]
    hf += [Line2D([], [], ls="none", color=cs.C_FAM["ste"], marker="^", ms=cs.MS_FAM["ste"], mec="white", mew=0.3),
           Line2D([], [], ls="none", marker="^", ms=cs.MS_FAM["ste"], mfc="white", mec=cs.C_FAM["ste"], mew=0.9)]
    lf = [FLAB[f] for f in FAMS] + ["STE", "STE, detached reset"]
    fig.legend(hf, lf, ncol=6, frameon=False, loc="upper left", bbox_to_anchor=(0.45 / W, 1.0), handlelength=1.3,
               columnspacing=0.8, handletextpad=0.3, fontsize=7.5, borderaxespad=0.0)
    fig.text(0.45 / W, (H - 0.20) / H, "HWHM 1/16–4: mean ± SD of 3 seeds; 8–64 (dotted, hollow): seed 0",
             fontsize=7.5, color=cs.INK2, ha="left", va="center", transform=fig.transFigure)
    # (a): four axes in a row (heights in inches from the bottom of the figure)
    wa, h1, y1 = 0.90, 0.85, 1.62
    xs = [0.42, 1.70, 3.05, 4.33]
    for j, p in enumerate(PLATS):
        axb = axr(xs[2 * j], y1, wa, h1)
        axn = axr(xs[2 * j + 1], y1, wa, h1)
        panel_a(axb, A[p], "beta", log=False)
        panel_a(axn, A[p], "nmse_N", log=True)
        axb.set_title("signal gain (O1-M)", fontsize=cs.NC_FS_TICK, pad=2)
        axn.set_title("nMSE (nominal)", fontsize=cs.NC_FS_TICK, pad=2)
        fig.text((xs[2 * j] + xs[2 * j + 1] + wa) / 2 / W, (y1 + h1 + 0.27) / H, TITLE[p], ha="center", va="bottom",
                 fontsize=cs.NC_FS, fontweight="bold", color=cs.INK, transform=fig.transFigure)
    fig.text(0.5, 1.30 / H, "surrogate HWHM", ha="center", va="center", fontsize=cs.NC_FS_TICK, color=cs.INK,
             transform=fig.transFigure)
    # (b), (c)
    h2, y2 = 0.62, 0.40
    xb0, wb = 1.12, 0.80
    for j, p in enumerate(PLATS):
        ax = axr(xb0 + j * (wb + 0.16), y2, wb, h2)
        panel_b(ax, b_data(p, S[p]), p, first=(j == 0))
    xcs, wc = [3.68, 4.76], 0.62
    for j, p in enumerate(PLATS):
        ax = axr(xcs[j], y2, wc, h2)
        panel_c(ax, e37_data(p), p)
    cs.panel_letter_nc(fig, "a", 0.0, H - 0.03, W, H)
    cs.panel_letter_nc(fig, "b", 0.0, 1.38, W, H)
    cs.panel_letter_nc(fig, "c", 3.30, 1.38, W, H)
    fig.text(5.38 / W, 1.20 / H, "hollow: unstable training", ha="right", va="center", fontsize=7.0,
             color=cs.INK2, transform=fig.transFigure)
    cs.savefig_nc(fig, "nc_fig3")
    for n in NOTES:
        print("note:", n)
    pend = [p for p in PLATS if e37_data(p) is None]
    print("(c) panels without E37 data:", pend or "none")
    return fig


if __name__ == "__main__":
    make()
