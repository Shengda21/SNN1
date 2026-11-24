"""Fig. 3 (fig:width): surrogate width and the straight-through estimator, three panels, 7.16 x 2.75 in.

(a) Both platforms: signal gain beta at O1-M (top) and nominal (N) test nMSE, log axis (bottom) against the HWHM
    of the peak-normalized surrogate (log axis 1/16..4; the STE in its own slot at the right: filled = original
    reset, hollow = detached reset). One line per family (triangular, sigmoid, ATan, escape-rate): mean +- SD over
    the three training seeds of the E16 members (e15_width_summary.csv, block w16). STE original reset: the five
    dm_ste members of e15_members.csv (mean +- SD over five seeds); detached reset: block w16d ste of
    e15_width_summary.csv (three seeds).
(b) Best single width against noise level rho (both platforms; e22_bestwidth_w16.csv): HWHM of the single
    member with the lowest test nMSE among HWHM 1/16..4 and the STE (STE on the top row), per family; solid =
    original reset (variant standard_3seeds), dashed = detached reset (variant detach_3seeds; triangular and
    ATan, whose top row is the detached STE).
(c) Mechanism at medium noise (O1-M), mean +- SD over seeds, both platforms (circle SARCOS, square arm):
    signal gain beta, first-layer weight norm ||W_1||_F (log axis) and the ratio of the response to the five
    lowest- over the five highest-variance input directions (e15_width_summary.csv). Groups: window (triangular
    HWHM 1/4, block w16), STE in layer 1 only and in layers 2-3 only (E19, results/<platform>/e19_placement.csv),
    STE in all layers (dm_ste, seeds 0-2 as in E19; if e19_placement.csv is absent the rows of the window, the five-
    seed dm_ste and the two placements are taken from e15_width_summary.csv / left empty), STE in all layers with
    detached reset (block w16d of e15_width_summary.csv, three seeds).
The flip-rate prediction, the layer-wise ablation and the E18 knobs of the previous version are drawn in
Fig. S7 (figS_position_extra.py), which imports the data loaders and panel functions of this module.

Run:  python fig3_width.py      (writes build/fig/fig3.pdf; SNN29_PNG=<dir> also writes a PNG)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from scipy.stats import spearmanr

import common_style as cs

cs.FS = cs.FS_SMALL = 6.5  # compact version for the 12-page budget (never below 6.5 pt)
cs.FS_PANEL = 7.5

PLATS = ["sarcos", "sim"]
LEVELS = ["N", "O1-L", "O1-M", "O1-H"]
RHO = {"sim": {"O1-L": 0.35, "O1-M": 0.7, "O1-H": 1.0}, "sarcos": {"O1-M": 0.5, "O1-H": 0.7}}
HW_MAIN = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
HW_ULTRA = [8.0, 16.0, 32.0, 64.0]
HW_E17 = (1.0, 4.0)
X_STE, X_BREAK = 7.85, 6.95
DODGE = {"tri": -0.17, "sig": -0.06, "atan": 0.06, "sre": 0.17}
DODGE_D = {"tri": -0.11, "atan": 0.11}
ORIG_BAND = (0.07, 0.25)  # HWHM of the original window members (method.tex / plan appendix C)
BAND = "#f0efec"
EDGE_ORIG = cs.INK      # edge of the original D-M members in (c)
NOTES = []

# (c) inset position in axes fractions (left, bottom, width, height), in the empty upper-left corner
INSET_C = {"sim": (0.26, 0.60, 0.44, 0.21), "sarcos": (0.26, 0.60, 0.44, 0.21)}
# (d) E18 direct labels. ("off", dx, dy, ha, va): offset in points from the anchor;
# ("at", beta, nu2, ha, va): text at data coordinates with a leader line to the anchor.
LAB18 = {
    "sim": {"width": ("off", 4, 2, "left", "bottom"), "membrane": ("at", 0.722, 0.437, "center", "center"),
            "augment": ("off", 4, 0, "left", "center"), "ba": ("off", 5, -2, "left", "top"),
            "ste": ("off", 0, -5, "center", "top"), "win": ("off", 6, -4, "left", "top"),
            "bin": ("off", -5, 0, "right", "center")},
    "sarcos": {"width": ("off", 4, 2, "left", "bottom"), "membrane": ("off", 6, -6, "right", "top"),
               "augment": ("off", -5, 0, "right", "center"), "ba": ("off", -6, 0, "right", "center"),
               "ste": ("off", 0, -5, "center", "top"), "win": ("at", 0.785, 0.215, "left", "center"),
               "relu": ("off", 0, -5, "center", "top"), "tanh": ("off", -5, 0, "right", "center"),
               "crelu": ("off", -5, 0, "right", "center"), "bin": ("at", 0.835, 0.405, "center", "bottom")},
}
AUG_ANCHOR = {"sim": -1, "sarcos": 2}   # index of the augmentation point that carries its label
WIDTH_ANCHOR = {"sim": "top", "sarcos": "top"}  # width label at the HWHM-4 point or at the highest point
TXT18 = {"width": "width", "membrane": "membrane", "augment": "input aug.", "ba": "B-A", "ste": "STE",
         "win": "window", "relu": "ReLU", "tanh": "tanh", "crelu": "clip.", "bin": "bin."}
TXT18_P = {}


def note(msg):
    NOTES.append(msg)
    print("note:", msg)


# ----------------------------------------------------------------------------- data
def _cond(p, lev):
    return cs.E15_COND[p].get(lev)


def _bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def _wide_e15(long, p, orig):
    t = long[long.role == "test"]
    base = t[t.cond == "N"].drop_duplicates("member").set_index("member")
    out = pd.DataFrame(index=base.index)
    if orig:
        out["block"] = base["prefix"]
        out["family"] = base["surrogate"].map(cs.FAM_OF_SURR)
        out["detach_reset"] = False
        out["placement"] = "all"
        out["membrane_noise"] = 0.0
        out["aug_scale"] = (base["aug_sigma"].fillna(0.0) / RHO[p]["O1-M"]).round(3)
        out["activation"] = np.where(base["surrogate"] == "none", "relu", "spike")
    else:
        for k in ["block", "family", "placement", "membrane_noise", "aug_scale", "activation"]:
            out[k] = base[k]
        out["detach_reset"] = _bool(base["detach_reset"])
    out["seed"] = base["seed"].astype(int)
    out["hwhm"] = base["hwhm"].astype(float)
    out["r"] = base["r_O1M"]
    for lev in LEVELS:
        c = _cond(p, lev)
        if c is not None:
            out[f"R_{lev}"] = t[t.cond == c].drop_duplicates("member").set_index("member")["R"]
    tm = t[t.cond == _cond(p, "O1-M")].drop_duplicates("member").set_index("member")
    out["beta"], out["nu2"] = tm["beta"], tm["nu2"]
    out["r_src"] = "e15"
    return out


def _wide_e16(p):
    e = cs.read(p, "e16_members.csv").set_index("member_id")
    out = pd.DataFrame(index=e.index)
    for k in ["block", "membrane_noise", "aug_scale", "activation", "seed"]:
        out[k] = e[k]
    out["family"] = [cs.FAM_OF_SURR.get(f, f) if isinstance(f, str) else "mlp" for f in e["family"]]
    out["placement"] = e["placement"].fillna("all")
    out["detach_reset"] = _bool(e["detach_reset"])
    out["hwhm"] = e["hwhm"].astype(float)
    cm = _cond(p, "O1-M")
    out["r"] = e[f"r_{cm}"]
    for lev in LEVELS:
        c = _cond(p, lev)
        if c is not None:
            out[f"R_{lev}"] = e[f"test_nmse_{c}"]
    out["beta"], out["nu2"] = e[f"beta_{cm}"], e[f"nu2_{cm}"]
    out["r_src"] = "e16"
    return out


def members(p):
    """One row per member: metadata, r (O1-M), beta and nu2 (O1-M), test nMSE R_<level>."""
    newf = cs.RES / p / "e15_members_new.csv"
    orig_long = cs.read(p, "e15_members.csv")
    py = float(orig_long.loc[orig_long.role == "test", "Py"].iloc[0])
    if newf.exists():
        new = _wide_e15(pd.read_csv(newf), p, orig=False)
        orig = _wide_e15(orig_long[orig_long.member.str.match(r"^(dm|ba|bn)_")], p, orig=True)
        M = pd.concat([new, orig])
        note(f"{p}: E15 pipeline for all members ({newf.name}: {len(new)}, e15_members.csv: {len(orig)})")
    else:
        M = _wide_e16(p)
        note(f"{p}: e15_members_new.csv missing -> e16_members.csv for all {len(M)} members "
             "(beta, nu2, nMSE identical to E15; r preliminary)")
    M["Py"] = py
    M["placement"] = M["placement"].fillna("all")
    M["seed"] = M["seed"].astype(int)
    return M


def summary(p):
    f = cs.RES / p / "e15_width_summary.csv"
    if not f.exists():
        note(f"{p}: e15_width_summary.csv missing -> (d) plane points from member means")
        return None
    S = pd.read_csv(f)
    S["detach_reset"] = _bool(S["detach_reset"])
    S["placement"] = S["placement"].fillna("all")
    return S


def srow(S, block, family=None, **kw):
    d = S[S.block == block]
    if family is not None:
        d = d[d.family == family]
    for k, v in kw.items():
        d = d[np.isclose(d[k].astype(float), v)] if isinstance(v, float) else d[d[k] == v]
    if len(d) != 1:
        raise KeyError(f"summary row {block} {family} {kw}: {len(d)} rows")
    return d.iloc[0]


def check_summary(M, S, p):
    """Max |member-level mean - e15_width_summary mean| over the rows of the summary."""
    if S is None:
        return np.nan
    worst = 0.0
    q = {"r": "r", "beta": "beta", "nu2": "nu2", "R_N": "nmse_N", "R_O1-M": "nmse_M", "R_O1-H": "nmse_H"}
    for _, row in S.iterrows():
        d = M[(M.block == row.block) & (M.detach_reset == row.detach_reset) & (M.placement == row.placement)]
        d = d[(d.family == row.family) | (pd.isna(row.family) & d.family.isna())]
        d = d[np.isclose(d.membrane_noise.astype(float), row.membrane_noise)]
        d = d[np.isclose(d.aug_scale.astype(float), row.aug_scale)]
        d = d[d.activation == row.activation]
        d = d[np.isclose(d.hwhm.astype(float), row.hwhm, equal_nan=True) | (np.isinf(d.hwhm) & np.isinf(row.hwhm))]
        if len(d) != row.n_seeds:
            note(f"{p}: summary row {row.block} {row.family} {row.hwhm}: {len(d)} members vs n_seeds {row.n_seeds}")
            continue
        for a, b in q.items():
            worst = max(worst, abs(d[a].mean() - row[f"{b}_mean"]))
    print(f"{p}: max |member mean - e15_width_summary| = {worst:.2e}")
    return worst


def flips(p, M):
    cm = _cond(p, "O1-M")
    newf = cs.RES / p / "e15_flip_new.csv"
    if not newf.exists():
        newf = cs.RES / p / "e15_flip_w16.csv"
        note(f"{p}: e15_flip_new.csv missing -> {newf.name} (w16 members only, partial)")
    fn = pd.read_csv(newf)
    fo = cs.read(p, "e15_flip.csv")
    fo = fo[fo.member.str.startswith("dm_")]
    f = pd.concat([fn, fo])
    f = f[(f.layer.astype(str) == "1") & (f.cond == cm)].drop_duplicates("member").set_index("member")
    keep = M.index[M.block.isin(["w16", "w16d", "dm"])]
    f = f.loc[f.index.intersection(keep), ["flip_pred_sg2", "flip_measured"]]
    return f.join(M[["block", "family", "hwhm", "detach_reset", "seed"]])


def snr_pooled(p):
    z = np.load(cs.RES / p / "e15_flip_neurons.npz")
    cm = _cond(p, "O1-M")
    win, ste = [], []
    for fam in ["atan", "sigmoid", "sre", "triangular", "ste"]:
        for s in range(5):
            k = f"dm_{fam}_s{s}||{cm}|snr"
            if k in z:
                (ste if fam == "ste" else win).append(np.asarray(z[k], float))
    return np.concatenate(win), np.concatenate(ste), len(win), len(ste)


def sel(M, block, family=None, detach=None, **kw):
    d = M[M.block == block]
    if family is not None:
        d = d[d.family == family]
    if detach is not None:
        d = d[d.detach_reset == detach]
    for k, v in kw.items():
        d = d[np.isclose(d[k].astype(float), v)] if isinstance(v, float) else d[d[k] == v]
    return d


def by_hwhm(d, col, hw):
    d = d[d.hwhm.round(4).isin([round(h, 4) for h in hw])]
    return d.groupby("hwhm")[col].agg(["mean", "std", "count"]).sort_index()


def ms(d, col):
    v = d[col].astype(float)
    return float(v.mean()), float(v.std()), int(v.count())


# ----------------------------------------------------------------------------- drawing helpers
def xh(h):
    return np.log2(np.asarray(h, float))


def width_axis(ax, show_labels=True):
    ax.set_xlim(-4.55, X_STE + 0.55)
    ax.xaxis.set_major_locator(FixedLocator([-4, -2, 0, 2, 4, 6, X_STE]))
    ax.xaxis.set_minor_locator(FixedLocator([-3, -1, 1, 3, 5]))
    ax.set_xticklabels(["1/16", "1/4", "1", "4", "16", "64", "STE"] if show_labels else [])
    ax.grid(axis="x", which="major", visible=False)
    ax.axvspan(xh(ORIG_BAND[0]), xh(ORIG_BAND[1]), color=BAND, lw=0, zorder=0)
    tr = ax.get_xaxis_transform()  # axis break between HWHM 64 and the STE slot
    ax.add_patch(Rectangle((X_BREAK - 0.2, -0.03), 0.4, 0.06, transform=tr, facecolor="white", edgecolor="none",
                           clip_on=False, zorder=6))
    for dx in (-0.12, 0.12):
        ax.plot([X_BREAK + dx - 0.1, X_BREAK + dx + 0.1], [-0.035, 0.035], transform=tr, color=cs.AXIS, lw=0.6,
                clip_on=False, zorder=7)


def corner(ax, text, loc="ul", **kw):
    x, ha = (0.03, "left") if loc[1] == "l" else (0.97, "right")
    y, va = (0.96, "top") if loc[0] == "u" else (0.04, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=cs.FS_SMALL, color=cs.INK2, zorder=9,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85), **kw)


def nice_ylim(ax, vals, pad=0.08, pad_top=None, log=False):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    pt = pad if pad_top is None else pad_top
    if log:
        lo, hi = np.log10(v.min()), np.log10(v.max())
        r = hi - lo
        ax.set_ylim(10 ** (lo - pad * r), 10 ** (hi + pt * r))
    else:
        lo, hi = v.min(), v.max()
        r = hi - lo
        ax.set_ylim(lo - pad * r, hi + pt * r)


def _spread(M, col, fams=None):
    fams = fams or cs.FAMS
    vals = []
    for blk in ["w16", "w16d", "dm"]:
        d = M[(M.block == blk) & (M.family.isin(fams + ["ste"]))]
        if blk == "dm":
            d = d[d.family == "ste"]
        g = d.groupby(["family", "hwhm", "detach_reset"])[col]
        vals += list(g.mean() + g.std().fillna(0)) + list(g.mean() - g.std().fillna(0))
    return vals


# ----------------------------------------------------------------------------- panels
def panel_c(ax, F, p):
    for blk, det in [("w16", False), ("dm", False), ("w16d", True)]:
        d = F[(F.block == blk) & (F.detach_reset == det)]
        for fam in cs.FAMS + ["ste"]:
            e = d[d.family == fam]
            if not len(e):
                continue
            c, mk = cs.C_FAM[fam], cs.MK_FAM[fam]
            size = (cs.MS_FAM[fam] * 1.1) ** 2
            z = 6 if fam == "ste" else 3
            if det:
                ax.scatter(e.flip_pred_sg2, e.flip_measured, s=size, marker=mk, facecolors="white", edgecolors=c,
                           linewidths=0.7, zorder=z)
            elif blk == "dm":
                ax.scatter(e.flip_pred_sg2, e.flip_measured, s=size, marker=mk, color=c, edgecolors=EDGE_ORIG,
                           linewidths=0.6, zorder=z + 1)
            else:
                ax.scatter(e.flip_pred_sg2, e.flip_measured, s=size, marker=mk, color=c, edgecolors="white",
                           linewidths=0.3, zorder=z)
    x, y = F.flip_pred_sg2, F.flip_measured
    xp, yp = 0.06 * (x.max() - x.min()), 0.06 * (y.max() - y.min())
    xlim = (x.min() - xp, x.max() + xp)
    ylim = (y.min() - yp, y.max() + 0.80 * (y.max() - y.min()))
    lo, hi = min(xlim[0], ylim[0]), max(xlim[1], ylim[1])
    ax.plot([lo, hi], [lo, hi], color=cs.MUTED, lw=0.6, ls=cs.LS_DOT, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
    rho_all = spearmanr(x, y)[0]
    Wn = F[F.family != "ste"]
    rho_win = spearmanr(Wn.flip_pred_sg2, Wn.flip_measured)[0]
    ax.set_xlabel("Predicted flip rate (Lemma 2)")
    return rho_all, rho_win, len(F), len(Wn)


def inset_snr(ax, snr):
    win, ste, nw, ns = snr
    lw_, ls_ = np.log10(win), np.log10(ste)
    bp = ax.boxplot([ls_, lw_], positions=[0, 1], widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True,
                    vert=False, medianprops=dict(color=cs.INK, lw=0.8), whiskerprops=dict(lw=0.6, color=cs.INK2),
                    capprops=dict(lw=0.6, color=cs.INK2), boxprops=dict(lw=0.6, color=cs.INK2))
    bp["boxes"][0].set_facecolor(cs.C_FAM["ste"])
    bp["boxes"][1].set_facecolor(cs.tint(cs.INK2, 0.72))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["STE", "win."])
    ax.set_ylim(-0.6, 1.6)
    lo = np.floor(min(np.percentile(lw_, 5), np.percentile(ls_, 5)))
    hi = np.ceil(max(np.percentile(lw_, 95), np.percentile(ls_, 95)))
    ticks = np.arange(lo, hi + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10 ** t:g}" for t in ticks])
    ax.set_xlim(lo - 0.08, hi + 0.08)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.text(-0.04, 1.0, r"SNR$_k$", transform=ax.transAxes, ha="right", va="bottom", fontsize=cs.FS,
            color=cs.INK2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=1.5, pad=1)
    ax.spines["top"].set_visible(True)
    ax.spines["bottom"].set_visible(False)
    return float(np.median(win)), float(np.median(ste)), nw, ns


def e17_values(M, p):
    narrow = sel(M, "w16", "tri", detach=False, hwhm=0.25).set_index("seed")
    out = {}
    for h in HW_E17:
        for pl in ["L1", "L23", "all"]:
            if pl == "all":
                d = sel(M, "w16", "tri", detach=False, hwhm=float(h))
            else:
                d = sel(M, "w17", "tri", hwhm=float(h), placement=pl)
            d = d.set_index("seed")
            idx = d.index.intersection(narrow.index)
            dr = d.loc[idx, "r"] - narrow.loc[idx, "r"]
            dR = d.loc[idx, "R_O1-M"] - narrow.loc[idx, "R_O1-M"]
            out[(h, pl)] = dict(dr=dr.mean(), dr_sd=dr.std(), dR=dR.mean(), dR_sd=dR.std(), n=len(idx))
    return out


def panel_d_e17(ax_r, ax_R, E):
    groups = [(p, h) for p in PLATS for h in HW_E17]
    off = {"L1": -0.26, "L23": 0.0, "all": 0.26}
    for ax, key, lab in [(ax_r, "dr", r"$\Delta r$"), (ax_R, "dR", r"$\Delta$nMSE, O1-M")]:
        for gi, (p, h) in enumerate(groups):
            for pl in ["L1", "L23", "all"]:
                v = E[p][(h, pl)]
                ax.bar(gi + off[pl], v[key], width=0.24, color=cs.C_PLACE[pl], edgecolor="white", linewidth=0.4,
                       zorder=3)
                ax.errorbar(gi + off[pl], v[key], yerr=v[key + "_sd"], color=cs.INK, lw=0, elinewidth=0.6,
                            capsize=0, zorder=4)
        ax.axhline(0, color=cs.AXIS, lw=0.6, zorder=2)
        ax.set_xlim(-0.55, len(groups) - 0.45)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{h:g}" for _, h in groups] if ax is ax_R else [])
        ax.grid(axis="x", visible=False)
        ax.axvline(1.5, color=cs.GRID, lw=0.6, zorder=1)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.35 * (hi - lo))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        corner(ax, lab, loc="ul")
        tr = ax.get_xaxis_transform()
        if ax is ax_r:
            continue
        for gx, p in [(0.5, PLATS[0]), (2.5, PLATS[1])]:
            ax.text(gx, -0.40, cs.PLATFORM_SHORT[p], transform=tr, ha="center", va="top", fontsize=cs.FS,
                    color=cs.INK2)
        if ax is ax_R:
            ax.text(-0.75, -0.16, "HWHM", transform=tr, ha="right", va="top", fontsize=cs.FS, color=cs.INK2)


def iso_risk(ax, py, levels, xlim, ylim):
    b = np.linspace(xlim[0], xlim[1], 400)
    for R in levels:
        n = R - (1 - b) ** 2 * py
        ok = (n > ylim[0]) & (n < ylim[1])
        if ok.sum() < 2:
            continue
        ax.plot(b[ok], n[ok], color=cs.GRID, lw=0.8, zorder=1)


def plane_points(M, S, p):
    """(beta, ||nu||^2) at O1-M; knob curves and references from e15_width_summary when present."""
    strong = cs.FAM_OF_SURR[cs.STRONG[p]]
    base = sel(M, "dm", strong)
    base = base[base.seed <= 2]
    P = {"base": (base.beta.mean(), base.nu2.mean())}

    def bn(row):
        return float(row["beta_mean"]), float(row["nu2_mean"])

    if S is not None:
        P["mem"] = np.array([P["base"]] + [bn(srow(S, "w18mem", membrane_noise=s)) for s in (0.25, 0.5, 1.0, 2.0)])
        P["aug"] = np.array([P["base"]] + [bn(srow(S, "w18aug", aug_scale=a)) for a in (0.25, 0.5, 1.0, 1.4)])
        w = S[(S.block == "w16") & (S.family == "tri") & ~S.detach_reset].sort_values("hwhm")
        P["width"] = w[w.hwhm.isin(HW_MAIN)][["beta_mean", "nu2_mean"]].values
        P["width_u"] = w[w.hwhm.isin(HW_ULTRA)][["beta_mean", "nu2_mean"]].values
        P["mlp"] = {"relu": bn(srow(S, "bn"))}
        for a in ["tanh", "crelu", "bin"]:
            P["mlp"][a] = bn(srow(S, "w18mlp", activation=a))
        P["ste"] = bn(srow(S, "dm", "ste"))
        P["ste_d"] = bn(srow(S, "w16d", "ste"))
    else:
        P["mem"] = np.array([P["base"]] + [tuple(sel(M, "w18mem", membrane_noise=s)[["beta", "nu2"]].mean())
                                           for s in (0.25, 0.5, 1.0, 2.0)])
        P["aug"] = np.array([P["base"]] + [tuple(sel(M, "w18aug", aug_scale=a)[["beta", "nu2"]].mean())
                                           for a in (0.25, 0.5, 1.0, 1.4)])
        w = sel(M, "w16", "tri", detach=False)
        P["width"] = w[w.hwhm.isin(HW_MAIN)].groupby("hwhm")[["beta", "nu2"]].mean().sort_index().values
        P["width_u"] = w[w.hwhm.isin(HW_ULTRA)].groupby("hwhm")[["beta", "nu2"]].mean().sort_index().values
        P["mlp"] = {"relu": tuple(sel(M, "bn")[["beta", "nu2"]].mean())}
        for a in ["tanh", "crelu", "bin"]:
            P["mlp"][a] = tuple(sel(M, "w18mlp", activation=a)[["beta", "nu2"]].mean())
        P["ste"] = tuple(sel(M, "dm", "ste")[["beta", "nu2"]].mean())
        P["ste_d"] = tuple(sel(M, "w16d", "ste")[["beta", "nu2"]].mean())
    P["ba"] = tuple(P["aug"][3])  # augmentation 1x = the B-A recipe (seeds 0-2 identical to ba_*_s0-2)
    win = M[(M.block == "dm") & (M.family.isin(cs.FAMS))]
    P["win_members"] = win[["beta", "nu2"]].values
    P["win"] = tuple(win[["beta", "nu2"]].mean())
    return P


def panel_d_e18(ax, M, S, p):
    P = plane_points(M, S, p)
    py = float(M.Py.iloc[0])
    pts = np.vstack([P["mem"], P["aug"], P["width"], P["width_u"], np.array(list(P["mlp"].values())),
                     P["win_members"], [P["ste"], P["ste_d"], P["ba"]]])
    xr = pts[:, 0].max() - pts[:, 0].min()
    yr = pts[:, 1].max() - pts[:, 1].min()
    xlim = (pts[:, 0].min() - 0.10 * xr, pts[:, 0].max() + 0.06 * xr)
    ylim = (pts[:, 1].min() - 0.08 * yr, pts[:, 1].max() + 0.24 * yr)
    levels = {"sim": [0.35, 0.40, 0.45, 0.50], "sarcos": [0.15, 0.25, 0.35, 0.45]}[p]
    iso_risk(ax, py, levels, xlim, ylim)
    wm = P["win_members"]
    ax.scatter(wm[:, 0], wm[:, 1], s=4, color=cs.C["D-M window"], linewidths=0, alpha=0.6, zorder=2)
    kw = dict(lw=1.0, zorder=4, solid_capstyle="round")
    w = P["width"]
    ax.plot(w[:, 0], w[:, 1], color=cs.C["width"], marker="o", ms=2.2, mew=0, **kw)
    if len(P["width_u"]):
        wu = np.vstack([w[-1], P["width_u"]])
        ax.plot(wu[:, 0], wu[:, 1], color=cs.C["width"], lw=0.7, ls=cs.LS_ULTRA, zorder=4)
        ax.plot(P["width_u"][:, 0], P["width_u"][:, 1], ls="none", marker="o", ms=1.5, color=cs.C["width"],
                zorder=4)
    m = P["mem"]
    ax.plot(m[:, 0], m[:, 1], color=cs.C_E18["mem"], ls=cs.LS_E18["mem"], marker=cs.MK_MEM, ms=4.6,
            mec=cs.C_E18["mem"], mew=0.8, **kw)  # stroke marker (the thin diamond read as a W3 optimum)
    a = P["aug"]
    ax.plot(a[:, 0], a[:, 1], color=cs.C_E18["aug"], ls=cs.LS_E18["aug"], marker=cs.MK_E18["aug"], ms=3.4,
            mfc="white", mec=cs.C_E18["aug"], mew=0.7, **kw)
    ax.plot(*P["win"], ls="none", marker=cs.MK["D-M window"], ms=5.5, color=cs.C["D-M window"], mec="white",
            mew=0.5, zorder=6)
    ax.plot(*P["ste"], ls="none", marker="^", ms=5.5, color=cs.C_FAM["ste"], mec="white", mew=0.5, zorder=6)
    ax.plot(*P["ste_d"], ls="none", marker="^", ms=5.0, mfc="white", mec=cs.C_FAM["ste"], mew=0.8, zorder=6)
    ax.plot(*P["ba"], ls="none", marker=cs.MK["B-A"], ms=5.5, color=cs.C["B-A"], mec="white", mew=0.5, zorder=6)
    for k, (b, n) in P["mlp"].items():
        ax.plot(b, n, ls="none", marker=cs.MK["MLP"] if k == "relu" else cs.MK_E18[k], ms=4.2, color=cs.C_E18["mlp"],
                mec="white", mew=0.3, zorder=6)
    allw = np.vstack([w, P["width_u"]]) if len(P["width_u"]) else w
    w_anchor = tuple(w[-1]) if WIDTH_ANCHOR[p] == "hwhm4" else tuple(allw[np.argmax(allw[:, 1])])
    anchors = {"width": w_anchor, "membrane": tuple(m[-1]),
               "augment": tuple(a[AUG_ANCHOR[p]]), "ba": P["ba"], "ste": P["ste"], "ste_d": P["ste_d"],
               "win": P["win"], **{k: v for k, v in P["mlp"].items()}}
    for k, spec in LAB18[p].items():
        txt = TXT18_P.get(p, {}).get(k, TXT18[k])
        kind, u, v, ha, va = spec
        if kind == "off":
            ax.annotate(txt, anchors[k], xytext=(u, v), textcoords="offset points", ha=ha, va=va,
                        fontsize=cs.FS_SMALL, color=cs.INK2, zorder=9)
        else:
            ax.annotate(txt, anchors[k], xytext=(u, v), textcoords="data", ha=ha, va=va, fontsize=cs.FS_SMALL,
                        color=cs.INK2, zorder=9,
                        arrowprops=dict(arrowstyle="-", color=cs.MUTED, lw=0.5, shrinkA=1.5, shrinkB=2.5))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    return P


def legend_mlp(fig, W, H, x, y):
    h = [Line2D([], [], ls="none", marker=cs.MK["MLP"] if k == "relu" else cs.MK_E18[k], ms=4.2,
                color=cs.C_E18["mlp"], mec="white", mew=0.3) for k in ["relu", "tanh", "crelu", "bin"]]
    fig.legend(h, ["MLP: ReLU", "tanh", "clipped", "binary"], ncol=4, frameon=False, bbox_to_anchor=(x / W, y / H),
               loc="lower right", handlelength=0.8, columnspacing=0.7, handletextpad=0.25, fontsize=cs.FS,
               borderaxespad=0)


def legend_e17(ax):
    h = [Patch(facecolor=cs.C_PLACE[k], edgecolor="none") for k in ["L1", "L23", "all"]]
    ax.legend(h, ["L1", "L2-3", "all"], ncol=3, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.04),
              handlelength=0.8, handleheight=0.7, columnspacing=0.6, handletextpad=0.25, fontsize=cs.FS,
              borderaxespad=0)




# ============================================================================= new Fig. 3
FIG_H = 2.8
PLATS3 = ["sarcos", "sim"]
LEVELS_B = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 16.0, np.inf]  # rows of the stair panel (b); last = STE
DODGE_B = {"tri": -0.27, "sig": -0.09, "atan": 0.09, "sre": 0.27}
X_STE3, X_BRK3 = 3.15, 2.62            # STE slot and axis break on the log2(HWHM) axis of (a) and (b)
DODGE3 = {"tri": -0.15, "sig": -0.05, "atan": 0.05, "sre": 0.15}
FAM_LAB3 = {"tri": "Triangular", "sig": "Sigmoid", "atan": "ATan", "sre": "Escape-rate"}
GROUPS_C = [("win", "window\n(tri HWHM 1/4)"), ("steL1", "STE in layer 1\nonly"), ("steL23", "STE in layers\n2–3 only"),
            ("ste", "STE\n(all layers)"), ("sted", "STE, detached\nreset (all)")]
C_GROUP = {"win": cs.C_FAM["tri"], "steL1": cs.tint(cs.C_FAM["ste"], 0.45), "steL23": cs.shade(cs.C_FAM["ste"], 0.25),
           "ste": cs.C_FAM["ste"], "sted": cs.C_FAM["ste"]}
MK_PLAT = {"sarcos": "o", "sim": "s"}
LAB_PLAT = {"sarcos": "SARCOS", "sim": "Simulated arm"}


def log2_axis(ax, ticks=(-4, -2, 0, 2), labels=("1/16", "1/4", "1", "4"), show_labels=True):
    """Shared HWHM axis (log2 positions, STE slot on the right with an axis break)."""
    ax.set_xlim(-4.45, X_STE3 + 0.55)
    ax.xaxis.set_major_locator(FixedLocator(list(ticks) + [X_STE3]))
    ax.xaxis.set_minor_locator(FixedLocator([t for t in (-3, -1, 1) if t not in ticks]))
    ax.set_xticklabels(list(labels) + ["STE"] if show_labels else [])
    ax.grid(axis="x", which="major", visible=False)
    tr = ax.get_xaxis_transform()
    ax.add_patch(Rectangle((X_BRK3 - 0.2, -0.04), 0.4, 0.08, transform=tr, facecolor="white", edgecolor="none",
                           clip_on=False, zorder=6))
    for dx in (-0.12, 0.12):
        ax.plot([X_BRK3 + dx - 0.1, X_BRK3 + dx + 0.1], [-0.045, 0.045], transform=tr, color=cs.AXIS, lw=0.6,
                clip_on=False, zorder=7)


def ste_orig_stats(p):
    """Original-reset STE (dm_ste, five seeds, e15_members.csv): mean and SD of beta (O1-M) and nominal nMSE."""
    m = cs.read(p, "e15_members.csv", ["member", "role", "cond", "beta", "R"])
    m = m[(m.role == "test") & m.member.str.startswith("dm_ste_s")]
    b = m[m.cond == cs.E15_COND[p]["O1-M"]].set_index("member").beta
    r = m[m.cond == "N"].set_index("member").R
    return {"beta": (b.mean(), b.std()), "nmse_N": (r.mean(), r.std()), "n": len(b)}


def a_data(p, S):
    out = {"fam": {}}
    for f in cs.FAMS:
        g = S[(S.block == "w16") & (S.family == f) & ~S.detach_reset & S.hwhm.round(4).isin([round(h, 4) for h in HW_MAIN])]
        out["fam"][f] = g.sort_values("hwhm")
    out["ste"] = ste_orig_stats(p)
    d = S[(S.block == "w16d") & (S.family == "ste")].iloc[0]
    out["sted"] = {"beta": (d.beta_mean, d.beta_sd), "nmse_N": (d.nmse_N_mean, d.nmse_N_sd), "n": int(d.n_seeds)}
    return out


def panel_a3(axes, A, show_ylabel):
    """axes = [beta strip, nMSE strip] of one platform."""
    for ax, key, log in ((axes[0], "beta", False), (axes[1], "nmse_N", True)):
        lo, hi = [], []
        for f in cs.FAMS:
            g = A["fam"][f]
            x = xh(g.hwhm) + DODGE3[f]
            y, e = g[f"{key}_mean"].values, g[f"{key}_sd"].values
            ax.errorbar(x, y, yerr=e, color=cs.C_FAM[f], lw=1.0, marker=cs.MK_FAM[f], ms=cs.MS_FAM[f],
                        mfc=cs.C_FAM[f], mec="white", mew=0.35, elinewidth=0.5, capsize=0, zorder=4)
            lo += list(y - e)
            hi += list(y + e)
        for dx, k, hollow in ((-0.2, "ste", False), (0.2, "sted", True)):
            m, e = A[k][key]
            ax.errorbar([X_STE3 + dx], [m], yerr=[e], color=cs.C_FAM["ste"], ls="none", marker="^",
                        ms=cs.MS_FAM["ste"] + 0.4, mfc="white" if hollow else cs.C_FAM["ste"],
                        mec=cs.C_FAM["ste"] if hollow else "white", mew=0.8 if hollow else 0.35, elinewidth=0.5,
                        capsize=0, zorder=5)
            lo.append(m - e)
            hi.append(m + e)
        if log:
            ax.set_yscale("log")
            nice_ylim(ax, lo + hi, pad=0.10, log=True)
            l0, h0 = ax.get_ylim()
            t = [c for c in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if l0 <= c <= h0]
            ax.yaxis.set_major_locator(FixedLocator(t[::2] if len(t) > 3 else t))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            nice_ylim(ax, lo + hi, pad=0.10)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
        log2_axis(ax, show_labels=(ax is axes[1]))
    if show_ylabel:
        axes[0].set_ylabel("Signal gain β\n(O1-M)", labelpad=2)
        axes[1].set_ylabel("Test nMSE\n(nominal)", labelpad=2)
    axes[1].set_xlabel("Surrogate HWHM", labelpad=0.5)


def b_data(p):
    return cs.read(p, "e22_bestwidth_w16.csv", ["variant", "family", "rho", "best_hwhm"])


def panel_b3(ax, d, p):
    lev = np.array(LEVELS_B)
    for variant, fams, det in (("standard_3seeds", cs.FAMS, False), ("detach_3seeds", ["tri", "atan"], True)):
        for f in fams:
            g = d[(d.variant == variant) & (d.family == f)].sort_values("rho")
            y = np.array([int(np.argmin(np.abs(np.log2(np.where(np.isfinite(lev), lev, 1e9)) -
                                               np.log2(h if np.isfinite(h) else 1e9)))) for h in g.best_hwhm.astype(float)])
            y = y + DODGE_B[f]
            c, mk = cs.C_FAM[f], cs.MK_FAM[f]
            if det:
                ax.plot(g.rho, y, drawstyle="steps-mid", color=c, lw=0.8, ls=cs.LS_DETACH, zorder=5,
                        marker=mk, ms=cs.MS_FAM[f] * 0.9, mfc="white", mec=c, mew=0.7, markevery=4)
            else:
                ax.plot(g.rho, y, drawstyle="steps-mid", color=c, lw=1.0, zorder=4, marker=mk, ms=cs.MS_FAM[f],
                        mfc=c, mec="white", mew=0.3, markevery=4)
    n = len(lev)
    ax.axhline(n - 1.5, color=cs.GRID, lw=0.6, zorder=1)
    ax.set_ylim(-0.7, n - 0.3)
    tk = [0, 2, 4, 6, 7, 8]
    labs = {0: "1/16", 2: "1/4", 4: "1", 6: "4", 7: "16", 8: "STE"}
    ax.yaxis.set_major_locator(FixedLocator(tk))
    ax.yaxis.set_minor_locator(FixedLocator([1, 3, 5]))
    ax.set_yticklabels([labs[t] for t in tk])
    ax.grid(axis="y", which="major", visible=True)
    ax.set_xlim(0.0, 1.2)
    ax.text(0.97, 0.60, LAB_PLAT[p], transform=ax.transAxes, ha="right", va="center", fontsize=cs.FS_SMALL,
            color=cs.INK2, zorder=9)


E19_KEY = {"all-window": "win", "steL1": "steL1", "steL23": "steL23", "all-STE": "ste"}


def e19_rows(p):
    """Rows of results/<platform>/e19_placement.csv (seeds 0-2, one row per configuration; column 'config' starts
    with all-window / steL1 / steL23 / all-STE) as {group key: {metric: (mean, sd)}}; {} if the file is absent."""
    f = cs.RES / p / "e19_placement.csv"
    if not f.exists():
        return {}
    t = pd.read_csv(f)
    cols = {"beta": "beta", "fro": "W1_fro", "ratio": "bottom_over_top"}
    out = {}
    for _, r in t.iterrows():
        key = E19_KEY.get(str(r["config"]).split(" ")[0])
        if key is not None:
            out[key] = {m: (float(r[f"{c}_mean"]), float(r[f"{c}_sd"])) for m, c in cols.items()}
    return out


def c_data(p, S):
    cols = {"beta": "beta", "fro": "W1_fro", "ratio": "bottom_over_top"}

    def pick(block, family, **kw):
        d = S[(S.block == block) & (S.family == family)]
        for k, v in kw.items():
            d = d[np.isclose(d[k].astype(float), v)]
        r = d.iloc[0]
        return {m: (float(r[f"{c}_mean"]), float(r[f"{c}_sd"])) for m, c in cols.items()}

    out = {"win": pick("w16", "tri", hwhm=0.25), "ste": pick("dm", "ste"), "sted": pick("w16d", "ste")}
    out.update(e19_rows(p))  # window, STE in all layers and the two placements: same seeds 0-2 (E19)
    return out


def panel_c3(axes, C):
    metrics = [("beta", "Signal gain\n\u03b2 (O1-M)", False), ("fro", "Layer-1\n$\\|W_1\\|_F$", True),
               ("ratio", "Low/high-var.\nresponse", False)]
    n = len(GROUPS_C)
    ypos = {k: n - 1 - i for i, (k, _) in enumerate(GROUPS_C)}
    missing = [k for k, _ in GROUPS_C if not all(k in C[p] for p in PLATS3)]
    for ax, (m, lab, log) in zip(axes, metrics):
        vals = []
        for p in PLATS3:
            for k, _ in GROUPS_C:
                if k not in C[p]:
                    continue
                mean, sd = C[p][k][m]
                col = C_GROUP[k]
                hollow = (k == "sted")
                dy = 0.17 if p == "sarcos" else -0.17
                ax.plot([mean - sd, mean + sd], [ypos[k] + dy] * 2, color=col, lw=0.8, solid_capstyle="butt", zorder=3)
                ax.plot([mean], [ypos[k] + dy], ls="none", marker=MK_PLAT[p], ms=3.6, mfc="white" if hollow else col,
                        mec=col, mew=0.8, zorder=4)
                vals += [mean - sd, mean + sd]
        if log:
            ax.set_xscale("log")
            ax.set_xlim(min(vals) / 1.5, max(vals) * 1.5)
            ax.xaxis.set_major_locator(FixedLocator([10, 100]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            span = max(vals) - min(vals)
            ax.set_xlim(min(vals) - 0.08 * span, max(vals) + 0.08 * span)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([ypos[k] for k, _ in GROUPS_C])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(lab, labelpad=1)
    axes[0].set_yticklabels([lab for _, lab in GROUPS_C])
    for ax in axes[1:]:
        ax.set_yticklabels([])
    for k in missing:  # reserved rows of the E19 experiment (filled in once the E19 rows exist)
        axes[1].text(0.5, ypos[k], "E19 pending", transform=axes[1].get_yaxis_transform(), ha="center",
                     va="center", fontsize=cs.FS_SMALL, color=cs.MUTED, style="italic")
    return missing


def make():
    cs.apply_style()
    S = {p: summary(p) for p in PLATS3}
    A = {p: a_data(p, S[p]) for p in PLATS3}
    B = {p: b_data(p) for p in PLATS3}
    C = {p: c_data(p, S[p]) for p in PLATS3}

    W, H = cs.DOUBLE_COL, FIG_H
    fig = plt.figure(figsize=(W, H))

    def axr(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    bot, top_ = 0.50, 2.38                       # axes bottom and top (inches)
    hh, gap = 0.90, 0.12                         # strip height and gap of the two-strip panels
    xa, wa, ga = 0.56, 0.84, 0.30                # (a): two platform columns
    xb, wb = 3.30, 1.15                          # (b)
    xc, wc, gc = 5.20, 0.56, 0.09                # (c): three metric columns

    # (a)
    for j, p in enumerate(PLATS3):
        x0 = xa + j * (wa + ga)
        axt = axr(x0, top_ - hh, wa, hh)
        axb_ = axr(x0, top_ - 2 * hh - gap, wa, hh)
        panel_a3([axt, axb_], A[p], show_ylabel=(j == 0))
        axt.set_title(cs.PLATFORM_NAME[p], fontsize=cs.FS, color=cs.INK, pad=2)
    cs.fig_label(fig, "a", 0.0 / W, (top_ + 0.20) / H)
    # (b)
    for i, p in enumerate(PLATS3):
        ax = axr(xb, top_ - (i + 1) * hh - i * gap, wb, hh)
        panel_b3(ax, B[p], p)
        if i == 1:
            ax.set_xlabel(r"Noise level $\rho$", labelpad=0.5)
        else:
            ax.set_xticklabels([])
            ax.set_ylabel("Best single width (HWHM)", labelpad=2)
    cs.fig_label(fig, "b", (xb - 0.60) / W, (top_ + 0.20) / H)
    # (c)
    axes_c = [axr(xc + k * (wc + gc), bot, wc, top_ - bot) for k in range(3)]
    missing = panel_c3(axes_c, C)
    cs.fig_label(fig, "c", (xc - 0.72) / W, (top_ + 0.20) / H)

    # legends: families (a, b), platforms (c)
    def fam_h(f):
        return Line2D([], [], color=cs.C_FAM[f], lw=1.0, marker=cs.MK_FAM[f], ms=cs.MS_FAM[f], mec="white", mew=0.35)
    h = [fam_h(f) for f in cs.FAMS]
    h += [Line2D([], [], ls="none", color=cs.C_FAM["ste"], marker="^", ms=cs.MS_FAM["ste"], mec="white", mew=0.35),
          Line2D([], [], ls="none", color=cs.C_FAM["ste"], marker="^", ms=cs.MS_FAM["ste"], mfc="white", mew=0.8),
          Line2D([], [], color=cs.INK2, lw=0.8, ls=cs.LS_DETACH, marker="o", ms=3.0, mfc="white", mew=0.7)]
    lab = [FAM_LAB3[f] for f in cs.FAMS] + ["STE", "STE, detached reset", "dashed: detached reset (b)"]
    fig.legend(h, lab, ncol=len(h), frameon=False, handlelength=1.4, columnspacing=0.8, handletextpad=0.3,
               fontsize=cs.FS, loc="center left", bbox_to_anchor=(0.0 / W, (H - 0.12) / H), borderaxespad=0)
    hp = [Line2D([], [], ls="none", marker=MK_PLAT[p], ms=3.6, mfc=cs.INK2, mec=cs.INK2, mew=0.8) for p in PLATS3]
    axes_c[-1].legend(hp, [LAB_PLAT[p] for p in PLATS3], loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2,
                      frameon=False, handlelength=0.8, columnspacing=0.8, handletextpad=0.25, fontsize=cs.FS,
                      borderaxespad=0)
    cs.savefig(fig, "fig3")
    print("(c) groups without data (E19):", missing or "none")
    return fig


if __name__ == "__main__":
    make()
