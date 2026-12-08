"""Static figures (matplotlib), drawn like the experiment GUI (tk_pns_project) so both read the same:

  * stimulated pulses red, not stimulated pulses green;
  * logistic curve in blue, threshold (G50) as an orange vertical line;
  * grey zone = gradients that cannot be reached at that rise time (hardware limit);
  * PNS line in blue, per-rise-time thresholds as blue points, equation G = G_rheo*(1 + tau/c).
Additions of this pipeline: confidence band of the line, individual G50 intervals.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .hardware import (MAX_GRADIENT_MT_PER_M, MAX_SLEW_T_PER_M_PER_S, max_gradient_for_tau,
                       rheobase_chronaxie, sigmoid)
from .subject_curves import psychometric

STIM, NOSTIM = "red", "green"                    # same colours as the experiment GUI
LINE, THRESH, REACH = "#1565c0", "#ff8c00", "#e5e5e5"
INK = "#1f2937"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9ca3af", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 160, "legend.frameon": False})


def _reachable_polygon(ax, x_max_us, g_max, slew_max):
    """Grey zone G <= max_gradient_for_tau(tau) (reachable); the rest of the plane stays white."""
    t = np.linspace(0, x_max_us, 400)
    gmax = np.array([max_gradient_for_tau(v, g_max, slew_max) for v in t])
    ax.fill_between(t, 0, gmax, color=REACH, lw=0, zorder=0, label="reachable (hardware limit)")


def plot_axis_line(df_axis, curve, params, sessions, out, title=None,
                   g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S):
    """Strength-duration plot of one axis: G vs rise time. Pulses red/green, model line + band,
    per-session G50 (blue points, with their 95% interval)."""
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    x_max = max(1000.0, float(df_axis["tau_us"].max()) + 100)
    y_max = g_max * 1.2
    _reachable_polygon(ax, x_max, g_max, slew_max)
    tau_us = curve["tau_ms"] * 1000
    if curve["g50"].notna().any():
        has_boot = "boot_lo" in curve and curve["boot_lo"].notna().any()
        lo, hi = (curve["boot_lo"], curve["boot_hi"]) if has_boot else (curve["lo"], curve["hi"])
        ax.fill_between(tau_us, lo, hi, color=LINE, alpha=0.15, lw=0, zorder=1,
                        label="95% band (subject bootstrap)" if has_boot else "95% band (delta method)")
        ex = curve["extrapolated"].to_numpy()
        ax.plot(tau_us[~ex], curve["g50"][~ex], color=LINE, lw=2, zorder=3, label="PNS line G50(tau)")
        if ex.any():
            ax.plot(tau_us[ex], curve["g50"][ex], color=LINE, lw=2, ls=(0, (3, 3)), zorder=3)
    yes = df_axis["stimulated"].to_numpy() == 1
    ax.scatter(df_axis["tau_us"][yes], df_axis["gradient_mTm"][yes], s=22, color=STIM, zorder=4, label="stimulated")
    ax.scatter(df_axis["tau_us"][~yes], df_axis["gradient_mTm"][~yes], s=22, color=NOSTIM, zorder=4,
               label="not stimulated")
    s = sessions[sessions["status"].isin(["ok", "separated"])]
    if len(s):
        lo = (s["G50"] - s["G50_lo"]).fillna(0).clip(lower=0)
        hi = (s["G50_hi"] - s["G50"]).fillna(0).clip(lower=0)
        ax.errorbar(s["tau_us"], s["G50"], yerr=[lo, hi], fmt="o", color=LINE, ms=7, mfc="white", mew=2,
                    capsize=3, lw=1.2, zorder=5, label="G50 per rise time (95% CI)")
    head = title or f"Axis {params['axis']}"
    rg, c = rheobase_chronaxie(params.get("dG_min_mTm", np.nan), params.get("SR_min_Tms", np.nan))
    if np.isfinite(rg):
        sign = "+" if c > 0 else "-"
        head += (f"\nG = {rg:.1f}·(1 {sign} τ/{abs(c):.0f})   [dG_min = {rg:.1f} mT/m, "
                 f"SR_min = {params['SR_min_Tms']:.0f} T/m/s, G in mT/m, τ in µs]"
                 + ("   negative slope" if c < 0 else ""))
    else:
        head += "\nline not identifiable (single rise time)"
    ax.set_title(head, loc="left", fontsize=10)
    ax.set_xlim(0, x_max); ax.set_ylim(0, y_max)
    ax.set_xlabel("rise time (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_subject_curves(d_subject, sessions, out, title=None,
                        g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S):
    """One panel per rise time, like the experiment GUI's threshold plot: pulses at P=1 (red) and
    P=0 (green), blue sigmoid, orange vertical threshold line (white background). Added: the
    G50 95% interval (orange segment at P=0.5) and the encoding bracket for separated sessions."""
    sess = sessions.sort_values("tau_us")
    n = len(sess)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.7 * cols, 3.1 * rows + 0.7), sharey=True, squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), sess.iterrows()):
        d = d_subject[d_subject["tau_us"] == r["tau_us"]]
        gm = max_gradient_for_tau(r["tau_us"], g_max, slew_max)
        x_max = gm * 1.2
        yes = d["stimulated"].to_numpy() == 1
        ax.scatter(d["gradient_mTm"][yes], np.ones(yes.sum()), s=28, color=STIM, zorder=4)
        ax.scatter(d["gradient_mTm"][~yes], np.zeros((~yes).sum()), s=28, color=NOSTIM, zorder=4)
        if r["status"] == "separated" and np.isfinite(r["bracket_lo"]) and np.isfinite(r["bracket_hi"]):
            ax.axvspan(r["bracket_lo"], r["bracket_hi"], color=THRESH, alpha=0.18, lw=0, zorder=1)
        if np.isfinite(r["bG"]) and r["bG"] > 0:
            x = np.linspace(0, x_max, 300)
            ax.plot(x, sigmoid(x, r["G50"], 1.0 / r["bG"]), color=LINE, lw=2, zorder=3)
        if np.isfinite(r["G50"]):
            ax.plot([r["G50"]] * 2, [-0.05, 1.05], color=THRESH, lw=1.6, zorder=2)
            lo = r["G50_lo"] if np.isfinite(r["G50_lo"]) else 0.0
            hi = r["G50_hi"] if np.isfinite(r["G50_hi"]) else x_max
            ax.plot([lo, hi], [0.5, 0.5], color=THRESH, lw=3.5, alpha=0.55, solid_capstyle="butt", zorder=2)
            ci = "" if not (np.isfinite(r["G50_lo"]) and np.isfinite(r["G50_hi"])) else \
                f" [{r['G50_lo']:.0f}, {r['G50_hi']:.0f}]"
            sl = f", slope {1 / r['bG']:.1f}" if r["bG"] > 0 else ""
            ax.set_title(f"{r['tau_us']:g} µs | G50 {r['G50']:.0f}{ci}\n{r['status']}, "
                         f"{int(r['n_pulses'])} pulses{sl}", fontsize=8.8, loc="left")
        else:
            ax.set_title(f"{r['tau_us']:g} µs | {r['status']}\n{int(r['n_pulses'])} pulses",
                         fontsize=8.8, loc="left")
        ax.set_xlim(0, x_max); ax.set_ylim(-0.08, 1.08)
        ax.set_xlabel("gradient (mT/m)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(stimulation)")
    fig.suptitle(title or "", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_subject_lines(df_axis, sub_curves, out, axis, g_max=MAX_GRADIENT_MT_PER_M,
                       slew_max=MAX_SLEW_T_PER_M_PER_S):
    """Threshold line of every subject (colour per subject), pulses red/green behind."""
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    x_max = max(1000.0, float(df_axis["tau_us"].max()) + 100)
    y_max = g_max * 1.2
    _reachable_polygon(ax, x_max, g_max, slew_max)
    yes = df_axis["stimulated"].to_numpy() == 1
    ax.scatter(df_axis["tau_us"][yes], df_axis["gradient_mTm"][yes], s=14, color=STIM, alpha=0.7, zorder=4)
    ax.scatter(df_axis["tau_us"][~yes], df_axis["gradient_mTm"][~yes], s=14, color=NOSTIM, alpha=0.7, zorder=4)
    cmap = plt.get_cmap("tab10")
    n_sub = sub_curves["subject"].nunique() if len(sub_curves) else 0
    for method, ls in (("mixed", "-"), ("separate", "--")):
        c = sub_curves[sub_curves["method"] == method] if len(sub_curves) else sub_curves
        for i, (s, g) in enumerate(c.groupby("subject")):
            col = LINE if n_sub <= 1 else cmap(i % 10)
            ax.plot(g["tau_ms"] * 1000, g["g50"], color=col, lw=1.8, ls=ls, zorder=3,
                    label=f"line per subject ({method})" if i == 0 else None)
    ax.set_xlim(0, x_max); ax.set_ylim(0, y_max)
    ax.set_xlabel("rise time (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    ax.set_title(f"Axis {axis}: threshold line per subject ({n_sub} subject(s))", loc="left")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Axis scaling between subjects
# ----------------------------------------------------------------------------------------------
def plot_scaling_pair(result, pair, rules, out, g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S):
    """One panel per combined axis for one (reference, target) pair: measured points of the reference (blue) and of the
    target (black; open = midpoint of a separated session), each with its least-squares straight line (points are never
    joined), and the prediction of each rule: dashed line = factor x reference line, diamonds = predicted points."""
    from .scaling import extend_line, pair_plot_data, rule_legend
    data = pair_plot_data(result, pair, rules)
    ref, tgt = pair
    n = max(len(data), 1)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 7.2), sharey=True, squeeze=False)
    xs = [v for d in data for v in list(d["reference"]["tau_us"]) + list(d["target"]["tau_us"])]
    x_max = max(xs + [500.0]) * 1.15
    ys = [v for d in data for v in list(d["reference"]["mTm"]) + list(d["target"]["mTm"]) + [y for r in d["rules"] for y in r["mTm"]]]
    y_max = min(max(ys + [50.0]) * 1.15, g_max * 1.05)
    for ax, d in zip(axes[0], data):
        _reachable_polygon(ax, x_max, g_max, slew_max)
        for who, col, cur, lw in ((f"reference {ref}", LINE, d["reference"], 1.8), (f"target {tgt}", INK, d["target"], 1.0)):
            if cur["line"] is not None:
                ext = extend_line(cur["line"], x_max)
                ax.plot(ext["tau_us"], ext["mTm"], color=col, lw=lw, alpha=0.35, zorder=2)
                ax.plot(cur["line"]["tau_us"], cur["line"]["mTm"], color=col, lw=lw, zorder=2, label=f"{who}: straight line")
            bm = cur["bracket_midpoint"]
            ax.scatter(cur["tau_us"][~bm], cur["mTm"][~bm], s=55, color=col, zorder=4, label=f"{who} measured")
            if bm.any():
                ax.scatter(cur["tau_us"][bm], cur["mTm"][bm], s=55, facecolors="white", edgecolors=col, linewidths=1.6,
                           zorder=4, label=f"{who} (separated: bracket midpoint)")
        for r in d["rules"]:
            if r["line"] is not None:
                ext = extend_line(r["line"], x_max)
                ax.plot(ext["tau_us"], ext["mTm"], ls="--", color=r["color"], lw=1.6, alpha=0.35, zorder=3)
                ax.plot(r["line"]["tau_us"], r["line"]["mTm"], ls="--", color=r["color"], lw=1.6, zorder=3)
            ax.plot(r["tau_us"], r["mTm"], ls="none", marker="D", ms=6, color=r["color"], zorder=3,
                    label=rule_legend(r))
        ax.set_title(d["axis"]); ax.set_xlim(0, x_max); ax.set_ylim(0, y_max)
        ax.set_xlabel("rise time (µs)")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=7.5, borderaxespad=0)
    axes[0][0].set_ylabel("threshold (mT/m)")
    fig.suptitle(f"Combined axes of {tgt} predicted from the reference {ref} "
                 "(pale part of a line = outside the measured rise times)", fontsize=11)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.36); fig.savefig(out); plt.close(fig)


def plot_scaling_errors(result, out):
    """Mean prediction error (%) of each rule, one bar per combined axis (bootstrap interval as error bar if computed)."""
    from .scaling import RULES
    s = result["summary"]
    order = s[s["combined_axis"] == "all"].sort_values("rank")["rule"].tolist() if len(s) else []
    groups = list(dict.fromkeys(s["combined_axis"])) if len(s) else []
    fig, ax = plt.subplots(figsize=(10, 1.6 + 0.6 * max(len(order), 1)))
    h = 0.8 / max(len(groups), 1)
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    for k, g in enumerate(groups):
        d = s[s["combined_axis"] == g].set_index("rule").reindex(order)
        y = np.arange(len(order)) + (k - (len(groups) - 1) / 2) * h
        xerr = None
        if "mean_error_hi" in d.columns and d["mean_error_hi"].notna().any():
            xerr = np.vstack([d["mean_error_pct"] - d["mean_error_lo"], d["mean_error_hi"] - d["mean_error_pct"]])
        ax.barh(y, d["mean_error_pct"], height=h, xerr=xerr, capsize=2,
                color=INK if g == "all" else cols[k % len(cols)], label="all combined axes" if g == "all" else g)
    ax.set_yticks(np.arange(len(order)), [RULES[r] for r in order]); ax.invert_yaxis()
    ax.set_xlabel("prediction error (%)")
    fig.suptitle("Mean prediction error of each rule (smaller is better)", x=0.02, ha="left", fontsize=11)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_scaling_factors(result, out):
    """Scale factor of each single axis per (reference, target) pair, with its bootstrap interval if computed."""
    from .scaling import pair_label
    f = result["factors"]
    f = f[f["status"] == "ok"] if len(f) else f
    pairs = list(dict.fromkeys(pair_label(r, t) for r, t in zip(f["reference"], f["target"])))
    fig, ax = plt.subplots(figsize=(7.5, 1.4 + 0.7 * max(len(pairs), 1)))
    off = {"X": -0.2, "Y": 0.0, "Z": 0.2}
    col = {"X": "#2e7d32", "Y": "#8d6e63", "Z": "#546e7a"}
    for a, d in f.groupby("axis"):
        y = np.array([pairs.index(pair_label(r, t)) for r, t in zip(d["reference"], d["target"])]) + off.get(a, 0)
        xerr = None
        if "factor_hi" in d.columns and d["factor_hi"].notna().any():
            xerr = np.vstack([d["scale_factor"] - d["factor_lo"], d["factor_hi"] - d["scale_factor"]])
        ax.errorbar(d["scale_factor"], y, xerr=xerr, fmt="o", ms=8, capsize=3, color=col.get(a, INK), label=f"axis {a}")
    ax.axvline(1.0, color="#9ca3af", ls=":")
    ax.set_yticks(range(len(pairs)), pairs); ax.invert_yaxis()
    ax.set_xlabel("scale factor (target / reference)")
    ax.set_title("Scale factor of each single axis (1 = same threshold)", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
