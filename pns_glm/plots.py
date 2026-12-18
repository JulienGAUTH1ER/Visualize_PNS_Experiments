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

from .hardware import (MAX_GRADIENT_MT_PER_M, MAX_SLEW_T_PER_M_PER_S, axis_factor, max_gradient_all_axes,
                       max_gradient_for_tau, x_axis_max, rheobase_chronaxie, sigmoid)
from .subject_curves import psychometric

STIM, NOSTIM = "red", "green"                    # same colours as the experiment GUI
LINE, THRESH, REACH = "#1565c0", "#ff8c00", "#e5e5e5"
SIM_COLOURS = ["#7c3aed", "#db2777", "#0d9488", "#b45309"]   # simulated thresholds, one colour per body model
INK = "#1f2937"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9ca3af", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 160, "legend.frameon": False})


LIMIT_COL = "#9ca3af"


def _reachable_polygon(ax, x_max_us, g_max, slew_max, axes=None):
    """Grey zone G <= max_gradient_for_tau(tau, axis) (reachable); the rest of the plane stays white.
    `axes` = one axis name or several (figures with several axes): the limit of the gradient norm depends on the axis
    (x sqrt 2 on X+Y, see hardware.axis_factor). With several limits, the grey zone is the largest one and the
    smaller ones are drawn as dashed grey lines."""
    names = [axes] if axes is None or isinstance(axes, str) else list(axes)
    groups = {}                                        # factor -> axis names sharing that limit
    for a in names:
        groups.setdefault(round(axis_factor(a), 9), []).append(a)
    t = np.linspace(0, x_max_us, 400)
    base = np.array([max_gradient_for_tau(v, g_max, slew_max) for v in t])
    top = max(groups)
    lab = "reachable (hardware limit)" if len(groups) == 1 else \
        f"reachable (hardware limit {', '.join(groups[top])})"
    ax.fill_between(t, 0, base * top, color=REACH, lw=0, zorder=0, label=lab)
    for f in sorted(groups, reverse=True)[1:]:
        ax.plot(t, base * f, color=LIMIT_COL, lw=1.2, ls=(0, (5, 3)), zorder=0.5,
                label=f"hardware limit {', '.join(groups[f])}")


def plot_axis_line(df_axis, curve, params, sessions, out, title=None,
                   g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S, mean=None, sim=None,
                   sim_mean=None, sim_scaled=None, berkeley=None, axis=None):
    """Strength-duration plot of one axis: G vs rise time. Pulses red/green, model line + band,
    per-session G50 (blue points, with their 95% interval). `mean` (optional, `mean_lines.mean_threshold_analysis` of
    this axis): the subjects' threshold lines (dotted) and their mean line (black) are added. `axis` (default
    params['axis']) sets the hardware limit of the gradient norm."""
    axis = axis if axis is not None else params.get("axis")
    fig, ax = plt.subplots(figsize=(8.4, 5.8))     # legend outside, on the right
    x_max = x_axis_max(df_axis["tau_us"])                  # measured range + margin (config display)
    y_max = max_gradient_all_axes(g_max, [axis]) * 1.2
    _reachable_polygon(ax, x_max, g_max, slew_max, axis)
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
    if mean is not None:
        _mean_overlay(ax, mean, x_max)
    y_max = _sim_overlay(ax, sim, sim_mean, y_max)
    if berkeley is not None:                                   # (analysis, show) of gui.state.berkeley_analysis
        _berkeley_overlay(ax, berkeley[0], set(berkeley[1] or ()), x_max)
    if sim_scaled is not None:                                 # (curve alpha x G_sim, label) or a list of them
        for i, (d, lab) in enumerate([sim_scaled] if isinstance(sim_scaled, tuple) else sim_scaled):
            if len(d):
                ax.plot(d["tau_us"], d["G_pred_mTm"], color="#15803d", lw=3.2, ls=(":", "-.")[i % 2], zorder=6,
                        label=lab)
                y_max = max(y_max, float(d["G_pred_mTm"].max()) * 1.05)
    ax.set_title(head, loc="left", fontsize=10)
    ax.set_xlim(0, x_max); ax.set_ylim(0, y_max)
    ax.set_xlabel("rise time (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)   # outside: never over the data
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[leg]); plt.close(fig)


def plot_subject_curves(d_subject, sessions, out, title=None,
                        g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S, axis=None):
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
        gm = max_gradient_for_tau(r["tau_us"], g_max, slew_max, axis)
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


def _sim_overlay(ax, sim, sim_mean, y_max):
    """Lowest simulated threshold per body model (`sim` = {model: simulations.simulation_min}) and their mean
    (`sim_mean` = simulations.simulation_mean), dash-dot. Returns y_max raised to show them."""
    for i, (m, d) in enumerate((sim or {}).items()):           # lowest simulated threshold per body model
        if d is not None and len(d):
            ax.plot(d["tau_us"], d["G_min_mTm"], color=SIM_COLOURS[i % len(SIM_COLOURS)], lw=2.4, ls="-.", zorder=6,
                    label=f"simulation {m}: lowest threshold")
            y_max = max(y_max, float(d["G_min_mTm"].max()) * 1.05)
    if sim_mean is not None and len(sim_mean):                 # mean of the models' lowest thresholds
        ax.plot(sim_mean["tau_us"], sim_mean["G_mean_mTm"], color="#374151", lw=3.2, ls="-.", zorder=6,
                label=f"simulation mean of {int(sim_mean['n_models'].iloc[0])} models")
        y_max = max(y_max, float(sim_mean["G_mean_mTm"].max()) * 1.05)
    return y_max


def plot_subject_lines(df_axis, sub_curves, out, axis, g_max=MAX_GRADIENT_MT_PER_M,
                       slew_max=MAX_SLEW_T_PER_M_PER_S, berkeley=None, sim=None, sim_mean=None):
    """Threshold line of every subject (colour per subject), pulses red/green behind. `berkeley` = (analysis, show)
    of gui.state.berkeley_analysis: Berkeley overlay as on the threshold-line figure. `sim` / `sim_mean`: lowest
    simulated threshold per body model and their mean, as on the threshold-line figure."""
    fig, ax = plt.subplots(figsize=(8.4, 5.8))     # legend outside, on the right
    x_max = x_axis_max(df_axis["tau_us"])                  # measured range + margin (config display)
    y_max = max_gradient_all_axes(g_max, [axis]) * 1.2
    _reachable_polygon(ax, x_max, g_max, slew_max, axis)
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
    y_max = _sim_overlay(ax, sim, sim_mean, y_max)
    if berkeley is not None:
        _berkeley_overlay(ax, berkeley[0], set(berkeley[1] or ()), x_max)
    ax.set_xlim(0, x_max); ax.set_ylim(0, y_max)
    ax.set_xlabel("rise time (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    ax.set_title(f"Axis {axis}: threshold line per subject ({n_sub} subject(s))", loc="left")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)   # outside: never over the data
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[leg]); plt.close(fig)


# ------------------------------------------------------------------ thresholds of every axis, mean of the subjects
AXIS_COLOURS = {"X": "#1f77b4", "Y": "#2ca02c", "Z": "#d62728", "X+Y": "#17becf", "X+Z": "#9467bd", "Y+Z": "#bcbd22",
                "X+Y+Z": "#ff7f0e", "X-Y": "#8c564b", "X-Z": "#e377c2", "Y-Z": "#7f7f7f", "X-Y-Z": "#393b79"}
MEAN_COL = "#111827"


def _axis_colour(axis, i):
    return AXIS_COLOURS.get(axis, plt.get_cmap("tab10")(i % 10))


def _draw_line(ax, a, b, lo, hi, x_max, colour, lw, label, zorder=3):
    """Straight line a + b*tau: solid over [lo, hi] (measured rise times), dashed from 0 to x_max (display only)."""
    x = np.array([0.0, x_max])
    ax.plot(x, a + b * x, color=colour, lw=lw * 0.6, ls=(0, (4, 3)), alpha=0.7, zorder=zorder)
    if np.isfinite(lo) and np.isfinite(hi):
        xs = np.array([lo, hi])
        ax.plot(xs, a + b * xs, color=colour, lw=lw, zorder=zorder + 0.1, label=label)
    else:
        ax.plot([], [], color=colour, lw=lw, label=label)


def _mean_overlay(ax, analysis, x_max):
    """Subjects' threshold lines (dotted, colour per subject) + their mean line (black)."""
    cmap = plt.get_cmap("tab10")
    for i, (_, l) in enumerate(analysis["lines"].iterrows()):
        if np.isfinite(l["intercept_mTm"]) and np.isfinite(l["slope_mTm_per_us"]):
            x = np.array([0.0, x_max])
            ax.plot(x, l["intercept_mTm"] + l["slope_mTm_per_us"] * x, color=cmap(i % 10), lw=1.3, ls=":",
                    zorder=3, label=f"{l['subject']}: threshold line")
    m = analysis["mean"]
    if len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
        r = m.iloc[0]
        _draw_line(ax, r["intercept_mTm"], r["slope_mTm_per_us"], r["tau_min_us"], r["tau_max_us"], x_max, MEAN_COL,
                   3.0, f"mean threshold line ({int(r['n_subjects'])} subjects)", zorder=6)


BERK_COL = "#ea580c"


def _berkeley_overlay(ax, an, show, x_max):
    """External-site data in the site's colour (an["site"]; Berkeley orange): band, subject lines, thresholds, No_PNS
    triangles, mean line (see gui.figures.add_berkeley). `an` may be a list of analyses (one per site, None skipped)."""
    if isinstance(an, (list, tuple)):
        for a in an:
            if a is not None:
                _berkeley_overlay(ax, a, show, x_max)
        return
    from .berkeley import site_colour
    site = an.get("site") or "Berkeley"
    col = site_colour(site)
    if "band" in show and an.get("band") is not None and an["band"]["lo_mTm"].notna().any():
        b = an["band"].dropna(subset=["lo_mTm"])
        ax.fill_between(b["tau_us"], b["lo_mTm"], b["hi_mTm"], color=col, alpha=0.15, lw=0, zorder=2,
                        label=f"{site}: 25-75 % of the subjects' lines")
    if "lines" in show:
        first = True
        for _, l in an["lines"].iterrows():
            if np.isfinite(l["intercept_mTm"]) and np.isfinite(l["slope_mTm_per_us"]) and np.isfinite(l["tau_min_us"]):
                xs = np.array([l["tau_min_us"], l["tau_max_us"]])
                ax.plot(xs, l["intercept_mTm"] + l["slope_mTm_per_us"] * xs, color=col, lw=0.9, alpha=0.25, zorder=2,
                        label=f"{site}: subject lines" if first else None)
                first = False
    from .berkeley import censored_counts
    t, c = an["thresholds"], an["censored"]
    if "points" in show:
        if len(t):
            x = t["tau_us"].to_numpy(float) + np.random.default_rng(1).uniform(-6, 6, len(t))
            ax.scatter(x, t["G50"], s=18, color=col, alpha=0.35, lw=0, zorder=4, label=f"{site}: thresholds")
        cc = censored_counts(c)
        if len(cc):
            ax.scatter(cc["tau_us"], cc["g_max"], s=60, marker="^", facecolors="none", edgecolors=col, zorder=4,
                       label=f"{site}: No_PNS (threshold above; number of subjects)")
            for _, r in cc.iterrows():
                ax.annotate(str(int(r["n"])), (r["tau_us"], r["g_max"]), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=col)
    m = an["mean"]
    if "mean" in show and len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
        r = m.iloc[0]
        t_end = float(max(t["tau_us"].max() if len(t) else 0.0, c["tau_us"].max() if len(c) else 0.0)) or x_max
        _draw_line(ax, r["intercept_mTm"], r["slope_mTm_per_us"], r["tau_min_us"], r["tau_max_us"], t_end, col,
                   3.4, f"{site}: mean line ({int(r['n_subjects'])} subjects)", zorder=6)
        if np.isfinite(r["tau_min_us"]) and r["tau_min_us"] == r["tau_max_us"]:
            ax.plot([r["tau_min_us"]], [r["intercept_mTm"] + r["slope_mTm_per_us"] * r["tau_min_us"]], "o",
                    color=col, ms=7, zorder=6.2)


def _rc_text(R, c):
    return f"R = {R:.1f} mT/m, c = {c:.0f} µs" if np.isfinite(R) and np.isfinite(c) else "no chronaxie (slope <= 0)"


def plot_thresholds_all_axes(thr, censored, lines, out, axes, title="", x_max=None,
                             g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S, figsize=(11.5, 6.2)):
    """One subject, every axis on the same plot (one colour per axis): thresholds used (filled circle = G50 of status
    ok, open circle = middle of the bracket of a separated session), censored sessions (triangle up at the highest
    gradient tested: threshold above it), straight line through the thresholds (solid over the measured rise times,
    dashed beyond). Legend: axis, rheobase R and chronaxie c of the line."""
    x_max = x_max or x_axis_max(list(thr["tau_us"]) + list(censored["tau_us"]))
    fig, ax = plt.subplots(figsize=figsize)
    _reachable_polygon(ax, x_max, g_max, slew_max, axes)
    for i, a in enumerate(axes):
        col = _axis_colour(a, i)
        t = thr[thr["axis"] == a] if len(thr) else thr
        l = lines[lines["axis"] == a] if len(lines) else lines
        if len(l) and np.isfinite(l.iloc[0]["intercept_mTm"]):
            r = l.iloc[0]
            lab = f"{a}: {_rc_text(r['rheobase_mTm'], r['chronaxie_us'])}"
            _draw_line(ax, r["intercept_mTm"], r["slope_mTm_per_us"], r["tau_min_us"], r["tau_max_us"], x_max, col,
                       2.2, lab)
        else:
            ax.plot([], [], color=col, lw=2.2, label=f"{a}: no line (< 2 rise times with a threshold)")
        if len(t):
            sep = (t["threshold_source"] == "bracket_midpoint").to_numpy()
            ax.scatter(t["tau_us"][~sep], t["G50"][~sep], s=46, color=col, zorder=5, edgecolor="white", lw=0.6)
            ax.scatter(t["tau_us"][sep], t["G50"][sep], s=46, facecolor="white", edgecolor=col, lw=1.8, zorder=5)
        c = censored[(censored["axis"] == a) & (censored["status"] == "no_stimulation")] if len(censored) else censored
        if len(c):
            dx = (i - (len(axes) - 1) / 2) * 5.0      # small shift per axis so equal censored values stay visible
            ax.scatter(c["tau_us"] + dx, c["g_max"], marker="^", s=60, facecolor="white", edgecolor=col, lw=1.6, zorder=5)
    h = [plt.Line2D([], [], marker="o", ls="", color="#6b7280", label="threshold: G50 (status ok)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#6b7280", mew=1.8,
                    label="threshold: middle of bracket (separated)"),
         plt.Line2D([], [], marker="^", ls="", mfc="white", mec="#6b7280", mew=1.6,
                    label="no stimulation: threshold > this value"),
         plt.Line2D([], [], color="#6b7280", lw=1.3, ls=(0, (4, 3)), label="line extended (display only)")]
    leg1 = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, title="axis: line G50 = R(1 + τ/c)",
                     title_fontsize=9, alignment="left")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=h, loc="lower left", bbox_to_anchor=(1.01, 0.0), fontsize=8.5)
    ax.set_xlim(0, x_max); ax.set_ylim(0, max_gradient_all_axes(g_max, axes) * 1.05)
    ax.set_xlabel("rise time τ (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[leg1, leg2]); plt.close(fig)


def plot_mean_lines_all_axes(mean, out, axes, title="", x_max=None, g_max=MAX_GRADIENT_MT_PER_M,
                             slew_max=MAX_SLEW_T_PER_M_PER_S, figsize=(11.5, 6.2)):
    """Mean threshold line of the subjects on every axis (one colour per axis): solid where every subject's line was
    measured, dashed beyond. Axes without a mean line (< 2 subject lines) are listed in the legend."""
    x_max = x_max or x_axis_max(mean["tau_max_us"] if len(mean) else ())
    fig, ax = plt.subplots(figsize=figsize)
    _reachable_polygon(ax, x_max, g_max, slew_max, axes)
    for i, a in enumerate(axes):
        col = _axis_colour(a, i)
        m = mean[mean["axis"] == a] if len(mean) else mean
        if len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
            r = m.iloc[0]
            lab = f"{a}: {_rc_text(r['rheobase_mTm'], r['chronaxie_us'])} (n = {int(r['n_subjects'])})"
            _draw_line(ax, r["intercept_mTm"], r["slope_mTm_per_us"], r["tau_min_us"], r["tau_max_us"], x_max, col,
                       2.6, lab)
        else:
            n = int(m.iloc[0]["n_subjects"]) if len(m) else 0
            ax.plot([], [], color=col, lw=2.6, alpha=0.3, label=f"{a}: no mean (only {n} subject line)")
    leg1 = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9,
                     title="axis: mean line G50 = R(1 + τ/c)", title_fontsize=9, alignment="left")
    ax.add_artist(leg1)
    h = [plt.Line2D([], [], color="#6b7280", lw=2.6, label="rise times measured in every subject"),
         plt.Line2D([], [], color="#6b7280", lw=1.5, ls=(0, (4, 3)), label="line extended (display only)")]
    leg2 = ax.legend(handles=h, loc="lower left", bbox_to_anchor=(1.01, 0.0), fontsize=8.5)
    ax.set_xlim(0, x_max); ax.set_ylim(0, max_gradient_all_axes(g_max, axes) * 1.05)
    ax.set_xlabel("rise time τ (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[leg1, leg2]); plt.close(fig)


def plot_threshold_grid(pulses, thr, censored, lines, out, axes, mean=None, title="", x_max=None, ncols=4,
                        g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S, figsize=(15.0, 6.6),
                        pulse_alpha=0.3, seed=0):
    """One panel per axis, all on one figure. Every pulse is drawn, transparent (red = stimulated, green = not;
    small horizontal jitter so equal pulses stay visible), over the thresholds used (circle: G50 of a session ok,
    open circle: middle of the bracket of a separated session), the censored sessions (triangle at the highest gradient
    tested) and the straight line through the thresholds (solid over the measured rise times, dashed beyond).
    Without `mean`: one subject (blue line). With `mean` (`mean_lines.mean_lines` table): every subject (one colour and
    one marker shape per subject, thin dotted lines) and the mean line of the subjects (black)."""
    rng = np.random.default_rng(seed)
    x_max = x_max or x_axis_max(pulses["tau_us"] if len(pulses) else ())
    n = len(axes)
    nrows = int(np.ceil((n + 1) / ncols))                    # + 1 cell for the legend
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    subs = sorted(set(pulses["subject"]) | set(lines["subject"])) if len(pulses) or len(lines) else []
    cmap = plt.get_cmap("tab10")
    sub_col = {s_: (LINE if mean is None else cmap(i % 10)) for i, s_ in enumerate(subs)}
    sub_mark = {s_: "osD^v<>p"[i % 8] for i, s_ in enumerate(subs)}
    for k, a in enumerate(axes):
        ax = axs[k // ncols][k % ncols]
        _reachable_polygon(ax, x_max, g_max, slew_max, a)
        d = pulses[pulses["axis"] == a] if len(pulses) else pulses
        for s_, ds in (d.groupby("subject") if len(d) else []):
            m = sub_mark[s_] if mean is not None else "o"
            x = ds["tau_us"].to_numpy(float) + rng.uniform(-7, 7, len(ds))
            yes = ds["stimulated"].to_numpy() == 1
            ax.scatter(x[yes], ds["gradient_mTm"][yes], s=13, marker=m, color=STIM, alpha=pulse_alpha, lw=0, zorder=2)
            ax.scatter(x[~yes], ds["gradient_mTm"][~yes], s=13, marker=m, color=NOSTIM, alpha=pulse_alpha, lw=0, zorder=2)
        head = a
        for s_ in subs:
            col = sub_col[s_]
            mk = sub_mark[s_] if mean is not None else "o"
            l = lines[(lines["axis"] == a) & (lines["subject"] == s_)] if len(lines) else lines
            if len(l) and np.isfinite(l.iloc[0]["intercept_mTm"]):
                r = l.iloc[0]
                if mean is None:
                    _draw_line(ax, r["intercept_mTm"], r["slope_mTm_per_us"], r["tau_min_us"], r["tau_max_us"], x_max,
                               col, 2.0, None)
                    head = f"{a}:  {_rc_text(r['rheobase_mTm'], r['chronaxie_us'])}"
                else:
                    xx = np.array([0.0, x_max])
                    ax.plot(xx, r["intercept_mTm"] + r["slope_mTm_per_us"] * xx, color=col, lw=1.3, ls=":", zorder=3)
            elif mean is None:
                head = f"{a}:  no line (< 2 rise times with a threshold)"
            t = thr[(thr["axis"] == a) & (thr["subject"] == s_)] if len(thr) else thr
            if len(t):
                sep = (t["threshold_source"] == "bracket_midpoint").to_numpy()
                ax.scatter(t["tau_us"][~sep], t["G50"][~sep], s=42, marker=mk, color=col, edgecolor="white", lw=0.7, zorder=5)
                ax.scatter(t["tau_us"][sep], t["G50"][sep], s=42, marker=mk, facecolor="white", edgecolor=col, lw=1.7, zorder=5)
            c = censored[(censored["axis"] == a) & (censored["subject"] == s_) & (censored["status"] == "no_stimulation")] \
                if len(censored) else censored
            if len(c):
                ax.scatter(c["tau_us"], c["g_max"], marker="^", s=55, facecolor="white", edgecolor=col, lw=1.6, zorder=5)
        if mean is not None:
            mr = mean[mean["axis"] == a]
            if len(mr) and np.isfinite(mr.iloc[0]["intercept_mTm"]):
                r = mr.iloc[0]
                _draw_line(ax, r["intercept_mTm"], r["slope_mTm_per_us"], r["tau_min_us"], r["tau_max_us"], x_max,
                           MEAN_COL, 2.6, None, zorder=6)
                head = f"{a}:  mean {_rc_text(r['rheobase_mTm'], r['chronaxie_us'])}"
            else:
                nl = int(mr.iloc[0]["n_subjects"]) if len(mr) else 0
                head = f"{a}:  no mean (only {nl} subject line)"
        ax.set_title(head, loc="left", fontsize=9.5)
        ax.set_xlim(0, x_max); ax.set_ylim(0, max_gradient_all_axes(g_max, axes) * 1.05)   # shared y
    for k in range(n, nrows * ncols):
        axs[k // ncols][k % ncols].axis("off")
    for r_ in range(nrows):
        axs[r_][0].set_ylabel("gradient (mT/m)")
    for c_ in range(ncols):
        axs[nrows - 1][c_].set_xlabel("rise time τ (µs)")
        if (nrows - 1) * ncols + c_ >= n and nrows > 1:          # empty last-row cell: label the panel above
            axs[nrows - 2][c_].xaxis.set_tick_params(labelbottom=True)
            axs[nrows - 2][c_].set_xlabel("rise time τ (µs)")
    grey = "#6b7280"
    h = [plt.Line2D([], [], marker="o", ls="", color=STIM, alpha=0.5, label="pulse: stimulated"),
         plt.Line2D([], [], marker="o", ls="", color=NOSTIM, alpha=0.5, label="pulse: not stimulated")]
    if mean is None:
        h += [plt.Line2D([], [], marker="o", ls="", color=LINE, label="threshold: G50 (status ok)"),
              plt.Line2D([], [], marker="o", ls="", mfc="white", mec=LINE, mew=1.7, label="threshold: middle of bracket (separated)"),
              plt.Line2D([], [], marker="^", ls="", mfc="white", mec=LINE, mew=1.6, label="no stimulation: threshold > this value"),
              plt.Line2D([], [], color=LINE, lw=2.0, label="line G50 = R(1 + τ/c)"),
              plt.Line2D([], [], color=LINE, lw=1.2, ls=(0, (4, 3)), label="line extended (display only)")]
    else:
        for s_ in subs:
            h.append(plt.Line2D([], [], marker=sub_mark[s_], ls=":", color=sub_col[s_], label=f"{s_}: thresholds, line"))
        h += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=grey, mew=1.7, label="open: middle of bracket (separated)"),
              plt.Line2D([], [], marker="^", ls="", mfc="white", mec=grey, mew=1.6, label="no stimulation: threshold > this value"),
              plt.Line2D([], [], color=MEAN_COL, lw=2.6, label="mean line (rise times of every subject)"),
              plt.Line2D([], [], color=MEAN_COL, lw=1.4, ls=(0, (4, 3)), label="mean line extended (display only)")]
    h.append(plt.matplotlib.patches.Patch(color=REACH, label="reachable (hardware limit)"))
    lax = axs[nrows - 1][ncols - 1]
    lax.legend(handles=h, loc="center left", fontsize=8.5, frameon=False)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def plot_variant(c, out, g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S):
    """Variant axis vs base axis (`axis_variants.compare_variant`): session thresholds (triangles = threshold above
    the highest gradient played) and the joint model's lines (solid = base, dashed = variant)."""
    thr, m = c["thresholds"], c["model"]
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    x_max = x_axis_max(thr["tau_us"])
    _reachable_polygon(ax, x_max, g_max, slew_max, c["base"])
    for (axis, which), col, mk in zip(((c["base"], "base"), (c["variant"], "variant")), ("#1d4ed8", "#9333ea"),
                                      ("o", "D")):
        ok = thr[np.isfinite(thr[f"{which}_G_mTm"])]
        dx = -5.0 if which == "base" else 5.0              # small horizontal offset: both visible at the same tau
        ax.scatter(ok["tau_us"] + dx, ok[f"{which}_G_mTm"], s=60, marker=mk, color=col, zorder=5, label=f"{axis}: thresholds")
        cen = thr[thr[f"{which}_status"].str.startswith("no stimulation")]
        if len(cen):
            ax.scatter(cen["tau_us"] + dx, [max_gradient_for_tau(t, g_max, slew_max, axis) for t in cen["tau_us"]], s=80, marker="^",
                       facecolors="none", edgecolors=col, zorder=5, label=f"{axis}: no stimulation (above)")
        cv = m["curves"]
        if len(cv):
            for i, (s, g) in enumerate(cv[cv["axis"] == axis].groupby("subject")):
                ax.plot(g["tau_us"], g["G50_mTm"], color=col, lw=2, ls="-" if which == "base" else "--", zorder=4,
                        label=f"{axis}: model" if i == 0 else None)
    head = f"{c['variant']} vs {c['base']}"
    if np.isfinite(m.get("wald_chi2", np.nan)):
        head += f"\ntest of no effect: Wald chi2 = {m['wald_chi2']:.2f}, {m['df']} df, p = {m['p_value']:.3f}"
    ax.set_title(head, loc="left", fontsize=10)
    ax.set_xlim(0, x_max); ax.set_ylim(0, max_gradient_all_axes(g_max, [c["base"]]) * 1.2)
    ax.set_xlabel("rise time (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[leg]); plt.close(fig)



def plot_axes_overlay(analysis, axes, out, show=("thresholds", "means"), scaled=None, g_max=MAX_GRADIENT_MT_PER_M,
                      slew_max=MAX_SLEW_T_PER_M_PER_S):
    """Several axes on one strength-duration figure (same content as the GUI with several axes picked)."""
    from .mean_lines import mean_line_values
    thr, cen, lines, mean = analysis["thresholds"], analysis["censored"], analysis["lines"], analysis["mean"]
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    taus = [float(d["tau_us"].max()) for d in (thr, cen) if len(d)]
    x_max = x_axis_max(taus)
    _reachable_polygon(ax, x_max, g_max, slew_max, axes)
    x = np.array([0.0, x_max])
    offs = np.linspace(-6, 6, len(axes)) if len(axes) > 1 else [0.0]
    y_top = max_gradient_all_axes(g_max, axes) * 1.1
    for k, a in enumerate(axes):
        col = _axis_colour(a, k)
        ax.plot([], [], color=col, lw=4, marker="o", label=a)
        if "thresholds" in show:
            t = thr[thr["axis"] == a]
            s = t[t["threshold_source"] == "G50"]
            ax.scatter(s["tau_us"] + offs[k], s["G50"], s=40, color=col, zorder=5)
            s = t[t["threshold_source"] == "bracket_midpoint"]
            ax.scatter(s["tau_us"] + offs[k], s["G50"], s=40, facecolors="white", edgecolors=col, lw=1.8, zorder=5)
            c = cen[(cen["axis"] == a) & (cen["status"] == "no_stimulation")]
            ax.scatter(c["tau_us"] + offs[k], c["g_max"], s=60, marker="^", facecolors="white", edgecolors=col,
                       lw=1.8, zorder=5)
        if "subject_lines" in show:
            for _, l in lines[lines["axis"] == a].iterrows():
                if np.isfinite(l["intercept_mTm"]) and np.isfinite(l["slope_mTm_per_us"]):
                    ax.plot(x, l["intercept_mTm"] + l["slope_mTm_per_us"] * x, color=col, lw=1, ls=":", alpha=0.7)
        m = mean[mean["axis"] == a]
        if "means" in show and len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
            r = m.iloc[0]
            ax.plot(x, mean_line_values(r, x), color=col, lw=1.8, ls="--")
            if np.isfinite(r["tau_min_us"]):
                xs = np.array([r["tau_min_us"], r["tau_max_us"]])
                ax.plot(xs, mean_line_values(r, xs), color=col, lw=4.5)
        d = (scaled or {}).get(a)
        if d is not None and len(d):
            ax.plot(d["tau_us"], d["G_pred_mTm"], color=col, lw=2.5, ls=(0, (1, 1.5)))
            y_top = max(y_top, float(d["G_pred_mTm"].max()) * 1.05)
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=INK, marker="o", ls="", label="G50"),
            Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="middle of bracket (separated)"),
            Line2D([], [], color=INK, marker="^", mfc="white", ls="", label="no stimulation up to this gradient"),
            Line2D([], [], color=INK, lw=4, label="mean line (common rise times)"),
            Line2D([], [], color=INK, lw=1.8, ls="--", label="mean line extended")]
    if "subject_lines" in show:
        keys.append(Line2D([], [], color=INK, lw=1, ls=":", label="subject lines"))
    if scaled:
        keys.append(Line2D([], [], color=INK, lw=2.5, ls=(0, (1, 1.5)), label="α × simulation"))
    ax.set_xlim(0, x_max); ax.set_ylim(0, y_top)
    ax.set_xlabel("rise time τ (µs)"); ax.set_ylabel("gradient amplitude (mT/m)")
    ax.set_title("Axes compared", loc="left")
    leg1 = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, title="axis")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=keys, loc="lower left", bbox_to_anchor=(1.01, 0.0), fontsize=8.5)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", bbox_extra_artists=[leg1, leg2]); plt.close(fig)
