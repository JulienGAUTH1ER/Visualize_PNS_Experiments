"""Interactive Plotly figures. Same conventions as the static figures (plots.py) and the experiment GUI:
red = stimulated, green = not stimulated, blue line / sigmoid, orange threshold, grey = reachable zone."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..hardware import (axis_factor, max_gradient_all_axes, max_gradient_for_tau, rheobase_chronaxie, sigmoid,
                        x_axis_max)

STIM, NOSTIM, LINE, THRESH, REACH = "red", "green", "#1565c0", "#ff8c00", "#e5e5e5"
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
           "#bcbd22", "#17becf"]
BASE = dict(template="plotly_white", margin=dict(l=60, r=20, t=80, b=50), legend=dict(orientation="h", y=-0.18))


def message_figure(text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=15))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(**BASE, height=300)
    return fig


def _reach(fig, x_max, g_max, slew_max, axes=None):
    """Grey reachable zone; `axes` = one axis name or several: the limit of the gradient norm depends on the axis
    (x sqrt 2 on X+Y, see hardware.axis_factor). With several limits: grey zone = the largest, the others dashed."""
    names = [axes] if axes is None or isinstance(axes, str) else list(axes)
    groups = {}
    for a in names:
        groups.setdefault(round(axis_factor(a), 9), []).append(a)
    t = np.linspace(0, x_max, 200)
    base = np.array([max_gradient_for_tau(v, g_max, slew_max) for v in t])
    top = max(groups)
    fig.add_trace(go.Scatter(x=t, y=base * top, mode="lines", line=dict(width=0), fill="tozeroy", fillcolor=REACH,
                             name="reachable (hardware limit)" if len(groups) == 1 else
                             f"reachable (hardware limit {', '.join(groups[top])})", hoverinfo="skip"))
    for f in sorted(groups, reverse=True)[1:]:
        fig.add_trace(go.Scatter(x=t, y=base * f, mode="lines", line=dict(width=1.2, dash="dash", color="#9ca3af"),
                                 name=f"hardware limit {', '.join(groups[f])}", hoverinfo="skip"))


def _pulses(fig, d, show_names=True, jitter=True, size=7, opacity=0.85, seed=0):
    rng = np.random.default_rng(seed)
    for val, col, name in ((1, STIM, "stimulated"), (0, NOSTIM, "not stimulated")):
        s = d[d["stimulated"] == val]
        x = s["tau_us"].to_numpy(float) + (rng.uniform(-10, 10, len(s)) if jitter else 0.0)
        fig.add_trace(go.Scatter(
            x=x, y=s["gradient_mTm"], mode="markers", name=name, showlegend=show_names,
            marker=dict(color=col, size=size, opacity=opacity),
            customdata=np.column_stack([s["subject"], s["pulse"], s["tau_us"]]) if len(s) else None,
            hovertemplate="%{customdata[0]} | pulse %{customdata[1]}<br>%{y:.1f} mT/m at %{customdata[2]:.0f} µs<extra></extra>"))


def line_title(params, axis) -> str:
    rg, c = rheobase_chronaxie(params.get("dG_min_mTm", np.nan), params.get("SR_min_Tms", np.nan))
    if not np.isfinite(rg):
        return f"Axis {axis}<br><sup>line not identifiable (single rise time, no stimulation or model not estimable)</sup>"
    sign = "+" if c > 0 else "-"
    return (f"Axis {axis}<br><sup>G = {rg:.1f}·(1 {sign} τ/{abs(c):.0f}) &nbsp;|&nbsp; dG_min = {rg:.1f} mT/m, "
           f"SR_min = {params['SR_min_Tms']:.0f} T/m/s (G in mT/m, τ in µs)"
           + (" &nbsp; <b>negative slope</b>" if c < 0 else "") + "</sup>")


def line_figure(df, curve, params, sessions, hw, axis, show=("pulses", "jitter", "sessions", "band"),
                status="ok", flags=None) -> go.Figure:
    """Strength-duration plot G50(tau) of one axis, pulses overlaid."""
    fig = go.Figure()
    x_max = x_axis_max(df["tau_us"])                       # measured range + margin (config display)
    _reach(fig, x_max, hw["g_max"], hw["slew_max"], axis)
    tau_us = curve["tau_ms"].to_numpy() * 1000
    if curve["g50"].notna().any():
        has_boot = "boot_lo" in curve and curve["boot_lo"].notna().any()
        lo, hi = (curve["boot_lo"], curve["boot_hi"]) if has_boot else (curve["lo"], curve["hi"])
        if "band" in show:
            fig.add_trace(go.Scatter(x=tau_us, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=tau_us, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(21,101,192,0.17)", hoverinfo="skip",
                                     name="95% band (subject bootstrap)" if has_boot else "95% band (delta method)"))
        ex = curve["extrapolated"].to_numpy()
        for mask, dash, nm in ((~ex, "solid", "PNS line G50(tau)"), (ex, "dash", "extrapolated")):
            if mask.any():
                # repeat the neighbouring point so the solid and dashed parts touch
                idx = np.where(mask)[0]
                idx = np.arange(max(idx[0] - 1, 0), min(idx[-1] + 1, len(tau_us) - 1) + 1) if dash == "dash" else idx
                fig.add_trace(go.Scatter(x=tau_us[idx], y=curve["g50"].to_numpy()[idx], mode="lines",
                                         line=dict(color=LINE, width=3, dash=dash), name=nm, showlegend=(dash == "solid"),
                                         hovertemplate="%{x:.0f} µs: G50 = %{y:.1f} mT/m<extra></extra>"))
    if "pulses" in show and len(df):
        _pulses(fig, df, jitter="jitter" in show)
    if "sessions" in show and sessions is not None and len(sessions):
        s = sessions[sessions["status"].isin(["ok", "separated"])]
        if len(s):
            lo_e = (s["G50"] - s["G50_lo"]).fillna(0).clip(lower=0)
            hi_e = (s["G50_hi"] - s["G50"]).fillna(0).clip(lower=0)
            fig.add_trace(go.Scatter(
                x=s["tau_us"], y=s["G50"], mode="markers", name="individual G50 (95% CI)",
                marker=dict(symbol="circle-open", size=9, color=LINE, line=dict(width=2)),
                error_y=dict(type="data", symmetric=False, array=hi_e, arrayminus=lo_e, color=LINE, thickness=1.2),
                customdata=np.column_stack([s["subject"], s["n_pulses"]]),
                hovertemplate="%{customdata[0]}: G50 = %{y:.1f} mT/m (%{customdata[1]} pulses)<extra></extra>"))
    if status != "ok":
        fig.add_annotation(text=f"model status: {status}", xref="paper", yref="paper", x=0.99, y=0.99,
                           xanchor="right", yanchor="top", showarrow=False, font=dict(color="#b00020"))
    fig.update_layout(**BASE, height=600, title=dict(text=line_title(params, axis), x=0.01),
                      xaxis=dict(title="rise time (µs)", range=[0, x_max]),
                      yaxis=dict(title="gradient amplitude (mT/m)",
                                 range=[0, max_gradient_all_axes(hw["g_max"], [axis]) * 1.2]))
    return fig


MEAN_COL = "#111827"
SIM_COLOURS = ["#7c3aed", "#db2777", "#0d9488", "#b45309"]


SIM_MEAN_COL = "#374151"


def add_simulation_mean(fig, d) -> go.Figure:
    """Mean over the body models of their lowest simulated thresholds (dark grey, dash-dot, thick)."""
    if d is not None and len(d):
        fig.add_trace(go.Scatter(x=d["tau_us"], y=d["G_mean_mTm"], mode="lines",
                                 name=f"simulation mean of {int(d['n_models'].iloc[0])} models ({d['models'].iloc[0]})",
                                 line=dict(color=SIM_MEAN_COL, width=4, dash="dashdot"),
                                 hovertemplate="simulation mean<br>%{x:.0f} µs: %{y:.1f} mT/m<extra></extra>"))
    return fig


SCALED_COL = "#15803d"


def add_scaled_simulation(fig, d, label: str, dash: str = "dot") -> go.Figure:
    """alpha x simulated lowest threshold (green, dotted, thick): prediction of the measured thresholds."""
    if d is not None and len(d):
        fig.add_trace(go.Scatter(x=d["tau_us"], y=d["G_pred_mTm"], mode="lines", name=label,
                                 line=dict(color=SCALED_COL, width=4, dash=dash),
                                 hovertemplate="α × simulation<br>%{x:.0f} µs: %{y:.1f} mT/m<extra></extra>"))
    return fig


def add_simulations(fig, sim_min: dict, all_models=None) -> go.Figure:
    """Lowest simulated threshold of each body model (one colour per model, dash-dot), over its simulated rise times."""
    order = list(all_models or sim_min)
    for m, d in sim_min.items():
        col = SIM_COLOURS[order.index(m) % len(SIM_COLOURS)] if m in order else SIM_COLOURS[0]
        if d is None or d.empty:
            continue
        fig.add_trace(go.Scatter(x=d["tau_us"], y=d["G_min_mTm"], mode="lines", name=f"simulation {m}: lowest threshold",
                                 line=dict(color=col, width=3, dash="dashdot"), customdata=d["lowest_name"],
                                 hovertemplate=f"{m}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<br>%{{customdata}}<extra></extra>"))
    return fig


BERK_COL = "#ea580c"


def add_berkeley(fig, an: dict, show, x_max: float, jitter: bool = True) -> go.Figure:
    """Data of an external site (an["site"], Berkeley by default) on a strength-duration figure, in the site's colour
    (Berkeley orange, Erlangen teal). show: 'points' = thresholds (semi-transparent circles)
    and No_PNS (open triangles at the highest gradient reachable); 'lines' = each subject's threshold line over its
    measured rise times (thin, transparent); 'mean' = mean line (thick, solid over the common measured range, dashed
    elsewhere); 'band' = 25-75 % band of the subjects' lines."""
    from ..berkeley import censored_counts, site_colour
    site = an.get("site") or "Berkeley"
    col = site_colour(site)
    fill = "rgba({},{},{},0.15)".format(*(int(col[k:k + 2], 16) for k in (1, 3, 5)))
    from ..mean_lines import mean_line_values
    show = set(show or ())
    thr, cen, lines = an["thresholds"], an["censored"], an["lines"]
    t_end = float(max(thr["tau_us"].max() if len(thr) else 0.0, cen["tau_us"].max() if len(cen) else 0.0)) or x_max

    def hover(d):
        return np.stack([d["subject"], d["sex"].fillna(""), d["age_years"].round(0), d["location"].fillna("")], axis=-1)
    if "band" in show and an.get("band") is not None and an["band"]["lo_mTm"].notna().any():
        b = an["band"].dropna(subset=["lo_mTm"])
        fig.add_trace(go.Scatter(x=b["tau_us"], y=b["hi_mTm"], mode="lines", line=dict(width=0), hoverinfo="skip",
                                 legendgroup=f"{site}_band", showlegend=False))
        fig.add_trace(go.Scatter(x=b["tau_us"], y=b["lo_mTm"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=fill, legendgroup=f"{site}_band",
                                 name=f"{site}: 25-75 % of the subjects' lines", hoverinfo="skip"))
    if "lines" in show:
        first = True
        for _, l in lines.iterrows():
            if np.isfinite(l["intercept_mTm"]) and np.isfinite(l["slope_mTm_per_us"]) and np.isfinite(l["tau_min_us"]):
                xs = np.array([l["tau_min_us"], l["tau_max_us"]])
                fig.add_trace(go.Scatter(x=xs, y=l["intercept_mTm"] + l["slope_mTm_per_us"] * xs, mode="lines",
                                         legendgroup=f"{site}_lines", showlegend=first, name=f"{site}: subject lines",
                                         line=dict(color=col, width=1), opacity=0.25,
                                         hovertemplate=f"{l['subject']}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<extra></extra>"))
                first = False
    if "points" in show:
        if len(thr):
            x = thr["tau_us"].to_numpy(float)
            if jitter:                                     # small horizontal jitter (seeded), as for our pulses
                x = x + np.random.default_rng(1).uniform(-6, 6, len(x))
            fig.add_trace(go.Scatter(x=x, y=thr["G50"], mode="markers", name=f"{site}: thresholds",
                                     marker=dict(symbol="circle", size=6, color=col, opacity=0.35,
                                                 line=dict(width=0)), customdata=hover(thr),
                                     hovertemplate="%{customdata[0]} (%{customdata[1]}, %{customdata[2]} y)<br>"
                                                   "%{x:.0f} µs: %{y:.0f} mT/m<br>%{customdata[3]}<extra></extra>"))
        cc = censored_counts(cen)
        if len(cc):                                         # one triangle per rise time, with the number of No_PNS
            fig.add_trace(go.Scatter(x=cc["tau_us"], y=cc["g_max"], mode="markers+text", text=cc["n"].astype(str),
                                     textposition="top center", textfont=dict(color=col, size=11),
                                     name=f"{site}: No_PNS (threshold above; number of subjects)",
                                     marker=dict(symbol="triangle-up-open", size=11, color=col),
                                     customdata=cc["subjects"],
                                     hovertemplate="No_PNS up to %{y:.0f} mT/m at %{x:.0f} µs<br>%{text} subject(s): "
                                                   "%{customdata}<extra></extra>"))
    m = an["mean"]
    if "mean" in show and len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
        r = m.iloc[0]
        x = np.array([0.0, t_end])                          # dashed part: up to the longest rise time of the site only
        fig.add_trace(go.Scatter(x=x, y=mean_line_values(r, x), mode="lines", legendgroup=f"{site}_mean",
                                 showlegend=False, line=dict(color=col, width=2.5, dash="dash"), hoverinfo="skip"))
        xs = np.array([r["tau_min_us"], r["tau_max_us"]]) if np.isfinite(r["tau_min_us"]) else x
        fig.add_trace(go.Scatter(x=xs, y=mean_line_values(r, xs), mode="lines+markers" if xs[0] == xs[-1] else "lines",
                                 legendgroup=f"{site}_mean", name=f"{site}: mean line ({int(r['n_subjects'])} subjects)",
                                 line=dict(color=col, width=5), marker=dict(size=9, color=col),
                                 hovertemplate=f"{site} mean<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<extra></extra>"))
    return fig


def add_mean_threshold_lines(fig, analysis: dict, x_max: float) -> go.Figure:
    """Overlay on a strength-duration figure: each subject's straight line through its session thresholds (thin,
    dotted, colour per subject, with the thresholds used) and the MEAN line of the subjects (thick, solid where every
    line was measured, dashed elsewhere). `analysis` = `mean_lines.mean_threshold_analysis` of one axis."""
    from ..mean_lines import mean_line_values
    lines, thr = analysis["lines"], analysis["thresholds"]
    subs = list(lines["subject"]) if len(lines) else []
    colour = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(subs)}
    x = np.array([0.0, float(x_max)])
    for _, l in lines.iterrows():
        s = l["subject"]
        t = thr[thr["subject"] == s]
        if len(t):
            fig.add_trace(go.Scatter(x=t["tau_us"], y=t["G50"], mode="markers", legendgroup=f"thr_{s}",
                                     name=f"{s}: thresholds used", showlegend=False,
                                     marker=dict(symbol="diamond", size=8, color=colour[s]),
                                     customdata=t["threshold_source"],
                                     hovertemplate=f"{s}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m (%{{customdata}})<extra></extra>"))
        if np.isfinite(l["intercept_mTm"]) and np.isfinite(l["slope_mTm_per_us"]):
            fig.add_trace(go.Scatter(x=x, y=l["intercept_mTm"] + l["slope_mTm_per_us"] * x, mode="lines",
                                     legendgroup=f"thr_{s}", name=f"{s}: threshold line",
                                     line=dict(color=colour[s], width=1.5, dash="dot"),
                                     hovertemplate=f"{s}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<extra></extra>"))
    m = analysis["mean"]
    if len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
        r = m.iloc[0]
        fig.add_trace(go.Scatter(x=x, y=mean_line_values(r, x), mode="lines", legendgroup="mean",
                                 name="mean line (extended)", showlegend=False,
                                 line=dict(color=MEAN_COL, width=2.5, dash="dash"), hoverinfo="skip"))
        if np.isfinite(r["tau_min_us"]):
            xs = np.array([r["tau_min_us"], r["tau_max_us"]])
            fig.add_trace(go.Scatter(x=xs, y=mean_line_values(r, xs), mode="lines", legendgroup="mean",
                                     name=f"mean threshold line ({int(r['n_subjects'])} subjects)",
                                     line=dict(color=MEAN_COL, width=4),
                                     hovertemplate="mean<br>%{x:.0f} µs: %{y:.1f} mT/m<extra></extra>"))
        else:
            fig.data[-1].showlegend = True
            fig.data[-1].name = f"mean threshold line ({int(r['n_subjects'])} subjects, no common rise-time range)"
    return fig


def subject_lines_figure(df, sub_curves, hw, axis, methods=("mixed", "separate"), highlight=None,
                         show=("pulses", "jitter")) -> go.Figure:
    """Threshold line of each subject (one colour per subject): solid = mixed model, dashed = separate fit."""
    fig = go.Figure()
    x_max = x_axis_max(df["tau_us"])                       # measured range + margin (config display)
    _reach(fig, x_max, hw["g_max"], hw["slew_max"], axis)
    subs = sorted(df["subject"].unique()) if len(df) else []
    colour = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(subs)}
    if "pulses" in show and len(df):
        _pulses(fig, df[df["subject"] == highlight] if highlight else df, jitter="jitter" in show,
                size=5 if not highlight else 8, opacity=0.35 if not highlight else 0.9)
    for method, dash in (("mixed", "solid"), ("separate", "dash")):
        if method not in methods or sub_curves is None or not len(sub_curves):
            continue
        c = sub_curves[sub_curves["method"] == method]
        for s, g in c.groupby("subject"):
            dim = highlight is not None and s != highlight
            fig.add_trace(go.Scatter(
                x=g["tau_ms"] * 1000, y=g["g50"], mode="lines", name=f"{s} ({method})",
                legendgroup=s, line=dict(color=colour.get(s, LINE), dash=dash, width=1.2 if dim else 3),
                opacity=0.25 if dim else 1.0,
                hovertemplate=f"{s} ({method})<br>%{{x:.0f}} µs: G50 = %{{y:.1f}} mT/m<extra></extra>"))
    n = len(subs)
    fig.update_layout(**{**BASE, "legend": dict(orientation="v", x=1.02)}, height=600,
                      title=dict(text=f"Axis {axis}: threshold line per subject ({n} subject(s))", x=0.01),
                      xaxis=dict(title="rise time (µs)", range=[0, x_max]),
                      yaxis=dict(title="gradient amplitude (mT/m)",
                                 range=[0, max_gradient_all_axes(hw["g_max"], [axis]) * 1.2]))
    return fig


def subject_curves_figure(d_subject, sessions, hw, title="", axis=None) -> go.Figure:
    """One panel per rise time: pulses at P=1 / P=0, sigmoid, orange G50 line and its interval."""
    sess = sessions.sort_values("tau_us")
    n = len(sess)
    if n == 0:
        return message_figure("no session for this subject on this axis")
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    titles = []
    for _, r in sess.iterrows():
        ci = f" [{r['G50_lo']:.0f}, {r['G50_hi']:.0f}]" if np.isfinite(r["G50_lo"]) and np.isfinite(r["G50_hi"]) else ""
        titles.append(f"{r['tau_us']:g} µs | G50 {r['G50']:.0f}{ci}<br><sup>{r['status']}, {int(r['n_pulses'])} pulses</sup>"
                      if np.isfinite(r["G50"]) else f"{r['tau_us']:g} µs | {r['status']}<br><sup>{int(r['n_pulses'])} pulses</sup>")
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, shared_yaxes=True,
                        horizontal_spacing=0.05, vertical_spacing=0.18 if rows > 1 else 0.1)
    for i, (_, r) in enumerate(sess.iterrows()):
        row, col = i // cols + 1, i % cols + 1
        d = d_subject[d_subject["tau_us"] == r["tau_us"]]
        x_max = max_gradient_for_tau(r["tau_us"], hw["g_max"], hw["slew_max"], axis) * 1.2
        if r["status"] == "separated" and np.isfinite(r["bracket_lo"]) and np.isfinite(r["bracket_hi"]):
            fig.add_vrect(x0=r["bracket_lo"], x1=r["bracket_hi"], fillcolor=THRESH, opacity=0.18, line_width=0, row=row, col=col)
        if np.isfinite(r["bG"]) and r["bG"] > 0:
            x = np.linspace(0, x_max, 200)
            fig.add_trace(go.Scatter(x=x, y=sigmoid(x, r["G50"], 1.0 / r["bG"]), mode="lines", showlegend=False,
                                     line=dict(color=LINE, width=2.5), hoverinfo="skip"), row=row, col=col)
        if np.isfinite(r["G50"]):
            fig.add_trace(go.Scatter(x=[r["G50"]] * 2, y=[-0.05, 1.05], mode="lines", showlegend=False,
                                     line=dict(color=THRESH, width=2), hoverinfo="skip"), row=row, col=col)
            lo = r["G50_lo"] if np.isfinite(r["G50_lo"]) else 0.0
            hi = r["G50_hi"] if np.isfinite(r["G50_hi"]) else x_max
            fig.add_trace(go.Scatter(x=[lo, hi], y=[0.5, 0.5], mode="lines", showlegend=False,
                                     line=dict(color=THRESH, width=7), opacity=0.5, hoverinfo="skip"), row=row, col=col)
        for val, colr in ((1, STIM), (0, NOSTIM)):
            s = d[d["stimulated"] == val]
            fig.add_trace(go.Scatter(x=s["gradient_mTm"], y=np.full(len(s), float(val)), mode="markers", showlegend=False,
                                     marker=dict(color=colr, size=8), customdata=s["pulse"],
                                     hovertemplate="pulse %{customdata}: %{x:.1f} mT/m<extra></extra>"), row=row, col=col)
        fig.update_xaxes(range=[0, x_max], title_text="gradient (mT/m)" if row == rows else None, row=row, col=col)
    fig.update_yaxes(range=[-0.08, 1.08])
    for r_ in range(1, rows + 1):
        fig.update_yaxes(title_text="P(stimulation)", row=r_, col=1)
    fig.update_layout(template="plotly_white", height=330 * rows + 90, margin=dict(l=60, r=20, t=90, b=50),
                      title=dict(text=title, x=0.01))
    return fig


VARIANT_COLS = ("#1d4ed8", "#9333ea")          # base axis, variant axis


def variant_figure(c: dict, hw) -> go.Figure:
    """Base axis vs variant axis (e.g. X vs "X shift_20mm"): session thresholds (circles; triangles = threshold above
    the highest gradient played) and the joint model's threshold lines (solid = base, dashed = variant)."""
    fig = go.Figure()
    thr, m = c["thresholds"], c["model"]
    x_max = x_axis_max(thr["tau_us"])
    _reach(fig, x_max, hw["g_max"], hw["slew_max"], c["base"])        # same direction for base and variant
    for (ax, which), col, sym in zip(((c["base"], "base"), (c["variant"], "variant")), VARIANT_COLS,
                                     ("circle", "diamond")):
        ok = thr[np.isfinite(thr[f"{which}_G_mTm"])]
        dx = -5.0 if which == "base" else 5.0              # small horizontal offset: both visible at the same tau
        fig.add_trace(go.Scatter(x=ok["tau_us"] + dx, y=ok[f"{which}_G_mTm"], mode="markers", name=f"{ax}: thresholds",
                                 marker=dict(symbol=sym, size=11, color=col), customdata=ok["subject"],
                                 hovertemplate="%{customdata}<br>%{y:.1f} mT/m<extra>" + ax + "</extra>"))
        cen = thr[thr[f"{which}_status"].str.startswith("no stimulation")]
        if len(cen):
            gm = [max_gradient_for_tau(t, hw["g_max"], hw["slew_max"], ax) for t in cen["tau_us"]]
            fig.add_trace(go.Scatter(x=cen["tau_us"] + dx, y=gm, mode="markers", name=f"{ax}: no stimulation (above)",
                                     marker=dict(symbol="triangle-up-open", size=12, color=col),
                                     customdata=cen["subject"],
                                     hovertemplate="%{customdata}<br>no stimulation at %{x:.0f} µs<extra></extra>"))
        cv = m["curves"]
        if len(cv):
            for s, g in cv[cv["axis"] == ax].groupby("subject"):
                fig.add_trace(go.Scatter(x=g["tau_us"], y=g["G50_mTm"], mode="lines", name=f"{ax}: model ({s})",
                                         line=dict(color=col, width=2.5, dash="solid" if which == "base" else "dash"),
                                         hovertemplate=f"{s} {ax}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<extra></extra>"))
    fig.update_layout(**{**BASE, "legend": dict(orientation="v", x=1.02)}, height=520,
                      title=dict(text=f"{c['variant']} vs {c['base']}", x=0.01),
                      xaxis=dict(title="rise time (µs)", range=[0, x_max]),
                      yaxis=dict(title="gradient amplitude (mT/m)",
                                 range=[0, max_gradient_all_axes(hw["g_max"], [c["base"]]) * 1.2]))
    return fig


def _axis_colour(axis: str, i: int) -> str:
    """Same colour per axis as the static figures (plots.AXIS_COLOURS); other axes (variants): Plotly palette."""
    from ..plots import AXIS_COLOURS
    return AXIS_COLOURS.get(axis, PALETTE[(i + 5) % len(PALETTE)])


def axes_figure(analysis: dict, hw: dict, axes, show=("thresholds", "means"), scaled=None,
                x_max: float | None = None) -> go.Figure:
    """Several axes on one strength-duration figure, one colour per axis.
    `analysis` = `mean_lines.mean_threshold_analysis` of these axes: session thresholds (filled = G50, open = middle of
    the bracket, triangle = no stimulation up to that gradient), subject lines (thin, dotted), mean line of the subjects
    (thick, solid over the rise times of every subject, dashed elsewhere). `scaled` = {axis: curve} of
    alpha x simulation (dotted, same colour)."""
    from ..mean_lines import mean_line_values
    fig = go.Figure()
    thr, cen, lines, mean = analysis["thresholds"], analysis["censored"], analysis["lines"], analysis["mean"]
    taus = [float(d["tau_us"].max()) for d in (thr, cen) if len(d)]
    x_max = max([x_max or 0.0, x_axis_max(taus)])
    _reach(fig, x_max, hw["g_max"], hw["slew_max"], axes)
    x = np.array([0.0, x_max])
    offsets = np.linspace(-6, 6, len(axes)) if len(axes) > 1 else [0.0]
    for k, a in enumerate(axes):
        col = _axis_colour(a, k)
        g = f"ax_{a}"
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines+markers", name=f"<b>{a}</b>", legendgroup=g,
                                 line=dict(color=col, width=4), marker=dict(color=col, size=8)))
        if "thresholds" in show:
            t = thr[thr["axis"] == a]
            for src, sym in (("G50", "circle"), ("bracket_midpoint", "circle-open")):
                s = t[t["threshold_source"] == src]
                if len(s):
                    fig.add_trace(go.Scatter(
                        x=s["tau_us"] + offsets[k], y=s["G50"], mode="markers", legendgroup=g, showlegend=False,
                        marker=dict(symbol=sym, size=9, color=col, line=dict(width=2, color=col)),
                        customdata=np.column_stack([s["subject"], s["status"]]),
                        hovertemplate=f"{a} | %{{customdata[0]}}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m "
                                      f"(%{{customdata[1]}})<extra></extra>"))
            c = cen[(cen["axis"] == a) & (cen["status"] == "no_stimulation")]
            if len(c):
                fig.add_trace(go.Scatter(
                    x=c["tau_us"] + offsets[k], y=c["g_max"], mode="markers", legendgroup=g, showlegend=False,
                    marker=dict(symbol="triangle-up-open", size=11, color=col, line=dict(width=2, color=col)),
                    customdata=c["subject"],
                    hovertemplate=f"{a} | %{{customdata}}<br>no stimulation up to %{{y:.0f}} mT/m at %{{x:.0f}} µs"
                                  "<extra></extra>"))
        if "subject_lines" in show:
            for _, l in lines[lines["axis"] == a].iterrows():
                if np.isfinite(l["intercept_mTm"]) and np.isfinite(l["slope_mTm_per_us"]):
                    fig.add_trace(go.Scatter(x=x, y=l["intercept_mTm"] + l["slope_mTm_per_us"] * x, mode="lines",
                                             legendgroup=g, showlegend=False, opacity=0.6,
                                             line=dict(color=col, width=1.2, dash="dot"),
                                             hovertemplate=f"{a} | {l['subject']}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m"
                                                           "<extra></extra>"))
        m = mean[mean["axis"] == a]
        if "means" in show and len(m) and np.isfinite(m.iloc[0]["intercept_mTm"]):
            r = m.iloc[0]
            fig.add_trace(go.Scatter(x=x, y=mean_line_values(r, x), mode="lines", legendgroup=g, showlegend=False,
                                     line=dict(color=col, width=2, dash="dash"), hoverinfo="skip"))
            if np.isfinite(r["tau_min_us"]):
                xs = np.array([r["tau_min_us"], r["tau_max_us"]])
                fig.add_trace(go.Scatter(x=xs, y=mean_line_values(r, xs), mode="lines", legendgroup=g,
                                         showlegend=False, line=dict(color=col, width=5),
                                         hovertemplate=f"{a}: mean of {int(r['n_subjects'])} subjects<br>"
                                                       "%{x:.0f} µs: %{y:.1f} mT/m<extra></extra>"))
        d = (scaled or {}).get(a)
        if d is not None and len(d):
            fig.add_trace(go.Scatter(x=d["tau_us"], y=d["G_pred_mTm"], mode="lines", legendgroup=g, showlegend=False,
                                     line=dict(color=col, width=3, dash="dot"),
                                     hovertemplate=f"{a}: α × simulation<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m"
                                                   "<extra></extra>"))
    ys = [max_gradient_all_axes(hw["g_max"], axes) * 1.1] + [float(d["G_pred_mTm"].max()) * 1.05 for d in (scaled or {}).values() if len(d)]
    fig.update_xaxes(title="rise time τ (µs)", range=[0, x_max])
    fig.update_yaxes(title="gradient amplitude (mT/m)", range=[0, max(ys)])
    fig.update_layout(**BASE, height=620, title=dict(
        text="Axes compared<br><sup>filled = G50, open = middle of the bracket, triangle = no stimulation up to that "
             "gradient; thick = mean line of the subjects (dashed outside their common rise times)"
             + ("; dotted = α × simulation" if scaled else "") + "</sup>"))
    return fig
