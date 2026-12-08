"""Interactive Plotly figures. Same conventions as the static figures (plots.py) and the experiment GUI:
red = stimulated, green = not stimulated, blue line / sigmoid, orange threshold, grey = reachable zone."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..hardware import max_gradient_for_tau, rheobase_chronaxie, sigmoid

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


def _reach(fig, x_max, g_max, slew_max):
    t = np.linspace(0, x_max, 200)
    fig.add_trace(go.Scatter(x=t, y=[max_gradient_for_tau(v, g_max, slew_max) for v in t], mode="lines",
                             line=dict(width=0), fill="tozeroy", fillcolor=REACH,
                             name="reachable (hardware limit)", hoverinfo="skip"))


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
    x_max = max(1000.0, float(df["tau_us"].max()) + 100) if len(df) else 1000.0
    _reach(fig, x_max, hw["g_max"], hw["slew_max"])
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
                      yaxis=dict(title="gradient amplitude (mT/m)", range=[0, hw["g_max"] * 1.2]))
    return fig


def subject_lines_figure(df, sub_curves, hw, axis, methods=("mixed", "separate"), highlight=None,
                         show=("pulses", "jitter")) -> go.Figure:
    """Threshold line of each subject (one colour per subject): solid = mixed model, dashed = separate fit."""
    fig = go.Figure()
    x_max = max(1000.0, float(df["tau_us"].max()) + 100) if len(df) else 1000.0
    _reach(fig, x_max, hw["g_max"], hw["slew_max"])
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
                      yaxis=dict(title="gradient amplitude (mT/m)", range=[0, hw["g_max"] * 1.2]))
    return fig


def subject_curves_figure(d_subject, sessions, hw, title="") -> go.Figure:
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
        x_max = max_gradient_for_tau(r["tau_us"], hw["g_max"], hw["slew_max"]) * 1.2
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


# ----------------------------------------------------------------------------------------------
# Axis scaling between subjects
# ----------------------------------------------------------------------------------------------
REF_COL, TGT_COL = "#1565c0", "#111827"


def scaling_pair_figure(result, pair, rules, hw) -> go.Figure:
    """One panel per combined axis for one (reference, target) pair: measured points of both subjects with their
    least-squares straight lines (points are never joined), and the prediction of each selected rule (dashed line =
    factor x reference line, diamonds = predicted points; factor and error in the legend)."""
    from ..scaling import extend_line, pair_plot_data, rule_legend
    data = pair_plot_data(result, pair, rules) if pair else []
    if not data:
        return message_figure("No (reference, target) pair to draw.")
    ref, tgt = pair
    n = len(data)
    fig = make_subplots(rows=1, cols=n, subplot_titles=[d["axis"] for d in data], shared_yaxes=True,
                        horizontal_spacing=0.04)
    xs = [v for d in data for v in list(d["reference"]["tau_us"]) + list(d["target"]["tau_us"])]
    x_max = max(xs + [500.0]) * 1.15
    ys = [v for d in data for v in list(d["reference"]["mTm"]) + list(d["target"]["mTm"])
          + [y for r in d["rules"] for y in r["mTm"]]]
    y_max = min(max(ys + [50.0]) * 1.15, hw["g_max"] * 1.05)
    t = np.linspace(0, x_max, 200)
    reach = [max_gradient_for_tau(v, hw["g_max"], hw["slew_max"]) for v in t]
    seen = set()
    for c, d in enumerate(data, start=1):
        first = c == 1
        fig.add_trace(go.Scatter(x=t, y=reach, mode="lines", line=dict(width=0), fill="tozeroy", fillcolor=REACH,
                                 name="reachable (hardware limit)", showlegend=first, hoverinfo="skip"), row=1, col=c)
        for who, col, cur, lw in (("reference " + ref, REF_COL, d["reference"], 2), ("target " + tgt, TGT_COL, d["target"], 1)):
            if cur["line"] is not None:
                ext = extend_line(cur["line"], x_max)
                fig.add_trace(go.Scatter(x=ext["tau_us"], y=ext["mTm"], mode="lines", opacity=0.35, showlegend=False,
                                         line=dict(color=col, width=lw), hoverinfo="skip"), row=1, col=c)
                fig.add_trace(go.Scatter(x=cur["line"]["tau_us"], y=cur["line"]["mTm"], mode="lines",
                                         line=dict(color=col, width=lw), name=f"{who}: straight line", showlegend=first,
                                         hoverinfo="skip"), row=1, col=c)
            sym = ["circle-open" if b else "circle" for b in cur["bracket_midpoint"]]
            fig.add_trace(go.Scatter(x=cur["tau_us"], y=cur["mTm"], mode="markers",
                                     line=dict(color=col, width=2), marker=dict(color=col, size=10, symbol=sym),
                                     name=f"{who} measured", showlegend=first,
                                     hovertemplate=f"{who}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<extra></extra>"), row=1, col=c)
        for r in d["rules"]:
            if r["line"] is not None:
                ext = extend_line(r["line"], x_max)
                fig.add_trace(go.Scatter(x=ext["tau_us"], y=ext["mTm"], mode="lines", opacity=0.35, showlegend=False,
                                         line=dict(color=r["color"], dash="dash", width=2), legendgroup=r["rule"],
                                         hoverinfo="skip"), row=1, col=c)
                fig.add_trace(go.Scatter(x=r["line"]["tau_us"], y=r["line"]["mTm"], mode="lines", showlegend=False,
                                         line=dict(color=r["color"], dash="dash", width=2), legendgroup=r["rule"],
                                         hoverinfo="skip"), row=1, col=c)
            fig.add_trace(go.Scatter(x=r["tau_us"], y=r["mTm"], mode="markers",
                                     marker=dict(color=r["color"], size=9, symbol="diamond"),
                                     name=f"{d['axis']}: {rule_legend(r)}", legendgroup=r["rule"],
                                     hovertemplate=f"{r['label']}<br>%{{x:.0f}} µs: %{{y:.1f}} mT/m<extra></extra>"),
                          row=1, col=c)
            seen.add(r["rule"])
        fig.update_xaxes(title_text="rise time (µs)", range=[0, x_max], row=1, col=c)
    fig.update_yaxes(title_text="threshold (mT/m)", range=[0, y_max], row=1, col=1)
    fig.update_layout(**{**BASE, "legend": dict(orientation="h", y=-0.25, font=dict(size=11))}, height=520,
                      title=dict(text=f"Prediction of the combined axes of {tgt} from the reference {ref} "
                                      "<br><sup>lines = least-squares straight lines (pale = outside the measured rise times); open circle = midpoint of a separated session</sup>", x=0.01, font=dict(size=14)))
    return fig


def scaling_error_figure(result) -> go.Figure:
    """Mean prediction error (%) of each rule over the (reference, target) pairs, one bar per combined axis;
    bootstrap interval as error bar when it was computed."""
    from ..scaling import RULES
    s = result["summary"]
    if s is None or s.empty:
        return message_figure("No prediction error to show.")
    order = s[s["combined_axis"] == "all"].sort_values("rank")["rule"].tolist()
    fig = go.Figure()
    for k, (t, d) in enumerate(s.groupby("combined_axis", sort=False)):
        d = d.set_index("rule").reindex(order).dropna(subset=["mean_error_pct"])
        err = None
        if "mean_error_hi" in d.columns and d["mean_error_hi"].notna().any():
            err = dict(type="data", symmetric=False, array=(d["mean_error_hi"] - d["mean_error_pct"]).to_numpy(),
                       arrayminus=(d["mean_error_pct"] - d["mean_error_lo"]).to_numpy())
        fig.add_trace(go.Bar(y=[RULES[r] for r in d.index], x=d["mean_error_pct"], orientation="h",
                             name="all combined axes" if t == "all" else t, error_x=err,
                             marker_color="#111827" if t == "all" else PALETTE[k % len(PALETTE)],
                             hovertemplate="%{y}<br>" + t + ": %{x:.1f}% error<extra></extra>"))
    fig.update_layout(**BASE, barmode="group", height=120 + 38 * len(order),
                      title=dict(text="Mean prediction error of each rule (smaller is better)", x=0.01, font=dict(size=14)))
    fig.update_xaxes(title_text="prediction error (%)", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    return fig


def scaling_factor_figure(result) -> go.Figure:
    """Scale factor of each single axis for each (reference, target) pair, with its bootstrap interval when computed."""
    from ..scaling import pair_label
    f = result["factors"]
    f = f[f["status"] == "ok"] if len(f) else f
    if f.empty:
        return message_figure("No single-axis scale factor.")
    fig = go.Figure()
    for k, (a, d) in enumerate(f.groupby("axis")):
        err = None
        if "factor_hi" in d.columns and d["factor_hi"].notna().any():
            err = dict(type="data", symmetric=False, array=(d["factor_hi"] - d["scale_factor"]).to_numpy(),
                       arrayminus=(d["scale_factor"] - d["factor_lo"]).to_numpy())
        fig.add_trace(go.Scatter(x=d["scale_factor"], y=[pair_label(r, t) for r, t in zip(d["reference"], d["target"])],
                                 mode="markers", name=f"axis {a}", error_x=err,
                                 marker=dict(size=12, color={"X": "#2e7d32", "Y": "#8d6e63", "Z": "#546e7a"}.get(a, PALETTE[k])),
                                 customdata=d["n_rise_times"],
                                 hovertemplate=f"axis {a}<br>%{{y}}: %{{x:.2f}} (%{{customdata}} rise times)<extra></extra>"))
    fig.add_vline(x=1.0, line=dict(color="#9ca3af", dash="dot"))
    fig.update_layout(**BASE, height=160 + 50 * f[["reference", "target"]].drop_duplicates().shape[0],
                      title=dict(text="Scale factor of each single axis (target / reference; 1 = same threshold)",
                                 x=0.01, font=dict(size=14)))
    fig.update_xaxes(title_text="scale factor")
    return fig
