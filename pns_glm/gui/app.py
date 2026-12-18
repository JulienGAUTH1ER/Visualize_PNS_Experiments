"""Interactive PNS explorer (Dash). Start with:  python -m pns_glm.cli gui

Layout: left column = controls, right = views (threshold line / subjects / model & data).
The right-hand view is rebuilt by ONE callback (`render`).
Heavy work (fits, bootstrap, individual G50) is cached in `state.Dataset`; the subject-level bootstrap
only runs when the button is pressed.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, dash_table, dcc, html, no_update

from .figures import axes_figure, variant_figure, add_berkeley, add_mean_threshold_lines, add_scaled_simulation, add_simulation_mean, add_simulations, line_figure, subject_curves_figure, subject_lines_figure
from .state import Dataset, make_selection

SEL = [("axis", "value"), ("subjects", "value"), ("sexes", "value"), ("age_range", "value"),
       ("covariates", "value"), ("interactions", "value"), ("model", "value"), ("penalty", "value"),
       ("age", "value"), ("sex", "value"), ("bmi", "value")]
SEL_NAMES = [n for n, _ in SEL]
VIEW = [("show", "value"), ("methods", "value"), ("subj_view", "value"), ("tab", "value"), ("sim_models", "value"), ("sim_mean", "value"),
        ("scale_ref", "value"), ("scale_axes", "value"), ("scale_pool", "value"), ("scale_source", "value"), ("scale_method", "value"),
        ("berk_show", "value"), ("ext_sites", "value"), ("cmp_show", "value")]
VIEW_NAMES = [n for n, _ in VIEW]
SEVERAL_AXES_TABS = ("line",)          # tabs that can overlay several axes; the others need a single axis

BOX = {"border": "1px solid #e5e7eb", "borderRadius": "8px", "padding": "8px 10px", "marginBottom": "10px"}
H = {"margin": "0 0 6px 0", "fontSize": "13px", "textTransform": "uppercase", "color": "#6b7280", "letterSpacing": "0.04em"}
SLIDER_TIP = {"placement": "bottom", "always_visible": True}


def _safe(name) -> str:
    s = str(name).replace("+", "p").replace("-", "m")
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def _fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _table(df: pd.DataFrame, page_size=12, filterable=False):
    df = df.astype(object).where(df.notna(), "")
    return dash_table.DataTable(
        data=df.to_dict("records"), columns=[{"name": str(c), "id": str(c)} for c in df.columns],
        page_size=page_size, sort_action="native", filter_action="native" if filterable else "none",
        style_table={"overflowX": "auto"}, style_cell={"fontSize": 12, "padding": "4px 8px", "textAlign": "left",
                                                       "maxWidth": 420, "whiteSpace": "normal", "height": "auto"},
        style_header={"fontWeight": "bold", "backgroundColor": "#f3f4f6"})


def _notes(items, colour="#92400e"):
    items = [i for i in dict.fromkeys(i for i in items if i)]
    return html.Ul([html.Li(i) for i in items], style={"color": colour, "fontSize": "13px", "margin": "6px 0"}) if items else None


def _values(args, names) -> dict:
    return dict(zip(names, args))


def _picked_axes(value) -> list:
    """Value of the axis menu (one axis, or a list when several are picked) -> list of axes."""
    if not value:
        return []
    return [value] if isinstance(value, str) else [a for a in value if a]


def _split_axes(ds: Dataset, vals: dict) -> tuple:
    """(values with `axis` = the single axis or None and `cmp_axes` = every axis picked, True when several)."""
    axes = [a for a in _picked_axes(vals.get("axis")) if a in ds.axes()]
    return dict(vals, axis=axes[0] if len(axes) == 1 else None, cmp_axes=axes), len(axes) > 1


# ---------------------------------------------------------------------------------- views
def _line_view(ds: Dataset, sel, v):
    r = ds.line(sel)
    ses = ds.sessions(sel.axis)
    ses = ses[ses["subject"].isin(sel.subjects)]
    fig = line_figure(r["df"], r["curve"], r["params"], ses, ds.hw, sel.axis, show=v.get("show") or (),
                      status=r["fit"].status)
    if "mean" in (v.get("show") or ()):
        r["mean"] = ds.mean_threshold(sel)
        add_mean_threshold_lines(fig, r["mean"], fig.layout.xaxis.range[1])
    r.update(_add_sim_overlay(fig, ds, sel.axis, v))
    if v.get("berk_show"):
        r["berk"] = _add_external_overlay(fig, ds, sel.axis, v)
    sc = _scale(ds, sel, v)
    if sc is not None:
        r["scale"] = sc
        for i, (d, lab) in enumerate(sc["curves"]):
            add_scaled_simulation(fig, d, lab, ("dot", "dashdot")[i % 2])
            top = float(d["G_pred_mTm"].max())
            if top * 1.05 > fig.layout.yaxis.range[1]:
                fig.update_yaxes(range=[0, top * 1.05])
    return fig, r


def _scale(ds: Dataset, sel, v):
    """Single scale factor of the Display options (None when off): dict(result, curve on this axis, label, subjects)."""
    from ..berkeley import select_berkeley_subjects
    from ..scale_factor import SAME_SEX, scaled_curve
    ref = v.get("scale_ref")
    if not ref or not len(ds.sim):
        return None
    source = v.get("scale_source") or "ours"
    pool = v.get("scale_pool") or "subjects"
    method = v.get("scale_method") or "geometric"
    forced = (ref == SAME_SEX or method == "censored") and pool != "subjects"
    if forced:
        pool = "subjects"
    subs = ds.select_subjects_any(v.get("subjects"), v.get("sexes"), v.get("age_range"))
    bsubs = ()
    if source != "ours" and len(ds.berk):
        full = ds.ranges()["age"]
        ar = v.get("age_range")
        ar = ar if ar and (ar[0] > full[0] or ar[1] < full[1]) else None
        bsubs = select_berkeley_subjects(ds.berk, v.get("sexes"), ar)
    res = ds.scale_factor(ref, v.get("scale_axes") or [], subs, pool, source, bsubs, method=method)
    ok = np.isfinite(res["alpha"])
    if ref == SAME_SEX:
        m = ds.scale_options()["same_sex_models"]
        curves = [(scaled_curve(ds.sim, mod, sel.axis, res["alpha"]),
                   f"α × simulation {mod} ({s} subjects; α = {res['alpha']:.2f})") for s, mod in sorted(m.items())
                  if ok and mod in ds.simulation_models()]
        name = "of each subject's sex (" + ", ".join(f"{s} -> {mod}" for s, mod in sorted(m.items())) + ")"
    else:
        name = "mean of the models" if ref == "mean" else ref
        curves = [(scaled_curve(ds.sim, ref, sel.axis, res["alpha"]),
                   f"α × simulation {name} (α = {res['alpha']:.2f})")] if ok else []
    curves = [(d, lab) for d, lab in curves if len(d)]
    return dict(result=res, curves=curves, subjects=subs, berk_subjects=bsubs, reference=name, source=source,
                forced_pool=forced)


def _add_sim_overlay(fig, ds: Dataset, axis: str, v) -> dict:
    """Simulation overlay of the Display box (lowest threshold per ticked body model, mean of the models), shared by
    the Threshold line and Subjects tabs; the y range grows to show it. Returns {"sim": ..., "sim_mean": ...} (only
    the keys that were asked for)."""
    r = {}
    if not (v.get("sim_models") or v.get("sim_mean")):
        return r
    r["sim"] = ds.simulation_min(axis, v.get("sim_models") or [])
    add_simulations(fig, r["sim"], ds.simulation_models())
    tops = [d["G_min_mTm"].max() for d in r["sim"].values() if len(d)]
    if v.get("sim_mean"):
        r["sim_mean"] = ds.simulation_mean(axis)
        add_simulation_mean(fig, r["sim_mean"])
        tops += [r["sim_mean"]["G_mean_mTm"].max()] if len(r["sim_mean"]) else []
    top = max(tops or [0.0])
    if top * 1.05 > fig.layout.yaxis.range[1]:                  # simulated thresholds above the figure: show them
        fig.update_yaxes(range=[0, top * 1.05])
    return r


def _ext_sites(ds: Dataset, v) -> list:
    """External sites ticked in the Display box (default: every site when the value was never set)."""
    picked = v.get("ext_sites")
    return [s for s in (ds.external_sites() if picked is None else picked) if s in ds.external_sites()]


def _add_external_overlay(fig, ds: Dataset, axis: str, v) -> dict:
    """Data of the ticked external sites (Berkeley, Erlangen, ...) on the figure, one colour per site:
    {site: analysis or None (no data on this axis)}."""
    ans = ds.external_analyses(axis, _ext_sites(ds, v), v.get("sexes"), v.get("age_range"))
    for an in ans.values():
        if an is not None:
            add_berkeley(fig, an, v["berk_show"], fig.layout.xaxis.range[1], jitter="jitter" in (v.get("show") or ()))
    return ans


def _subjects_view(ds: Dataset, sel, v, extra: dict | None = None):
    """(subject-lines figure, 0/1 curves of the highlighted subject or None, per-subject parameters). `extra`, if
    given, receives the simulation overlay data ({"sim", "sim_mean"})."""
    sc, sp = ds.subject_lines(sel)
    d = ds.df(sel)
    hi = v.get("subj_view") if v.get("subj_view") in sel.subjects else None
    fig = subject_lines_figure(d, sc, ds.hw, sel.axis, methods=v.get("methods") or (), highlight=hi,
                               show=v.get("show") or ())
    sim = _add_sim_overlay(fig, ds, sel.axis, v)
    if extra is not None:
        extra.update(sim)
    if v.get("berk_show"):                       # external sites (points / subject lines / mean), as on Threshold line
        _add_external_overlay(fig, ds, sel.axis, v)
    fig2 = None
    if hi:
        ses = ds.sessions(sel.axis)
        fig2 = subject_curves_figure(d[d["subject"] == hi], ses[ses["subject"] == hi], ds.hw,
                                     title=f"{hi} - axis {sel.axis}: individual 0/1 curves", axis=sel.axis)
    return fig, fig2, sp


def _axes_view(ds: Dataset, v):
    """Several axes on one figure (several axes picked in the axis menu): (figure, analysis, scale result or None, subjects, axes)."""
    axes = [a for a in (v.get("cmp_axes") or []) if a in ds.axes()]
    subs = ds.select_subjects_any(v.get("subjects"), v.get("sexes"), v.get("age_range"))
    an = ds.mean_threshold_axes(axes, subs)
    show = list(v.get("cmp_show") or [])
    sc = None
    if "alpha" in show and v.get("scale_ref") and axes:
        sel = make_selection(ds, dict(v, axis=axes[0]))
        sc = _scale(ds, sel, v) if sel is not None else None
    fig = axes_figure(an, ds.hw, axes, show=show, scaled=_axes_scaled(ds, v, axes, sc, subs))
    return fig, an, sc, subs, axes


def _axes_children(ds, v):
    fig, an, sc, subs, axes = _axes_view(ds, v)
    if not axes:
        return [html.Div("Pick the axes to show in the axis menu.")]
    notes = [f"{len(subs)} subject(s): {', '.join(subs)}. Lines: fitted on each subject's 0/1 pulses (all rise times, "
             "Firth logistic model), 95 % profile intervals on R and c in the table below. Points shown: ok -> G50, "
             "separated -> middle of [highest No, lowest Yes] (display only, not used by the lines); no stimulation -> "
             "triangle at the largest gradient tested (its pulses are in the lines)."]
    if "alpha" in (v.get("cmp_show") or []):
        if not v.get("scale_ref"):
            notes.append("α × simulation: choose a reference under “Scale factor α” (Display).")
        elif sc is not None:
            notes.append(f"α = {sc['result']['alpha']:.3f} ({sc['reference']}, from the axes ticked under "
                         "“Axes used to estimate α”), applied to every axis shown.")
            if v.get("scale_ref") == "same_sex":
                notes.append("Same-sex reference: drawn only when the selected subjects share one sex.")
    m = an["mean"].copy()
    tab = pd.DataFrame(dict(axis=m["axis"], n_subjects=m["n_subjects"], rheobase_mTm=m["rheobase_mTm"].round(1),
                            chronaxie_us=m["chronaxie_us"].round(0), slope_mTm_per_us=m["slope_mTm_per_us"].round(4),
                            common_rise_times_us=[f"{a:g}-{b:g}" if np.isfinite(a) else "" for a, b in
                                                  zip(m["tau_min_us"], m["tau_max_us"])], status=m["status"]))
    bad = [r["axis"] for _, r in m.iterrows() if np.isfinite(r["slope_mTm_per_us"]) and r["slope_mTm_per_us"] <= 0]
    if bad:
        notes.append("Mean line with a slope ≤ 0 (not physiological, look at the subject lines): " + ", ".join(bad))
    return [_notes(notes, "#374151"), _graph(fig), html.H4("Mean threshold line per axis", style=H), _table(tab, 15),
            html.H4("Threshold line of each subject (fitted on the pulses, 95 % profile intervals)", style=H),
            _table(_line_table(an["lines"]), 15, True)]


def _line_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Subject lines with the 95 % intervals of R and c ('open' = not bounded by the data on that side)."""
    if not len(lines):
        return pd.DataFrame(columns=["subject", "axis", "status"])
    ci = lambda lo, hi, d: "" if not (np.isfinite(lo) or np.isfinite(hi)) else \
        "[" + ", ".join(f"{v:.{d}f}" if np.isfinite(v) else "open" for v in (lo, hi)) + "]"
    f = lambda c: pd.to_numeric(lines[c], errors="coerce") if c in lines else pd.Series(np.nan, index=lines.index)
    return pd.DataFrame(dict(subject=lines["subject"], axis=lines["axis"], rise_times_us=lines["rise_times_us"],
                             n_pulses=lines["n_pulses"] if "n_pulses" in lines else "",
                             rheobase_mTm=f("rheobase_mTm").round(1),
                             rheobase_95CI=[ci(a, b, 1) for a, b in zip(f("rheobase_lo"), f("rheobase_hi"))],
                             chronaxie_us=f("chronaxie_us").round(0),
                             chronaxie_95CI=[ci(a, b, 0) for a, b in zip(f("chronaxie_lo"), f("chronaxie_hi"))],
                             slope_mTm_per_us=f("slope_mTm_per_us").round(4), status=lines["status"]))


def _graph(fig):
    return dcc.Graph(figure=fig, config={"displaylogo": False, "responsive": True,
                                         "toImageButtonOptions": {"format": "svg"}})


def _line_children(ds, sel, v):
    fig, r = _line_view(ds, sel, v)
    f, p = r["fit"], r["params"]
    head = (f"{f.n_subjects} subject(s) · {f.n_obs} pulses ({f.n_events} stimulated) · "
            f"{f.method or f.kind} · status: {f.status}")
    if r["bootstrap"]:
        binfo = f"Subject-level bootstrap: {p['boot_n_ok']} usable replicates; band and CIs are percentile intervals."
    elif r["boot_stale"]:
        binfo = "Covariate values changed since the last bootstrap: showing the delta-method band. Recompute to update."
    else:
        binfo = "Band: delta method (model-based, fast). Press “Compute bootstrap” for subject-level intervals."
    rows = []

    def ci(lo, hi):
        return f"[{_fmt(lo)}, {_fmt(hi)}]" if np.isfinite(lo) and np.isfinite(hi) else ""
    rows.append(dict(parameter="dG_min = rheobase", unit="mT/m", estimate=_fmt(p["dG_min_mTm"]), SE_delta=_fmt(p["dG_min_se"]),
                     bootstrap_95CI=ci(p["dG_min_boot_lo"], p["dG_min_boot_hi"])))
    rows.append(dict(parameter="SR_min", unit="T/m/s", estimate=_fmt(p["SR_min_Tms"]), SE_delta=_fmt(p["SR_min_se"]),
                     bootstrap_95CI=ci(p["SR_min_boot_lo"], p["SR_min_boot_hi"])))
    rows.append(dict(parameter="chronaxie = dG_min / SR_min", unit="µs", estimate=_fmt(p["chronaxie_us"], 0), SE_delta="",
                     bootstrap_95CI=ci(p["chronaxie_boot_lo"], p["chronaxie_boot_hi"])))
    if np.isfinite(p.get("G50_single_tau_mTm", np.nan)):
        rows.append(dict(parameter="G50 at the single rise time", unit="mT/m", estimate=_fmt(p["G50_single_tau_mTm"]),
                         SE_delta="", bootstrap_95CI=""))
    if p.get("sigma_u") is not None and np.isfinite(p["sigma_u"]):
        rows.append(dict(parameter="random-intercept SD", unit="logit", estimate=_fmt(p["sigma_u"], 3), SE_delta="",
                         bootstrap_95CI=""))
    out = [html.Div(head, style={"fontWeight": 600, "margin": "4px 0"}),
           html.Div(binfo, style={"fontSize": "13px", "color": "#374151"}),
           _notes(str(p["flags"]).split(" | ") if p["flags"] else []),
           _graph(fig), html.H4("Threshold line parameters", style=H), _table(pd.DataFrame(rows))]
    if "mean" in r:
        out += _mean_children(r["mean"])
    if "sim" in r:
        out += _sim_children(r["sim"], sel.axis, r.get("sim_mean"), "sim_mean" in r)
    for site, an in (r.get("berk") or {}).items():
        out += _berk_children(an, sel.axis, ds.berkeley_axes(site), site)
        if "compare" in (v.get("berk_show") or ()) and an is not None:
            out += _berk_compare_children(ds.berkeley_comparison(sel.axis, sel.subjects, v.get("sexes"),
                                                                 v.get("age_range"), site))
    if "scale" in r:
        out += _scale_children(r["scale"], sel.axis)
    from ..axis_variants import variant_pairs
    subs = ds.select_subjects_any(v.get("subjects"), v.get("sexes"), v.get("age_range"))
    for base, var in variant_pairs(ds.axes()):
        if sel.axis in (base, var):
            out += _variant_children(ds.variant_comparison(base, var, subs), ds.hw)
    return out


def _variant_children(c, hw) -> list:
    """Variant axis (e.g. X shift_20mm) vs its base axis: figure, test, tables."""
    from ..axis_variants import EQUATIONS
    m = c["model"]
    title = html.H4(f"{c['variant']} compared with {c['base']}", style=H)
    if m["status"] in ("no_subject_on_both_axes", "no_variation"):
        return [title, _notes([f"No subject with pulses on both {c['base']} and {c['variant']} (after the filters)."
                               if m["status"] == "no_subject_on_both_axes" else "All pulses give the same answer: no model."])]
    eq = html.Ul([html.Li([html.B(n + ": "), html.Code(e)]) for n, e in EQUATIONS],
                 style={"fontSize": "13px", "margin": "4px 0"})
    head = (f"Subjects on both axes: {', '.join(m['subjects'])} · {m['n_pulses']} pulses · test of no effect: "
            f"Wald χ² = {m['wald_chi2']:.2f}, {m['df']} df, p = {m['p_value']:.3f}")
    notes = ["Same steepness of the 0/1 curves on both axes (assumption); one intercept per subject; the effect of the "
             "variant is common to the subjects. Firth penalty; 95 % intervals by the delta method.",
             "Thresholds table: ok -> G50, separated -> middle of [highest No, lowest Yes]; ratio = variant / base when "
             "both are known."]
    if m["status"] == "slope_not_positive":
        notes.append("The fitted steepness is not positive: the model is not usable.")
    if m["df"] == 1:
        notes.append("The variant axis has a single rise time: the effect is a constant shift (c1 left out).")
    return [title, html.Div(head, style={"fontWeight": 600}), _graph(variant_figure(c, hw)),
            html.Div("Equations used", style={"fontWeight": 600}), eq, _notes(notes, "#374151"),
            html.Div("Effect of the variant on the threshold (G50 variant - G50 base)",
                     style={"fontWeight": 600, "marginTop": "6px"}), _table(m["effect"].round(2)),
            html.Div("Threshold lines of the model", style={"fontWeight": 600, "marginTop": "6px"}),
            _table(m["lines"].round(2)),
            html.Div("Session thresholds", style={"fontWeight": 600, "marginTop": "6px"}),
            _table(c["thresholds"].round(2), 12, True)]


def _berk_compare_children(c) -> list:
    """Our thresholds and mean line against an external site (berkeley_compare; tables keep the column names
    berkeley_*: they hold the values of the site named in the heading)."""
    from ..berkeley_compare import EQUATIONS
    site = c.get("site", "Berkeley")
    eq = html.Ul([html.Li([html.B(n + ": "), html.Code(e.replace("Berkeley", site))]) for n, e in EQUATIONS],
                 style={"fontSize": "13px", "margin": "4px 0"})
    notes = [f"Same method on both sides ({site} has thresholds only): lines = least squares through the session "
             f"thresholds; ours: status ok (G50) and separated (middle of [highest No, lowest Yes]). {site} lines are only "
             "evaluated at rise times they were measured at (no extrapolation); a percentile needs at least 5 lines.",
             "Binomial test: points treated as independent, although several come from the same subject (optimistic).",
             "Our side has too few subjects for a bootstrap: point values only."]
    s = c["summary"]
    head = ""
    if len(s):
        r = s.iloc[-1]
        head = (f"{int(r['n_points'])} of our thresholds: {int(r['n_inside_25_75'])} inside the {site} 25-75 % "
                f"interval, {int(r['n_below_25'])} below, {int(r['n_above_75'])} above (expected outside: "
                f"{r['expected_outside']:.1f}; binomial p = {r['p_binomial_outside']:.2f}); median percentile "
                f"{r['median_percentile']:.0f}")
    return [html.H4(f"Our data compared with {site}", style=H),
            html.Div(f"Columns named berkeley_* hold the {site} values." if site != "Berkeley" else "",
                     style={"fontSize": "12px", "color": "#6b7280"}),
            html.Div(head, style={"fontWeight": 600}),
            html.Div("Equations used", style={"fontWeight": 600}), eq, _notes(notes, "#374151"),
            html.Div(f"Mean lines ({site}: 95 % bootstrap interval)", style={"fontWeight": 600, "marginTop": "6px"}),
            _table(c["lines"].round(3)),
            html.Div("Mean lines at our rise times", style={"fontWeight": 600, "marginTop": "6px"}),
            _table(c["values"].round(3)),
            html.Div("Each of our thresholds", style={"fontWeight": 600, "marginTop": "6px"}),
            _table(c["points"].round(2), 10, True)]


def _berk_children(an, axis: str, berk_axes, site: str = "Berkeley") -> list:
    """Lines of an external site under the figure: equations, mean line, each subject's line, No_PNS per rise time."""
    from ..berkeley import BAND_EQUATION
    from ..mean_lines import MEAN_EQUATIONS_THRESHOLDS as MEAN_EQUATIONS     # external sites: thresholds only, no pulses
    if an is None:
        return [html.H4(f"{site} data", style=H),
                _notes([f"No {site} data on axis {axis} ({site} axes: {', '.join(berk_axes) or 'none'})."], "#374151")]
    mean, lines = an["mean"], an["lines"]
    notes = [f"{site} subjects after the sex / age filters: {len(an['subjects'])} (the subject filter applies to our "
             f"subjects only). {site} gives thresholds only (no pulses): each line is the least-squares line through the "
             "subject's thresholds (ours are fitted on the pulses); No_PNS = censored "
             "(drawn at the highest gradient reachable, min(slew × τ, G_max), never fitted).",
             "Subject lines are drawn over their measured rise times only.",
             BAND_EQUATION.format(n=3) + "."]
    if len(mean):
        r = mean.iloc[0]
        if r["status"] == "too_few_lines":
            notes.append(f"No mean line: fewer than 2 {site} subjects have a line on this axis.")
        if r["subjects_without_line"]:
            notes.append(f"Without a line (one rise time with a threshold), not in the mean: {r['subjects_without_line']}.")
        bad = lines[lines["status"] == "not_physiological"]["subject"].tolist()
        if bad:
            notes.append(f"Lines with intercept or slope ≤ 0 (no chronaxie) are still in the mean, as for our data: "
                         f"{', '.join(bad)}.")
    eq = html.Ul([html.Li([html.B(n + ": "), html.Code(e)]) for n, e in MEAN_EQUATIONS],
                 style={"fontSize": "13px", "margin": "4px 0"})
    mt = mean.assign(subject=f"{site} mean")[["subject", "rheobase_mTm", "slope_mTm_per_us", "chronaxie_us",
                                               "n_subjects", "tau_min_us", "tau_max_us", "status"]]
    lt = lines[["subject", "rise_times_us", "rheobase_mTm", "slope_mTm_per_us", "chronaxie_us", "status"]]
    s = an["thresholds"].groupby("tau_us").size().rename("thresholds").to_frame().join(
        an["censored"].groupby("tau_us").size().rename("No_PNS"), how="outer").fillna(0).astype(int).reset_index()
    return [html.H4(f"{site} data", style=H), html.Div("Equations used", style={"fontWeight": 600}), eq,
            _notes(notes, "#374151"), _table(pd.concat([mt, lt], ignore_index=True).round(3), 10, True),
            html.Div("Values per rise time", style={"fontWeight": 600, "marginTop": "6px"}), _table(s)]


def _scale_children(sc: dict, axis: str) -> list:
    """Single scale factor: value, equations, per-axis errors (option “Scale factor” of the Display box)."""
    from ..scale_factor import EQUATIONS
    res = sc["result"]
    pool = ("every threshold of every subject is one point" if res["pool"] == "subjects" else
            "mean of the subjects' thresholds at each (axis, rise time), only where every subject has one")
    eq = html.Ul([html.Li([html.B(n + ": "), html.Code(e)]) for n, e in EQUATIONS],
                 style={"fontSize": "13px", "margin": "4px 0"})
    who = []
    if sc["source"] in ("ours", "both"):
        who.append(f"ours: {', '.join(sc['subjects']) or 'none'}")
    if sc["source"] != "ours":
        site = "external sites" if sc["source"] == "both" else sc["source"]
        who.append(f"{site}: {len(sc['berk_subjects'])} subjects (sex / age filters)")
    notes = [f"Reference: simulation {sc['reference']} (lowest simulated threshold, gradient norm). "
             f"Axes used for α: {', '.join(res['axes']) or 'none'}. Measured data: {'; '.join(who)} ({pool}).",
             "Measured thresholds: status ok (G50) and separated (middle of [highest No, lowest Yes]); external sites: "
             "their values. Only rise times inside the simulated range are used (no extrapolation).",
             ("Censored method (Tobit): the sessions without a threshold are used: no stimulation up to g_max -> "
              "threshold above g_max, stimulation from the lowest gradient -> threshold below it "
              f"({res.get('n_censored', 0)} such sessions). Per-axis ratio intervals are not computed with this method."
              if res.get("method") == "censored" else
              "Geometric mean: no_stimulation / No_PNS (and all_stimulation) are left out (counted below): α is biased "
              "low by leaving out the least sensitive. The censored method uses them."),
             "External sites have only X, Y, Z (their shifted axes never enter α): combined axes come from our data "
             "only."]
    if res.get("no_model"):
        notes.append(f"Left out (sex unknown, no model to compare with): {', '.join(res['no_model'])}.")
    if res.get("n_boot") and sc["source"] in ("ours", "both"):
        notes.append("Bootstrap over our subjects: with this few subjects the interval of our α is too narrow "
                     "(it cannot show the spread between people).")
    if sc["forced_pool"]:
        notes.append("Same-sex reference / censored method: every subject's thresholds are used (the mean of the "
                     "subjects is not possible).")
    if res["pool"] == "mean" and sc["source"] != "ours":
        notes.append("Mean of the subjects: per source, kept only where EVERY selected subject has a threshold "
                     "(few external points).")
    if res["status"] != "ok":
        notes.append("No measured threshold on the chosen axes inside the simulated rise times: no factor.")
        return [html.H4("Scale factor simulation → measurement", style=H), _notes(notes, "#92400e")]
    cens = res.get("method") == "censored"
    head = (f"α = {res['alpha']:.3f} ({'censored estimate' if cens else 'geometric mean'})  ·  {res['n_points']} "
            f"points{' + ' + str(res.get('n_censored', 0)) + ' censored sessions' if cens else ''} on {res['n_axes']} "
            f"axis/axes  ·  {'σ (Tobit)' if cens else 'SD of log ratios'} = {res['sd_log']:.3f}  ·  "
            f"change of the ratio with rise time: "
            f"{_fmt(res['tau_trend_pct_per_100us'], 1)} % per 100 µs")
    if not sc["curves"]:
        notes.append(f"Axis {axis} is not simulated for this reference: no scaled curve on this figure.")
    pa = res["per_axis"].copy()
    pa["used_for_alpha"] = pa["used_for_alpha"].map({True: "yes", False: "no (prediction)"})
    pa = pa.rename(columns={"alpha_axis": "ratio_on_axis", "error_pct": "error_with_alpha_pct",
                            "alpha_without_axis": "alpha_without_this_axis",
                            "error_without_axis_pct": "error_leave_axis_out_pct"})
    extra = []
    bs = res.get("by_source")
    if bs is not None and len(bs):
        extra += [html.Div("α per source (95 % bootstrap interval over the subjects)" if res.get("n_boot") else
                           "α per source", style={"fontWeight": 600, "marginTop": "6px"}), _table(bs.round(3))]
    df = res.get("difference")
    if df is not None and len(df):
        extra += [html.Div("Ours vs each external site (same axes; bootstrap)",
                           style={"fontWeight": 600, "marginTop": "6px"}),
                  _table(df.round(3))]
    return [html.H4("Scale factor simulation → measurement", style=H),
            html.Div(head, style={"fontWeight": 600, "margin": "4px 0"}),
            html.Div("Equations used", style={"fontWeight": 600}), eq, _notes(notes, "#374151"), *extra,
            html.Div("Per axis", style={"fontWeight": 600, "marginTop": "6px"}),
            _table(pa.round(3)),
            html.Details([html.Summary("Points used (measured / simulated)", style={"fontSize": "13px"}),
                          _table(res["points"].round(3), 10, True)])]


def _sim_children(sim_min: dict, axis: str, sim_mean=None, mean_asked=False) -> list:
    """Table of the lowest simulated threshold (both ends of the simulated rise times) under the figure."""
    rows, missing = [], []
    for m, d in sim_min.items():
        if d.empty:
            missing.append(m)
            continue
        for _, r in d.iloc[[0, -1]].iterrows():
            rows.append(dict(model=m, tau_us=round(r["tau_us"], 1), lowest_simulated_threshold_mTm=round(r["G_min_mTm"], 2),
                             nerve_segment=r["lowest_name"]))
    if sim_mean is not None and len(sim_mean):
        for _, r in sim_mean.iloc[[0, -1]].iterrows():
            rows.append(dict(model=f"mean ({r['models']})", tau_us=round(r["tau_us"], 1),
                             lowest_simulated_threshold_mTm=round(r["G_mean_mTm"], 2), nerve_segment=""))
    notes = ["Simulation: lowest threshold over all the simulated nerve segments at each rise time "
             "(G_sim(τ) = min over segments k of G_k(τ)), drawn over the simulated rise times only.",
             "Simulated thresholds are given as the norm of the gradient vector, like the measurements "
             "(set by simulations.amplitude in config.yaml at import; per_channel: value of the figure × √(number of "
             "axes), e.g. × √2 on X+Y)."]
    if mean_asked:
        notes.append("Mean of the models: arithmetic mean of their lowest thresholds at each rise time, "
                     "G_mean(τ) = mean over models m of G_sim,m(τ), over the rise times simulated by every model."
                     if sim_mean is not None and len(sim_mean) else
                     f"No mean of the models on axis {axis}: every model needs a simulation of this axis.")
    if missing:
        notes.append(f"No simulation of axis {axis} for: {', '.join(missing)}.")
    return [html.H4("Simulated thresholds", style=H), _notes(notes, "#374151"),
            _table(pd.DataFrame(rows)) if rows else None]


def _mean_children(m: dict) -> list:
    """Equations, mean line and subjects' lines under the threshold-line figure (option “mean threshold line”)."""
    from ..mean_lines import MEAN_EQUATIONS
    mean, lines = m["mean"], m["lines"]
    notes = ["Subject lines fitted on the 0/1 pulses of every rise time (sessions without stimulation included; no "
             "bracket midpoint needed); 95 % profile-likelihood intervals on R and c. Mean line solid where every "
             "subject's line was measured, dashed elsewhere."]
    if len(mean):
        r = mean.iloc[0]
        if r["status"] == "too_few_lines":
            notes.append("No mean line: fewer than 2 subjects have a line (pulses at ≥ 2 rise times) on this axis.")
        if r["subjects_without_line"]:
            notes.append(f"Without a line (pulses at < 2 rise times, or no stimulation at all), not in the mean: "
                         f"{r['subjects_without_line']}.")
    eq = html.Ul([html.Li([html.B(n + ": "), html.Code(e)]) for n, e in MEAN_EQUATIONS],
                 style={"fontSize": "13px", "margin": "4px 0"})
    mt = mean.assign(subject="mean")[["subject", "rheobase_mTm", "slope_mTm_per_us", "chronaxie_us", "n_subjects",
                                      "tau_min_us", "tau_max_us", "status"]]
    return [html.H4("Mean threshold line of the subjects", style=H), html.Div("Equations used", style={"fontWeight": 600}),
            eq, _notes(notes, "#374151"), _table(mt.round(3)),
            html.Div("Line of each subject (95 % profile intervals; open = not bounded by the data)",
                     style={"fontWeight": 600, "marginTop": "6px"}), _table(_line_table(lines))]


def _subjects_children(ds, sel, v):
    sim = {}
    fig, fig2, sp = _subjects_view(ds, sel, v, sim)
    note = []
    if not sel.mixed and "mixed" in (v.get("methods") or ()):
        note.append("Solid (mixed-model) lines need “Mixed model” in the model options; only separate fits are drawn now.")
    note.append("Mixed: population line + the subject's random intercept (band = population coefficients only). "
                "Separate: GLM on that subject's pulses alone (needs several rise times; unstable with few pulses).")
    out = [_notes(note, "#374151"), _graph(fig)]
    if fig2 is not None:
        out += [html.H4("Individual 0/1 curves of the selected subject", style=H), _graph(fig2)]
    else:
        out.append(html.Div("Pick a subject under “Subject view” to highlight it and see its 0/1 curves per rise time.",
                            style={"fontSize": "13px", "color": "#6b7280"}))
    cols = [c for c in ["subject", "method", "status", "n_pulses", "n_taus", "dG_min_mTm", "dG_min_se", "SR_min_Tms",
                        "SR_min_se", "flags"] if c in sp.columns]
    out += [html.H4("Per-subject line parameters", style=H), _table(sp[cols].round(2), 10, True)]
    if "sim" in sim:
        out += _sim_children(sim["sim"], sel.axis, sim.get("sim_mean"), "sim_mean" in sim)
    return out


def _model_children(ds, sel, v):
    f = ds.fit(sel)
    pt = f.params_table().round(4)
    info = [f"terms: {', '.join(f.names) or '-'}", f"log-likelihood: {_fmt(f.loglik, 2)}",
            f"gradient range: {f.g_range[0]:g} - {f.g_range[1]:g} mT/m"]
    if f.sigma is not None:
        info.append(f"random-intercept SD σ_u = {f.sigma:.3f} (LR vs population GLM: {_fmt(f.lrt_sigma, 2)})")
    iss = ds.issues
    if len(iss):
        iss = iss[(iss["axis"] == sel.axis) | iss["axis"].isna()][["level", "code", "subject", "axis", "tau_us", "message"]]
    return [html.Div(f"{f.method or f.kind} · status: {f.status}", style={"fontWeight": 600}),
            _notes(info, "#374151"), _notes(f.flags),
            html.H4("Coefficients (logit scale)", style=H), _table(pt),
            html.H4("Data-quality messages (this axis + global)", style=H), _table(iss, 8, True)]


# ---------------------------------------------------------------------------------- exports
def _mpl_export(ds: Dataset, sel, v, ext):
    from .. import plots
    with ds._lock, tempfile.TemporaryDirectory() as td:
        out = Path(td) / f"figure.{ext}"
        tab, subj = v.get("tab"), v.get("subj_view")
        if tab == "line":
            r = ds.line(sel)
            ses = ds.sessions(sel.axis)
            mean = ds.mean_threshold(sel) if "mean" in (v.get("show") or ()) else None
            sim = ds.simulation_min(sel.axis, v.get("sim_models")) if v.get("sim_models") else None
            sim_mean = ds.simulation_mean(sel.axis) if v.get("sim_mean") else None
            sc = _scale(ds, sel, v)
            scaled = sc["curves"] if sc is not None and sc["curves"] else None
            berk = (list(ds.external_analyses(sel.axis, _ext_sites(ds, v), v.get("sexes"), v.get("age_range")).values())
                    if v.get("berk_show") else None)
            plots.plot_axis_line(r["df"], r["curve"], r["params"], ses[ses["subject"].isin(sel.subjects)], out,
                                 mean=mean, sim=sim, sim_mean=sim_mean, sim_scaled=scaled,
                                 berkeley=(berk, v["berk_show"]) if berk is not None else None, axis=sel.axis,
                                 **ds.hw)
            name = f"axis_{_safe(sel.axis)}_line"
        elif tab == "subjects" and subj in sel.subjects:
            ses = ds.sessions(sel.axis)
            d = ds.df(sel)
            plots.plot_subject_curves(d[d["subject"] == subj], ses[ses["subject"] == subj], out,
                                      title=f"{subj} - axis {sel.axis}: individual 0/1 curves", axis=sel.axis,
                                      **ds.hw)
            name = f"curves_{_safe(subj)}_{_safe(sel.axis)}"
        elif tab == "subjects":
            sc, _ = ds.subject_lines(sel)
            berk = (list(ds.external_analyses(sel.axis, _ext_sites(ds, v), v.get("sexes"), v.get("age_range")).values())
                    if v.get("berk_show") else None)
            sim = ds.simulation_min(sel.axis, v.get("sim_models")) if v.get("sim_models") else None
            sim_mean = ds.simulation_mean(sel.axis) if v.get("sim_mean") else None
            plots.plot_subject_lines(ds.df(sel), sc, out, sel.axis, sim=sim, sim_mean=sim_mean,
                                     berkeley=(berk, v["berk_show"]) if berk is not None else None, **ds.hw)
            name = f"axis_{_safe(sel.axis)}_subject_lines"
        else:
            return None, None
        return out.read_bytes(), f"{name}.{ext}"


def _axes_export(ds: Dataset, v, ext):
    """Static (matplotlib) figure of several axes overlaid."""
    from .. import plots
    fig, an, sc, subs, axes = _axes_view(ds, v)
    if not axes:
        return None, None
    with ds._lock, tempfile.TemporaryDirectory() as td:
        out = Path(td) / f"figure.{ext}"
        plots.plot_axes_overlay(an, axes, out, show=v.get("cmp_show") or (),
                                scaled=_axes_scaled(ds, v, axes, sc, subs), **ds.hw)
        return out.read_bytes(), f"axes_{_safe('_'.join(axes))}.{ext}"


def _axes_scaled(ds, v, axes, sc, subs):
    """{axis: α × simulated curve} for several axes overlaid, or None. Same-sex reference: drawn only when the
    selected subjects share one sex (one body model)."""
    from ..scale_factor import SAME_SEX, scaled_curve
    if sc is None or not np.isfinite(sc["result"]["alpha"]):
        return None
    ref = v.get("scale_ref")
    if ref == SAME_SEX:
        sex = ds.pulses.drop_duplicates("subject").set_index("subject").reindex(list(subs))["sex"]
        mods = {ds.scale_options()["same_sex_models"].get(s) for s in sex}
        ref = mods.pop() if len(mods) == 1 else None
        if not ref:
            return None
    return {a: scaled_curve(ds.sim, ref, a, sc["result"]["alpha"]) for a in axes}


# ---------------------------------------------------------------------------------- app
def create_app(cfg) -> Dash:
    ds = Dataset(cfg)
    spec0 = ds.base_spec
    app = Dash(__name__, title="PNS GLM explorer", suppress_callback_exceptions=False)

    def lab(text, comp):
        return html.Div([html.Div(text, style={"fontSize": "12px", "color": "#4b5563", "marginBottom": "2px"}), comp],
                        style={"marginBottom": "8px"})

    sidebar = html.Div([
        html.H3("PNS GLM explorer", style={"margin": "0 0 8px 0"}),
        html.Div([html.H4("Data", style=H),
                  html.Button("Reload data from disk", id="reload", n_clicks=0),
                  html.Div(id="data_info", style={"fontSize": "12px", "color": "#6b7280", "marginTop": "4px"})], style=BOX),
        html.Div([html.H4("Subjects", style=H),
                  lab("Subjects (empty = all)", dcc.Dropdown(id="subjects", multi=True, placeholder="all subjects")),
                  lab("Sex", dcc.Checklist(id="sexes", options=["F", "M"], value=["F", "M"], inline=True)),
                  lab("Age range (years)", dcc.RangeSlider(id="age_range", min=0, max=100, step=1, value=[0, 100],
                                                          tooltip=SLIDER_TIP, marks=None))], style=BOX),
        html.Div(id="grp_line", children=[
        html.Div([html.H4("Axis", style=H),
                  lab("Gradient axis (pick several to overlay them)",
                      dcc.Dropdown(id="axis", multi=True, placeholder="pick an axis")),
                  html.Div(id="box_cmp", style={"display": "none"}, children=lab(
                      "Several axes (Threshold line tab)",
                      dcc.Checklist(id="cmp_show", value=["thresholds", "means"],
                                    options=[{"label": " thresholds", "value": "thresholds"},
                                             {"label": " mean lines", "value": "means"},
                                             {"label": " subject lines", "value": "subject_lines"},
                                             {"label": " α × simulation", "value": "alpha"}])))], style=BOX),
        html.Div([html.H4("Model", style=H),
                  lab("Covariates in the model", dcc.Checklist(
                      id="covariates", options=[{"label": "age", "value": "age"}, {"label": "sex", "value": "sex"},
                                                {"label": "BMI", "value": "bmi"}],
                      value=list(spec0.covariates), inline=True)),
                  dcc.Checklist(id="interactions", options=[{"label": " covariate × rise-time terms", "value": "yes"}],
                                value=["yes"] if spec0.tau_interactions else []),
                  lab("Type", dcc.RadioItems(id="model", options=[{"label": " logistic GLM", "value": "glm"},
                                                                   {"label": " mixed (random intercept)", "value": "mixed"}],
                                             value="mixed" if spec0.random_intercept else "glm")),
                  lab("Penalty (GLM)", dcc.Dropdown(id="penalty", options=["firth", "auto", "none"], value=spec0.penalty,
                                                    clearable=False))], style=BOX),
        html.Div([html.H4("Covariate values of the line", style=H),
                  html.Div(id="box_age", children=lab("Age (years)", dcc.Slider(id="age", min=0, max=100, step=1, value=30,
                                                                                tooltip=SLIDER_TIP, marks=None))),
                  html.Div(id="box_bmi", children=lab("BMI (kg/m²)", dcc.Slider(id="bmi", min=10, max=45, step=0.5, value=24,
                                                                                tooltip=SLIDER_TIP, marks=None))),
                  html.Div(id="box_sex", children=lab("Sex", dcc.Dropdown(id="sex", options=["F", "M"], value="F",
                                                                          clearable=False))),
                  html.Div(id="cov_hint", style={"fontSize": "12px", "color": "#6b7280"})], style=BOX),
        html.Div([html.H4("Display", style=H),
                  dcc.Checklist(id="show", options=[{"label": " pulses", "value": "pulses"},
                                                    {"label": " jitter", "value": "jitter"},
                                                    {"label": " individual G50", "value": "sessions"},
                                                    {"label": " uncertainty band", "value": "band"},
                                                    {"label": " mean threshold line of the subjects", "value": "mean"}],
                                value=["pulses", "jitter", "sessions", "band"]),
                  lab("Subject lines shown", dcc.Checklist(id="methods", options=[{"label": " mixed", "value": "mixed"},
                                                                                  {"label": " separate", "value": "separate"}],
                                                           value=["mixed", "separate"], inline=True)),
                  lab("Subject view (highlight + 0/1 curves)", dcc.Dropdown(id="subj_view", placeholder="none")),
                  lab("Simulations (lowest threshold, Threshold line and Subjects tabs)",
                      dcc.Checklist(id="sim_models", options=ds.simulation_models(), value=[], inline=True)),
                  dcc.Checklist(id="sim_mean", value=[],
                                options=[{"label": " mean of the models (" + " + ".join(ds.simulation_models()) + ")",
                                          "value": "mean", "disabled": len(ds.simulation_models()) < 2}]),
                  html.Div("" if ds.simulation_models() else "No simulation: run `python -m pns_glm.cli import-simulations`.",
                           style={"fontSize": "12px", "color": "#6b7280"}),
                  lab("External sites (Threshold line and Subjects tabs)", dcc.Checklist(
                      id="ext_sites", value=ds.external_sites()[:1], inline=True,
                      options=[{"label": f" {s} ({', '.join(ds.berkeley_axes(s))})", "value": s}
                               for s in ds.external_sites()])),
                  lab("External data shown", dcc.Checklist(
                      id="berk_show", value=[],
                      options=[{"label": " thresholds and No_PNS", "value": "points", "disabled": not len(ds.berk)},
                               {"label": " subject lines", "value": "lines", "disabled": not len(ds.berk)},
                               {"label": " mean line + 25-75 % band", "value": "mean", "disabled": not len(ds.berk)},
                               {"label": " compare with our data (tables)", "value": "compare",
                                "disabled": not len(ds.berk)}])),
                  html.Div("" if len(ds.berk) else "No external data: see berkeley.dir and external_sites in config.yaml.",
                           style={"fontSize": "12px", "color": "#6b7280"}),
                  lab("Scale factor α = measured / simulated (Threshold line tab)", dcc.Dropdown(
                      id="scale_ref", placeholder="off",
                      options=[{"label": m, "value": m} for m in ds.simulation_models()]
                      + ([{"label": "mean of the models", "value": "mean"}] if len(ds.simulation_models()) > 1 else [])
                      + ([{"label": "model of each subject's sex", "value": "same_sex"}]
                         if len(ds.simulation_models()) > 1 else []))),
                  lab("Estimate of α", dcc.RadioItems(
                      id="scale_method", value="geometric",
                      options=[{"label": " geometric mean (sessions without a threshold left out)", "value": "geometric"},
                               {"label": " censored (Tobit: uses them)", "value": "censored"}])),
                  lab("Measured data used for α", dcc.RadioItems(
                      id="scale_source", value="ours",
                      options=[{"label": " ours", "value": "ours"}]
                      + [{"label": f" {s} (X, Y, Z)", "value": s} for s in ds.external_sites()]
                      + [{"label": " ours + every external site", "value": "both", "disabled": not len(ds.berk)}])),
                  lab("Axes used to estimate α", dcc.Checklist(
                      id="scale_axes", options=ds.simulation_axes(), inline=True,
                      value=ds.simulation_axes())),          # default: every axis both simulated and measured
                  lab("Measured points", dcc.RadioItems(
                      id="scale_pool", value="subjects",
                      options=[{"label": " every subject's thresholds", "value": "subjects"},
                               {"label": " mean of the subjects", "value": "mean"}]))], style=BOX),
        ]),
        html.Div([html.H4("Uncertainty (bootstrap on demand)", style=H),
                  lab("Replicates", dcc.Input(id="n_boot", type="number", min=20, step=10,
                                              value=max(ds.n_boot_default, 20), style={"width": "90px"})),
                  html.Div(id="row_boot_line", children=[
                      html.Div("Threshold line: subjects are resampled and the model refitted.",
                               style={"fontSize": "12px", "color": "#6b7280", "marginBottom": "4px"}),
                      html.Button("Compute bootstrap", id="boot_btn", n_clicks=0),
                      dcc.Loading(html.Div(id="boot_status", style={"fontSize": "12px", "marginTop": "6px",
                                                                    "minHeight": "18px"}), type="dot")])],
                 style=BOX),
        html.Div([html.H4("Export", style=H),
                  dcc.Dropdown(id="fmt", options=["png", "svg", "pdf"], value="png", clearable=False,
                               style={"width": "90px", "display": "inline-block", "marginRight": "6px"}),
                  html.Button("Figure", id="dl_fig"), html.Button("Interactive HTML", id="dl_html", style={"marginLeft": "6px"}),
                  html.Div(html.Button("Parameters + curves (ZIP)", id="dl_zip"), style={"marginTop": "6px"}),
                  html.Div(id="export_msg", style={"fontSize": "12px", "color": "#92400e", "marginTop": "4px"}),
                  dcc.Download(id="dl_fig_data"), dcc.Download(id="dl_html_data"), dcc.Download(id="dl_zip_data")], style=BOX),
        dcc.Store(id="version", data=0), dcc.Store(id="boot_tick", data=0),
    ], style={"width": "330px", "minWidth": "330px", "padding": "12px", "overflowY": "auto", "height": "100vh",
              "boxSizing": "border-box", "background": "#fafafa", "borderRight": "1px solid #e5e7eb"})

    main = html.Div([
        dcc.Tabs(id="tab", value="line", children=[dcc.Tab(label="Threshold line", value="line"),
                                                   dcc.Tab(label="Subjects", value="subjects"),
                                                   dcc.Tab(label="Model & data", value="model")]),
        dcc.Loading(html.Div(id="content", style={"paddingTop": "8px"}), type="circle"),
    ], style={"flex": 1, "padding": "12px 18px", "overflowY": "auto", "height": "100vh", "boxSizing": "border-box"})

    app.layout = html.Div([sidebar, main], style={"display": "flex", "fontFamily": "Segoe UI, Arial, sans-serif"})

    # ---- (re)load data: axis list, slider bounds
    @app.callback(Output("axis", "options"), Output("axis", "value"),
                  Output("age_range", "min"), Output("age_range", "max"), Output("age_range", "value"),
                  Output("age", "min"), Output("age", "max"), Output("age", "value"),
                  Output("bmi", "min"), Output("bmi", "max"), Output("bmi", "value"),
                  Output("data_info", "children"), Output("version", "data"),
                  Input("reload", "n_clicks"), State("axis", "value"), State("version", "data"))
    def init(n, axis, version):
        if n:
            ds.reload()
        axes = ds.axes()
        rg = ds.ranges()
        a, b = rg["age"], rg["bmi"]
        info = ("no data found: check data_root in config.yaml" if ds.empty else
                f"{ds.pulses['subject'].nunique()} subject(s), {len(axes)} axis(es), {len(ds.pulses)} pulses")
        keep = [x for x in _picked_axes(axis) if x in axes]
        return (axes, keep or axes[:1], a[0], a[1], [a[0], a[1]],
                a[0], a[1], round(a[2]), b[0], b[1], round(b[2], 1), info, (version or 0) + 1)

    @app.callback(Output("subjects", "options"), Output("subjects", "value"), Output("subj_view", "options"),
                  Input("axis", "value"), Input("version", "data"), State("subjects", "value"))
    def subject_options(axis, _v, picked):
        """Subjects measured on the axis (on any of them when several are picked). The current choice is kept."""
        subs = sorted({s for a in _picked_axes(axis) for s in ds.subjects(a)}, key=list(ds.subjects()).index)
        keep = [s for s in (picked or []) if s in subs]
        return subs, keep, subs

    @app.callback(Output("box_age", "style"), Output("box_bmi", "style"), Output("box_sex", "style"),
                  Output("cov_hint", "children"), Input("covariates", "value"))
    def show_cov(covs):
        covs = covs or []
        st = lambda c: {} if c in covs else {"display": "none"}
        return st("age"), st("bmi"), st("sex"), "" if covs else "No covariate in the model: the line is the same for everyone."

    @app.callback(Output("box_cmp", "style"), Input("axis", "value"))
    def show_cmp(axis):
        return {} if len(_picked_axes(axis)) > 1 else {"display": "none"}

    # ---- main view
    @app.callback(Output("content", "children"),
                  [Input(i, p) for i, p in SEL] + [Input(i, p) for i, p in VIEW] +
                  [Input("version", "data"), Input("boot_tick", "data")])
    def render(*args):
        vals = _values(args, SEL_NAMES + VIEW_NAMES)
        if ds.empty:
            return html.Div("No data. Check `paths.data_root` in config.yaml, then press “Reload data from disk”.")
        vals, several = _split_axes(ds, vals)
        if several:
            if vals["tab"] not in SEVERAL_AXES_TABS:
                return html.Div("Several axes are picked: this tab shows one axis at a time. Keep a single axis in "
                                "the axis menu, or go to the Threshold line tab to see the axes together.",
                                style={"color": "#92400e"})
            try:
                return [k for k in _axes_children(ds, vals) if k is not None]
            except Exception as e:
                return html.Div(f"Could not build this view: {type(e).__name__}: {e}", style={"color": "#b00020"})
        sel = make_selection(ds, vals)
        if sel is None:
            return html.Div("Choose an axis.")
        if not sel.subjects:
            return html.Div("No subject matches the filters on this axis.", style={"color": "#92400e"})
        try:
            tab = vals["tab"]
            kids = (_line_children if tab == "line" else _subjects_children if tab == "subjects" else _model_children)(ds, sel, vals)
            return [k for k in kids if k is not None]
        except Exception as e:                              # a bad combination must not kill the app
            return html.Div(f"Could not build this view: {type(e).__name__}: {e}", style={"color": "#b00020"})

    # ---- bootstrap on demand
    @app.callback(Output("boot_tick", "data"), Output("boot_status", "children"), Input("boot_btn", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State("n_boot", "value")], prevent_initial_call=True)
    def boot(n, *args):
        vals, several = _split_axes(ds, _values(args[:-1], SEL_NAMES))
        if several:
            return no_update, "pick a single axis to bootstrap its threshold line"
        sel = make_selection(ds, vals)
        if sel is None or not sel.subjects:
            return no_update, "nothing to bootstrap"
        t0 = time.time()
        try:
            r = ds.run_bootstrap(sel, int(args[-1] or ds.n_boot_default))
        except Exception as e:
            return no_update, f"bootstrap failed: {type(e).__name__}: {e}"
        ok = r["params"]["boot_n_ok"]
        msg = f"{ok} usable replicates in {time.time() - t0:.0f} s" if ok else "bootstrap not available: " + str(r["params"]["flags"])
        return time.time(), msg

    # ---- exports
    @app.callback(Output("dl_fig_data", "data"), Output("export_msg", "children"), Input("dl_fig", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW] + [State("fmt", "value")],
                  prevent_initial_call=True)
    def export_fig(n, *args):
        vals, several = _split_axes(ds, _values(args[:-1], SEL_NAMES + VIEW_NAMES))
        if several:
            if vals["tab"] not in SEVERAL_AXES_TABS:
                return no_update, "several axes are picked: keep a single axis for this tab"
            data, name = _axes_export(ds, vals, args[-1])
            return (dcc.send_bytes(lambda b: b.write(data), name), "") if data else (no_update, "pick axes first")
        sel = make_selection(ds, vals)
        if sel is None or not sel.subjects:
            return no_update, "nothing to export"
        data, name = _mpl_export(ds, sel, vals, args[-1])
        if data is None:
            return no_update, "this tab has no figure: use the ZIP export for tables"
        return dcc.send_bytes(lambda b: b.write(data), name), ""

    @app.callback(Output("dl_html_data", "data"), Input("dl_html", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW], prevent_initial_call=True)
    def export_html(n, *args):
        vals, several = _split_axes(ds, _values(args, SEL_NAMES + VIEW_NAMES))
        if several:
            if vals["tab"] not in SEVERAL_AXES_TABS:
                return no_update
            fig, _, _, _, axes = _axes_view(ds, vals)
            return dcc.send_string(fig.to_html(include_plotlyjs=True), f"axes_{_safe('_'.join(axes))}.html")
        sel = make_selection(ds, vals)
        if sel is None or not sel.subjects or vals["tab"] == "model":
            return no_update
        fig = _line_view(ds, sel, vals)[0] if vals["tab"] == "line" else _subjects_view(ds, sel, vals)[0]
        return dcc.send_string(fig.to_html(include_plotlyjs=True), f"axis_{_safe(sel.axis)}_{vals['tab']}.html")

    @app.callback(Output("dl_zip_data", "data"), Input("dl_zip", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW], prevent_initial_call=True)
    def export_zip(n, *args):
        vals, _ = _split_axes(ds, _values(args, SEL_NAMES + VIEW_NAMES))
        sel = make_selection(ds, vals)          # several axes picked: no single axis, nothing to export
        if sel is None or not sel.subjects:
            return no_update
        blob = ds.export_bundle(sel)
        return dcc.send_bytes(lambda b: b.write(blob), f"pns_glm_axis_{_safe(sel.axis)}.zip")

    return app
