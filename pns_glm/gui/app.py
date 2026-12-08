"""Interactive PNS explorer (Dash). Start with:  python -m pns_glm.cli gui

Layout: left column = controls, right = views (threshold line / subjects / axis scaling / model & data).
The left column shows the common filters plus ONLY the controls of the open tab (the others are hidden, not destroyed,
so they keep their values). The right-hand view is rebuilt by ONE callback (`render`).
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

from ..scaling import GLOSSARY, RULES, readable_tables, reference_pairs
from .figures import (line_figure, message_figure, scaling_error_figure, scaling_factor_figure, scaling_pair_figure,
                      subject_curves_figure, subject_lines_figure)
from .state import Dataset, ScaleSel, make_selection

SEL = [("axis", "value"), ("subjects", "value"), ("sexes", "value"), ("age_range", "value"),
       ("covariates", "value"), ("interactions", "value"), ("model", "value"), ("penalty", "value"),
       ("age", "value"), ("sex", "value"), ("bmi", "value")]
SEL_NAMES = [n for n, _ in SEL]
VIEW = [("show", "value"), ("methods", "value"), ("subj_view", "value"), ("tab", "value"),
        ("scale_ref", "value"), ("scale_pair", "value"), ("scale_targets", "value"), ("scale_rules", "value"),
        ("scale_opts", "value")]
LINE_TABS = ("line", "subjects", "model")
HIDE = {"display": "none"}
VIEW_NAMES = [n for n, _ in VIEW]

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


# ---------------------------------------------------------------------------------- views
def _line_view(ds: Dataset, sel, v):
    r = ds.line(sel)
    ses = ds.sessions(sel.axis)
    ses = ses[ses["subject"].isin(sel.subjects)]
    fig = line_figure(r["df"], r["curve"], r["params"], ses, ds.hw, sel.axis, show=v.get("show") or (),
                      status=r["fit"].status)
    return fig, r


def _subjects_view(ds: Dataset, sel, v):
    sc, sp = ds.subject_lines(sel)
    d = ds.df(sel)
    hi = v.get("subj_view") if v.get("subj_view") in sel.subjects else None
    fig = subject_lines_figure(d, sc, ds.hw, sel.axis, methods=v.get("methods") or (), highlight=hi,
                               show=v.get("show") or ())
    fig2 = None
    if hi:
        ses = ds.sessions(sel.axis)
        fig2 = subject_curves_figure(d[d["subject"] == hi], ses[ses["subject"] == hi], ds.hw,
                                     title=f"{hi} - axis {sel.axis}: individual 0/1 curves")
    return fig, fig2, sp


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
    return [html.Div(head, style={"fontWeight": 600, "margin": "4px 0"}),
            html.Div(binfo, style={"fontSize": "13px", "color": "#374151"}),
            _notes(str(p["flags"]).split(" | ") if p["flags"] else []),
            _graph(fig), html.H4("Threshold line parameters", style=H), _table(pd.DataFrame(rows))]


def _subjects_children(ds, sel, v):
    fig, fig2, sp = _subjects_view(ds, sel, v)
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



def sidebar_styles(tab) -> tuple:
    """Styles of (line controls, scaling controls, line bootstrap row, scaling bootstrap row) for the open tab."""
    line = tab in LINE_TABS
    return ({} if line else HIDE), (HIDE if line else {}), ({} if line else HIDE), (HIDE if line else {})


# ---------------------------------------------------------------------------------- axis scaling
def _pair_value(ref, tgt) -> str:
    return f"{ref}||{tgt}"


def _scale_selection(ds: Dataset, v: dict):
    """Widget values -> ScaleSel (None when the data have no combined axis)."""
    if not ds.targets():
        return None
    picked = v.get("scale_targets")
    picked = ds.scaling_targets() if picked is None else picked
    targets = tuple(t for t in ds.targets() if t in picked)
    subs = ds.select_subjects_any(v.get("subjects"), v.get("sexes"), v.get("age_range"))
    opts = v.get("scale_opts") or []
    ref = v.get("scale_ref") or "each"
    pairs = reference_pairs(subs, ref)
    pv = v.get("scale_pair")
    pair = next((p for p in pairs if _pair_value(*p) == pv), pairs[0] if pairs else ())
    rules = tuple(r for r in (v.get("scale_rules") or ()) if r in RULES)
    return ScaleSel(subs, ref, targets, ("ok", "separated") if "separated" in opts else ("ok",),
                    "g50" if "firth" in opts else "midpoint", "interpolate" in opts, tuple(pair), rules)


def _glossary():
    return html.Details([html.Summary("What the words mean", style={"cursor": "pointer", "fontWeight": 600}),
                         html.Ul([html.Li([html.B(k + ": "), t]) for k, t in GLOSSARY],
                                 style={"fontSize": "13px", "margin": "4px 0"})],
                        open=True, style={"margin": "4px 0 8px 0", "color": "#374151"})


def _scaling_children(ds: Dataset, v: dict):
    ss = _scale_selection(ds, v)
    if ss is None:
        return [html.Div("No combined axis (X+Y, X+Z, ...) in the data.", style={"color": "#92400e"})]
    if not ss.targets:
        return [html.Div("Choose at least one combined axis in the left column.", style={"color": "#92400e"})]
    if len(ss.subjects) < 2:
        return [html.Div("At least two subjects are needed (one reference, one target): widen the subject filters.",
                         style={"color": "#92400e"})]
    r, boot = ds.scaling_result(ss)
    if not r["pairs"]:
        return [html.Div(f"The reference {ss.reference} is not among the selected subjects.", style={"color": "#92400e"})]
    head = (f"Reference: {'each subject in turn' if ss.reference == 'each' else ss.reference} · "
            f"{len(r['pairs'])} (reference, target) pair(s) · combined axes: {', '.join(ss.targets)} · sessions used: "
            f"{', '.join(ss.statuses)}" + (f" (separated -> {'Firth G50' if ss.separated_value == 'g50' else 'bracket midpoint'})"
                                           if "separated" in ss.statuses else "")
            + (" · reference = its straight line through its points" if ss.interpolate else ""))
    notes = []
    if not boot:
        notes.append("No interval yet: press “Compute uncertainty (bootstrap)” in the left column. It adds intervals "
                     "and never changes the values.")
    else:
        notes.append(f"Intervals in brackets: {r['bootstrap']['n_boot']} measurement-bootstrap draws "
                     f"({int(100 * r['bootstrap']['level'])}%).")
    if len(r["unusable"]):
        notes.append(f"{int(r['unusable']['n_sessions'].sum())} session(s) left out (no usable threshold, e.g. no "
                     "stimulation at the highest reachable gradient). They are listed in the ZIP export.")
    if not ss.rules:
        notes.append("No rule selected for the figure: choose rules in the left column.")
    tabs = readable_tables(r)
    out = [html.Div(head, style={"fontWeight": 600, "margin": "4px 0"}), _glossary(), _notes(notes, "#374151"),
           _graph(scaling_pair_figure(r, ss.pair, ss.rules, ds.hw)),
           _graph(scaling_error_figure(r)),
           html.H4("Prediction error (%) of each rule, per pair", style=H)]
    for t, tab in tabs["errors"].items():
        out += [html.Div(t, style={"fontWeight": 600, "marginTop": "6px"}), _table(tab, 12)]
    out += [_graph(scaling_factor_figure(r)),
            html.H4("Scale factor of each single axis (number of rise times in brackets)", style=H),
            _table(tabs["factors"], 10)]
    return [o for o in out if o is not None]


# ---------------------------------------------------------------------------------- exports
def _mpl_export(ds: Dataset, sel, v, ext):
    from .. import plots
    with ds._lock, tempfile.TemporaryDirectory() as td:
        out = Path(td) / f"figure.{ext}"
        tab, subj = v.get("tab"), v.get("subj_view")
        if tab == "scaling":
            ss = _scale_selection(ds, v)
            if ss is None or not ss.pair or not ss.targets:
                return None, None
            r, _ = ds.scaling_result(ss)
            plots.plot_scaling_pair(r, ss.pair, ss.rules, out, **ds.hw)
            return out.read_bytes(), f"scaling_{_safe(ss.pair[0])}_to_{_safe(ss.pair[1])}.{ext}"
        if tab == "line":
            r = ds.line(sel)
            ses = ds.sessions(sel.axis)
            plots.plot_axis_line(r["df"], r["curve"], r["params"], ses[ses["subject"].isin(sel.subjects)], out, **ds.hw)
            name = f"axis_{_safe(sel.axis)}_line"
        elif tab == "subjects" and subj in sel.subjects:
            ses = ds.sessions(sel.axis)
            d = ds.df(sel)
            plots.plot_subject_curves(d[d["subject"] == subj], ses[ses["subject"] == subj], out,
                                      title=f"{subj} - axis {sel.axis}: individual 0/1 curves", **ds.hw)
            name = f"curves_{_safe(subj)}_{_safe(sel.axis)}"
        elif tab == "subjects":
            sc, _ = ds.subject_lines(sel)
            plots.plot_subject_lines(ds.df(sel), sc, out, sel.axis, **ds.hw)
            name = f"axis_{_safe(sel.axis)}_subject_lines"
        else:
            return None, None
        return out.read_bytes(), f"{name}.{ext}"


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
                  lab("Gradient axis", dcc.Dropdown(id="axis", clearable=False))], style=BOX),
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
                                                    {"label": " uncertainty band", "value": "band"}],
                                value=["pulses", "jitter", "sessions", "band"]),
                  lab("Subject lines shown", dcc.Checklist(id="methods", options=[{"label": " mixed", "value": "mixed"},
                                                                                  {"label": " separate", "value": "separate"}],
                                                           value=["mixed", "separate"], inline=True)),
                  lab("Subject view (highlight + 0/1 curves)", dcc.Dropdown(id="subj_view", placeholder="none"))], style=BOX),
        ]),
        html.Div(id="grp_scale", style=HIDE, children=[
        html.Div([html.H4("Axis scaling", style=H),
                  lab("Reference subject", dcc.Dropdown(id="scale_ref", clearable=False,
                                                        value=ds.scaling_opt["reference"],
                                                        options=[{"label": "each subject in turn", "value": "each"}])),
                  lab("Pair shown in the figure (reference -> target)", dcc.Dropdown(id="scale_pair", clearable=False)),
                  lab("Combined axes to predict", dcc.Checklist(id="scale_targets", inline=True,
                                                                value=list(ds.scaling_targets()))),
                  lab("Rules drawn in the figure", dcc.Dropdown(
                      id="scale_rules", multi=True, value=[r for r in ds.scaling_opt["rules_shown"]],
                      options=[{"label": lbl, "value": k} for k, lbl in RULES.items()])),
                  dcc.Checklist(id="scale_opts", options=[
                      {"label": " use 'separated' sessions", "value": "separated"},
                      {"label": " separated: Firth G50 instead of the bracket midpoint", "value": "firth"},
                      {"label": " reference = straight line through its points (else: same rise times only)", "value": "interpolate"}],
                      value=[o for o, on in (("separated", "separated" in ds.scaling_opt["statuses"]),
                                             ("firth", ds.scaling_opt["separated_value"] == "g50"),
                                             ("interpolate", ds.scaling_opt["interpolate"])) if on])], style=BOX),
        ]),
        html.Div([html.H4("Uncertainty (bootstrap on demand)", style=H),
                  lab("Replicates", dcc.Input(id="n_boot", type="number", min=20, step=10,
                                              value=max(ds.n_boot_default, 20), style={"width": "90px"})),
                  html.Div(id="row_boot_line", children=[
                      html.Div("Threshold line: subjects are resampled and the model refitted.",
                               style={"fontSize": "12px", "color": "#6b7280", "marginBottom": "4px"}),
                      html.Button("Compute bootstrap", id="boot_btn", n_clicks=0),
                      dcc.Loading(html.Div(id="boot_status", style={"fontSize": "12px", "marginTop": "6px",
                                                                    "minHeight": "18px"}), type="dot")]),
                  html.Div(id="row_boot_scale", style=HIDE, children=[
                      html.Div("Axis scaling: each threshold is redrawn within its own measurement uncertainty. "
                               "The first run also computes the interval of every threshold (about 30 s).",
                               style={"fontSize": "12px", "color": "#6b7280", "marginBottom": "4px"}),
                      html.Button("Compute uncertainty (bootstrap)", id="scale_boot_btn", n_clicks=0),
                      dcc.Loading(html.Div(id="scale_boot_status", style={"fontSize": "12px", "marginTop": "6px",
                                                                          "minHeight": "18px"}), type="dot")])],
                 style=BOX),
        html.Div([html.H4("Export", style=H),
                  dcc.Dropdown(id="fmt", options=["png", "svg", "pdf"], value="png", clearable=False,
                               style={"width": "90px", "display": "inline-block", "marginRight": "6px"}),
                  html.Button("Figure", id="dl_fig"), html.Button("Interactive HTML", id="dl_html", style={"marginLeft": "6px"}),
                  html.Div(html.Button("Parameters + curves (ZIP)", id="dl_zip"), style={"marginTop": "6px"}),
                  html.Div(id="export_msg", style={"fontSize": "12px", "color": "#92400e", "marginTop": "4px"}),
                  dcc.Download(id="dl_fig_data"), dcc.Download(id="dl_html_data"), dcc.Download(id="dl_zip_data")], style=BOX),
        dcc.Store(id="version", data=0), dcc.Store(id="boot_tick", data=0), dcc.Store(id="scale_tick", data=0),
    ], style={"width": "330px", "minWidth": "330px", "padding": "12px", "overflowY": "auto", "height": "100vh",
              "boxSizing": "border-box", "background": "#fafafa", "borderRight": "1px solid #e5e7eb"})

    main = html.Div([
        dcc.Tabs(id="tab", value="line", children=[dcc.Tab(label="Threshold line", value="line"),
                                                   dcc.Tab(label="Subjects", value="subjects"),
                                                   dcc.Tab(label="Axis scaling", value="scaling"),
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
        return (axes, axis if axis in axes else (axes[0] if axes else None), a[0], a[1], [a[0], a[1]],
                a[0], a[1], round(a[2]), b[0], b[1], round(b[2], 1), info, (version or 0) + 1)

    @app.callback(Output("subjects", "options"), Output("subjects", "value"), Output("subj_view", "options"),
                  Output("scale_ref", "options"), Output("scale_targets", "options"),
                  Input("axis", "value"), Input("version", "data"), Input("tab", "value"), State("subjects", "value"))
    def subject_options(axis, _v, tab, picked):
        """Line tabs: subjects measured on the axis. Axis scaling: every subject. The current choice is kept."""
        every = ds.subjects()
        subs = every if tab == "scaling" else (ds.subjects(axis) if axis else [])
        keep = [s for s in (picked or []) if s in subs]
        return (subs, keep, ds.subjects(axis) if axis else [],
                [{"label": "each subject in turn", "value": "each"}] + every, ds.targets())

    # ---- left column: only the controls of the open tab (hidden, not destroyed: they keep their values)
    @app.callback(Output("grp_line", "style"), Output("grp_scale", "style"), Output("row_boot_line", "style"),
                  Output("row_boot_scale", "style"), Input("tab", "value"))
    def sidebar_for_tab(tab):
        return sidebar_styles(tab)

    @app.callback(Output("scale_pair", "options"), Output("scale_pair", "value"),
                  Input("scale_ref", "value"), Input("subjects", "value"), Input("sexes", "value"),
                  Input("age_range", "value"), Input("version", "data"), State("scale_pair", "value"))
    def pair_options(ref, subjects, sexes, age_range, _v, current):
        if ds.empty:
            return [], None
        pairs = reference_pairs(ds.select_subjects_any(subjects, sexes, age_range), ref or "each")
        opts = [{"label": f"{a} -> {b}", "value": _pair_value(a, b)} for a, b in pairs]
        vals = [o["value"] for o in opts]
        return opts, (current if current in vals else (vals[0] if vals else None))

    @app.callback(Output("box_age", "style"), Output("box_bmi", "style"), Output("box_sex", "style"),
                  Output("cov_hint", "children"), Input("covariates", "value"))
    def show_cov(covs):
        covs = covs or []
        st = lambda c: {} if c in covs else {"display": "none"}
        return st("age"), st("bmi"), st("sex"), "" if covs else "No covariate in the model: the line is the same for everyone."

    # ---- main view
    @app.callback(Output("content", "children"),
                  [Input(i, p) for i, p in SEL] + [Input(i, p) for i, p in VIEW] +
                  [Input("version", "data"), Input("boot_tick", "data"), Input("scale_tick", "data")])
    def render(*args):
        vals = _values(args, SEL_NAMES + VIEW_NAMES)
        if ds.empty:
            return html.Div("No data. Check `paths.data_root` in config.yaml, then press “Reload data from disk”.")
        if vals["tab"] == "scaling":
            try:
                return _scaling_children(ds, vals)
            except Exception as e:                          # a bad combination must not kill the app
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
        vals = _values(args[:-1], SEL_NAMES)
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

    # ---- axis scaling: uncertainty on demand (intervals only)
    @app.callback(Output("scale_tick", "data"), Output("scale_boot_status", "children"),
                  Input("scale_boot_btn", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW] + [State("n_boot", "value")],
                  prevent_initial_call=True)
    def scale_boot(n, *args):
        vals = _values(args[:-1], SEL_NAMES + VIEW_NAMES)
        ss = _scale_selection(ds, vals)
        if ss is None or len(ss.subjects) < 2 or not ss.targets:
            return no_update, "nothing to bootstrap"
        t0 = time.time()
        try:
            u = ds.run_scaling_bootstrap(ss, int(args[-1] or ds.n_boot_default))
        except Exception as e:
            return no_update, f"bootstrap failed: {type(e).__name__}: {e}"
        ok = int(u["factors"]["n_boot_ok"].max()) if len(u["factors"]) else 0
        return time.time(), (f"{ok} draws in {time.time() - t0:.0f} s" if ok else "no value to bootstrap")

    # ---- exports
    @app.callback(Output("dl_fig_data", "data"), Output("export_msg", "children"), Input("dl_fig", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW] + [State("fmt", "value")],
                  prevent_initial_call=True)
    def export_fig(n, *args):
        vals = _values(args[:-1], SEL_NAMES + VIEW_NAMES)
        sel = make_selection(ds, vals)
        if vals["tab"] != "scaling" and (sel is None or not sel.subjects):
            return no_update, "nothing to export"
        data, name = _mpl_export(ds, sel, vals, args[-1])
        if data is None:
            return no_update, "this tab has no figure: use the ZIP export for tables"
        return dcc.send_bytes(lambda b: b.write(data), name), ""

    @app.callback(Output("dl_html_data", "data"), Input("dl_html", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW], prevent_initial_call=True)
    def export_html(n, *args):
        vals = _values(args, SEL_NAMES + VIEW_NAMES)
        if vals["tab"] == "scaling":
            ss = _scale_selection(ds, vals)
            if ss is None or not ss.pair or not ss.targets:
                return no_update
            r, _ = ds.scaling_result(ss)
            figs = [scaling_pair_figure(r, ss.pair, ss.rules, ds.hw), scaling_error_figure(r), scaling_factor_figure(r)]
            html_ = "".join(f.to_html(include_plotlyjs=(k == 0)) for k, f in enumerate(figs))
            return dcc.send_string(html_, f"scaling_{_safe(ss.pair[0])}_to_{_safe(ss.pair[1])}.html")
        sel = make_selection(ds, vals)
        if sel is None or not sel.subjects or vals["tab"] == "model":
            return no_update
        fig = _line_view(ds, sel, vals)[0] if vals["tab"] == "line" else _subjects_view(ds, sel, vals)[0]
        return dcc.send_string(fig.to_html(include_plotlyjs=True), f"axis_{_safe(sel.axis)}_{vals['tab']}.html")

    @app.callback(Output("dl_zip_data", "data"), Input("dl_zip", "n_clicks"),
                  [State(i, p) for i, p in SEL] + [State(i, p) for i, p in VIEW], prevent_initial_call=True)
    def export_zip(n, *args):
        vals = _values(args, SEL_NAMES + VIEW_NAMES)
        if vals["tab"] == "scaling":
            ss = _scale_selection(ds, vals)
            if ss is None or len(ss.subjects) < 2 or not ss.targets:
                return no_update
            blob = ds.export_bundle(None, ds.scaling_result(ss)[0])
            return dcc.send_bytes(lambda b: b.write(blob), "pns_glm_axis_scaling.zip")
        sel = make_selection(ds, vals)
        if sel is None or not sel.subjects:
            return no_update
        blob = ds.export_bundle(sel)
        return dcc.send_bytes(lambda b: b.write(blob), f"pns_glm_axis_{_safe(sel.axis)}.zip")

    return app
