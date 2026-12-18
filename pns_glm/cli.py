"""Command line: python -m pns_glm.cli parse [--config config.yaml]"""
from __future__ import annotations

import argparse
import os

from .config import load_config
from .parsing import load_dataset
from .models import fit_all_axes
from .models.design import ModelSpec
from .quality import full_issues, summary_table, to_markdown


def cmd_parse(args) -> int:
    cfg = load_config(args.config)
    res = load_dataset(cfg)
    issues = full_issues(res, cfg)
    out = cfg.ensure_output_dir()

    res.pulses.to_csv(out / "pulses.csv", index=False, encoding="utf-8")
    res.sessions.to_csv(out / "sessions.csv", index=False, encoding="utf-8")
    issues.to_csv(out / "quality_report.csv", index=False, encoding="utf-8")
    summary_table(res).to_csv(out / "data_summary.csv", index=False, encoding="utf-8")
    (out / "quality_report.md").write_text(to_markdown(res, issues, cfg), encoding="utf-8")

    n_err = int((issues["level"] == "ERROR").sum())
    n_warn = int((issues["level"] == "WARNING").sum())
    print(f"{len(res.sessions)} session file(s), {len(res.pulses)} pulse(s), "
          f"{res.sessions['subject'].nunique() if not res.sessions.empty else 0} subject(s) "
          f"-> {out}")
    print(f"Data-quality: {n_err} error(s), {n_warn} warning(s). See {out / 'quality_report.md'}")
    return 1 if n_err and args.strict else 0


def _spec_from_args(cfg, args) -> ModelSpec:
    s = cfg.model_spec
    return ModelSpec(
        covariates=tuple(args.covariates) if args.covariates is not None else s.covariates,
        tau_interactions=s.tau_interactions and not args.no_interactions,
        penalty=args.penalty or s.penalty,
        random_intercept=args.mixed or s.random_intercept,
        n_quad=s.n_quad, prior_sd=s.prior_sd, reference=s.reference)


def cmd_fit(args) -> int:
    import pandas as pd
    cfg = load_config(args.config)
    res = load_dataset(cfg)
    spec = _spec_from_args(cfg, args)
    fits = fit_all_axes(res.pulses, spec) if not res.pulses.empty else {}
    out = cfg.ensure_output_dir()
    rows, par = [], []
    for axis, f in fits.items():
        t = f.thresholds()
        rows.append(dict(axis=axis, model=f.kind, status=f.status, n_subjects=f.n_subjects, n_pulses=f.n_obs,
                         n_stim=f.n_events, dG_min_mTm=t["dG_min"], dG_min_se=t["dG_min_se"],
                         SR_min_Tms=t["SR_min"], SR_min_se=t["SR_min_se"], sigma_u=f.sigma,
                         terms=",".join(f.names), flags=" | ".join(f.flags)))
        pt = f.params_table(); pt.insert(0, "axis", axis); par.append(pt)
        print(f"[{axis}] {f.status}: {f.n_subjects} subject(s), {f.n_obs} pulses, {f.n_events} stimulated")
        for fl in f.flags:
            print("    -", fl)
    pd.DataFrame(rows).to_csv(out / "model_summary.csv", index=False)
    if par:
        pd.concat(par).to_csv(out / "model_parameters.csv", index=False)
    return 0


def cmd_lines(args) -> int:
    """Population and per-subject threshold lines G50(tau) with intervals."""
    import pandas as pd
    from .lines import axis_lines, subject_lines
    cfg = load_config(args.config)
    lc = cfg.raw.get("lines", {}) or {}
    n_boot = args.bootstrap if args.bootstrap is not None else int(lc.get("n_boot", 200))
    level, seed, n_grid = float(lc.get("level", 0.95)), int(lc.get("seed", 0)), int(lc.get("n_grid", 60))
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    spec = _spec_from_args(cfg, args)
    fits = fit_all_axes(res.pulses, spec)
    raw_cov = {k: v for k, v in dict(age=args.age, sex=args.sex, bmi=args.bmi).items() if v is not None}
    out = cfg.ensure_output_dir()
    curves, params, scurves, sparams = [], [], [], []
    for axis, f in fits.items():
        d = res.pulses[res.pulses["axis"] == axis]
        r = axis_lines(d, f, raw_cov, n_boot=n_boot, seed=seed, level=level, n_grid=n_grid)
        curves.append(r["curve"]); params.append(r["params"])
        c, p = subject_lines(d, f, level=level)
        scurves.append(c); sparams.append(p)
        pr = r["params"]
        print(f"[{axis}] {f.status}: dG_min={pr['dG_min_mTm']:.1f} mT/m, SR_min={pr['SR_min_Tms']:.1f} T/m/s "
              f"({f.n_subjects} subject(s), bootstrap ok: {pr['boot_n_ok']})")
        if pr["flags"]:
            for fl in pr["flags"].split(" | "):
                print("    -", fl)
    pd.DataFrame(params).to_csv(out / "line_parameters.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "population_lines.csv", index=False)
    pd.concat(scurves, ignore_index=True).to_csv(out / "subject_lines.csv", index=False)
    pd.concat(sparams, ignore_index=True).to_csv(out / "subject_line_parameters.csv", index=False)
    print(f"-> {out}")
    return 0


def cmd_subject_curves(args) -> int:
    """Individual 0/1 psychometric curve per subject x axis x rise time."""
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    level = float((cfg.raw.get("lines", {}) or {}).get("level", 0.95))
    tab = fit_all_sessions(res.pulses, level)
    out = cfg.ensure_output_dir()
    tab.to_csv(out / "subject_tau_curves.csv", index=False)
    show = tab[["subject", "axis", "tau_us", "n_pulses", "n_stim", "status", "G50", "G50_lo", "G50_hi",
                "algo_threshold_mTm"]]
    print(show.round(1).to_string(index=False))
    print(f"-> {out / 'subject_tau_curves.csv'}")
    return 0


def cmd_line_combination(args) -> int:
    """Line combination between subjects: predict the line of a combined axis of a target subject from the reference's
    line, using the rheobase and chronaxie ratios of the single axes."""
    from .line_combination import EQUATIONS, line_combination_analysis, line_combination_options, readable_tables
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    opt = line_combination_options(cfg.raw)
    if args.reference:
        opt["reference"] = args.reference
    if args.statuses:
        opt["statuses"] = tuple(args.statuses)
    if args.separated_value:
        opt["separated_value"] = args.separated_value
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    level = float((cfg.raw.get("lines", {}) or {}).get("level", 0.95))
    sessions = fit_all_sessions(res.pulses, level)
    r = line_combination_analysis(sessions, opt, pulses=res.pulses)       # lines fitted on the pulses
    out = cfg.ensure_output_dir()
    r["lines"].to_csv(out / "line_combination_lines.csv", index=False)
    r["ratios"].to_csv(out / "line_combination_ratios.csv", index=False)
    r["errors"].to_csv(out / "line_combination_errors.csv", index=False)
    r["predictions"].to_csv(out / "line_combination_predictions.csv", index=False)
    r["summary"].to_csv(out / "line_combination_summary.csv", index=False)
    print(f"Reference: {'each subject in turn' if opt['reference'] == 'each' else opt['reference']} | lines fitted on "
          "the 0/1 pulses | thresholds of the target used for the prediction error: "
          f"{', '.join(opt['statuses'])}" + (f" (separated -> {'Firth G50' if opt['separated_value'] == 'g50' else 'bracket midpoint'})"
                                              if "separated" in opt["statuses"] else ""))
    print("\nEquations")
    for name, eq in EQUATIONS:
        print(f"  {name}: {eq}")
    if not r["pairs"]:
        print("No (reference, target) pair: check line_combination.reference and that at least two subjects have data.")
        return 1
    tabs = readable_tables(r)
    print("\nLine of each subject x axis (fitted on the 0/1 pulses): rheobase R (mT/m), chronaxie c (us) "
          "[95 % profile interval], (number of rise times)")
    print(tabs["lines"].to_string(index=False))
    print("\nRatios target / reference on the single axes: r_R / r_c")
    print(tabs["ratios"].to_string(index=False))
    for t, tab in tabs["errors"].items():
        print(f"\n{t}: prediction error (%) of each rule, per pair (smaller is better)")
        print(tab.to_string(index=False))
    s = r["summary"]
    if len(s):
        print("\nAll combined axes together: mean prediction error (%) and number of (pair x combined axis) won")
        print(s[s["combined_axis"] == "all"][["rank", "rule_label", "n_pairs", "mean_error_pct", "max_error_pct", "n_wins"]]
              .round(1).rename(columns={"rule_label": "rule", "n_pairs": "n"}).to_string(index=False))
    print(f"\n-> {out}/line_combination_*.csv (lines, ratios, errors, predictions, summary)")
    return 0


def cmd_mean_lines(args) -> int:
    """Straight threshold line of each subject on each axis and the mean line of the subjects (arithmetic mean of the
    intercepts and slopes). Figures: all axes of one subject per figure, and all mean lines in one figure."""
    from .axes import subject_sort_key
    from .mean_lines import MEAN_EQUATIONS, complete_axes, mean_threshold_analysis
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    level = float((cfg.raw.get("lines", {}) or {}).get("level", 0.95))
    sessions = fit_all_sessions(res.pulses, level, with_ci=False)
    if args.subjects:
        sessions = sessions[sessions["subject"].isin(args.subjects)]
    axes = args.axes or complete_axes(sessions)
    r = mean_threshold_analysis(sessions, axes=axes, statuses=tuple(args.statuses), separated_value=args.separated_value,
                                pulses=res.pulses, level=level)              # lines fitted on the pulses
    out = cfg.ensure_output_dir()
    r["lines"].to_csv(out / "subject_threshold_lines.csv", index=False)
    r["mean"].to_csv(out / "mean_threshold_lines.csv", index=False)
    print(f"Axes: {', '.join(axes)} | lines fitted on the 0/1 pulses of every rise time | thresholds drawn (not "
          f"fitted): {', '.join(args.statuses)}"
          + (" (separated -> bracket midpoint)" if args.separated_value == "midpoint" else " (separated -> Firth G50)"))
    print("\nEquations")
    for name, eq in MEAN_EQUATIONS:
        print(f"  {name}: {eq}")
    print("\nLine of each subject x axis")
    print(r["lines"][["subject", "axis", "rise_times_us", "rheobase_mTm", "rheobase_lo", "rheobase_hi", "chronaxie_us",
                      "chronaxie_lo", "chronaxie_hi", "status"]].round(1).to_string(index=False))
    print("(rheobase_lo/hi, chronaxie_lo/hi: 95 % profile-likelihood interval; NaN = open on that side)")
    print("\nMean line of the subjects per axis")
    print(r["mean"].drop(columns=["intercept_mTm"]).round(3).to_string(index=False))
    if not args.no_figures:
        from .plots import plot_mean_lines_all_axes, plot_threshold_grid, plot_thresholds_all_axes
        from .hardware import limits
        hwkw = limits(cfg.raw)
        fig_dir = out / "figures"
        fig_dir.mkdir(exist_ok=True)
        from .hardware import x_axis_max
        x_max = float(args.x_max) if args.x_max is not None else x_axis_max(sessions["tau_us"])
        for s in sorted(sessions["subject"].unique(), key=subject_sort_key):
            plot_thresholds_all_axes(r["thresholds"][r["thresholds"]["subject"] == s],
                                     r["censored"][r["censored"]["subject"] == s], r["lines"][r["lines"]["subject"] == s],
                                     fig_dir / f"thresholds_{_safe(s)}.png", axes, title=f"{s}: threshold per axis",
                                     x_max=x_max, **hwkw)
        plot_mean_lines_all_axes(r["mean"], fig_dir / "thresholds_mean.png", axes,
                                 title=f"Mean threshold line of {sessions['subject'].nunique()} subjects", x_max=x_max, **hwkw)
        pul = res.pulses[res.pulses["axis"].isin(axes) & res.pulses["subject"].isin(sessions["subject"].unique())]
        for s in sorted(sessions["subject"].unique(), key=subject_sort_key):     # one panel per axis
            plot_threshold_grid(pul[pul["subject"] == s], r["thresholds"][r["thresholds"]["subject"] == s],
                                r["censored"][r["censored"]["subject"] == s], r["lines"][r["lines"]["subject"] == s],
                                fig_dir / f"thresholds_grid_{_safe(s)}.png", axes, x_max=x_max, **hwkw)
        plot_threshold_grid(pul, r["thresholds"], r["censored"], r["lines"], fig_dir / "thresholds_grid_mean.png", axes,
                            mean=r["mean"], x_max=x_max, **hwkw)
        print(f"\n-> {fig_dir}/thresholds_*.png")
    print(f"-> {out}/subject_threshold_lines.csv, mean_threshold_lines.csv")
    return 0


def _safe(name: str) -> str:
    s = str(name).replace("+", "p").replace("-", "m")      # X+Y+Z -> XpYpZ, X-Y-Z -> XmYmZ (no collisions)
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def cmd_plot(args) -> int:
    """Static figures: axis lines, individual 0/1 curves, per-subject lines."""
    from .lines import axis_lines, subject_lines
    from .plots import plot_axis_line, plot_subject_curves, plot_subject_lines
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    lc = cfg.raw.get("lines", {}) or {}
    n_boot = args.bootstrap if args.bootstrap is not None else int(lc.get("n_boot", 200))
    level = float(lc.get("level", 0.95))
    spec = _spec_from_args(cfg, args)
    fits = fit_all_axes(res.pulses, spec)
    sessions = fit_all_sessions(res.pulses, level)
    from .hardware import limits
    hwkw = limits(cfg.raw)
    fig_dir = cfg.ensure_output_dir() / "figures"
    fig_dir.mkdir(exist_ok=True)
    raw_cov = {k: v for k, v in dict(age=args.age, sex=args.sex, bmi=args.bmi).items() if v is not None}
    n = 0
    for axis, f in fits.items():
        d = res.pulses[res.pulses["axis"] == axis]
        r = axis_lines(d, f, raw_cov, n_boot=n_boot, seed=int(lc.get("seed", 0)), level=level)
        sa = sessions[sessions["axis"] == axis]
        plot_axis_line(d, r["curve"], r["params"], sa, fig_dir / f"axis_{_safe(axis)}_line.png", axis=axis,
                       **hwkw); n += 1
        sc, _ = subject_lines(d, f, level=level)
        plot_subject_lines(d, sc, fig_dir / f"axis_{_safe(axis)}_subject_lines.png", axis, **hwkw); n += 1
        for subj, ds in d.groupby("subject"):
            ss = sa[sa["subject"] == subj]
            plot_subject_curves(ds, ss, fig_dir / f"curves_{_safe(subj)}_{_safe(axis)}.png",
                                title=f"{subj} - axis {axis}: individual 0/1 curves", axis=axis, **hwkw); n += 1
    print(f"{n} figure(s) -> {fig_dir}")
    return 0


def cmd_validate(args) -> int:
    from .validation import run_all
    cfg = load_config(args.config)
    res, edge = run_all(n_rep=args.reps, n_rep_mixed=max(args.reps // 3, 20))
    out = cfg.ensure_output_dir()
    res.to_csv(out / "validation_results.csv", index=False)
    edge.to_csv(out / "validation_edge_cases.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(edge[["case", "crashed", "status"]].to_string(index=False))
    return 0


def cmd_run_all(args) -> int:
    """parse + fit + lines + subject-curves + plot in one go, with the model options of config.yaml
    (or the command-line overrides). Everything lands in the output folder."""
    cfg = load_config(args.config)
    base = dict(config=args.config, covariates=args.covariates, no_interactions=args.no_interactions,
                penalty=args.penalty, mixed=args.mixed, bootstrap=args.bootstrap, age=args.age, bmi=args.bmi,
                sex=args.sex, strict=False)
    ns = argparse.Namespace(**base)
    steps = [("parse", cmd_parse), ("fit", cmd_fit), ("lines", cmd_lines), ("subject-curves", cmd_subject_curves)]
    if not args.no_figures:
        steps.append(("plot", cmd_plot))
    for name, fn in steps:
        print(f"\n=== {name} ===")
        if fn(ns) != 0:
            print(f"stopped at step '{name}'")
            return 1
    print(f"\nAll outputs are in {cfg.output_dir}")
    return 0


def _external_sites(b: dict, wanted) -> list:
    """Sites of load_berkeley with data, restricted to `wanted` (names, any case) when given."""
    have = list(dict.fromkeys(b["sessions"]["site"])) if len(b["sessions"]) else []
    if wanted:
        w = {x.lower() for x in wanted}
        have = [h for h in have if h.lower() in w]
    return have


def cmd_berkeley(args) -> int:
    """Thresholds of the external sites (Berkeley, Erlangen, ...): data summary, quality checks, threshold line of each
    subject and mean line (same method as `mean-lines`), one site at a time. CSV files in <output_dir>/<site>/."""
    from .axes import axis_sort_key
    from .berkeley import berkeley_line_analysis, berkeley_summary, load_berkeley, select_berkeley_subjects
    from .config import PROJECT_DIR
    from .mean_lines import MEAN_EQUATIONS_THRESHOLDS as MEAN_EQUATIONS     # external sites: thresholds only
    cfg = load_config(args.config)
    b = load_berkeley(cfg.raw, PROJECT_DIR)
    sites = _external_sites(b, args.sites)
    if not sites:
        print("no external-site file found (berkeley.dir / external_sites in config.yaml, or --sites)"); return 1
    print("Equations")
    for name, eq in MEAN_EQUATIONS:
        print(f"  {name}: {eq}")
    for site in sites:
        ses = b["sessions"][b["sessions"]["site"] == site]
        raw, iss, opt = b["raw"][b["raw"]["site"] == site], b["issues"][b["issues"]["site"] == site], b["sites"][site]
        subs = select_berkeley_subjects(ses, args.sexes, (args.age_min, args.age_max))
        axes = args.axes or sorted(ses["axis"].unique(), key=axis_sort_key)       # shifted axes included
        r = berkeley_line_analysis(ses, axes, subs)
        out = cfg.ensure_output_dir() / site.lower()
        out.mkdir(exist_ok=True)
        summ = berkeley_summary(raw)
        for name, df in (("data_summary", summ), ("quality_checks", iss), ("sessions", ses),
                         ("subject_threshold_lines", r["lines"]), ("mean_threshold_lines", r["mean"])):
            df.to_csv(out / f"{site.lower()}_{name}.csv", index=False)
        print(f"\n==================== {site} ====================")
        print(f"{site}: {ses['subject'].nunique()} subject(s), {len(subs)} after the filters; "
              f"{(ses['status'] == 'ok').sum()} thresholds, {(ses['status'] == 'no_stimulation').sum()} No_PNS "
              f"(censored); {len(opt['exclude'])} excluded cell rule(s)")
        print("\nData per axis x rise time")
        print(summ.drop(columns=["site"]).round(1).to_string(index=False))
        print("\nQuality checks (nothing removed; use exclude in config.yaml)")
        print(iss.drop(columns=["site"]).round(1).to_string(index=False) if len(iss) else "  none")
        print("\nLine of each subject x axis")
        print(r["lines"][["subject", "axis", "rise_times_us", "rheobase_mTm", "slope_mTm_per_us", "chronaxie_us",
                          "status"]].round(3).to_string(index=False))
        print("\nMean line of the subjects per axis")
        print(r["mean"].drop(columns=["intercept_mTm", "subjects"]).round(3).to_string(index=False))
        print(f"\n-> {out}")
    return 0


def cmd_compare_berkeley(args) -> int:
    """Our thresholds and mean lines against each external site's (axes X, Y, Z), see berkeley_compare.py. CSV in
    <output_dir>/<site>/compare_*.csv."""
    from .berkeley import load_berkeley, select_berkeley_subjects
    from .berkeley_compare import EQUATIONS, compare_with_berkeley
    from .config import PROJECT_DIR
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    b = load_berkeley(cfg.raw, PROJECT_DIR)
    sites = _external_sites(b, args.sites)
    if not sites:
        print("no external-site data (berkeley.dir / external_sites in config.yaml, or --sites)"); return 1
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    ses = fit_all_sessions(res.pulses, float((cfg.raw.get("lines", {}) or {}).get("level", 0.95)), with_ci=False)
    ours = args.subjects or sorted(ses["subject"].unique())
    print("Equations (Berkeley = the external site named above each block)")
    for n, e in EQUATIONS:
        print(f"  {n}: {e}")
    for site in sites:
        bses = b["sessions"][b["sessions"]["site"] == site]
        bsub = select_berkeley_subjects(bses, args.sexes, (args.age_min, args.age_max))
        opt = b["sites"][site]
        axes = args.axes or list(dict.fromkeys(opt["axis_map"].values()))
        c = compare_with_berkeley(ses, bses, axes, ours, bsub, opt["compare_n_boot"], opt["compare_seed"])
        out = cfg.ensure_output_dir() / site.lower()
        out.mkdir(exist_ok=True)
        for k in ("points", "summary", "lines", "values"):
            c[k].to_csv(out / f"compare_{k}.csv", index=False)
        print(f"\n==================== {site} ====================")
        print(f"Our subjects: {', '.join(ours)} | {site} subjects: {len(bsub)} | bootstrap: {opt['compare_n_boot']} "
              f"replicates, seed {opt['compare_seed']} (columns berkeley_* = {site})")
        print(f"\nOur thresholds in the {site} distribution (same rise time)")
        print(c["summary"].round(3).to_string(index=False))
        print(f"\nMean lines ({site} 95 % bootstrap interval)")
        print(c["lines"].round(2).to_string(index=False))
        print("\nMean lines at our rise times")
        print(c["values"].round(2).to_string(index=False))
        print("\nEach of our thresholds")
        print(c["points"].round(1).to_string(index=False))
        print(f"\n-> {out}")
    return 0


def cmd_compare_variants(args) -> int:
    """Variant axes (parsing.axis_variants, e.g. "X shift_20mm") against their base axis. CSV + figure in
    <output_dir>/variants/."""
    import numpy as np
    from . import plots
    from .axis_variants import EQUATIONS, compare_variant, variant_pairs
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    pairs = variant_pairs(sorted(res.pulses["axis"].unique()))
    if not pairs:
        print("no variant axis (parsing.axis_variants in config.yaml)"); return 1
    ses = fit_all_sessions(res.pulses, float((cfg.raw.get("lines", {}) or {}).get("level", 0.95)), with_ci=False)
    out = cfg.ensure_output_dir() / "variants"
    out.mkdir(exist_ok=True)
    from .hardware import limits
    hw = limits(cfg.raw)
    print("Equations")
    for n, e in EQUATIONS:
        print(f"  {n}: {e}")
    for base, var in pairs:
        c = compare_variant(res.pulses, ses, base, var, args.subjects)
        m, tag = c["model"], var.replace(" ", "_").replace("+", "p")
        print(f"\n== {var} vs {base}: subjects {', '.join(m['subjects']) or 'none'}, {m['n_pulses']} pulses, status "
              f"{m['status']}")
        if np.isfinite(m["wald_chi2"]):
            print(f"   test of no effect: Wald chi2 = {m['wald_chi2']:.2f}, {m['df']} df, p = {m['p_value']:.4f}")
        print(c["thresholds"].round(2).to_string(index=False))
        print(m["effect"].round(2).to_string(index=False))
        print(m["lines"].round(2).to_string(index=False))
        c["thresholds"].to_csv(out / f"{tag}_thresholds.csv", index=False)
        m["effect"].to_csv(out / f"{tag}_effect.csv", index=False)
        m["lines"].to_csv(out / f"{tag}_lines.csv", index=False)
        plots.plot_variant(c, out / f"{tag}.png", **hw)
    print(f"\n-> {out}")
    return 0


def cmd_import_simulations(args) -> int:
    """MATLAB figures of simulated thresholds -> one CSV read by the GUI (simulations.file) + a summary."""
    from pathlib import Path
    from .config import PROJECT_DIR
    from .simulations import import_simulations, simulation_options, simulation_summary
    cfg = load_config(args.config)
    opt = simulation_options(cfg.raw, PROJECT_DIR)
    sources = [Path(s) for s in args.sources] if args.sources else opt["sources"]
    unit = args.tau_unit or opt["tau_unit"]
    if not sources:
        print("no source folder: set simulations.sources in config.local.yaml or pass --sources"); return 1
    missing = [str(s) for s in sources if not Path(s).is_dir()]
    if missing:
        print("source folder(s) not found: " + ", ".join(missing)); return 1
    sim = import_simulations(sources, unit, opt["amplitude"])
    if sim.empty:
        print("no <model>_<axes>_axis.fig file and no Thresholds_<AXIS>_axis_<model> folder found in the source "
              "folders"); return 1
    out = Path(args.out) if args.out else opt["file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    sim.to_csv(out, index=False)
    summ = simulation_summary(sim)
    summ.to_csv(out.with_name("simulation_summary.csv"), index=False)
    print(f"{sim['model'].nunique()} model(s), {sim.groupby(['model', 'axis']).ngroups} model x axis, "
          f"{sim.groupby(['model', 'axis', 'line']).ngroups} lines (rise time unit in the figures: {unit}; "
          f"amplitude in the figures: {opt['amplitude']}"
          + (", converted to the gradient norm: x sqrt(number of axes)" if opt["amplitude"] == "per_channel" else "")
          + "; .mat files, when present, give the rise time in s and the threshold in T/m"
          + ")")
    print("\nLowest simulated threshold (mT/m, gradient norm) at both ends of the simulated rise times, "
          "and the nerve segment")
    print(summ.round(2).to_string(index=False))
    print(f"\n-> {out}\n-> {out.with_name('simulation_summary.csv')}")
    return 0


def cmd_bundle(args) -> int:
    """Self-contained folder (code, data, simulations, config, launchers) to run the GUI elsewhere."""
    from .bundle import make_bundle
    from .config import PROJECT_DIR
    cfg = load_config(args.config)
    try:
        r = make_bundle(cfg, PROJECT_DIR, args.dest, overwrite=args.overwrite, include_fig=not args.no_fig)
    except (FileExistsError, ValueError) as e:
        print(e); return 1
    print(f"-> {r['dest']}")
    print(f"   {r['n_files']} session files of {len(r['subjects'])} subject(s), {r['n_sim_rows']} simulation rows, "
          f"{r['n_fig_sources']} simulation source folder(s), {len(r['berkeley_files'])} Berkeley file(s)")
    print("   First time: setup_env.bat; then run_gui.bat (see README_GUI.txt). Contains participant data: do not share.")
    return 0


def cmd_gui(args) -> int:
    """Interactive explorer (Dash). Open the printed address in a browser."""
    from .gui.app import create_app
    cfg = load_config(args.config)
    g = cfg.raw.get("gui", {}) or {}
    host, port = args.host or g.get("host", "127.0.0.1"), int(args.port or g.get("port", 8050))
    app = create_app(cfg)
    print(f"PNS GLM explorer: http://{host}:{port}  (Ctrl+C to stop)")
    app.run(host=host, port=port, debug=args.debug)
    return 0


def cmd_check_private(args):
    from .privacy import main as check_main
    return check_main(args.mode)


def cmd_slides(args):
    from .slides import build_deck
    try:
        out = build_deck(args.outline, args.out)
    except PermissionError as e:
        print(f"cannot write {e.filename}: close it in PowerPoint, then run the command again")
        return 1
    print(f"-> {out}")
    if args.open and hasattr(os, "startfile"):
        os.startfile(out)                              # Windows: opens it in PowerPoint
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pns_glm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse", help="read all sessions, write the tidy pulse table and the quality report")
    p.add_argument("--config", default=None, help="path to config.yaml (default: project config.yaml)")
    p.add_argument("--strict", action="store_true", help="exit with code 1 if there is any ERROR")
    p.set_defaults(func=cmd_parse)
    f = sub.add_parser("fit", help="fit the model on every axis and write model_summary.csv / model_parameters.csv")
    f.add_argument("--config", default=None)
    f.add_argument("--covariates", nargs="*", choices=["age", "sex", "bmi"], default=None,
                   help="override config (give none to disable all covariates)")
    f.add_argument("--no-interactions", action="store_true", help="no covariate x tau terms")
    f.add_argument("--penalty", choices=["firth", "auto", "none"], default=None)
    f.add_argument("--mixed", action="store_true", help="random intercept per subject")
    f.set_defaults(func=cmd_fit)
    l = sub.add_parser("lines", help="threshold lines G50(tau): population + per subject, bootstrap intervals")
    l.add_argument("--config", default=None)
    l.add_argument("--covariates", nargs="*", choices=["age", "sex", "bmi"], default=None)
    l.add_argument("--no-interactions", action="store_true")
    l.add_argument("--penalty", choices=["firth", "auto", "none"], default=None)
    l.add_argument("--mixed", action="store_true")
    l.add_argument("--bootstrap", type=int, default=None, help="subject-level bootstrap replicates (0 = none)")
    l.add_argument("--age", type=float, default=None, help="age (years) at which the population line is drawn")
    l.add_argument("--bmi", type=float, default=None)
    l.add_argument("--sex", choices=["F", "M"], default=None)
    l.set_defaults(func=cmd_lines)
    pl = sub.add_parser("plot", help="static figures of the lines and of the individual curves")
    pl.add_argument("--config", default=None)
    pl.add_argument("--covariates", nargs="*", choices=["age", "sex", "bmi"], default=None)
    pl.add_argument("--no-interactions", action="store_true")
    pl.add_argument("--penalty", choices=["firth", "auto", "none"], default=None)
    pl.add_argument("--mixed", action="store_true")
    pl.add_argument("--bootstrap", type=int, default=None)
    pl.add_argument("--age", type=float, default=None)
    pl.add_argument("--bmi", type=float, default=None)
    pl.add_argument("--sex", choices=["F", "M"], default=None)
    pl.set_defaults(func=cmd_plot)
    c = sub.add_parser("subject-curves", help="individual psychometric curve per subject x axis x rise time")
    c.add_argument("--config", default=None)
    c.set_defaults(func=cmd_subject_curves)
    v = sub.add_parser("validate", help="Monte-Carlo validation on synthetic data with known parameters")
    v.add_argument("--config", default=None)
    v.add_argument("--reps", type=int, default=150)
    v.set_defaults(func=cmd_validate)
    a = sub.add_parser("run-all", help="parse, fit, lines, subject curves and figures in one command")
    a.add_argument("--config", default=None)
    a.add_argument("--covariates", nargs="*", choices=["age", "sex", "bmi"], default=None)
    a.add_argument("--no-interactions", action="store_true")
    a.add_argument("--penalty", choices=["firth", "auto", "none"], default=None)
    a.add_argument("--mixed", action="store_true")
    a.add_argument("--bootstrap", type=int, default=None)
    a.add_argument("--age", type=float, default=None)
    a.add_argument("--bmi", type=float, default=None)
    a.add_argument("--sex", choices=["F", "M"], default=None)
    a.add_argument("--no-figures", action="store_true", help="skip the static figures")
    a.set_defaults(func=cmd_run_all)
    lc = sub.add_parser("line-combination",
                        help="line combination between subjects: rheobase and chronaxie ratios predict a combined axis")
    lc.add_argument("--config", default=None)
    lc.add_argument("--reference", default=None,
                    help="'each' (every subject in turn) or a subject name (default: line_combination.reference)")
    lc.add_argument("--statuses", nargs="+", default=None, help="session statuses used (default: line_combination.statuses)")
    lc.add_argument("--separated-value", choices=["midpoint", "g50"], default=None,
                    help="threshold of a separated session (default: line_combination.separated_value)")
    lc.set_defaults(func=cmd_line_combination)
    ml = sub.add_parser("mean-lines", help="threshold line of each subject on each axis and the mean line of the subjects")
    ml.add_argument("--config", default=None)
    ml.add_argument("--axes", nargs="+", default=None,
                    help="axes (default: axes measured at every rise time by every subject)")
    ml.add_argument("--subjects", nargs="+", default=None, help="subjects to use (default: all)")
    ml.add_argument("--statuses", nargs="+", default=["ok", "separated"], help="session statuses used as thresholds")
    ml.add_argument("--separated-value", choices=["midpoint", "g50"], default="midpoint",
                    help="threshold of a separated session")
    ml.add_argument("--x-max", type=float, default=None,
                    help="right end of the rise-time axis of the figures (us); default: config.yaml display")
    ml.add_argument("--no-figures", action="store_true", help="skip the figures")
    ml.set_defaults(func=cmd_mean_lines)
    bk = sub.add_parser("berkeley", help="external sites (Berkeley, Erlangen, ...): checks, subject lines and mean "
                                         "line (as mean-lines)")
    bk.add_argument("--config", default=None)
    bk.add_argument("--sites", nargs="+", default=None, help="external sites (default: every site with data)")
    bk.add_argument("--axes", nargs="+", default=None, help="default: every axis of the site, shifted ones included")
    bk.add_argument("--sexes", nargs="+", default=None, help="F and/or M (default: both)")
    bk.add_argument("--age-min", type=float, default=0.0)
    bk.add_argument("--age-max", type=float, default=200.0)
    bk.set_defaults(func=cmd_berkeley)
    cb = sub.add_parser("compare-berkeley", help="our thresholds and mean lines against each external site's (X, Y, Z)")
    cb.add_argument("--config", default=None)
    cb.add_argument("--sites", nargs="+", default=None, help="external sites (default: every site with data)")
    cb.add_argument("--axes", nargs="+", default=None, help="default: the axes of config.yaml berkeley.axis_map")
    cb.add_argument("--subjects", nargs="+", default=None, help="our subjects (default: all)")
    cb.add_argument("--sexes", nargs="+", default=None, help="external subjects: F and/or M (default: both)")
    cb.add_argument("--age-min", type=float, default=0.0)
    cb.add_argument("--age-max", type=float, default=200.0)
    cb.set_defaults(func=cmd_compare_berkeley)
    cv = sub.add_parser("compare-variants", help="variant axes (e.g. X shift_20mm) against their base axis")
    cv.add_argument("--config", default=None)
    cv.add_argument("--subjects", nargs="+", default=None)
    cv.set_defaults(func=cmd_compare_variants)
    si = sub.add_parser("import-simulations", help="MATLAB .fig of simulated thresholds -> CSV used by the GUI")
    si.add_argument("--config", default=None)
    si.add_argument("--sources", nargs="+", default=None, help="folders of <model>_<axes>_axis.fig, Thresholds_<AXIS>_axis_<model> folders or folders "
                         "holding them (default: simulations.sources)")
    si.add_argument("--tau-unit", choices=["ms", "us", "s"], default=None, help="unit of the rise time in the figures")
    si.add_argument("--out", default=None, help="CSV to write (default: simulations.file)")
    si.set_defaults(func=cmd_import_simulations)
    b = sub.add_parser("bundle", help="self-contained folder (code, data, simulations, launchers) to run the GUI")
    b.add_argument("dest", help="folder to create (outside the project)")
    b.add_argument("--config", default=None)
    b.add_argument("--overwrite", action="store_true", help="replace the folder if it exists")
    b.add_argument("--no-fig", action="store_true", help="do not copy the source .fig files of the simulations")
    b.set_defaults(func=cmd_bundle)
    cp = sub.add_parser("check-private", help="block participant data in commits / pushes (git hooks in .githooks/)")
    g_ = cp.add_mutually_exclusive_group()
    g_.add_argument("--staged", dest="mode", action="store_const", const="staged", help="staged files (pre-commit)")
    g_.add_argument("--push", dest="mode", action="store_const", const="push", help="commits not on the remote")
    g_.add_argument("--all", dest="mode", action="store_const", const="all", help="every tracked file (default)")
    cp.set_defaults(func=cmd_check_private, mode="all")
    sd = sub.add_parser("slides", help="PowerPoint deck from a YAML outline (text + figures, see pns_glm/slides.py)")
    sd.add_argument("outline", nargs="?", default="slides.local.yaml", help="outline file (default: slides.local.yaml)")
    sd.add_argument("--out", default=None, help="pptx to write (default: deck.output of the outline)")
    sd.add_argument("--open", action="store_true", help="open the deck when it is written")
    sd.set_defaults(func=cmd_slides)
    g = sub.add_parser("gui", help="interactive explorer (browser)")
    g.add_argument("--config", default=None)
    g.add_argument("--host", default=None)
    g.add_argument("--port", type=int, default=None)
    g.add_argument("--debug", action="store_true", help="Dash debug mode (auto-reload)")
    g.set_defaults(func=cmd_gui)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
