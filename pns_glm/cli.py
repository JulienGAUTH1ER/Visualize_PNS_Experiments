"""Command line: python -m pns_glm.cli parse [--config config.yaml]"""
from __future__ import annotations

import argparse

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


def cmd_scaling(args) -> int:
    """Axis scaling between subjects: predict a combined axis of a target subject from a reference subject."""
    from .scaling import readable_tables, scaling_analysis, scaling_options, scaling_uncertainty, with_intervals
    from .subject_curves import fit_all_sessions
    cfg = load_config(args.config)
    opt = scaling_options(cfg.raw)
    if args.reference:
        opt["reference"] = args.reference
    if args.statuses:
        opt["statuses"] = tuple(args.statuses)
    if args.separated_value:
        opt["separated_value"] = args.separated_value
    if args.no_interpolate:
        opt["interpolate"] = False
    res = load_dataset(cfg)
    if res.pulses.empty:
        print("no pulse found"); return 1
    lc = cfg.raw.get("lines", {}) or {}
    level = float(lc.get("level", 0.95))
    n_boot = int(args.bootstrap if args.bootstrap is not None else lc.get("n_boot", 200))
    # the bootstrap needs the interval of each individual G50 (slower); the G50 and brackets themselves are identical
    sessions = fit_all_sessions(res.pulses, level, with_ci=n_boot > 0)
    r = scaling_analysis(sessions, opt)
    out = cfg.ensure_output_dir()
    if n_boot > 0 and r["pairs"]:
        unc = scaling_uncertainty(r, n_boot=n_boot, seed=int(lc.get("seed", 0)), level=level)
        r = with_intervals(r, unc)
    r["factors"].to_csv(out / "scaling_single_axis_factors.csv", index=False)
    r["errors"].to_csv(out / "scaling_rule_errors.csv", index=False)
    r["predictions"].to_csv(out / "scaling_predictions.csv", index=False)
    r["summary"].to_csv(out / "scaling_rule_summary.csv", index=False)
    r["unusable"].to_csv(out / "scaling_unusable_sessions.csv", index=False)
    print(f"Reference: {'each subject in turn' if opt['reference'] == 'each' else opt['reference']} | sessions used: "
          f"{', '.join(opt['statuses'])}" + (f" (separated -> {'Firth G50' if opt['separated_value'] == 'g50' else 'bracket midpoint'})"
                                              if "separated" in opt["statuses"] else "")
          + f" | reference: {'straight line through its points' if opt['interpolate'] else 'measured values at the same rise times'}")
    if not r["pairs"]:
        print("No (reference, target) pair: check scaling.reference and that at least two subjects have data."); return 1
    if r.get("bootstrap"):
        print(f"Uncertainty: {int(100 * level)}% intervals in brackets, from {n_boot} measurement-bootstrap draws "
              "(each session threshold redrawn within its own uncertainty). The main values are computed without bootstrap.")
    if len(r["unusable"]):
        print(f"{int(r['unusable']['n_sessions'].sum())} session(s) left out (no usable threshold): "
              f"see scaling_unusable_sessions.csv")
    tabs = readable_tables(r)
    print("\nScale factor of each single axis = target threshold / reference threshold "
          "(geometric mean over the common rise times; number of rise times in brackets)")
    print(tabs["factors"].to_string(index=False))
    for t, tab in tabs["errors"].items():
        print(f"\n{t}: prediction error (%) of each rule, per pair (smaller is better)")
        print(tab.to_string(index=False))
    s = r["summary"]
    if len(s):
        print("\nAll combined axes together: mean prediction error (%) and number of (pair x combined axis) won")
        cols = ["rank", "rule_label", "n_pairs", "mean_error_pct"] +             [c for c in ("mean_error_lo", "mean_error_hi") if c in s.columns] + ["max_error_pct", "n_wins"]
        print(s[s["combined_axis"] == "all"][cols].round(1).rename(columns={"rule_label": "rule", "n_pairs": "n"})
              .to_string(index=False))
    print(f"\n-> {out}/scaling_*.csv (single_axis_factors, rule_errors, predictions, rule_summary, unusable_sessions)")
    if not args.no_figures:
        from . import plots
        fd = out / "figures"
        fd.mkdir(exist_ok=True)
        for old in fd.glob("scaling_*.png"):          # figures of pairs that no longer exist must not linger
            old.unlink()
        hw = cfg.raw.get("hardware", {}) or {}
        hwk = dict(g_max=float(hw.get("max_gradient_mTm", 200.0)), slew_max=float(hw.get("max_slew_Tm_s", 900.0)))
        for ref, tgt in r["pairs"]:
            plots.plot_scaling_pair(r, (ref, tgt), opt["rules_shown"], fd / f"scaling_{_safe(ref)}_to_{_safe(tgt)}.png", **hwk)
        plots.plot_scaling_errors(r, fd / "scaling_rule_errors.png")
        plots.plot_scaling_factors(r, fd / "scaling_single_axis_factors.png")
        print(f"-> {fd}/scaling_*.png (one figure per pair, rule errors, single-axis factors)")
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
    hw = cfg.raw.get("hardware", {}) or {}
    hwkw = dict(g_max=float(hw.get("max_gradient_mTm", 200.0)), slew_max=float(hw.get("max_slew_Tm_s", 900.0)))
    fig_dir = cfg.ensure_output_dir() / "figures"
    fig_dir.mkdir(exist_ok=True)
    raw_cov = {k: v for k, v in dict(age=args.age, sex=args.sex, bmi=args.bmi).items() if v is not None}
    n = 0
    for axis, f in fits.items():
        d = res.pulses[res.pulses["axis"] == axis]
        r = axis_lines(d, f, raw_cov, n_boot=n_boot, seed=int(lc.get("seed", 0)), level=level)
        sa = sessions[sessions["axis"] == axis]
        plot_axis_line(d, r["curve"], r["params"], sa, fig_dir / f"axis_{_safe(axis)}_line.png", **hwkw); n += 1
        sc, _ = subject_lines(d, f, level=level)
        plot_subject_lines(d, sc, fig_dir / f"axis_{_safe(axis)}_subject_lines.png", axis, **hwkw); n += 1
        for subj, ds in d.groupby("subject"):
            ss = sa[sa["subject"] == subj]
            plot_subject_curves(ds, ss, fig_dir / f"curves_{_safe(subj)}_{_safe(axis)}.png",
                                title=f"{subj} - axis {axis}: individual 0/1 curves", **hwkw); n += 1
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
    s = sub.add_parser("scaling", help="axis scaling between subjects: predict a combined axis from a reference subject")
    s.add_argument("--config", default=None)
    s.add_argument("--reference", default=None, help="'each' (every subject in turn) or a subject name (default: scaling.reference)")
    s.add_argument("--statuses", nargs="+", default=None, help="session statuses used (default: scaling.statuses)")
    s.add_argument("--separated-value", choices=["midpoint", "g50"], default=None,
                   help="threshold of a separated session (default: scaling.separated_value)")
    s.add_argument("--no-interpolate", action="store_true", help="use only rise times measured on both subjects (no straight line for the reference)")
    s.add_argument("--no-figures", action="store_true", help="skip the static figures")
    s.add_argument("--bootstrap", type=int, default=None,
                   help="measurement-bootstrap draws for the intervals (default: lines.n_boot; 0 = no interval)")
    s.set_defaults(func=cmd_scaling)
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
