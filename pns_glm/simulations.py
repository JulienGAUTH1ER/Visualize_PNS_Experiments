"""Simulated PNS thresholds (body-model simulations), to compare with the measured thresholds.

Input: MATLAB figures `<model>_<axes>_axis.fig` (e.g. MZygote_xy_axis.fig -> model MZygote, axis X+Y), one per gradient
axis. Each figure holds one straight threshold line per nerve segment (DisplayName such as
"R_Facial_Nerve (G492) (cluster 2)"), y = threshold in mT/m, x = rise time in `tau_unit` (ms by default:
0.05 -> 50 us).

`import_simulations` turns the figures into one tidy table (one row per point of each line), written as CSV by the command
`import-simulations` so that the GUI never needs the .fig files. The value compared with the measurements is the
LOWEST simulated threshold over all the nerve segments at each rise time (the first segment to be stimulated):

    G_sim(tau) = min over segments k of G_k(tau)

Every line is a straight segment, so G_sim is piecewise linear (lower envelope); it is evaluated on a grid of rise times
inside the simulated range (never extrapolated).

Gradient amplitude convention. The simulation drives every coil of a combined axis with the weight 1
(axes_weights = [1 1 0] for X+Y, [1 1 1] for X+Y+Z, stored in the .mat files next to the figures), so its threshold is
the amplitude PER CHANNEL. The measurements give the NORM of the gradient vector. With `amplitude: per_channel`
(default) the import converts to the norm:

    G_mTm = sqrt(n_axes) * G_channel_mTm      (x1 single axis, x sqrt(2) two axes, x sqrt(3) three axes)

and keeps the figure's value in G_channel_mTm. With `amplitude: norm` nothing is converted.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .axes import axis_sort_key

SIM_COLUMNS = ["model", "axis", "source_file", "line", "name", "nerve", "cluster", "point", "tau_us", "G_mTm",
               "G_channel_mTm"]
MIN_COLUMNS = ["model", "axis", "tau_us", "G_min_mTm", "lowest_line", "lowest_name"]
TAU_FACTOR = {"ms": 1000.0, "us": 1.0, "s": 1e6}
AMPLITUDES = ("per_channel", "norm")
_FILE = re.compile(r"^(?P<model>.+?)_(?P<axes>[xyz]+)_axis$", re.IGNORECASE)


def simulation_options(raw: dict | None, project_dir: Path | None = None) -> dict:
    """`simulations:` section of config.yaml: file (CSV, relative to the project folder), sources (folders of .fig),
    tau_unit (ms | us | s), amplitude (per_channel | norm: what the figures' thresholds are)."""
    s = dict((raw or {}).get("simulations", {}) or {})
    f = Path(s.get("file") or "simulations/simulation_lines.csv")
    if not f.is_absolute() and project_dir is not None:
        f = Path(project_dir) / f
    unit = str(s.get("tau_unit", "ms")).lower()
    if unit not in TAU_FACTOR:
        raise ValueError(f"simulations.tau_unit must be one of {list(TAU_FACTOR)}, got {unit!r}")
    amp = str(s.get("amplitude", "per_channel")).lower()
    if amp not in AMPLITUDES:
        raise ValueError(f"simulations.amplitude must be one of {list(AMPLITUDES)}, got {amp!r}")
    src = [Path(p) for p in (s.get("sources") or [])]
    if project_dir is not None:                                   # relative folders -> next to the project
        src = [p if p.is_absolute() else Path(project_dir) / p for p in src]
    ssm = {str(k).upper(): str(v) for k, v in (s.get("same_sex_models") or {"M": "MZygote", "F": "FZygote"}).items()}
    return dict(file=f, sources=src, tau_unit=unit, amplitude=amp, same_sex_models=ssm,
                scale_n_boot=int(s.get("scale_n_boot", 2000)), scale_seed=int(s.get("scale_seed", 0)),
                scale_n_boot_censored=int(s.get("scale_n_boot_censored", 500)))


def norm_factor(axis: str, amplitude: str = "per_channel") -> float:
    """Factor turning the simulated threshold into the norm of the gradient vector: sqrt(number of axes) for a
    per-channel amplitude (weights 1 on every coil), 1 if the figures already give the norm."""
    return float(np.sqrt(axis.count("+") + 1)) if amplitude == "per_channel" else 1.0


def parse_file_name(stem: str):
    """'MZygote_xy_axis' -> ('MZygote', 'X+Y'); None if the name does not follow <model>_<axes>_axis."""
    m = _FILE.match(stem)
    if not m:
        return None
    return m["model"], "+".join(m["axes"].upper())


def parse_line_name(name: str) -> tuple:
    """'R_Facial_Nerve (G492) (cluster 2)' -> ('R_Facial_Nerve', 2). Missing parts -> (name, NaN)."""
    c = re.search(r"\(cluster\s*(\d+)\)", name)
    nerve = re.sub(r"\s*\((G\d+|cluster\s*\d+)\)", "", name).strip()
    return nerve, (int(c.group(1)) if c else np.nan)


def read_simulation_figure(path, tau_unit="ms", amplitude="per_channel") -> pd.DataFrame:
    """One .fig -> tidy rows (SIM_COLUMNS); G_mTm = norm_factor(axis, amplitude) * value of the figure."""
    from .matlab_fig import read_fig_lines
    p = Path(path)
    mm = parse_file_name(p.stem)
    if mm is None:
        raise ValueError(f"{p.name}: expected a name like <model>_<axes>_axis.fig (e.g. MZygote_xy_axis.fig)")
    model, axis = mm
    k = norm_factor(axis, amplitude)
    rows = []
    for i, ln in enumerate(read_fig_lines(p)["lines"], start=1):
        nerve, cluster = parse_line_name(ln["name"])
        for j, (x, y) in enumerate(zip(ln["x"], ln["y"]), start=1):
            rows.append(dict(model=model, axis=axis, source_file=p.name, line=i, name=ln["name"], nerve=nerve,
                             cluster=cluster, point=j, tau_us=float(x) * TAU_FACTOR[tau_unit], G_mTm=k * float(y),
                             G_channel_mTm=float(y)))
    return pd.DataFrame(rows, columns=SIM_COLUMNS)


def import_simulations(sources, tau_unit="ms", amplitude="per_channel") -> pd.DataFrame:
    """Every <model>_<axes>_axis.fig of the source folders -> one table. Files with another name are skipped."""
    parts = []
    for d in sources:
        for f in sorted(Path(d).glob("*.fig")):
            if parse_file_name(f.stem) is not None:
                parts.append(read_simulation_figure(f, tau_unit, amplitude))
    if not parts:
        return pd.DataFrame(columns=SIM_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def load_simulations(path) -> pd.DataFrame:
    """The CSV written by `import-simulations` (empty table if the file does not exist)."""
    p = Path(path)
    if not p.is_file():
        return pd.DataFrame(columns=SIM_COLUMNS)
    return pd.read_csv(p)


def simulation_min(sim: pd.DataFrame, model: str, axis: str, n_grid: int = 141) -> pd.DataFrame:
    """Lowest simulated threshold over all the lines of (model, axis), on a grid of rise times inside the simulated range
    (common range of the lines). Columns MIN_COLUMNS; empty if there is no simulation for this model and axis."""
    s = sim[(sim["model"] == model) & (sim["axis"] == axis)]
    if s.empty:
        return pd.DataFrame(columns=MIN_COLUMNS)
    lines = [g.sort_values("tau_us") for _, g in s.groupby("line")]
    lo = max(g["tau_us"].min() for g in lines)
    hi = min(g["tau_us"].max() for g in lines)
    if not hi >= lo:
        return pd.DataFrame(columns=MIN_COLUMNS)
    tau = np.linspace(lo, hi, n_grid) if hi > lo else np.array([lo])
    vals = np.vstack([np.interp(tau, g["tau_us"].to_numpy(float), g["G_mTm"].to_numpy(float)) for g in lines])
    k = vals.argmin(0)
    ids = [int(g["line"].iloc[0]) for g in lines]
    nm = [str(g["name"].iloc[0]) for g in lines]
    return pd.DataFrame(dict(model=model, axis=axis, tau_us=tau, G_min_mTm=vals[k, np.arange(len(tau))],
                             lowest_line=[ids[i] for i in k], lowest_name=[nm[i] for i in k]), columns=MIN_COLUMNS)


def simulation_mean(sim: pd.DataFrame, axis: str, models=None, n_grid: int = 141) -> pd.DataFrame:
    """Arithmetic mean over body models of their lowest simulated thresholds on `axis`, at each rise time:
        G_mean(tau) = mean over models m of G_sim,m(tau)
    on the rise times simulated by EVERY model (common range). `models` default: every model of `sim`. Empty if one of
    the models has no simulation of this axis or there is no common range. Columns: axis, tau_us, G_mean_mTm, n_models,
    models."""
    cols = ["axis", "tau_us", "G_mean_mTm", "n_models", "models"]
    models = sorted(sim["model"].unique()) if models is None else list(models)
    mins = [simulation_min(sim, m, axis) for m in models]
    if not models or any(d.empty for d in mins):
        return pd.DataFrame(columns=cols)
    lo, hi = max(d["tau_us"].min() for d in mins), min(d["tau_us"].max() for d in mins)
    if not hi >= lo:
        return pd.DataFrame(columns=cols)
    tau = np.linspace(lo, hi, n_grid) if hi > lo else np.array([lo])
    vals = np.vstack([np.interp(tau, d["tau_us"].to_numpy(float), d["G_min_mTm"].to_numpy(float)) for d in mins])
    return pd.DataFrame(dict(axis=axis, tau_us=tau, G_mean_mTm=vals.mean(0), n_models=len(models),
                             models=" ".join(models)), columns=cols)


def simulation_summary(sim: pd.DataFrame) -> pd.DataFrame:
    """Per model x axis: number of lines, simulated rise times, lowest threshold at the two ends and its segment."""
    rows = []
    for (m, a), _ in sim.groupby(["model", "axis"]):
        mn = simulation_min(sim, m, a)
        if mn.empty:
            continue
        f, l = mn.iloc[0], mn.iloc[-1]
        rows.append(dict(model=m, axis=a, n_lines=int(sim[(sim["model"] == m) & (sim["axis"] == a)]["line"].nunique()),
                         tau_min_us=f["tau_us"], tau_max_us=l["tau_us"], G_min_at_tau_min=f["G_min_mTm"],
                         lowest_at_tau_min=f["lowest_name"], G_min_at_tau_max=l["G_min_mTm"],
                         lowest_at_tau_max=l["lowest_name"]))
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["model", "axis"], key=lambda c: c.map(axis_sort_key) if c.name == "axis" else c)
    return out.reset_index(drop=True)
