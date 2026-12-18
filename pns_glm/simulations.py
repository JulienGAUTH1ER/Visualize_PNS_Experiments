"""Simulated PNS thresholds (body-model simulations), to compare with the measured thresholds.

Two input layouts are read (a source folder may hold either, or both):

* Per-axis figures `<model>_<axes>_axis.fig` (e.g. MZygote_xy_axis.fig -> model MZygote, axis X+Y), one per gradient
  axis. Each figure holds one straight threshold line per nerve segment (DisplayName such as
  "R_Facial_Nerve (G492) (cluster 2)"), y = threshold in mT/m, x = rise time in `tau_unit` (ms by default:
  0.05 -> 50 us).
* Per-sensor folders `Thresholds_<AXIS>_axis_<model>` written by the MATLAB pipeline (influence_of_one_parameter.m),
  e.g. Thresholds_XZ_axis_MZygote (axis X+Z) or Thresholds_X-Z_axis_FZygote (axis X-Z): one file per nerve segment,
  `<model>_<exp>_axis_<label>.fig` and, when present, the matching `.mat` (struct `data`: t_rise in s, AP_thresh in
  T/m per channel, axes_weights, label, sensor_rank). The `.mat` is read when it exists (exact values, no unit to
  guess), otherwise the `.fig` (same convention as above). The model and the axis come from the folder name. A source
  folder may be such a folder itself or contain them (e.g. the folder `Simulations` holding every
  `Thresholds_*` folder); other sub-folders are ignored.

A (model, axis) found in several places is imported once (first source wins; the others are reported in a warning).

`import_simulations` turns the figures into one tidy table (one row per point of each line), written as CSV by the command
`import-simulations` so that the GUI never needs the .fig files. The value compared with the measurements is the
LOWEST simulated threshold over all the nerve segments at each rise time (the first segment to be stimulated):

    G_sim(tau) = min over segments k of G_k(tau)

Every line is a straight segment, so G_sim is piecewise linear (lower envelope); it is evaluated on a grid of rise times
inside the simulated range (never extrapolated).

Gradient amplitude convention. The simulation drives every coil of a combined axis with the weight 1
(axes_weights = [1 1 0] for X+Y, [1 0 -1] for X-Z, [1 1 1] for X+Y+Z, stored in the .mat files next to the figures),
so its threshold is the amplitude PER CHANNEL. The measurements give the NORM of the gradient vector. With
`amplitude: per_channel` (default) the import converts to the norm:

    G_mTm = sqrt(n_axes) * G_channel_mTm      (x1 single axis, x sqrt(2) two axes, x sqrt(3) three axes, whatever
                                               the signs; = |axes_weights| * G_channel_mTm in general)

and keeps the figure's value in G_channel_mTm. With `amplitude: norm` nothing is converted.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .axes import axis_name, axis_sort_key, components

SIM_COLUMNS = ["model", "axis", "source_file", "line", "name", "nerve", "cluster", "point", "tau_us", "G_mTm",
               "G_channel_mTm"]
MIN_COLUMNS = ["model", "axis", "tau_us", "G_min_mTm", "lowest_line", "lowest_name"]
TAU_FACTOR = {"ms": 1000.0, "us": 1.0, "s": 1e6}
AMPLITUDES = ("per_channel", "norm")
_FILE = re.compile(r"^(?P<model>.+?)_(?P<axes>[xyz]+)_axis$", re.IGNORECASE)
_FOLDER = re.compile(r"^Thresholds_(?P<axes>[-+0-9.XYZ]+)_axis_(?P<model>.+)$", re.IGNORECASE)
_AXIS_TOKEN = re.compile(r"([+-]?)(\d*\.?\d*)([XYZ])", re.IGNORECASE)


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
    ssm = {str(k).upper(): str(v) for k, v in (s.get("same_sex_models") or {}).items()}
    return dict(file=f, sources=src, tau_unit=unit, amplitude=amp, same_sex_models=ssm,
                scale_n_boot=int(s.get("scale_n_boot", 2000)), scale_seed=int(s.get("scale_seed", 0)),
                scale_n_boot_censored=int(s.get("scale_n_boot_censored", 500)))


def norm_factor(axis: str, amplitude: str = "per_channel") -> float:
    """Factor turning the simulated threshold into the norm of the gradient vector: sqrt(number of axes) for a
    per-channel amplitude (weights 1 on every coil), 1 if the figures already give the norm."""
    return float(np.sqrt(len(components(axis)))) if amplitude == "per_channel" else 1.0


def parse_file_name(stem: str):
    """'MZygote_xy_axis' -> ('MZygote', 'X+Y'); None if the name does not follow <model>_<axes>_axis."""
    m = _FILE.match(stem)
    if not m:
        return None
    return m["model"], "+".join(m["axes"].upper())


def folder_weights(token: str):
    """Axis part of a Thresholds_<AXIS>_axis_<model> folder -> coil weights: 'XZ' -> [1,0,1], 'X-Z' -> [1,0,-1],
    '-X' -> [-1,0,0], '2XY' -> [2,1,0]. None if the token is not a sequence of (sign)(weight)(X|Y|Z)."""
    toks = _AXIS_TOKEN.findall(token)
    if not toks or "".join(a + b + c for a, b, c in toks).upper() != token.upper():
        return None
    w = np.zeros(3)
    for sign, mag, name in toks:
        k = "XYZ".index(name.upper())
        if w[k] != 0:
            return None
        w[k] = (float(mag) if mag else 1.0) * (-1.0 if sign == "-" else 1.0)
    return w if np.any(w) else None


def parse_folder_name(name: str):
    """'Thresholds_XZ_axis_MZygote' -> ('MZygote', 'X+Z', [1,0,1]); 'Thresholds_X-Z_axis_FZygote' ->
    ('FZygote', 'X-Z', [1,0,-1]). None if the name does not follow Thresholds_<AXIS>_axis_<model>."""
    m = _FOLDER.match(name)
    if not m:
        return None
    w = folder_weights(m["axes"])
    if w is None:
        return None
    return m["model"], axis_name(w), w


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


def _read_sensor_mat(path):
    """`data` struct of a per-sensor .mat -> (tau_us array, G_channel_mTm array, weights or None, label or None)."""
    from scipy.io import loadmat
    d = loadmat(str(path), squeeze_me=True, struct_as_record=False)["data"]
    tau = np.atleast_1d(np.asarray(d.t_rise, float)) * 1e6                     # s -> us
    g = np.atleast_1d(np.asarray(d.AP_thresh, float)) * 1e3                    # T/m -> mT/m
    w = np.asarray(d.axes_weights, float).ravel() if hasattr(d, "axes_weights") else None
    label = str(d.label) if hasattr(d, "label") else None
    return tau, g, w, label


def read_sensor_folder(folder, tau_unit="ms", amplitude="per_channel") -> pd.DataFrame:
    """One Thresholds_<AXIS>_axis_<model> folder -> tidy rows (SIM_COLUMNS), one line per nerve segment (file).
    The .mat of a segment is read when it exists, otherwise its .fig."""
    from .matlab_fig import read_fig_lines
    d = Path(folder)
    parsed = parse_folder_name(d.name)
    if parsed is None:
        raise ValueError(f"{d.name}: expected a folder name like Thresholds_<AXIS>_axis_<model> "
                         "(e.g. Thresholds_X-Z_axis_MZygote)")
    model, axis, w_folder = parsed
    k_norm = float(np.linalg.norm(w_folder)) if amplitude == "per_channel" else 1.0
    stems = sorted({f.stem for f in d.iterdir() if f.is_file() and f.suffix.lower() in (".fig", ".mat")})
    rows = []
    for i, stem in enumerate(stems, start=1):
        mat, fig = d / f"{stem}.mat", d / f"{stem}.fig"
        label = stem.split("_axis_", 1)[1] if "_axis_" in stem else stem
        if mat.is_file():
            tau, g, w, lab = _read_sensor_mat(mat)
            if w is not None and w.size == 3 and not np.allclose(w, w_folder):
                raise ValueError(f"{mat.name}: axes_weights {w.tolist()} do not match the folder {d.name}")
            label = lab or label
            source = mat.name
        else:
            ln = read_fig_lines(fig)["lines"]
            if len(ln) != 1:
                raise ValueError(f"{fig.name}: expected one line (one nerve segment), found {len(ln)}")
            tau = np.asarray(ln[0]["x"], float) * TAU_FACTOR[tau_unit]
            g = np.asarray(ln[0]["y"], float)
            source = fig.name
        nerve, cluster = parse_line_name(label)
        for j, (x, y) in enumerate(zip(tau, g), start=1):
            rows.append(dict(model=model, axis=axis, source_file=source, line=i, name=label, nerve=nerve,
                             cluster=cluster, point=j, tau_us=float(x), G_mTm=k_norm * float(y),
                             G_channel_mTm=float(y)))
    return pd.DataFrame(rows, columns=SIM_COLUMNS)


def find_simulation_files(sources) -> list:
    """What import_simulations reads, in order: ('figure', path) for each <model>_<axes>_axis.fig and ('folder', path)
    for each Thresholds_<AXIS>_axis_<model> folder, either given as a source or directly inside one."""
    found = []
    for src in sources:
        d = Path(src)
        if not d.is_dir():
            continue
        if parse_folder_name(d.name) is not None:
            found.append(("folder", d))
            continue
        found += [("figure", f) for f in sorted(d.glob("*.fig")) if parse_file_name(f.stem) is not None]
        found += [("folder", s) for s in sorted(p for p in d.iterdir() if p.is_dir())
                  if parse_folder_name(s.name) is not None]
    return found


def import_simulations(sources, tau_unit="ms", amplitude="per_channel") -> pd.DataFrame:
    """Every <model>_<axes>_axis.fig and every Thresholds_<AXIS>_axis_<model> folder of the sources -> one table.
    Other files and folders are skipped. A (model, axis) already read from an earlier file or folder is skipped
    (warning)."""
    parts, origin, skipped = [], {}, []
    for kind, path in find_simulation_files(sources):
        key = (parse_folder_name(path.name)[:2] if kind == "folder" else parse_file_name(path.stem))
        if key in origin:
            skipped.append(f"{key[0]} {key[1]}: {path} (already read from {origin[key]})")
            continue
        df = (read_sensor_folder(path, tau_unit, amplitude) if kind == "folder"
              else read_simulation_figure(path, tau_unit, amplitude))
        if df.empty:
            continue
        origin[key] = path
        parts.append(df)
    if skipped:
        warnings.warn("simulations found twice, only the first one is used:\n  " + "\n  ".join(skipped))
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
