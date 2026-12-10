"""Axis naming and sorting. Logic reused from pns_to_excel.py (same names, same convention)."""
from __future__ import annotations

import re

import numpy as np


def axis_label(vec) -> str:
    """[1,0,0] -> 'X' ; [1,-1,-1] -> '+X-Y-Z' ; [0,1,1] -> '+Y+Z' ; [-1,0,0] -> '-X'."""
    parts = []
    for name, v in zip("XYZ", vec):
        if abs(v) < 1e-9:
            continue
        sign = "+" if v > 0 else "-"
        mag = "" if abs(abs(v) - 1) < 1e-9 else f"{abs(v):g}"
        parts.append((sign, mag, name))
    if len(parts) == 1 and parts[0][0] == "+" and parts[0][1] == "":
        return parts[0][2]
    return "".join(f"{s}{m}{n}" for s, m, n in parts) or "0"


def pipeline_axis(label: str) -> str:
    """Name used in the Excel file and the MATLAB pipeline: '+X-Y' -> 'X-Y', 'X' -> 'X'."""
    return label[1:] if label.startswith("+") else label


def axis_name(vec) -> str:
    """Vector -> pipeline axis name, e.g. [1,-1,0] -> 'X-Y'."""
    return pipeline_axis(axis_label(vec))


def base_axis(label: str) -> str:
    """Gradient direction of an axis name, without its variant tag: 'X shift_20mm' -> 'X', 'X+Y' -> 'X+Y'."""
    return str(label).split(" ", 1)[0]


def axis_variant(label: str) -> str:
    """Variant tag of an axis name ('' if none): 'X shift_20mm' -> 'shift_20mm'."""
    p = str(label).split(" ", 1)
    return p[1] if len(p) > 1 else ""


def axis_sort_key(label: str):
    """X, Y, Z first, then the other axes; a variant ('X shift_20mm') right after its base axis."""
    simple = {"X": 0, "Y": 1, "Z": 2}
    b, v = base_axis(label), axis_variant(label)
    return (0, simple[b], "", v) if b in simple else (1, 0, b, v)


def subject_sort_key(s):
    s = str(s)
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def axis_vector(label: str) -> np.ndarray:
    """'X' -> [1,0,0]; 'X-Y' -> [1,-1,0]/sqrt2; '+Y+Z' -> [0,1,1]/sqrt2 (unit vector)."""
    label = base_axis(label)
    toks = re.findall(r"([+-]?)([XYZ])", str(label).upper())
    if not toks or "".join(s + n for s, n in toks).lstrip("+") != str(label).upper().lstrip("+"):
        raise ValueError(f"unknown axis label {label!r}")
    v = np.zeros(3)
    for s, n in toks:
        v["XYZ".index(n)] = -1.0 if s == "-" else 1.0
    return v / np.linalg.norm(v)


def components(label: str) -> list:
    """Single axes involved in an axis name: 'X-Y' -> ['X', 'Y']."""
    return [n for n in "XYZ" if n in base_axis(label).upper()]


def target_axes(axes) -> list:
    """Combined axes (>= 2 components) of a list of axis names."""
    return sorted([a for a in axes if len(components(a)) >= 2], key=axis_sort_key)


def straight_line(tau_known, g_known):
    """Least-squares straight line G = a + b*tau through one subject's thresholds on one axis (the shape of a PNS
    threshold line). Returns (a, b, tau_min, tau_max), or None with fewer than 2 distinct rise times."""
    x, y = np.asarray(tau_known, float), np.asarray(g_known, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(np.unique(x)) < 2:
        return None
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b), float(x.min()), float(x.max())


def line_values(tau_known, g_known, tau_new) -> np.ndarray:
    """Values of the subject's straight line (see `straight_line`) at `tau_new`, NEVER extrapolated: NaN outside
    [min, max] of the known rise times. With a single known rise time, only that exact rise time gets its value."""
    t = np.atleast_1d(np.asarray(tau_new, float))
    out = np.full(t.shape, np.nan)
    x, y = np.asarray(tau_known, float), np.asarray(g_known, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) == 0:
        return out
    fit = straight_line(x, y)
    if fit is None:
        exact = np.isin(t, x)
        out[exact] = y[0]
        return out
    a, b, lo, hi = fit
    inside = (t >= lo) & (t <= hi)
    out[inside] = a + b * t[inside]
    return out
    order = np.argsort(x)
    x, y = x[order], y[order]
    exact = np.isin(t, x)
    out[exact] = [y[x == v][0] for v in t[exact]]
    if len(x) >= 2:
        inside = ~exact & (t >= x[0]) & (t <= x[-1])
        out[inside] = np.interp(t[inside], x, y)
    return out


def extend_line(line: dict, x_max: float) -> dict:
    """The same straight line (given by two points tau_us / mTm) drawn over the whole figure, from rise time 0 to
    `x_max` (display only: no value is ever read on the extended part)."""
    t, g = np.asarray(line["tau_us"], float), np.asarray(line["mTm"], float)
    b = (g[1] - g[0]) / (t[1] - t[0])
    x = np.array([0.0, float(x_max)])
    return dict(tau_us=x, mTm=g[0] + b * (x - t[0]))
