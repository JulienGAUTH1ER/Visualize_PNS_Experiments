"""Helpers to build a fake data tree in a temporary folder."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TEMPLATE = """=== PNS Experiment Summary ===
Date: {date}
Subject: {field}
Gradient axis: {vec} [X Y Z]
Tau (rise time): {tau} us
Max pulses: 40
Target precision: 2.0 %

Pulses completed: {n}
Final estimated threshold: 60.00 mT/m
Threshold estimate SD (bootstrap): n/a mT/m
Final estimated slope: 20.00
Convergence reached: No

Pulse-by-pulse detail (this session):
  #   Gradient (mT/m)    Tau (us)   Stimulation  Est. threshold   Threshold SD
{rows}"""


def make_text(pulses, vec="[0.0, 1.0, 0.0]", tau=120.0, date="2026-12-02 18:44:59", field="test"):
    """pulses: list of (gradient, stim) or (gradient, stim, tau) or raw strings for custom rows."""
    rows = []
    for i, p in enumerate(pulses, 1):
        if isinstance(p, str):
            rows.append(p)
            continue
        g, s = p[0], p[1]
        t = p[2] if len(p) > 2 else tau
        rows.append(f"  {i:>1}  {g:>16}  {t:>11g}  {s:>12}  {45.0:>14.2f}  {'n/a':>13}")
    return TEMPLATE.format(date=date, field=field, vec=vec, tau=tau, n=len(pulses), rows="\n".join(rows))


def write_session(root: Path, subject: str, name: str, text: str, folder="pns_data", encoding="utf-8"):
    d = Path(root) / "Impulse_meas" / subject / folder
    d.mkdir(parents=True, exist_ok=True)
    f = d / name
    f.write_bytes(text.encode(encoding))
    return f


def write_info(root: Path, rows: list[dict]):
    pd.DataFrame(rows).to_excel(Path(root) / "subjects_info.xlsx", index=False)


def write_config(root: Path, pooling="all", dedup=True, variants=()) -> Path:
    cfg = Path(root) / "config.yaml"
    cfg.write_text(
        f"paths:\n  data_root: '{root}'\n  output_dir: 'out'\nparsing:\n  pooling: {pooling}\n  drop_exact_duplicates: {str(dedup).lower()}\n"
        f"  axis_variants: [{', '.join(variants)}]\n"
        "quality:\n  min_subjects_per_axis: 5\n  plausible:\n    age_years: [10, 100]\n    bmi: [14, 50]\n",
        encoding="utf-8")
    return cfg
