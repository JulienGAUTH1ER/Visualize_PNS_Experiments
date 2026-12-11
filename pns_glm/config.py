"""Configuration loading. One YAML file drives the whole pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from .models.design import ModelSpec

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_DIR / "config.yaml"
ENV_VAR = "PNS_GLM_CONFIG"          # optional: path to another config file
LOCAL_NAME = "config.local.yaml"    # optional, not versioned: machine-specific values (e.g. paths.data_root)


@dataclass
class Config:
    raw: dict
    data_root: Path
    impulse_dir: Path
    subjects_info: Path
    pns_excel: Path
    output_dir: Path
    data_dir_name: str
    pooling: str
    drop_exact_duplicates: bool
    min_subjects_per_axis: int
    plausible: dict
    model_spec: ModelSpec
    axis_variants: tuple = ()          # file-name tags -> separate axis "<axis> <tag>" (parsing.axis_variants)

    def ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir


def _model_spec(m: dict) -> ModelSpec:
    ref = {k: float(v) for k, v in (m.get("reference") or {}).items() if v is not None}
    return ModelSpec(covariates=tuple(m.get("covariates") or ()),
                     tau_interactions=bool(m.get("tau_interactions", True)),
                     penalty=str(m.get("penalty", "firth")).lower(),
                     random_intercept=bool(m.get("random_intercept", False)),
                     n_quad=int(m.get("n_quad", 15)), prior_sd=float(m.get("prior_sd", 100.0)),
                     reference=ref or None)


def _merge(base: dict, over: dict) -> dict:
    """Values of `over` replace those of `base`, section by section (nested dicts merged)."""
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load the YAML config. Priority: argument > PNS_GLM_CONFIG env variable > config.yaml.
    A `config.local.yaml` next to that file (not versioned) overrides any of its values, e.g. paths.data_root."""
    cfg_path = Path(path or os.environ.get(ENV_VAR) or DEFAULT_CONFIG)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    local = cfg_path.resolve().parent / LOCAL_NAME
    if local.is_file():
        with open(local, "r", encoding="utf-8") as fh:
            raw = _merge(raw, yaml.safe_load(fh) or {})

    paths, parsing, quality = raw.get("paths", {}), raw.get("parsing", {}), raw.get("quality", {})
    data_root = Path(paths["data_root"]).expanduser()
    if not data_root.is_absolute():                     # relative -> next to the config file (portable folder)
        data_root = cfg_path.resolve().parent / data_root
    out_dir = Path(paths.get("output_dir", "outputs"))
    if not out_dir.is_absolute():
        out_dir = cfg_path.resolve().parent / out_dir

    pooling = str(parsing.get("pooling", "all")).lower()
    if pooling not in ("all", "latest"):
        raise ValueError(f"parsing.pooling must be 'all' or 'latest', got {pooling!r}")

    from .hardware import configure
    configure(raw)
    return Config(
        raw=raw,
        data_root=data_root,
        impulse_dir=data_root / paths.get("impulse_dir", "Impulse_meas"),
        subjects_info=data_root / paths.get("subjects_info", "subjects_info.xlsx"),
        pns_excel=data_root / paths.get("pns_excel", "PNS_Martinos.xlsx"),
        output_dir=out_dir,
        data_dir_name=parsing.get("data_dir_name", "pns_data"),
        pooling=pooling,
        drop_exact_duplicates=bool(parsing.get("drop_exact_duplicates", True)),
        min_subjects_per_axis=int(quality.get("min_subjects_per_axis", 5)),
        plausible=quality.get("plausible", {}),
        model_spec=_model_spec(raw.get("model", {}) or {}),
        axis_variants=tuple(str(t) for t in (parsing.get("axis_variants") or ())),
    )
