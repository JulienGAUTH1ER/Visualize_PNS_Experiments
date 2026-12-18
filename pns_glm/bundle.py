"""Self-contained folder to run the GUI on any Windows computer with Anaconda (command `bundle`).

    <dest>/
      pns_glm/                  the code (no tests, no caches)
      config.yaml               this project's settings, with RELATIVE paths: data_root = data, simulations = simulations/...
      data/                     the measurements the GUI reads: Impulse_meas/<subject>/<pns_data>/*.txt (files directly in
                                that folder only, as the parser), subjects_info.xlsx, PNS_Martinos.xlsx
      simulations/              simulation_lines.csv + simulation_summary.csv (+ fig/: the source .fig files, if any)
      external/<site>/          threshold files of the external sites (Berkeley, Erlangen, ...): participant data too
      environment.yml, requirements.txt, README.md
      setup_env.bat             creates the conda environment `pns_glm` (once)
      run_gui.bat               starts the GUI and opens the browser
      README_GUI.txt            how to use the folder

Nothing outside `dest` is modified. An existing `dest` is refused unless `overwrite=True` (then it is replaced).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

CODE_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")

SETUP_BAT = r"""@echo off
rem Creates the conda environment "pns_glm" used by run_gui.bat (run once).
setlocal
cd /d "%~dp0"
call :find_conda || goto :eof
call "%CONDA_ROOT%\Scripts\activate.bat"
call conda env list | findstr /b /c:"pns_glm " >nul && (
    echo The environment pns_glm already exists. To rebuild it: conda env remove -n pns_glm, then run this file again.
    pause & goto :eof
)
call conda env create -f environment.yml
echo.
echo Done. Start the GUI with run_gui.bat
pause
goto :eof

:find_conda
for %%D in ("%CONDA_ROOT%" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if exist "%%~D\Scripts\activate.bat" ( set "CONDA_ROOT=%%~D" & exit /b 0 )
)
echo Anaconda or Miniconda was not found. Install it, or set CONDA_ROOT to its folder (e.g. set CONDA_ROOT=C:\anaconda3).
pause
exit /b 1
"""

RUN_BAT = r"""@echo off
rem Starts the PNS GUI of this folder and opens it in the browser. Close this window (or Ctrl+C) to stop it.
setlocal
cd /d "%~dp0"
call :find_conda || goto :eof
call "%CONDA_ROOT%\Scripts\activate.bat" pns_glm || (
    echo The environment pns_glm does not exist yet: run setup_env.bat first.
    pause & goto :eof
)
start "" http://127.0.0.1:{port}
python -m pns_glm.cli gui --config "%~dp0config.yaml"
pause
goto :eof

:find_conda
for %%D in ("%CONDA_ROOT%" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if exist "%%~D\Scripts\activate.bat" ( set "CONDA_ROOT=%%~D" & exit /b 0 )
)
echo Anaconda or Miniconda was not found. Install it, or set CONDA_ROOT to its folder (e.g. set CONDA_ROOT=C:\anaconda3).
pause
exit /b 1
"""

README = """PNS GUI - self-contained folder
================================

First time on a computer (needs Anaconda or Miniconda):
  1. double-click setup_env.bat      (creates the conda environment "pns_glm", a few minutes, needs internet)
Then, every time:
  2. double-click run_gui.bat        (the browser opens on http://127.0.0.1:{port}; if the page is empty, reload it)

Contents
  data/          measured sessions ({n_files} files, {n_subjects} subject(s)) + subjects_info.xlsx
  simulations/   simulated thresholds ({sim_info})
  external/<site>/    {berk_info}
  config.yaml    all settings; paths are relative to this folder
  pns_glm/       the code

Adding data
  * new subject:  copy its folder into data/Impulse_meas/<subject>/{data_dir}/ (the .txt session files), add the
    subject to data/subjects_info.xlsx, then press "Reload data from disk" in the GUI.
  * new simulations: put the <model>_<axes>_axis.fig files or the Thresholds_<AXIS>_axis_<model> folders in a folder,
    then in an Anaconda Prompt in this folder:
        conda activate pns_glm
        python -m pns_glm.cli import-simulations --sources <folder> [<folder> ...]
    (rise times of the figures in {tau_unit}; change simulations.tau_unit in config.yaml if needed)

This folder contains participant data (ours in data/, the external sites' in external/): keep it on secured
storage and do not share it.
"""


def _relative_config(raw: dict, n_sources: int, sites: dict | None = None) -> dict:
    cfg = yaml.safe_load(yaml.safe_dump(raw))           # deep copy
    cfg.setdefault("paths", {})
    cfg["paths"]["data_root"] = "data"
    cfg["paths"]["output_dir"] = "outputs"
    sim = cfg.setdefault("simulations", {})
    sim["file"] = "simulations/simulation_lines.csv"
    sim["sources"] = [f"simulations/fig/source_{i + 1}" for i in range(n_sources)]
    cfg.setdefault("berkeley", {})["dir"] = "external/berkeley"
    for name, srcs in (sites or {}).items():         # external sites: external/<site>/<source folder>
        sec = cfg["berkeley"] if name == "Berkeley" else cfg.setdefault("external_sites", {}).setdefault(name, {})
        sec["dir"] = f"external/{name.lower()}"
        real = [s for s in srcs if s[0] != "."]
        if real:
            sec["sources"] = [dict(dir=d, **({"variant": v} if v else {})) for d, v in srcs]
        else:
            sec.pop("sources", None)
    return cfg


def make_bundle(cfg, project_dir: Path, dest: Path, overwrite: bool = False, include_fig: bool = True) -> dict:
    """Build the folder (see module docstring). Returns a summary dict (counts, paths)."""
    from .simulations import find_simulation_files, load_simulations, simulation_options
    dest = Path(dest).resolve()
    project_dir = Path(project_dir).resolve()
    if dest == project_dir or project_dir in dest.parents:
        raise ValueError("the destination must be outside the project folder")
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"{dest} exists: choose another folder or pass --overwrite")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    shutil.copytree(project_dir / "pns_glm", dest / "pns_glm", ignore=CODE_IGNORE)
    for f in ("environment.yml", "requirements.txt", "README.md"):
        if (project_dir / f).is_file():
            shutil.copy2(project_dir / f, dest / f)

    # measurements: only what the parser reads
    n_files, subjects = 0, set()
    if cfg.impulse_dir.is_dir():
        for sub in sorted(p for p in cfg.impulse_dir.iterdir() if p.is_dir()):
            src = sub / cfg.data_dir_name
            if not src.is_dir():
                continue
            out = dest / "data" / cfg.impulse_dir.name / sub.name / cfg.data_dir_name
            for f in sorted(src.iterdir()):
                if f.is_file() and f.suffix.lower() == ".txt":
                    out.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, out / f.name)
                    n_files += 1
                    subjects.add(sub.name)
    for f in (cfg.subjects_info, cfg.pns_excel):
        if f.is_file():
            (dest / "data").mkdir(exist_ok=True)
            shutil.copy2(f, dest / "data" / f.name)

    # simulations: the CSV read by the GUI, the summary, and the source figures
    opt = simulation_options(cfg.raw, project_dir)
    sim = load_simulations(opt["file"])
    (dest / "simulations").mkdir()
    if opt["file"].is_file():
        shutil.copy2(opt["file"], dest / "simulations" / "simulation_lines.csv")
        summ = opt["file"].with_name("simulation_summary.csv")
        if summ.is_file():
            shutil.copy2(summ, dest / "simulations" / summ.name)
    sources = [s for s in opt["sources"] if Path(s).is_dir()] if include_fig else []
    for i, s in enumerate(sources):
        out = dest / "simulations" / "fig" / f"source_{i + 1}"
        out.mkdir(parents=True)
        for kind, path in find_simulation_files([s]):
            if kind == "figure":
                shutil.copy2(path, out / path.name)
            else:                                       # Thresholds_<AXIS>_axis_<model>: its .fig / .mat files
                (out / path.name).mkdir()
                for f in sorted(path.iterdir()):
                    if f.is_file() and f.suffix.lower() in (".fig", ".mat"):
                        shutil.copy2(f, out / path.name / f.name)

    # thresholds of the external sites (Berkeley, Erlangen, ...): the files that are read, per source folder
    from .berkeley import external_site_options, find_axis_file
    berk_files, layout = [], {}
    for o in external_site_options(cfg.raw, project_dir):
        srcs = []
        for folder, variant in o["sources"]:
            rel = "." if Path(folder) == Path(o["dir"]) else Path(folder).name
            for a in o["axis_map"]:
                f = find_axis_file(folder, a, o["file_pattern"])
                if f is None:
                    continue
                out = dest / "external" / o["name"].lower() / rel
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / f.name)
                berk_files.append(f.name)
            srcs.append((rel, variant))
        layout[o["name"]] = srcs

    cfg_out = _relative_config(cfg.raw, len(sources), layout)
    header = ("# Configuration of this self-contained folder (written by `python -m pns_glm.cli bundle`).\n"
              "# Paths are relative to this file. Same settings as the project, see README.md.\n")
    (dest / "config.yaml").write_text(header + yaml.safe_dump(cfg_out, sort_keys=False, allow_unicode=True),
                                      encoding="utf-8")
    port = int((cfg.raw.get("gui", {}) or {}).get("port", 8050))
    sim_info = (f"{sim['model'].nunique()} model(s): {', '.join(sorted(sim['model'].unique()))}" if len(sim)
                else "none yet")
    for name, text in (("setup_env.bat", SETUP_BAT), ("run_gui.bat", RUN_BAT.replace("{port}", str(port)))):
        (dest / name).write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
    (dest / "README_GUI.txt").write_text(README.format(port=port, n_files=n_files, n_subjects=len(subjects),
                                                       sim_info=sim_info, data_dir=cfg.data_dir_name,
                                                       tau_unit=opt["tau_unit"],
                                                       berk_info=(f"external-site thresholds ({len(berk_files)} file(s): "
                                                                  f"{', '.join(berk_files)}; participant data of "
                                                                  f"another site)") if berk_files else "none"),
                                        encoding="utf-8")
    return dict(dest=dest, n_files=n_files, subjects=sorted(subjects), n_sim_rows=len(sim), n_fig_sources=len(sources),
                berkeley_files=berk_files)
