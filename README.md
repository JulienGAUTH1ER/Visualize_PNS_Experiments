# PNS GLM pipeline

Pulse-by-pulse logistic regression of peripheral nerve stimulation (PNS) on an MRI gradient system.
Every pulse (gradient amplitude G, rise time tau, stimulated yes/no) is one binary observation. From the fitted
model the PNS threshold line of each gradient axis is derived:

    logit P(stim) = b0 + bG*G + bTau*tau + sum_k ( c_k*x_k + d_k*x_k*tau )        x_k = age, sex, BMI
    P = 0.5   <=>   G50(tau) = dG_min + SR_min * tau
    dG_min = -(b0 + sum c_k x_k) / bG   [mT/m]      SR_min = -(bTau + sum d_k x_k) / bG   [T/m/s]

Chronaxie = dG_min / SR_min and rheobase = dG_min (Weiss / Lapicque form G = G_rheo*(1 + tau/c), as in the experiment GUI).
G is the amplitude of the NORM of the gradient vector (also for combined axes such as X+Y). tau is in ms inside the models
(SR_min in T/m/s = mT/m per ms) and in us in tables and figures.

---------------------------------------------------------------------------------------------------------------------
## 1. Installation (Windows, Anaconda Prompt)

A dedicated environment avoids the NumPy 2 / pyarrow / numexpr / openpyxl conflicts of the base environment.
```
cd C:\path\to\pns_glm
conda env create -f environment.yml
conda activate pns_glm
python -m pns_glm.cli run-all
python -m pns_glm.cli gui
```
Without conda: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`.
To update later: `conda env update -f environment.yml --prune`.

## 2. Configuration: `config.yaml` (the only place with paths and options)

| Section | Key | Meaning |
|---|---|---|
| `paths` | `data_root` | folder containing `Impulse_meas/` and `subjects_info.xlsx` (use single quotes on Windows). Set it in `config.local.yaml` (next to `config.yaml`, not versioned), which overrides any value of `config.yaml` |
| | `impulse_dir`, `subjects_info`, `pns_excel`, `output_dir` | relative to `data_root` (output: relative to the project) |
| `parsing` | `data_dir_name` | `pns_data`: only `.txt` files directly in this folder are read (`pns_data_raw` is ignored) |
| | `pooling` | `all` = pool every session of a subject x axis x tau (default); `latest` = most recent session only (as `pns_to_excel.py`) |
| | `drop_exact_duplicates` | a file saved twice is counted once and flagged |
| | `axis_variants` | tags in the session file name that make a separate axis: with `[shift_20mm]`, a file of axis X named `..._shift_20mm_...` belongs to the axis `X shift_20mm`, analysed like any other axis (figures, lines, tables), e.g. to compare shifted and unshifted measurements. Simulations only exist for the plain axes (external sites may have variant axes too, section 12b), and a variant axis never enters the scale factor α |
| `quality` | `min_subjects_per_axis`, `plausible` | warning thresholds of the data-quality report |
| `model` | `covariates` | any of `age`, `sex`, `bmi` (`[]` = none) |
| | `tau_interactions` | covariate x rise-time terms (covariates may change SR_min) |
| | `penalty` | `firth` (default) / `auto` (Firth only under separation) / `none` |
| | `random_intercept` | `true` = mixed-effects model (random intercept per subject) |
| | `reference` | centring values of age / BMI (empty = mean over the subjects of each fit) |
| `lines` | `n_boot`, `level`, `seed`, `n_grid` | subject-bootstrap replicates, confidence level, random seed, points of the curve |
| `hardware` | `max_gradient_mTm`, `max_slew_Tm_s` | gradient system limits (grey "reachable" zone in the figures) |
| `gui` | `host`, `port` | address of the interactive app |

Another configuration file can be used with `--config path\to\file.yaml` or the environment variable `PNS_GLM_CONFIG`.

## 3. Data layout and rules
```
data_root\
    Impulse_meas\<subject_id>\pns_data\*.txt          <- read
                             \pns_data_raw\*.txt      <- ignored
    subjects_info.xlsx   columns: Subject, Sex (F/M), Age (years), Height (cm), Weight (kg)
```
* The subject ID is the name of the folder that contains `pns_data` (the `Subject:` field inside the files is not used).
* BMI = weight / height(m)^2, computed from `subjects_info.xlsx`. Sex also accepts female/male, femme/homme.
* Axis names follow `pns_to_excel.py`: vector [1,-1,0] -> `X-Y`, [1,1,1] -> `X+Y+Z`.
* Observations are `Gradient (mT/m)`, `Tau (us)`, `Stimulation`. `Est. threshold` and `Threshold SD` (the adaptive algorithm's running
  estimates) are kept in `pulses.csv` for diagnostics only. `n/a` values are handled and reported.
* Sessions without any stimulation are kept: they are informative (all "No").
* **Gradient limit of the first two subjects.** Their sessions were acquired with a maximum gradient
  of 200 mT/m on the gradient NORM for every axis, combined axes included. The hardware allows more on a combined axis
  (200 mT/m per channel, i.e. 282.8 mT/m on X+Y and 346.4 mT/m on X+Y+Z, the limit drawn in the figures). For these two
  subjects, a session with no stimulation on a combined axis therefore stopped at 200 mT/m, not at the hardware limit.

### Adding subjects, axes or rise times
1. Copy the new subject folder (with its `pns_data` folder) under `Impulse_meas\`.
2. Add one row per new subject to `subjects_info.xlsx` (the subject name must equal the folder name).
3. Run `python -m pns_glm.cli run-all` again, or press **Reload data from disk** in the GUI.

New axes and rise times are detected from the files; no code change is needed. Read `outputs\quality_report.md` after each parse: it
lists missing demographics, `n/a` values, duplicate sessions, sessions without stimulation and axes with too few subjects.

## 3b. Variant axes (e.g. a 20 mm shift)

With `parsing.axis_variants: [shift_20mm]`, the sessions whose file name contains `_shift_20mm_` form the axis
`X shift_20mm` (section 2). On the Threshold line tab of X or of `X shift_20mm`, and with
`python -m pns_glm.cli compare-variants` (CSV + figure in `outputs/variants/`), the two axes are compared:

* session thresholds side by side (ok -> G50, separated -> bracket midpoint, no stimulation shown as such) and the
  ratio variant / base;
* one logistic model on the pulses of both axes of the subjects measured on both (Firth):
  `logit P = a_subject + bG G + bT tau + s (c0 + c1 tau)`, `s = 1` on the variant. Effect of the variant on the
  threshold `G50_variant - G50_base = -(c0 + c1 tau) / bG` with 95 % delta-method intervals, Wald test of no effect
  (2 df; 1 df and `c1` left out if the variant has a single rise time). Assumption: same steepness of the 0/1 curves
  on both axes. A variant axis never enters the scale factor α.

## 4. Commands
```
python -m pns_glm.cli run-all [--covariates age sex bmi] [--mixed] [--bootstrap 500]   # everything below in one go
python -m pns_glm.cli parse            # tidy table + data-quality report
python -m pns_glm.cli fit              # model per axis
python -m pns_glm.cli lines            # population + per-subject lines with bootstrap intervals
python -m pns_glm.cli subject-curves   # one 0/1 curve per subject x axis x rise time
python -m pns_glm.cli plot             # static figures
python -m pns_glm.cli line-combination # line combination between subjects (section 10)
python -m pns_glm.cli mean-lines       # threshold line per subject x axis + mean line of the subjects (section 11)
python -m pns_glm.cli import-simulations  # simulated thresholds (.fig) -> simulations/simulation_lines.csv (section 12)
python -m pns_glm.cli berkeley         # external sites (Berkeley, Erlangen): checks, lines, mean lines (section 12b)
python -m pns_glm.cli compare-berkeley # our thresholds and mean lines against each external site's (section 12b)
python -m pns_glm.cli compare-variants # variant axes (e.g. X shift_20mm) against their base axis (section 3b)
python -m pns_glm.cli slides --open    # PowerPoint deck from slides.local.yaml (section 14)
python -m pns_glm.cli bundle <folder>  # self-contained folder to run the GUI elsewhere (section 13)
python -m pns_glm.cli gui              # interactive explorer
python -m pns_glm.cli validate --reps 150   # Monte-Carlo check on synthetic data with known parameters
python -m unittest discover -s tests -t . -v  # unit + end-to-end tests
```
Model options given on the command line override `config.yaml`: `--covariates age sex bmi`, `--no-interactions`, `--penalty`, `--mixed`,
and for the line: `--age 30 --sex F --bmi 22` (values at which the population line is drawn).

## 5. Outputs (folder `outputs/`)
The folder is not versioned (`.gitignore`): it holds participant data. Regenerate it with the commands of section 4.


| File | Content |
|---|---|
| `pulses.csv` | tidy table, one row per pulse: subject, axis, tau, pulse #, gradient, stimulated, date, file, sex, age, height, weight, BMI |
| `sessions.csv`, `data_summary.csv` | one row per file / per subject x axis summary |
| `quality_report.csv`, `quality_report.md` | data-quality issues (ERROR / WARNING / INFO) |
| `model_summary.csv`, `model_parameters.csv` | per axis: status, flags, dG_min, SR_min (delta-method SE); betas with SE, z, p |
| `line_parameters.csv` | per axis: dG_min, SR_min, rheobase, chronaxie, SE and subject-bootstrap percentile CI |
| `population_lines.csv` | G50(tau) on a grid with delta-method and bootstrap bands; `extrapolated` flag outside the observed tau |
| `subject_lines.csv`, `subject_line_parameters.csv` | line of each subject (`mixed` = population line + random intercept; `separate` = GLM on that subject only) |
| `subject_tau_curves.csv` | individual G50 per subject x axis x rise time (profile-likelihood CI, slope, bracket [highest No, lowest Yes], status, last estimate of the adaptive algorithm) |
| `validation_results.csv`, `validation_edge_cases.csv` | Monte-Carlo validation |
| `line_combination_lines.csv` | line of each subject x axis: intercept, slope, rheobase, chronaxie, rise times used, status |
| `line_combination_ratios.csv` | rheobase and chronaxie ratios target / reference per pair and single axis |
| `line_combination_errors.csv`, `line_combination_summary.csv` | prediction error of each rule per pair x combined axis; mean, rank, wins |
| `line_combination_predictions.csv` | every predicted point: rise time, measurement, prediction, error (%) |
| `subject_threshold_lines.csv`, `mean_threshold_lines.csv` | straight line through the thresholds of each subject x axis; mean line of the subjects per axis (rheobase, slope, chronaxie, common rise-time range, status) |
| `figures/thresholds_<subject>.png`, `figures/thresholds_mean.png` | all axes of one subject on one plot; all mean lines on one plot |
| `figures/thresholds_grid_<subject>.png`, `figures/thresholds_grid_mean.png` | one panel per axis on one figure, every pulse drawn transparent: one subject (its line), or every subject with the mean line |
| `figures/` | `axis_<axis>_line.png`, `axis_<axis>_subject_lines.png`, `curves_<subject>_<axis>.png` (`+` -> `p`, `-` -> `m`) |

Status values. Model: `ok | no_data | no_stimulation | all_stimulation | not_converged`. Individual session:
`ok | separated | no_stimulation | all_stimulation | single_level | slope_not_positive | too_few_pulses`. A status other than `ok`
is never replaced by an invented number: the bracket or the censoring is reported instead.

## 6. Interactive GUI (`python -m pns_glm.cli gui`, then open http://127.0.0.1:8050)
* **Left column (sidebar):** sections that open and close by clicking their title, choices in drop-down menus. Open at
  start: Data, Subjects (empty = all; sex and age filters), Axis, Our data on the figure, Export. Closed at start:
  Simulations, External sites, Scale factor α, Model (GLM or mixed, covariates age / sex / BMI, covariate x tau terms,
  penalty), Covariate values of the line (sliders / menu, instant, no refit), Uncertainty (bootstrap).
* **Threshold line:** G50(tau) + band, pulses (red = stimulated, green = not stimulated), individual G50 with 95% CI, parameter table.
  Display option **mean threshold line of the subjects**: each selected subject's straight line through its thresholds (dotted)
  and their mean line (black, solid where every line was measured), with the equations and a table (section 11).
  **Simulations** (sidebar): tick a body model to draw its lowest simulated threshold on the axis (section 12).
* **Subjects:** line of each subject (solid = mixed, dashed = separate), highlight one subject and see its 0/1 curves per rise time.
  The **Simulations** of the sidebar are drawn here too (same curves and table as on the Threshold line tab).
* **Model & data:** coefficients, flags, data-quality messages.
* **Bootstrap on demand (uncertainty only, it never changes a value):** press *Compute bootstrap* (subjects are resampled, 200 replicates by default, from a few seconds to a minute).
  The result is cached for that model and those covariate values; moving a covariate afterwards falls back to the delta-method band
  until you recompute.
* **Exports:** *Figure* (PNG / SVG / PDF of the current view), *Interactive HTML* (self-contained), *ZIP* with betas + SE, line parameters,
  curves, per-subject lines, individual G50, the pulses used and `selection.json` (all settings, bootstrap used or not, flags).


**Several axes at once:** pick several axes in the *Gradient axis* menu. The Threshold line tab then shows them on one
figure, one colour per axis: session
thresholds (filled = G50, open = middle of the bracket, triangle = no stimulation up to that gradient), mean line of
the subjects (thick over their common rise times, dashed beyond), optional subject lines and α × simulation (the
scale factor of the sidebar, applied to every axis shown), and a table of the mean lines (rheobase, chronaxie).
What is drawn is chosen under “Several axes”, which appears below the menu. The Subjects and Model & data tabs, the
bootstrap and the ZIP export need a single axis.
The figure exports as png / svg / pdf or interactive HTML.

## 7. Methodological notes
* **Adaptive design.** Each level depends only on previous responses, so the likelihood of the pulse-by-pulse model stays valid
  (likelihood-based inference is not biased by sequential designs when the model is correct). The cost is that levels cluster around
  the threshold, so the slope is estimated from a narrow range of G and the model-based SE should be read with caution.
* **Repeated measures.** Pulses of one subject are correlated. Intervals on the population line therefore come from a **subject-level
  bootstrap** (all pulses of a drawn subject travel together; a subject drawn twice is a distinct cluster). The delta-method band is
  the fast, model-based alternative and ignores between-subject correlation in the GLM.
* **Mixed model.** Random intercept per subject (adaptive Gauss-Hermite). Subject lines = population line + random intercept; their band
  reflects the population coefficients only. A random slope is not fitted.
* **Separation / small samples.** Firth penalty (GLM) and a weak prior (mixed model). Constant covariates (e.g. one sex only), a single
  rise time, no stimulation or all stimulation never crash the fit: the term is dropped or the status says what is missing.
  With a single rise time only G50 at that rise time exists (dG_min and SR_min are not identifiable and are left empty).
* **Extrapolation.** The line is drawn from tau = 0; the dashed part lies outside the observed rise times.
* **Sessions pooled or latest.** Choose with `parsing.pooling`. With `all`, a subject measured twice at the same tau contributes twice.
* **Validation.** `validate` recovers known dG_min / SR_min on synthetic adaptive data (see `outputs/validation_*.csv`).
* **Comparison with the threshold-based pipeline.** `subject_tau_curves.csv` gives, next to each individual G50, the last running
  estimate of the adaptive algorithm (`algo_threshold_mTm`), which is the value used by `pns_to_excel.py` / the MATLAB pipeline.

## 8. Troubleshooting
* *"No data found"*: check `paths.data_root` (single quotes) and that the files are in a folder named exactly `pns_data`.
* *Subject without demographics*: its pulses are used by models without covariates, excluded from models that need the missing
  covariate; it is listed in the quality report.
* *Import errors with NumPy / pyarrow*: you are in the base environment; run `conda activate pns_glm`.
* *First open of an axis in the GUI is slow*: individual G50 intervals are computed once per axis, then cached.
* *Bootstrap says "unreliable" or "skipped"*: too few subjects or too many failed replicates; the delta-method band is shown instead.

## 9. Project structure
```
config.yaml, environment.yml, requirements.txt
pns_glm/  parsing.py demographics.py axes.py quality.py       data -> tidy table + quality report
          models/ design.py glm.py mixed.py api.py threshold.py   GLM (Firth), mixed model, G50 line
          lines.py subject_curves.py                           lines, bootstrap, individual curves
          plots.py hardware.py                                 static figures, hardware limits
          synthetic.py validation.py                           validation on synthetic data
          thresholds.py line_combination.py                    session thresholds, line combination between subjects
          mean_lines.py                                        mean threshold line of several subjects
          matlab_fig.py simulations.py                         read MATLAB .fig (R2014b+), simulated thresholds
          scale_factor.py                                      single factor simulation -> measurement
          berkeley.py berkeley_compare.py                      external-site thresholds, comparison with ours
          axis_variants.py                                     variant axis (e.g. X shift_20mm) vs its base axis
          bundle.py                                            self-contained GUI folder
          gui/ state.py figures.py app.py                      interactive explorer
          cli.py                                               commands
tests/    parsing, models, lines, thresholds, line combination, simulations, scale factor, Berkeley, GUI back-end,
          bundle, end-to-end
```

## 10. Line combination between subjects (in progress)
Being built (see `PROMPT_line_combination.md`). A combined axis (X+Y, X+Z, Y+Z) of a target subject is predicted from the
reference subject's line on that combined axis, using how the two subjects differ on the single axes X, Y, Z.

* Line of one subject on one axis: `G50(tau) = a + b*tau = R*(1 + tau/c)`, rheobase `R = a` (mT/m), chronaxie `c = a/b` (us).
* Ratios on a single axis: `r_R = R_target / R_reference`, `r_c = c_target / c_reference`.
* A rule (no change, one component axis, geometric or arithmetic mean, smallest, largest, rheobase only, chronaxie only) turns
  the ratios of the two component axes into one `r_R` and one `r_c`; predicted line `(r_R*R_ref)*(1 + tau/(r_c*c_ref))`.
* Error: `100*(exp(sqrt(mean[ln(G_pred/G_measured)^2])) - 1)` % on the target's measured thresholds.

```
python -m pns_glm.cli line-combination                       # every subject in turn as reference
python -m pns_glm.cli line-combination --reference <subject> # one fixed reference
python -m pns_glm.cli line-combination --statuses ok         # control: ok sessions only
```
Options: `config.yaml`, section `line_combination:`. Results on real subjects are not versioned: keep them in `RESULTS_local.md`.

## 11. Mean threshold line of several subjects

Each subject x axis gets a least-squares straight line through its session thresholds (status `ok` -> G50, `separated` ->
middle of [highest No, lowest Yes]; `no_stimulation` is censored: drawn as a triangle at the highest gradient tested, never
fitted). The mean line of the subjects is the arithmetic mean of their lines:

```
G50_s(tau)    = a_s + b_s*tau = R_s*(1 + tau/c_s)
G50_mean(tau) = mean(a_s) + mean(b_s)*tau,   R_mean = mean(a_s),   c_mean = R_mean / mean(b_s)
```

`c_mean` is not the mean of the chronaxies. A subject needs at least 2 rise times with a threshold to have a line; an axis
needs at least 2 lines to have a mean (status `too_few_lines`, or `partial` when some subject of the axis has no line). The
mean is solid over the rise times measured in every subject, dashed beyond (display only).

```
python -m pns_glm.cli mean-lines                              # axes measured at every rise time by every subject
python -m pns_glm.cli mean-lines --axes X Y Z --subjects <s1> <s2>
```

## 12. Simulated thresholds

Simulations come in two layouts; a folder of `simulations.sources` may hold either:

- **Per-sensor folders** written by the MATLAB pipeline (`influence_of_one_parameter.m`):
  `Thresholds_<AXIS>_axis_<model>`, e.g. `Thresholds_XZ_axis_MZygote` (axis `X+Z`) or `Thresholds_X-Z_axis_FZygote`
  (axis `X-Z`, a `-` before a negative coil weight). One file per nerve segment, `<model>_<exp>_axis_<label>.fig`, and
  when present the matching `.mat` (struct `data`: `t_rise` in s, `AP_thresh` in T/m per channel, `axes_weights`,
  `label`). The `.mat` is read when it exists (exact values, no unit to set), otherwise the `.fig`. Model and axis come
  from the folder name; the `axes_weights` of a `.mat` must match it. A source may be such a folder or the folder that
  holds them (e.g. `Data\Simulations`: every `Thresholds_*` folder inside is read, other sub-folders are ignored).
- **Per-axis figures** `<model>_<axes>_axis.fig` (e.g. `MZygote_xy_axis.fig` -> model `MZygote`, axis `X+Y`), one
  threshold line per nerve segment.

In a `.fig`, y is in mT/m and x is the rise time in `simulations.tau_unit` (**ms** by default: 0.05 -> 50 µs). Figures
are read without MATLAB (`matlab_fig.py` decodes the objects of R2014b+ figures). A model x axis found twice (e.g. in
both layouts) is read from the first source only, with a warning. Everything is stored once as CSV:

```
python -m pns_glm.cli import-simulations                     # folders in simulations.sources (config.local.yaml)
python -m pns_glm.cli import-simulations --sources <folder1> <folder2>
```

The GUI compares the measurements with the **lowest simulated threshold** of each model,
`G_sim(tau) = min over segments k of G_k(tau)` (first segment stimulated), drawn over the simulated rise times only.

Gradient amplitude: the simulation drives every coil of a combined axis with weight ±1 (`axes_weights = [1 1 0]` for
X+Y, `[1 0 -1]` for X-Z, `[1 1 1]` for X+Y+Z, stored in the `.mat` files next to the figures), so a figure gives the
amplitude **per channel**, while the measurements give the **norm** of the gradient vector. With
`simulations.amplitude: per_channel` (default) the import converts: `G_mTm = sqrt(number of axes) * G_channel_mTm`
(x1, x1.414, x1.732, whatever the signs); the figure's value
stays in the column `G_channel_mTm`. Set `amplitude: norm` for figures that already give the norm, then re-run
`import-simulations`.
Option **mean of the models**: arithmetic mean of these lowest thresholds over all the models (e.g. male + female),
`G_mean(tau) = mean over models m of G_sim,m(tau)`, on the rise times simulated by every model (none if a model lacks the axis).
`simulations/` is not versioned.

**Single scale factor** (sidebar, "Scale factor α", module `scale_factor.py`): one factor between a simulation
reference (a model, or the mean of the models) and the measured session thresholds (ok -> G50, separated -> bracket
midpoint; no_stimulation left out) of the selected subjects, on the axes ticked under "Axes used to estimate α" (default: every axis that is both simulated and measured):

    alpha = exp( mean over points of log(G_meas / G_sim) )        G_pred(axis, tau) = alpha * G_sim(axis, tau)

Points: every subject's thresholds, or the mean of the subjects at each (axis, rise time) where every subject has one.
Only rise times inside the simulated range are used. The Threshold line tab draws `alpha * G_sim` (green, dotted) and a
table per simulated axis: ratio measured/simulated on the axis, error of the single α on it
(`100 * (exp(sqrt(mean(log(G_meas / G_pred)^2))) - 1)` %), and, for the axes used, the leave-one-axis-out error
(α re-estimated without the axis): what to expect on an axis that was not measured.

Options of the same box:
* **Reference "model of each subject's sex"**: each subject is compared with the model of its sex
  (`simulations.same_sex_models`, default `{M: MZygote, F: FZygote}`); subjects of unknown sex are left out and listed.
  Needs every subject's thresholds (not the mean of the subjects).
* **Measured data used for α**: ours, one external site (Berkeley, Erlangen; X, Y, Z; sex / age filters) or ours +
  every external site. Combined axes always come from our data only, shifted axes never. External `No_PNS` and our `no_stimulation` are left out and counted per source (inside the simulated rise
  times of the axes used): leaving them out biases α low.
* **Estimate of α**: geometric mean (sessions without a threshold left out, which biases α low) or **censored**
  (Tobit, every subject's thresholds only): `log(G_meas / G_sim) = log(alpha) + e`, `e ~ N(0, sigma^2)`, maximum
  likelihood with the thresholds (density) and the censored sessions (no stimulation up to `g_max` ->
  `P(G > g_max)`; our `all_stimulation` -> `P(G < g_min)`). Without censored sessions both give the same α. The
  bootstrap refits it on each replicate (`simulations.scale_n_boot_censored`, default 500); subjects with only
  censored sessions are resampled too. Per-axis ratio intervals are not computed with this method.
* **Uncertainty** (every subject's thresholds): bootstrap over the subjects, resampled within each source
  (`simulations.scale_n_boot`, `simulations.scale_seed`): 95 % intervals of α per source and of the per-axis ratios;
  with several sources, α_ours / α_site for each external site on the axes both have, per axis and together, with
  `p = 2 min(P(d <= 0), P(d >= 0))`, `d` = log of that ratio over the replicates. With very few subjects of ours the
  interval of our α is too narrow (it cannot show the spread between people).

## 12b. Thresholds of external sites (Berkeley, Erlangen)

Thresholds measured at other sites with the same methods as ours (X, Y, Z; rise times in the column names, in us;
`No_PNS` / `NoPNS` = no stimulation up to the highest gradient that can be played). Berkeley: put the three files
`Berkeley data <A> axis.csv` in `external/berkeley/` (not versioned: participant data; folder and options in the
`berkeley:` section of `config.yaml`). Other sites: `external_sites:` in `config.yaml`, one entry per site (folder,
`subject_prefix`, e.g. `ER` for Erlangen, hardware limits; missing keys taken from `berkeley:`). A file is found by
`file_pattern` or, failing that, by "<A> axis" in its name (spaces or underscores; UTF-8 with or without BOM).

Several measurement conditions of a site go in sub-folders listed in `sources`, each with a variant tag: e.g. the
Berkeley subjects shifted by 2 cm and 4 cm along Z (`Berkeley_data_Zshift_2cm` -> `shift_20mm`,
`Berkeley_data_Zshift_4cm` -> `shift_40mm`) give the axes `X shift_20mm`, `Y shift_40mm`, ..., shown on the same tabs
as our shifted sessions (same subject number = same person in every sub-folder).

* `pns_glm/berkeley.py` reads them into a table in the SAME format as our individual sessions: a value -> status `ok`
  (threshold = the value), `No_PNS` -> `no_stimulation` (censored, drawn at `min(max_slew * tau, max_gradient)`, never
  fitted). Subjects are named `<subject_prefix><n>` (`BK<n>`, `ER<n>`), column `site` = site name. Quality checks (unreadable values, subject information differing between the
  files, thresholds lower than at a shorter rise time, outliers by robust z-score of log G at the same axis x rise time)
  are reported, nothing is removed: list the cells to leave out in `berkeley.exclude`.
* Threshold lines: the project's method, unchanged (`mean_lines.mean_threshold_analysis`): each subject's
  least-squares line, then the mean of the intercepts and of the slopes.
* `python -m pns_glm.cli berkeley [--sites Berkeley Erlangen] [--axes X Y Z] [--sexes F M] [--age-min A] [--age-max B]`:
  summary, checks, lines per site, CSV files in `outputs/<site>/`.
* GUI, sidebar section "External sites" (pick Berkeley and / or Erlangen, then what is shown; Threshold line and
  Subjects tabs; every axis a site has, shifted ones included): thresholds and No_PNS (one colour per site: Berkeley
  orange, Erlangen teal; semi-transparent), each subject's line over its measured rise times, mean line (solid over the rise times measured by
  every line, dashed elsewhere) and, as a separate option, the 25-75 % band of the subjects' lines (at each rise time, percentiles of
  `a_s + b_s * tau` over the lines measured at tau; at least 3 lines). The sex and age filters apply to the external
  sites; the subject filter does not. The age slider covers our ages and the external ones. No_PNS are drawn as one
  triangle per rise time with the number of subjects; external thresholds get the same small horizontal jitter as our
  pulses.
* Comparison with our data (`pns_glm/berkeley_compare.py`; GUI option "compare with our data (tables)";
  `python -m pns_glm.cli compare-berkeley [--sites ...] [--axes X Y Z] [--subjects ...] [--sexes F M] [--age-min A]
  [--age-max B]`, CSV `outputs/<site>/compare_*.csv`; one comparison per ticked site, written below for Berkeley; the
  columns keep the names `berkeley_*` for every site):
  - each of our thresholds (ok -> G50, separated -> bracket midpoint) is placed in the Berkeley distribution at the same
    rise time: Berkeley lines `a_s + b_s * tau` evaluated at our tau, only the lines measured at tau (no extrapolation,
    at least 5 lines); percentile = share of Berkeley values below ours. Under the same population half of our
    thresholds fall outside the Berkeley 25-75 % interval: two-sided binomial test of that count (points treated as
    independent, which is optimistic);
  - our mean line against Berkeley's (R = a_mean, c = a_mean / b_mean, and the line at our rise times inside the
    Berkeley rise times) with a 95 % percentile interval from a bootstrap over the Berkeley subjects
    (`berkeley.compare_n_boot`, `berkeley.compare_seed`). Our side has too few subjects for a bootstrap.

## 13. Self-contained GUI folder

```
python -m pns_glm.cli bundle C:\path\to\PNS_GUI      # --overwrite to replace it
```

Creates a folder with the code, `config.yaml` with relative paths, `data/` (only the session `.txt` files, `subjects_info.xlsx`,
`PNS_Martinos.xlsx`), `simulations/` (CSV + source `.fig` / `Thresholds_*` folders), `external/<site>/` (the external-site threshold files, if
present; flagged in `README_GUI.txt`), `environment.yml` and two launchers: `setup_env.bat` (creates
the conda environment once) and `run_gui.bat` (starts the GUI and opens the browser). It contains participant data:
keep it on secured storage.


## 14. Slides from an outline (`python -m pns_glm.cli slides`)

The deck is described by a YAML outline (text, numbers, figures from `outputs/`) and built in one command; the
layout (16:9, boxes, tables, native charts, speaker notes) is done by `pns_glm/slides.py`, whose
docstring lists the slide types (`title`, `section`, `bullets`, `image`, `table`, `stats`, `bars`, `closing`).

```
python -m pns_glm.cli slides --open                 # slides.local.yaml -> deck.output, opened in PowerPoint
python -m pns_glm.cli slides other.yaml --out x.pptx
```

* Edit the outline, rebuild: changes made directly in PowerPoint are lost at the next build (close the deck in
  PowerPoint before rebuilding, or the file is locked).
* Look: white slides, small centred underlined title, content in rectangles outlined in colour whose text starts
  with a bold lead (`"**Label:** text"`), figure on the left and boxes on the right.
* `deck.template: <file.pptx>`: the deck keeps the theme (fonts, colours) of an existing presentation and reuses its
  first slide as the title slide (its card and motif also frame the section slides); its other slides are left out.
* `skip: true` leaves a slide out without deleting it; `**bold**` inside any text.
* `slides.local.yaml` and `outputs/slides/` hold real results: they are not versioned.
* Needs `python-pptx` (in `environment.yml` / `requirements.txt`).


## 15. Participant data never leaves this computer

Pulse files, subject information, results, simulations, Berkeley data, local settings and decks are git-ignored
(`.gitignore`). On top of that, two git hooks (`.githooks/`) run `python -m pns_glm.cli check-private`:

* **pre-commit** (staged files) and **pre-push** (every commit not yet on GitHub) are refused when they contain a
  data / result file (`outputs/`, `simulations/`, `external/`, `.xlsx`, `.mat`, `.csv`, `.png`, `.pptx`, ...), a
  `*.local.yaml` / `RESULTS_local.md`, a **real subject ID** (the folder names under `data_root/impulse_dir` on this
  machine), a personal path `C:\Users\<name>` or an e-mail address (GitHub noreply excepted);
* enable them once per clone: `git config core.hooksPath .githooks`; they need the `pns_glm` environment (without
  it the commit / push is refused);
* audit everything that is tracked: `python -m pns_glm.cli check-private --all`.

Fictitious test data (`tests/`) use invented names (S000, BK01, ...).


## 16. Settings: everything in config.yaml

No setting is written in the code: the data folders, the gradient limits (`hardware`), the rise-time range of the
figures (`display`), the body models per sex (`simulations.same_sex_models`), the Berkeley axes
(`berkeley.axis_map`, default axes of `berkeley` / `compare-berkeley`), bootstrap counts and seeds. Values specific to
this computer (paths) go in `config.local.yaml`. The code keeps only fallbacks used when a key is missing.
