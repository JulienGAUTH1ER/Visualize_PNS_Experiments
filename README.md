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

### Adding subjects, axes or rise times
1. Copy the new subject folder (with its `pns_data` folder) under `Impulse_meas\`.
2. Add one row per new subject to `subjects_info.xlsx` (the subject name must equal the folder name).
3. Run `python -m pns_glm.cli run-all` again, or press **Reload data from disk** in the GUI.

New axes and rise times are detected from the files; no code change is needed. Read `outputs\quality_report.md` after each parse: it
lists missing demographics, `n/a` values, duplicate sessions, sessions without stimulation and axes with too few subjects.

## 4. Commands
```
python -m pns_glm.cli run-all [--covariates age sex bmi] [--mixed] [--bootstrap 500]   # everything below in one go
python -m pns_glm.cli parse            # tidy table + data-quality report
python -m pns_glm.cli fit              # model per axis
python -m pns_glm.cli lines            # population + per-subject lines with bootstrap intervals
python -m pns_glm.cli subject-curves   # one 0/1 curve per subject x axis x rise time
python -m pns_glm.cli plot             # static figures
python -m pns_glm.cli scaling          # axis scaling between subjects (section 10)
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
| `scaling_single_axis_factors.csv` | scale factor of X, Y, Z per (reference, target) pair, rise times used, interval if bootstrapped |
| `scaling_rule_errors.csv`, `scaling_rule_summary.csv` | prediction error of each rule per pair x combined axis; mean over pairs, rank, number of wins |
| `scaling_predictions.csv` | every predicted point: rise time, reference value, factor, prediction, measurement, error (%) |
| `scaling_unusable_sessions.csv` | sessions left out of the scaling (no usable threshold) and why |
| `figures/` | `axis_<axis>_line.png`, `axis_<axis>_subject_lines.png`, `curves_<subject>_<axis>.png` (`+` -> `p`, `-` -> `m`), `scaling_<reference>_to_<target>.png`, `scaling_rule_errors.png`, `scaling_single_axis_factors.png` |

Status values. Model: `ok | no_data | no_stimulation | all_stimulation | not_converged`. Individual session:
`ok | separated | no_stimulation | all_stimulation | single_level | slope_not_positive | too_few_pulses`. A status other than `ok`
is never replaced by an invented number: the bracket or the censoring is reported instead.

## 6. Interactive GUI (`python -m pns_glm.cli gui`, then open http://127.0.0.1:8050)
* **Left column, changes with the tab.** Always: subjects (empty = all), sex and age filters, uncertainty (bootstrap), exports.
  *Threshold line / Subjects / Model & data:* axis; covariates (age, sex, BMI), covariate x tau terms, GLM or mixed model, penalty;
  covariate values of the line (sliders / menu, instant, no refit); display options.
  *Axis scaling:* reference subject, pair shown in the figure, combined axes to predict, rules drawn, session options.
* **Threshold line:** G50(tau) + band, pulses (red = stimulated, green = not stimulated), individual G50 with 95% CI, parameter table.
* **Subjects:** line of each subject (solid = mixed, dashed = separate), highlight one subject and see its 0/1 curves per rise time.
* **Model & data:** coefficients, flags, data-quality messages.
* **Axis scaling:** glossary, prediction figure of one (reference, target) pair, prediction error of each rule (figure + tables),
  scale factors of the single axes (figure + table). See section 10.
* **Bootstrap on demand (uncertainty only, it never changes a value):** press *Compute bootstrap* (subjects are resampled, 200 replicates by default, from a few seconds to a minute).
  The result is cached for that model and those covariate values; moving a covariate afterwards falls back to the delta-method band
  until you recompute.
* **Exports:** *Figure* (PNG / SVG / PDF of the current view), *Interactive HTML* (self-contained), *ZIP* with betas + SE, line parameters,
  curves, per-subject lines, individual G50, the pulses used and `selection.json` (all settings, bootstrap used or not, flags).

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
          scaling.py                                           axis scaling between subjects
          gui/ state.py figures.py app.py                      interactive explorer
          cli.py                                               commands
tests/    parsing, models, lines, scaling, GUI back-end, end-to-end
```

## 10. Axis scaling between subjects
**Question.** Can a combined axis (X+Y, X+Z, Y+Z) of one subject be predicted from another subject's measurement on that same combined
axis, using only how the two subjects differ on the single axes X, Y and Z?

### Words used
| Word | Meaning |
|---|---|
| Reference | the subject whose measured curves are used to make the prediction |
| Target | the subject whose combined axis is predicted; its combined-axis measurements are only used to check the prediction |
| Straight line | least-squares line G = a + b x rise time through the measured points of one subject on one axis (the shape of a PNS threshold line). Measured points are never joined to each other. In the figures the line is extended from rise time 0 to the edge; the pale part lies outside the measured rise times and is display only |
| Scale factor | target threshold / reference threshold on one single axis: **one value per axis and per pair** |
| Rule | how the scale factors of the single axes become one factor for a combined axis |
| Prediction error | typical distance between prediction and measurement, in % (10% = on average 10% off) |
| Bootstrap interval | range compatible with the measurement uncertainty of each threshold (95%); it never changes a value |

### Method
1. **Thresholds.** One threshold per subject x axis x rise time (individual G50, `subject_tau_curves.csv`). `ok` sessions use their G50;
   `separated` sessions use the middle of the bracket [highest No, lowest Yes] (option `separated_value: g50` uses the Firth G50).
   Other statuses are left out and listed in `scaling_unusable_sessions.csv`.
2. **Reference value at a rise time.** Read on the reference's straight line on that axis, only inside its measured rise times
   (never extrapolated). Option `interpolate: false` / `--no-interpolate`: only rise times measured on both subjects, measured values.
   Target values are always the measured ones.
3. **Scale factor of a single axis** (X, Y, Z) = geometric mean of target / reference over the common rise times.
   0.80 means the target needs on average 20% less gradient than the reference on that axis; 1.15 means 15% more.
   The reverse pair gives about the inverse factor.
4. **Rule -> one factor for the combined axis.** `no_scaling` (factor 1), `factor_X` / `factor_Y` / `factor_Z` (the factor of one
   component axis), `geometric_mean`, `arithmetic_mean`, `smallest`, `largest` (of the component axes), `best_axis` (the component
   axis whose factor best predicts the OTHER combined axes of the same pair; never chosen on the axis it predicts).
5. **Prediction** = rule factor x reference value on the combined axis, at each rise time measured on the target.
   **Error** = log RMSE between prediction and measurement, shown as % (`100 x (exp(rmse) - 1)`).
6. **Observed factor** (information only): the factor measured directly on the combined axis, i.e. what a perfect rule would give.
7. **Uncertainty (optional).** Each threshold is redrawn within its own uncertainty (`ok`: profile-likelihood CI; `separated`: uniform
   in the bracket), everything is recomputed, 2.5 / 97.5 percentiles. The main values are computed without bootstrap.

Reference: `each` = every subject in turn (all ordered pairs), or a fixed subject. Options: `config.yaml`, section `scaling:`.

### Commands
```
python -m pns_glm.cli scaling                       # every subject in turn as reference, intervals with lines.n_boot draws
python -m pns_glm.cli scaling --bootstrap 0         # no interval (fast)
python -m pns_glm.cli scaling --reference <subject>  # one fixed reference
python -m pns_glm.cli scaling --statuses ok         # control: ok sessions only
python -m pns_glm.cli scaling --no-interpolate      # control: same rise times only
```

### Results
Results on real subjects are not versioned (they identify the participants). Keep them next to the project in `RESULTS_local.md` (ignored by git).

### Limits
* **Two subjects** = one pair seen in both directions: the results can contradict a common rule, not prove one.
* **Few rise times:** the factors of Y and Z rest on 2 rise times each.
* **One factor per axis** assumes the ratio between subjects does not change with the rise time.
* **Separated sessions and the straight line** add uncertainty (bracket midpoints, values read on the line); see the controls.
* **The reference's own measurement error** on the combined axis goes straight into the prediction.
