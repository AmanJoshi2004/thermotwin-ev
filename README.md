# ThermoTwin

**A virtual temperature sensor and thermal headroom forecaster for EV traction motors.**
CS 441 (Applied Machine Learning) final project.

**Presentation video, dashboard demo and slides:** [Google Drive folder](https://drive.google.com/drive/folders/1dGIzzx15FH2TkgtCrM10dLluS6jIwxpg)

An electric car cannot put a temperature sensor on its spinning rotor, so it guesses the
magnet temperature and cuts power early to be safe. ThermoTwin estimates the four internal
temperatures of a permanent magnet synchronous motor (rotor magnet, stator yoke, stator
tooth, stator winding) every 0.5 s from signals the controller already has. It then answers
the practical question: **how long can the motor hold this load, and how much current can it
take, before something overheats?**

- **Training data:** [Electric Motor Temperature (Kaggle)](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature),
  185 h of 2 Hz test-bench data from a 52 kW motor, 69 sessions. Used **only for training**
  and model selection (6 sessions are held out as a final real-data check).
- **Test data:** *ThermoBench*, **simulated** driving data that we generate ourselves (the course
  does not allow evaluating on a dataset curated for ML). See [Testing](#testing-thermobench).
- **Models:** a ladder from a trivial baseline to a physics-structured thermal neural network
  (TNN), tuned with session-based k-fold cross-validation and feature selection.

See [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for the plan and insights.

---

## Notebooks (the main deliverable)

| Notebook | What it does | Run time |
| --- | --- | --- |
| [`01_data_and_eda`](notebooks/01_data_and_eda.ipynb) | training data: sessions, distributions, correlations | < 1 min |
| [`02_feature_selection_and_training`](notebooks/02_feature_selection_and_training.ipynb) | GroupKFold CV, leakage demo, feature selection (mutual information, forward selection of time scales, input ablation, tree importance), hyperparameter search, 7 models, significance tests, learning curve, final models in `runs/final` | ~1 h (set `QUICK = True` for ~10 min) |
| [`03_simulated_test_data`](notebooks/03_simulated_test_data.ipynb) | builds ThermoBench: motor identification, 3 calibrated thermal simulators, fidelity check, drive-cycle scenarios | < 1 min (calibration loaded from file) |
| [`04_evaluation_on_thermobench`](notebooks/04_evaluation_on_thermobench.ipynb) | final test: accuracy per simulator and scenario, significance tests, sensor faults, alarms, unit variation, headroom demo | a few min |

The notebooks are written from `notebooks/src/*.py` by `python notebooks/_build.py` (plain Python
is easier to review and diff). Edit the `.py` files, rebuild (this clears outputs), then execute:
`jupyter nbconvert --to notebook --execute --inplace notebooks/0X_*.ipynb` (or Run All in Jupyter).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; skip if you have torch
pip install -r requirements.txt && pip install -e . && pip install jupyter
pytest -q                                                # unit tests on generated data, a few seconds
```

Get the data (the Kaggle file needs no account through this URL; or download it from the page):

```bash
curl -L -o data/emt.zip https://www.kaggle.com/api/v1/datasets/download/wkirgsn/electric-motor-temperature
unzip data/emt.zip -d data && rm data/emt.zip          # -> data/measures_v2.csv
python scripts/download_epa_cycles.py                    # -> data/cycles/
```

Then run the notebooks in order (01 → 04). The command-line equivalents of notebook 03 are:

```bash
python -m thermotwin.sim.calibrate     # ~10 min: identify the motor, calibrate 3 simulators -> data/sim/
python -m thermotwin.sim.testset       # ~10 s: generate ThermoBench -> data/thermobench/
python -m thermotwin.bench.run --run runs/final          # ThermoBench report -> runs/final/thermobench/
```

Demo:

```bash
streamlit run app/dashboard.py                           # http://localhost:8501, run folder runs/final
```

The dashboard replays a ThermoBench scenario or a recorded session (▶ Play or the time slider)
and shows the model estimate (red) against the true temperature (blue), the 95% upper bound,
a 10-minute forecast, time to limit and the maximum safe current. A recording is in the
Drive folder linked above.

**macOS note:** LightGBM and PyTorch each bring their own OpenMP library. `import thermotwin`
imports LightGBM first and makes PyTorch single-threaded on macOS, which avoids a crash and a
deadlock. Import `thermotwin` before `torch` in your own scripts.

## What is in the repo

```
notebooks/           01-04 (see above); src/ holds their Python sources
src/thermotwin/
  config.py          columns, held-out sessions, EWMA spans, demo temperature limits
  data.py            load + validate measures_v2.csv
  features.py        physics features + causal moving averages (batch and streaming, identical)
  splits.py          session-based splits and GroupKFold (never random rows)
  models/
    tabular.py       coolant floor, ridge (raw / EWMA), LightGBM, MLP
    sequence.py      GRU, thermal neural network (TNN)
  physics.py         motor electrical model identified from data (MTPA + field weakening)
  sim/               the test-data simulators
    network.py       batched implicit thermal-network solver + loss model
    simulators.py    A: grey-box 4-node, B: physics 8-node, C: finite-volume 26-cell
    calibrate.py     calibrate on training sessions, fidelity on held-out sessions
    testset.py       generate ThermoBench (scenarios x simulators x motor units)
  bench/             ThermoBench scenarios, faults, property tests, scoring (evaluate.py), runner
  conformal.py       one-sided 95% upper bounds (+ adaptive conformal)
  headroom.py        time to limit, max sustainable current
  train.py           command-line training (used by CI with --synthetic)
app/dashboard.py     Streamlit dashboard
tests/               unit tests (GitHub Actions on every push)
```

## The model ladder

| Rung | Model | Question it answers |
| --- | --- | --- |
| 0 | `coolant_floor`: coolant + offset | How much is there to learn? |
| 1 | `linear_raw`: ridge on 7 raw signals | Can instantaneous signals explain temperature? |
| 2 | `linear_ewma`: ridge + moving averages | Is memory what matters? |
| 3 | `lgbm`: LightGBM on the same features | What does non-linearity add? |
| 3b | `mlp`: neural network on the same features | Does a neural network on features beat trees? |
| 4 | `gru`: recurrent network | Can a network learn the memory itself? |
| 5 | `tnn`: thermal neural network (**proposed**) | Does physics structure beat black boxes? |

Inputs: `ambient, coolant, u_d, u_q, i_d, i_q, motor_speed`. `torque` is excluded (derived
from currents, not measurable in a car). Targets: `pm, stator_yoke, stator_tooth, stator_winding`.
Feature set, time scales and hyperparameters are chosen by grouped cross-validation in
notebook 02 (results in `runs/final/training_summary.json`).

## Testing: ThermoBench (simulated, designed by us)

The Kaggle sessions are used for training and model selection only. The official test suite is
generated in notebook 03:

1. **Motor model identified from the training data.** Least squares on the d/q voltage and
   torque equations (R² 0.99 to 0.999). Replayed on held-out sessions it reproduces the measured
   currents and voltages (correlation 0.97 to 0.999).
2. **Three structurally different thermal simulators** of the same motor, each calibrated on
   the training sessions only and checked on the 6 held-out real sessions (open loop over
   hours: 4.2 to 5.1 K mean RMSE, stator 2 to 5 K):
   - A: grey-box 4-node network, all 17 parameters identified from data
   - B: 8-node physics network from geometry and materials (Taylor-Couette airgap, end-space
     convection), 11 calibrated factors
   - C: 26-cell finite-volume model (radial conduction, separate tooth and slot channels,
     3-cell end winding), 11 calibrated factors
3. **Driving scenarios:** EPA UDDS, HWFET and US06 cycles through a vehicle model in winter,
   mild, desert and weak-pump conditions, plus hill climbs, towing, a cool-down and hot track
   laps. Sensor noise is added to the inputs.

Tiers: **B1** accuracy against the simulated truth, per simulator and scenario, plus physics
property tests. **B2** sensor faults (noise, stuck coolant sensor, dropped samples, ambient
bias). **B3** over-temperature alarms (recall, lead time, false alarms per hour). **B4**
simulated motors whose losses and cooling differ by about 10%. Winter (0 °C) and desert (40 °C)
air lie outside the training range (8.8 to 30.7 °C) and are reported separately as *climate
extrapolation*.

Geometry, materials and vehicle parameters are stated assumptions (the motor's drawings are
not public); calibration corrects their overall scale, and conclusions are drawn only where
all three simulators agree.

## Results

Proposed model: **TNN** (thermal neural network). Mean squared error in K² over the 4 targets
(lower is better); full tables and plots in notebooks 02 and 04, raw numbers in `runs/final/`.

| Model | 5-fold grouped CV (Kaggle) | 6 held-out real sessions | **ThermoBench (test)** | ThermoBench, in training climate | ThermoBench, outside it |
| --- | --- | --- | --- | --- | --- |
| coolant_floor | 407.1 | 300.9 | 207.0 | 239.2 | 176.8 |
| linear_raw (baseline) | 144.1 | 148.9 | 490.6 | 69.3 | 886.5 |
| linear_ewma | 5.00 | 8.49 | 34.6 | 8.1 | 59.5 |
| lgbm | 8.91 | 5.55 | 35.2 | 15.3 | 53.8 |
| mlp | 5.89 | 3.53 | 38.8 | 17.5 | 58.8 |
| gru | 4.63 | 3.85 | 31.8 | 11.9 | 50.4 |
| **tnn** | **3.92** | **3.34** | **13.1** | **6.2** | **19.5** |

- On ThermoBench the TNN is best on all three simulators (TNN 1st and GRU 2nd on A, B and C; only ridge and
  LightGBM swap 3rd/4th on A) and
  significantly better than every other model (Friedman p ≈ 1e-41; paired Wilcoxon with Holm
  correction, p < 0.001 against each; it wins 45 to 51 of the 51 sessions). Mean absolute error
  2.7 K, worst error 20 K.
- On the real-data CV its lead over GRU, ridge and MLP is *not* significant: the self-designed
  test separates models that bench data cannot (the MLP is 3.5 K² on held-out bench sessions but
  38.8 K² on ThermoBench).
- All models degrade in climates outside the training range (0 °C, 40 °C); the TNN least.
- Limits: conformal 95% upper bounds calibrated on bench data cover only about 64% of
  ThermoBench samples, and alarm recall is 64% (TNN, upper bound). The simulators reproduce real
  held-out sessions to 4.2 to 5.1 K RMSE (rotor magnet about 7 K).

Report material, mapped to the grading rubric: [docs/REPORT_NOTES.md](docs/REPORT_NOTES.md).

## Credits

Dataset: W. Kirchgässner, O. Wallscheid, J. Böcker, Paderborn University (cite as the Kaggle
page asks). TNN idea: Kirchgässner et al., *Thermal neural networks: Lumped-parameter thermal
modeling with state-space machine learning*, 2023. Our implementation is written from the
paper. AI assistance (Claude) was used to draft code and documentation, as the course allows.
