# Report notes (map to the CS 441 grading rubric)

Raw material for the report template, section by section. Every number comes from the executed
notebooks (`notebooks/0X_*.ipynb`) and `runs/final/`. Figures are in `docs/figures/`.
Write the report in your own words; the video and slides must not be made with AI.

---

## 1. Problem description (15)

**Goal and motivation [5].** A traction motor's rotor magnets lose magnetisation permanently if
overheated, but a production car cannot put a sensor on the spinning rotor. Manufacturers
derate early or oversize motors; production estimators carry about ±15 °C tolerance. We build a
*virtual temperature sensor*: software on the existing controller, no extra hardware.

**Use case [5].** The motor controller runs the model every 0.5 s. It estimates 4 internal
temperatures and turns them into decisions: time until a part reaches its limit at the current
load, maximum current for the next 60 s, and an over-temperature alarm on a 95% upper bound.
Users: powertrain/controls engineers; benefit to drivers is less unnecessary power cutting.
Demo: `streamlit run app/dashboard.py` (and the FastAPI service in `api/`).

**ML formulation [5].** Sequence regression. Input: 7 signals at 2 Hz (ambient, coolant,
u_d, u_q, i_d, i_q, motor speed). Output: 4 temperatures (rotor magnet `pm`, stator yoke,
tooth, winding) at every time step. Torque is excluded (not measured in a car). Metric: MSE in
K² over the 4 targets (also MAE, worst-case error), per session.
Figure: `eda_session20.png` (one input/output example).

## 2. ML approach (40)

**Baseline and approaches [5].** A ladder, each rung answering one question:

| Rung | Model | Question |
| --- | --- | --- |
| 0 | coolant_floor: coolant + per-target offset | how much is there to learn? |
| 1 | linear_raw: ridge on the 7 raw signals (**baseline**) | do instantaneous signals suffice? |
| 2 | linear_ewma: ridge + moving averages + physics features | is memory what matters? |
| 3 | lgbm: LightGBM on the same features | does non-linearity add? |
| 3b | mlp: feed-forward network on the same features | neural net vs trees? |
| 4 | gru: recurrent network on raw inputs | can a network learn the memory itself? |
| 5 | **tnn: thermal neural network (proposed)** | does physics structure beat black boxes? |

The TNN (Kirchgässner et al., 2023, implemented from the paper) is a lumped thermal network whose
conductances and losses are small neural networks of the inputs; the state is integrated in
time, so it cannot drift unboundedly and needs few parameters (822 vs 4,612 for the GRU and
300,000 for LightGBM).

**Training approach and hyperparameters [5].**
- Splits: 6 sessions (58, 60, 62, 65, 72, 74; 21 h) held out as a final real-data check; the
  other 63 sessions (164 h) used for 5-fold **GroupKFold by session**.
- Leakage demonstration: random row K-fold reports 3.76 K², grouped folds 5.15 K² (same model),
  so random splits look about 27% better than reality.
- Feature engineering: physics features (|i|, |u|, apparent power, electrical power, i², i·speed,
  s·speed) and causal exponentially weighted means / std over several time spans.
- Feature selection (notebook 02, section 2):
  - mutual-information filter (`train_mutual_information.png`): the best instantaneous feature
    (u_q) ranks only 18th, so memory features carry the information;
  - forward selection of time spans with grouped CV: none 125.7 → 10 min 16.8 → +30 min 7.09 →
    +5 min 5.55 → +60 min 4.95 → +2 min **4.84 K²** (`train_span_selection.png`);
  - backward elimination of input groups: removing coolant +2875%, physics features +371%,
    EW std +61%, voltages +30%, ambient only +3.2% → **ambient dropped** (it barely varies on
    the bench, so it cannot be learned). Final set: 93 features, spans 2/5/10/30/60 min.
- Hyperparameters, all by grouped CV:
  - ridge alpha curve → alpha = 100 (`train_ridge_alpha.png`);
  - LightGBM random search, 10 configs → num_leaves 63, learning rate 0.05, min_child_samples
    100, colsample 0.8, lambda 10 (CV 7.37 K² vs 8.80 for the worst config);
  - MLP grid, 4 configs → hidden (128, 64), alpha 0.1 (4.89 vs 6.76 K²);
  - GRU (hidden 32) and TNN (hidden 16): Adam, lr 1e-2, 2 s steps, truncated BPTT chunks of
    256 steps, up to 100 epochs with early stopping on 3 inner validation sessions per fold
    (`train_seq_curves.png`).
- Uncertainty: split-conformal one-sided 95% upper bounds from out-of-fold residuals
  (`runs/final/conformal.json`).

**Quality / innovation [30].** Physics-structured model vs black boxes; feature and span
selection; conformal safety bounds; a headroom engine (time-to-limit, max current) built on
the stateful model; three independently structured simulators to make test conclusions
robust to modelling choices.

## 3. Data (40)

**Sources and collection [5].**
- Training: Kaggle *Electric Motor Temperature* (Paderborn University), 185 h, 69 sessions,
  2 Hz, 52 kW PMSM on a test bench. Used for training and model selection only.
- Test: **ThermoBench**, data we designed and generated (the course forbids testing on an ML
  dataset). Pipeline (notebook 03, `sim_pipeline_us06_desert.png`):
  1. public EPA drive cycles (UDDS city, HWFET highway, US06 aggressive; not ML data) →
  2. our vehicle model (mass, drag, rolling resistance, gear ratio; road grade for hills) →
     motor speed and torque →
  3. our motor model, **identified from the training data** by least squares on the d/q
     voltage and torque equations (R² 0.995 / 0.992 / 0.999; two independent estimates of
     the magnet flux agree, 0.112 vs 0.120 Vs), with MTPA control and field weakening →
     i_d, i_q, u_d, u_q (`sim_electrical_validation.png`) →
  4. three thermal simulators → ground-truth temperatures →
  5. realistic sensor noise on the inputs only.

**Curation and organisation [5].**
- Three simulators, structurally different:
  - A: grey-box 4-node network, 17 parameters identified from data;
  - B: 8-node physics network from geometry and materials (Taylor-Couette airgap and
    end-space convection correlations), 11 calibration factors;
  - C: 26-cell radial finite-volume model with separate tooth/slot channels and a 3-cell
    end winding, 11 calibration factors.
- Calibrated on training sessions only; validated open loop (hours, no resets) on the 6
  held-out real sessions: mean RMSE A 4.20 K, B 5.03 K, C 5.12 K; rotor magnet ≈ 7 K is the
  weakest part (`sim_fidelity_session60.png`). B and C agree within 0.1–0.4 K; A differs from
  them by 2.2–3.5 K, a measure of modelling uncertainty.
- 17 scenarios: UDDS/HWFET/US06 × winter (0 °C), mild (25 °C), desert (40 °C), weak pump; hill
  climbs, steep hill then idle, towing in desert heat, hot track laps (pm reaches about 105–108 °C).
- Tiers: B1 main (17 scenarios × 3 simulators = 51 sessions, 50 h); B4 unit variation (3
  simulated motors with ±10% loss/cooling spread × 3 scenarios × 3 simulators = 27 sessions);
  total 78 sessions, 75 h. B2 faults and B3 alarms are computed on B1.
- Each session is labelled `in_range` or `climate_extrapolation` (ambient outside the
  training range 8.8–30.7 °C; 51.5% of samples). Distribution check: `sim_train_vs_test.png`.
- Stored in `data/thermobench/` with a per-session JSON description.

**Quality / effort / innovation [30].** System identification from data, three calibrated and
validated simulators, designed stress scenarios, explicit train/test distribution analysis.

## 4. Experiments & analysis (40)

**Real data (notebook 02)**, MSE K²:

| Model | 5-fold CV | held-out 6 sessions | held-out MAE / max (K) |
| --- | --- | --- | --- |
| coolant_floor | 407.1 | 300.9 | 14.1 / 58.7 |
| linear_raw | 144.1 | 148.9 | 9.4 / 76.4 |
| linear_ewma | 5.00 | 8.49 | 1.49 / 68.0 |
| lgbm | 8.91 | 5.55 | 1.69 / 16.9 |
| mlp | 5.89 | 3.53 | 1.24 / 26.4 |
| gru | 4.63 | 3.85 | 1.43 / 30.3 |
| **tnn** | **3.92** | **3.34** | 1.41 / **7.8** |

Friedman p = 6.5e-54. Against the TNN (paired Wilcoxon, Holm): significantly better than
lgbm, linear_raw, coolant_floor; **not** significantly better than gru, linear_ewma, mlp
(`train_cv_boxplot.png`). Learning curve: `train_learning_curve.png`.

**ThermoBench (notebook 04)**, MSE K²:

| Model | all 51 | sim A | sim B | sim C | in range | extrapolation | unit variation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **tnn** | **13.1** | **8.5** | **15.2** | **15.5** | **6.2** | **19.5** | **14.3** |
| gru | 31.8 | 24.5 | 35.1 | 35.7 | 11.9 | 50.4 | 33.0 |
| linear_ewma | 34.6 | 29.5 | 36.9 | 37.5 | 8.1 | 59.5 | 26.9 |
| lgbm | 35.2 | 28.7 | 38.1 | 38.7 | 15.3 | 53.8 | 29.0 |
| mlp | 38.8 | 31.9 | 42.0 | 42.6 | 17.5 | 58.8 | 39.3 |
| coolant_floor | 207.0 | 234.4 | 193.4 | 193.2 | 239.2 | 176.8 | 217.7 |
| linear_raw | 490.6 | 506.2 | 482.5 | 483.1 | 69.3 | 886.5 | 219.4 |

- TNN: MAE 2.7 K, worst 20.2 K; per target MSE pm 20.6, yoke 8.7, tooth 9.1, winding 13.9.
- Significance: Friedman p = 1.6e-41; TNN vs each other model, Holm-corrected Wilcoxon
  p < 0.001, TNN better in 45–51 of 51 sessions; bootstrap 95% CI of the gap vs GRU
  13.7–23.6 K². Ranking identical on all 3 simulators (rank 1 everywhere).
- B2 faults (TNN): clean 13.1, noise 13.1, 10% dropouts 13.1, 2 °C ambient bias 11.1, stuck
  coolant sensor 16.1; same ordering for all models.
- B3 alarms (threshold = 95th percentile of truth): on the upper bound the TNN catches 64%
  of events, median lead 102 s, 0.05 false alarms/h; on the estimate only 9%.
- Coverage of the 95% upper bound on ThermoBench: TNN 64% (vs 95% on real held-out data).
- Physics property tests: TNN passes cooldown, current monotonicity, determinism and 6 h
  boundedness; fails the coolant-shift test (as do all learned models except lgbm).
- Figures: `test_mse_by_simulator.png`, `test_scenario_heatmap.png`, `test_examples_pm.png`.

**Conclusions (well-justified).**
1. Memory is the dominant factor: adding moving averages cuts ridge error 29× (144 → 5.0).
2. On bench data the top models are statistically tied; on the self-designed driving test the
   physics-structured TNN is clearly and significantly best, consistently across 3 simulators,
   climates, faults and unit variation. Black-box models that fit bench data well (MLP 3.5 K²)
   transfer poorly (38.8 K²).
3. Everything degrades outside the training climate; the TNN degrades least (6.2 → 19.5).
4. Uncertainty bounds learned on bench data do not transfer to new conditions (64% coverage):
   a safety system needs recalibration or wider bounds under distribution shift.

**Honest limitations.** Ground truth comes from simulators with 4–5 K fidelity (rotor ≈ 7 K),
so differences smaller than that are not meaningful; geometry/vehicle parameters are
assumptions; some rotor calibration factors hit bounds (effective, not physical, values; see
notebook 03); one motor only.

Targets set at the proposal stage vs achieved (TNN): real held-out MAE 1.41 K overall
(target ≤ 2 K rotor / ≤ 1.5 K stator) and worst 7.8 K (target ≤ 8 K) — met on real data;
on ThermoBench coverage (64% vs ≥ 95%) and alarm recall (64% vs ≥ 95%) are **not** met.

## 5. Video (30), done by the group, no AI

Hard limits (slide template): **at most 5 min without a demo, at most 6 min with the demo.**
Follow the slide template's order: problem (≤ 1 min); approach: pipeline with exact inputs and
outputs, one input/output example (`eda_session20.png`), proposed method and baselines, data
collection/curation with sizes and how the test set was built (2–3 min); results: metrics,
quantitative results, analysis, conclusions (1–2 min); optional dashboard demo (≤ 1 min,
`streamlit run app/dashboard.py`). Put names and NetIDs on the title slide. Upload publicly
viewable (YouTube unlisted or Drive "anyone with the link") and paste the link in the report.

## 6. Checklist (avoid penalties)

- [ ] **Code link** (−30 if missing): push this repo and put the GitHub URL in the report.
- [ ] **Data link/description**: `data/thermobench/` is in the repo; Kaggle link for training.
- [ ] **Group contributions** (−10 if missing): list each member and what they did.
- [ ] **Test data not from an ML source** (−20): ThermoBench is generated by us from EPA cycles
      and our own identified/calibrated models; say this explicitly in the report.
- [ ] Acknowledgements: dataset authors, TNN paper, EPA cycles, and AI assistance used for
      code/documentation.
- [ ] Mark pages for each graded section in Gradescope; add all group members.
