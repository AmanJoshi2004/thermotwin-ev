# Report notes

These are our working notes for the final report, organised by the CS 441 rubric (points in
brackets). Every number here comes from the executed notebooks (`notebooks/0X_*.ipynb`) or from
`runs/final/`, and the figures are in `docs/figures/`. The report itself should be written in our
own words; the video and slides must be made without AI.

---

## 1. Problem description (15)

**Goal and motivation [5].** Electric car motors use permanent magnets in the rotor, and if those
magnets get too hot they lose strength for good. The problem is that you can't put a temperature
sensor on a part that spins at 6000 rpm, so manufacturers either cut power early to be safe or
build a bigger motor than they need. Production estimators are said to carry around ±15 °C
uncertainty. We want a *virtual sensor*: software on the existing motor controller that estimates
the temperatures from signals the controller already has, with no extra hardware.

**Use case [5].** The controller runs our model every 0.5 s. It estimates four internal
temperatures and turns them into decisions the car can act on:
- how long until a part hits its limit if the driver keeps the current load,
- the maximum current that is safe for the next 60 s,
- an over-temperature alarm based on a 95% upper bound.

The people who would use this are powertrain and controls engineers. For drivers it would mean
less unnecessary power cutting. We have a working demo (`streamlit run app/dashboard.py`) and a
small API in `api/`.

**ML formulation [5].** This is sequence regression.
- Input: 7 signals at 2 Hz (ambient, coolant, u_d, u_q, i_d, i_q, motor speed).
- Output: 4 temperatures at every time step (rotor magnet `pm`, stator yoke, stator tooth,
  stator winding).
- We leave torque out on purpose, because a production car doesn't measure it.
- Main metric: MSE in K² over the four targets, computed per session. We also report MAE and the
  worst-case error.
- Figure: `eda_session20.png` shows one example of inputs and outputs.

## 2. ML approach (40)

**Baseline and approaches [5].** We built a "ladder" of models where each step answers one
question:

| Step | Model | Question it answers |
| --- | --- | --- |
| 0 | coolant_floor: coolant temperature + a fixed offset per target | how much is there to learn at all? |
| 1 | linear_raw: ridge on the 7 raw signals (**baseline**) | are the instantaneous signals enough? |
| 2 | linear_ewma: ridge + moving averages + physics features | is memory what matters? |
| 3 | lgbm: LightGBM on the same features | does non-linearity help? |
| 3b | mlp: feed-forward network on the same features | neural net vs trees? |
| 4 | gru: recurrent network on the raw inputs | can a network learn the memory itself? |
| 5 | **tnn: thermal neural network (proposed)** | does physics structure beat black boxes? |

The TNN follows Kirchgässner et al. (2023); we implemented it ourselves from the paper. It is a
small thermal circuit (nodes connected by heat conductances), but the conductances and the heat
losses are predicted by small neural networks from the inputs. The state is integrated over time,
so it can't drift off to infinity, and it needs very few parameters: 822, against 4,612 for the
GRU and about 300,000 for LightGBM.

**Training approach and hyperparameters [5].**
- *Splits.* We held out 6 sessions (58, 60, 62, 65, 72, 74; 21 h) as a final check on real data.
  The other 63 sessions (164 h) were used for 5-fold cross-validation, always grouped by session
  (GroupKFold).
- *Why grouped.* Neighbouring rows are 0.5 s apart and nearly identical, so a random split leaks.
  We measured it: with the same model, random row folds give 3.76 K² and grouped folds give
  5.15 K². Random splitting would have made us look about 27% better than we are.
- *Feature engineering.* Physics-motivated features (|i|, |u|, apparent power, electrical power,
  i², i·speed, s·speed), plus causal exponentially weighted means and standard deviations over
  several time spans.
- *Feature selection* (notebook 02, section 3). We used three different methods:
  - *Mutual-information filter* (`train_mutual_information.png`). The best instantaneous feature
    (u_q) only ranks 18th; almost everything above it is a moving average. So memory is where the
    information is.
  - *Forward selection of time spans* with grouped CV. Ridge error goes 125.7 (no averages)
    → 16.8 (10 min) → 7.09 (+30 min) → 5.55 (+5 min) → 4.95 (+60 min) → 4.84 K² (+2 min). We
    stopped once a step improved by less than 2%, so the 20-minute and 2-hour spans were not added
    (`train_span_selection.png`).
  - *Backward elimination of input groups.* Removing coolant costs +2875%, the physics features
    +371%, the EW standard deviations +61%, the voltages +30%, and ambient only +3.2%. Our rule was
    to drop anything costing less than 5%, so ambient went. It barely varies on the bench, so there
    is little to learn from it. We end up with 93 features on spans of 2, 5, 10, 30 and 60 min.
- *Hyperparameters*, all chosen by grouped CV:
  - Ridge: alpha swept from 0.1 to 1e6; the minimum is at 100 (`train_ridge_alpha.png`).
  - LightGBM: random search over 10 configurations. The best was num_leaves 63, learning rate
    0.05, min_child_samples 100, colsample 0.8, lambda 10, with 7.37 K² against 8.80 for the worst.
  - MLP: grid over 4 configurations. The best was (128, 64) with alpha 0.1, at 4.89 K² against
    6.76 for the same network with weaker regularisation.
  - GRU (hidden 32) and TNN (hidden 16): Adam, learning rate 1e-2, 2 s steps, truncated
    backpropagation over chunks of 256 steps, up to 100 epochs, with early stopping on 3 separate
    validation sessions in every fold (`train_seq_curves.png`). We used the settings from the TNN
    paper, adapted to our step size, rather than searching them (see limitations).
- *Uncertainty.* One-sided 95% upper bounds by split-conformal prediction on the out-of-fold
  residuals (`runs/final/conformal.json`).

**Quality / innovation [30].** What we think makes this more than a standard model comparison:
- a physics-structured model compared fairly against black-box models;
- three kinds of feature selection, with the results feeding straight into the final feature set;
- conformal safety bounds, and a "headroom" engine (time to limit, maximum current) that runs the
  stateful model forward;
- three independently built simulators, so our test conclusions don't depend on one modelling
  choice.

## 3. Data (40)

**Sources and collection [5].**
- *Training.* The Kaggle *Electric Motor Temperature* dataset from Paderborn University: 185 h,
  69 sessions at 2 Hz, recorded on a test bench with a 52 kW permanent magnet motor. We used it
  only for training and model selection.
- *Test.* **ThermoBench**, which we designed and generated ourselves, since the course doesn't
  allow testing on an existing ML dataset. The pipeline (notebook 03, `sim_pipeline_us06_desert.png`)
  has five steps:
  1. Public EPA drive cycles: UDDS (city), HWFET (highway) and US06 (aggressive). These are
     regulatory speed traces, not ML data.
  2. Our vehicle model (mass, drag, rolling resistance, gear ratio, road grade for hills) turns
     vehicle speed into motor speed and torque.
  3. Our motor model turns those into i_d, i_q, u_d, u_q. We **identified it from the training
     data** with least squares on the d/q voltage and torque equations: R² 0.995, 0.992 and 0.999.
     As a sanity check, the voltage and torque equations give two independent estimates of the
     magnet flux, 0.112 and 0.120 Vs, which agree within 7%. MTPA control and field weakening are
     included (`sim_electrical_validation.png`).
  4. Three thermal simulators produce the ground-truth temperatures.
  5. We add realistic sensor noise to the inputs only.

**Curation and organisation [5].**
- *Three simulators*, deliberately built differently:
  - A: a grey-box 4-node network with 17 parameters identified from data;
  - B: an 8-node physics network built from geometry and materials (with standard convection
    correlations for the air gap and end space) and 11 calibration factors;
  - C: a 26-cell radial finite-volume model with separate tooth and slot channels and a 3-cell
    end winding, also with 11 calibration factors.
- *Calibration and validation.* All three are calibrated on training sessions only, then checked
  open loop (hours of simulation with no resets) on the 6 held-out real sessions. Mean RMSE is
  4.20 K for A, 5.03 K for B and 5.12 K for C. The rotor magnet is the weakest part at about 7 K
  (`sim_fidelity_session60.png`). B and C agree with each other within 0.1 to 0.4 K, while A
  differs from them by 2.2 to 3.5 K. We read that gap as a measure of modelling uncertainty.
- *Scenarios.* 17 in total: UDDS, HWFET and US06 under four conditions each (winter 0 °C, mild
  25 °C, desert 40 °C, weak pump), plus hill climbs, a steep hill followed by idling, towing in
  desert heat and hot track laps. In the track scenario the magnet reaches about 105 to 108 °C.
- *Tiers.* B1 is the main set: 17 scenarios × 3 simulators = 51 sessions, 50 h. B4 is unit
  variation: 3 simulated motors with ±10% spread in losses and cooling × 3 scenarios × 3 simulators
  = 27 sessions. That is 78 sessions and 75 h in total. B2 (sensor faults) and B3 (alarms) are
  computed on B1.
- *Distribution shift.* Each session is labelled `in_range` or `climate_extrapolation`. The second
  means ambient is outside the training range of 8.8 to 30.7 °C, which applies to 51.5% of
  samples. Speeds, torques and currents stay inside the training envelope. See
  `sim_train_vs_test.png`.
- Everything is stored in `data/thermobench/` with a JSON description for each session.

**Quality / effort / innovation [30].**
- the motor's electrical model is identified from data;
- three simulators are calibrated and validated against held-out real data;
- the stress scenarios are designed by us;
- the shift between training and test data is analysed explicitly.

## 4. Experiments and analysis (40)

**Real data (notebook 02)**, MSE in K²:

| Model | 5-fold CV | held-out 6 sessions | held-out MAE / max (K) |
| --- | --- | --- | --- |
| coolant_floor | 407.1 | 300.9 | 14.1 / 58.7 |
| linear_raw | 144.1 | 148.9 | 9.4 / 76.4 |
| linear_ewma | 5.00 | 8.49 | 1.49 / 68.0 |
| lgbm | 8.91 | 5.55 | 1.69 / 16.9 |
| mlp | 5.89 | 3.53 | 1.24 / 26.4 |
| gru | 4.63 | 3.85 | 1.43 / 30.3 |
| **tnn** | **3.92** | **3.34** | 1.41 / **7.8** |

The models clearly differ overall (Friedman p = 6.5e-54). Compared one by one with the TNN
(paired Wilcoxon, Holm-corrected), only LightGBM and the two baselines are significantly worse.
**The GRU, linear_ewma and MLP are statistically tied with the TNN on bench data.** The TNN
actually has the lower error in only 18 to 27 of the 63 sessions against those three. Its
advantage is consistency: its worst session is about 17 K², while the others have a few sessions
in the hundreds (`train_cv_boxplot.png`). By MAE the MLP is slightly better (1.24 vs 1.41 K on
held-out data).

The learning curve (`train_learning_curve.png`) shows LightGBM still improving at 164 h, while
ridge levels off after about 35 h.

**ThermoBench (notebook 04)**, MSE in K²:

| Model | all 51 | sim A | sim B | sim C | in range | extrapolation | unit variation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **tnn** | **13.1** | **8.5** | **15.2** | **15.5** | **6.2** | **19.5** | **14.3** |
| gru | 31.8 | 24.5 | 35.1 | 35.7 | 11.9 | 50.4 | 33.0 |
| linear_ewma | 34.6 | 29.5 | 36.9 | 37.5 | 8.1 | 59.5 | 26.9 |
| lgbm | 35.2 | 28.7 | 38.1 | 38.7 | 15.3 | 53.8 | 29.0 |
| mlp | 38.8 | 31.9 | 42.0 | 42.6 | 17.5 | 58.8 | 39.3 |
| coolant_floor | 207.0 | 234.4 | 193.4 | 193.2 | 239.2 | 176.8 | 217.7 |
| linear_raw | 490.6 | 506.2 | 482.5 | 483.1 | 69.3 | 886.5 | 219.4 |

- *TNN accuracy.* MAE 2.7 K and worst error 20.2 K. Per target: pm 20.6, yoke 8.7, tooth 9.1,
  winding 13.9 K².
- *Significance.* Friedman p = 1.6e-41. Against every other model, Holm-corrected Wilcoxon gives
  p < 0.001, and the TNN wins 45 to 51 of the 51 sessions. The bootstrap 95% CI of its lead over
  the GRU is 13.7 to 23.6 K².
- *Ranking.* The TNN is 1st and the GRU 2nd on all three simulators. The only change is that
  linear_ewma and LightGBM swap 3rd and 4th on simulator A.
- *Per scenario* (`test_scenario_heatmap.png`). The TNN isn't best everywhere: linear_ewma beats
  it on two in-range highway scenarios (hwfet_mild 5.0 vs 8.2, hwfet_weak_pump 8.6 vs 9.8). The
  TNN's big wins are in the climate-extrapolation scenarios, for example udds_desert 2.1 against
  28.9 or more. The hardest scenario for everyone is us06_track_hot (TNN 60.8).
- *Hot scenarios* (`test_examples_pm.png`). Every model underestimates the magnet. In
  us06_track_hot the TNN is about 15 to 17 K low, which is the dangerous direction for protection.
- *B2, sensor faults (TNN).* Clean 13.1, noise 13.1, 10% dropouts 13.1, 2 °C ambient bias 11.1,
  stuck coolant sensor 16.1. Every model keeps the same order under every fault.
- *B3, alarms* (threshold = 95th percentile of the true temperature). On its upper bound the TNN
  catches 64% of events, with a median warning of 102 s and 0.05 false alarms per hour. On the
  point estimate it catches only 9%.
- *Coverage.* The 95% upper bound holds 64% of the time on ThermoBench, against 95.1% on the real
  held-out data.
- *Physics checks.* The TNN passes cooldown, current monotonicity, determinism and 6-hour
  boundedness. It fails the coolant-shift test, as do all learned models except LightGBM.
- Figures: `test_mse_by_simulator.png`, `test_scenario_heatmap.png`, `test_examples_pm.png`.

**What we conclude.**
1. **Memory matters most.** Adding moving averages cuts the ridge error by 29× (144 → 5.0 K²).
   The choice of features mattered more than the choice of model.
2. **The self-designed test separates models that bench data can't.** On bench data the top four
   models are statistically tied. On ThermoBench the TNN is clearly and significantly the best,
   on every simulator, in both climate groups, under faults and under unit variation. The MLP
   shows the gap best: 3.5 K² on held-out bench sessions, 38.8 K² on ThermoBench. Fitting the bench
   well doesn't mean transferring well.
3. **Everything gets worse outside the training climate,** but the TNN degrades the least
   (6.2 → 19.5 K², 3.2×, against 3.4 to 7.3× for the others).
4. **Our uncertainty bounds don't survive the shift.** Coverage drops to 64%. Conformal
   guarantees assume test data looks like calibration data, and new climates break that
   assumption. A real safety system would need recalibration or wider bounds when conditions
   change.

**Threats to validity, and how we handled them.**
- *Simulator A may favour the TNN.* A is a lumped thermal network, the same family as the TNN,
  and the TNN's lead is largest there (8.5 vs 15.2 and 15.5 K²). This is exactly why we built B
  and C differently. On those the TNN still beats the next best model by more than 2×, and it
  ranks first on all three.
- *ThermoBench numbers are not real-world errors.* The simulators are themselves 4.2 to 5.1 K off
  from real measurements (about 18 to 26 K² as MSE), and that is more than the TNN's error on
  ThermoBench. So ThermoBench scores measure how well a model agrees with the simulators. They are
  good for comparing models, not for claiming absolute accuracy on a car. For real-world accuracy
  we rely on the 6 held-out real sessions (TNN MAE 1.41 K, worst 7.8 K).
- *The simulators are calibrated on the same training data.* They can't introduce physics that
  the bench data doesn't contain. The new things in ThermoBench are the driving patterns, the
  climates and the unit variation, not a new motor.

**Limitations.**
- The simulators' fidelity is 4 to 5 K (about 7 K for the rotor), so differences smaller than
  that on ThermoBench aren't meaningful.
- The vehicle and geometry parameters are assumptions.
- Some rotor calibration factors hit their bounds, so they are effective values, not physical
  ones (see notebook 03).
- All of this is for one motor.
- The neural models were trained with one random seed each. On ThermoBench the TNN's margin
  (45 to 51 wins out of 51, CI far from zero) is much larger than seed noise could explain. On
  bench data, where the margins are small, we don't claim a difference.
- The GRU and TNN settings came from the paper and were not searched, because sequence models
  are much more expensive per CV run. If anything this works against our proposed model.

**Targets from the proposal vs what we achieved (TNN).**
- On real data, both targets were met:
  - overall MAE 1.41 K on held-out sessions (target ≤ 2 K rotor, ≤ 1.5 K stator);
  - worst error 7.8 K (target ≤ 8 K).
- On ThermoBench, two targets were not met:
  - upper-bound coverage 64% (target ≥ 95%);
  - alarm recall 64% (target ≥ 95%).

## 5. Video (30), made by the group without AI

Hard limits from the slide template: **at most 5 minutes without a demo, at most 6 minutes with
it.** Follow the template's order:
1. The problem (about 1 min).
2. The approach (2 to 3 min):
   - the pipeline with its exact inputs and outputs;
   - one input/output example (`eda_session20.png`);
   - the proposed method and the baselines;
   - how the data was collected and curated, including sizes and how the test set was built.
3. Results (1 to 2 min): metrics, numbers, analysis, conclusions.
4. Optionally, a dashboard demo (up to 1 min, `streamlit run app/dashboard.py`).

Put names and NetIDs on the title slide, upload the video so anyone with the link can view it
(YouTube unlisted or Google Drive), and paste the link into the report.

## 6. Checklist (to avoid penalties)

- [ ] **Code link** (−30 if missing). Push the repo and put the GitHub URL in the report.
- [ ] **Data link/description.** `data/thermobench/` is in the repo; give the Kaggle link for
      the training data.
- [ ] **Group contributions** (−10 if missing). List each member and what they did.
- [ ] **Test data not from an ML source** (−20). Say explicitly in the report that ThermoBench is
      generated by us from EPA cycles and our own identified and calibrated models.
- [ ] **Acknowledgements.** The dataset authors, the TNN paper, the EPA cycles, and the AI
      assistance we used for code and documentation.
- [ ] In Gradescope, mark the pages for each graded section and add every group member.
