# data/

| Path | What | In git? | How to (re)generate |
| --- | --- | --- | --- |
| `measures_v2.csv` / `.parquet` | Kaggle training data (Paderborn test bench), **training only** | no (300 MB, Kaggle licence) | see the main README; notebook 01 writes the Parquet copy |
| `cycles/` | EPA drive cycles (public US government speed traces) | yes | `python scripts/download_epa_cycles.py` |
| `sim/calibration.json` | identified motor model + calibrated simulator factors | yes | `python -m thermotwin.sim.calibrate` (or notebook 03) |
| `thermobench/` | **the test set we designed**: 78 simulated sessions (51 main + 27 unit-variation), 75 h at 2 Hz, inputs with sensor noise and the ground-truth temperatures from 3 simulators; `thermobench.json` describes every session | yes (30 MB) | `python -m thermotwin.sim.testset` (or notebook 03) |

ThermoBench columns: the 7 model inputs, the 4 true temperatures, `torque`, `vehicle_speed_kmh`,
`profile_id` (session), `simulator` (greybox4 / lptn8 / fv26), `scenario`, `tier` (main /
unit1-3) and `condition` (in_range / climate_extrapolation).
