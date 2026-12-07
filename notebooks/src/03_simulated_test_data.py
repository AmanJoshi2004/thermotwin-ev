# %% [markdown]
# # 03 · Building the test set: ThermoBench, simulated motor data
#
# **Course rule:** the final evaluation must use data we design ourselves, not a dataset curated
# for ML (Kaggle). We train on the Kaggle bench data (notebook 02) and **test on simulated driving
# data** generated here.
#
# A test set is only useful if it is realistic and has trustworthy ground truth. So we:
#
# 1. **Identify the real motor's electrical behaviour** from the training sessions (d/q voltage and
#    torque equations), so simulated drives produce realistic currents and voltages.
# 2. Build **three structurally different thermal simulators** of the same motor:
#    - **A, grey-box 4-node network:** every parameter identified from data
#    - **B, physics 8-node network:** built from geometry and materials, 11 calibration factors
#    - **C, finite-volume model (26 cells):** resolves radial heat conduction, same 11 factors
# 3. **Calibrate** each simulator on the training sessions only, and **validate** it on 6 held-out
#    measured sessions (simulator fidelity).
# 4. **Drive** the motor through public EPA drive cycles (city, highway, aggressive) in different
#    climates and loads, with a vehicle model. Then add realistic sensor noise to the inputs.
#
# Using three simulators matters: if the ranking of ML models is the same on all three, our
# conclusions do not hinge on one modelling choice.
#
# **Leakage control:** the 6 held-out sessions (58, 60, 62, 65, 72, 74) are never used for
# calibration. The test scenarios (EPA cycles, climates, hills, towing) do not occur in the bench
# data at all.

# %%
import os, sys, json, warnings
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))

import thermotwin  # noqa: F401  (sets the LightGBM/PyTorch threading fix on macOS)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thermotwin.config import GROUP, HOLDOUT_PROFILES, INPUTS, TARGETS, DT_S
from thermotwin.physics import MotorModel
from thermotwin.bench import scenarios as sc
from thermotwin.bench.cycles import load_cycle
from thermotwin.sim.network import LossModel, simulate_frame, initial_sensors
from thermotwin.sim.simulators import SIMULATORS, LABELS
from thermotwin.sim import calibrate as cal_mod, testset

FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
SIM_COLORS = {"greybox4": "#2a6fdb", "lptn8": "#e07b39", "fv26": "#2ca02c"}
NAMES = {"pm": "Rotor magnet", "stator_yoke": "Stator yoke", "stator_tooth": "Stator tooth",
         "stator_winding": "Stator winding"}

df = pd.read_parquet("data/measures_v2.parquet")
train = df[~df[GROUP].isin(HOLDOUT_PROFILES)]
hold = df[df[GROUP].isin(HOLDOUT_PROFILES)]
print(f"training sessions: {train[GROUP].nunique()} ({len(train) * DT_S / 3600:.0f} h), "
      f"held-out sessions: {sorted(hold[GROUP].unique())} ({len(hold) * DT_S / 3600:.1f} h)")

# %% [markdown]
# **Setup.** Same split as notebook 02. The simulators are calibrated on the 63 training sessions only; the 6 held-out sessions are used only to check how faithful they are.

# %% [markdown]
# ## 1. Identify the motor's electrical model from the training data
#
# A permanent magnet synchronous motor obeys (steady state, d/q frame, electrical speed ω):
#
# $u_d = R\,i_d - \omega L_q i_q, \qquad u_q = R\,i_q + \omega (L_d i_d + \psi_{pm}), \qquad
# T = \tfrac{3}{2} p\,(\psi_{pm} + (L_d - L_q) i_d)\, i_q$
#
# These are linear in the unknowns, so ordinary least squares on 1.2 million training samples
# identifies them. Two independent estimates of ψ and L_d − L_q (from voltages and from torque)
# give a consistency check.

# %%
motor, fit = MotorModel.from_data(train)
pd.Series({"pole pairs (assumed)": motor.pole_pairs, "psi_pm from voltages (Vs)": motor.psi_pm,
           "psi_pm from torque (Vs)": motor.psi_torque, "L_d (mH)": motor.l_d * 1e3, "L_q (mH)": motor.l_q * 1e3,
           "L_q - L_d from voltages (mH)": (motor.l_q - motor.l_d) * 1e3,
           "L_q - L_d from torque (mH)": motor.dl_torque * 1e3, "R effective (mOhm)": motor.r_s * 1e3,
           "voltage limit (V)": motor.u_max, "current limit (A)": motor.i_max,
           **{f"R² {k[3:]}": v for k, v in fit.items()}}).round(4).to_frame("value")

# %% [markdown]
# **Result.** The fit is very good (R² 0.995 for u_d, 0.992 for u_q, 0.999 for torque). The check we trust most is the magnet flux: the voltage equation gives 0.112 Vs and the torque equation gives 0.120 Vs. Two different equations agree within 7%. L_q is larger than L_d (0.74 vs 0.52 mH), as expected for a motor with buried magnets.

# %% [markdown]
# **Validation:** give the identified model the *measured* speed and torque of a held-out session
# and compare the currents and voltages it produces (MTPA control plus field weakening) with the
# measured ones.

# %%
s = hold[hold[GROUP] == 60]
el = motor.operate(s["motor_speed"].to_numpy(), s["torque"].to_numpy())
t_min = np.arange(len(s)) * DT_S / 60
fig, axes = plt.subplots(2, 2, figsize=(12, 5.5), sharex=True)
for ax, c in zip(axes.ravel(), ["i_d", "i_q", "u_d", "u_q"]):
    ax.plot(t_min, s[c].to_numpy(), color="#9a9a9a", lw=1.2, label="measured")
    ax.plot(t_min, el[c].to_numpy(), color="#2a6fdb", lw=0.8, label="identified model")
    r = np.corrcoef(s[c], el[c])[0, 1]
    ax.set_title(f"{c}  (correlation {r:.3f})"); ax.set_ylabel("A" if c[0] == "i" else "V")
axes[0, 0].legend(); axes[1, 0].set_xlabel("minutes"); axes[1, 1].set_xlabel("minutes")
fig.suptitle("Electrical model replayed on held-out session 60")
plt.tight_layout(); plt.savefig(FIG / "sim_electrical_validation.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** Replaying held-out session 60, which wasn't used in the fit:
# - i_q matches almost exactly (correlation 1.000); u_d is 0.998 and u_q 0.986.
# - i_d is the weakest (0.966). Our field-weakening rule is simpler than the real controller, so it sometimes picks a slightly different d-axis current.
#
# That's good enough to generate realistic inputs.

# %% [markdown]
# ## 2. Three thermal simulators of the same motor
#
# All three are thermal networks, $C\,\dot T = P(T) - L(n)\,T + g_{cool} T_{cool} + g_{amb} T_{amb}$,
# solved with implicit Euler (stable for any time step). They differ in **structure**:
#
# | | A: grey-box | B: physics LPTN | C: finite volume |
# |---|---|---|---|
# | nodes | 4 (one per sensor) | 8 parts | 26 radial cells + 3 end-winding cells |
# | parameters from | data only (17 fitted) | geometry + materials, 11 factors fitted | geometry + materials, 11 factors fitted |
# | winding sensor | the winding node | end winding | middle end-winding cell |
# | airgap / end-space convection | fitted speed law | Taylor–Couette + empirical correlations | same correlations, per cell |
# | gradients inside a part | no | no | yes (radial) |
#
# **Losses** (shared nominal model, scaled by calibration factors): copper (temperature-dependent
# resistance), iron (hysteresis + eddy, depends on frequency and flux), magnet eddy currents,
# and bearing/windage friction.

# %%
pd.DataFrame([{"simulator": LABELS[k], "nodes": f().n, "total heat capacity (kJ/K)": round(f().cap.sum() / 1e3, 1),
               "links": len(f().links) + len(f().speed_links)} for k, f in SIMULATORS.items()]).set_index("simulator")

# %% [markdown]
# **What we see.** The three simulators work at very different levels of detail (4, 8 and 26 nodes). After calibration their total heat capacity still lands in the same range (18.5 to 22.3 kJ/K), which is a nice consistency check.

# %% [markdown]
# ## 3. Calibrate on the training sessions
#
# Least squares on the 4 measured temperatures of all 63 training sessions at once (10 s steps,
# open loop from each session's first measurement). Factors are fitted in log space, so they
# stay positive. Calibration takes about 10 minutes, so by default we load the saved result. Set
# `RUN_CALIBRATION = True` to redo it (or run `python -m thermotwin.sim.calibrate`).

# %%
RUN_CALIBRATION = False
CAL = Path("data/sim/calibration.json")
loss = LossModel()
if RUN_CALIBRATION or not CAL.exists():
    cal_mod.main(["--data", "data/measures_v2.parquet", "--out", "data/sim"])
calib = json.loads(CAL.read_text())
factors = {k: v["factors"] for k, v in calib["sims"].items()}
pd.DataFrame({LABELS[k]: {"train RMSE before (K)": v["train_rmse_before_K"], "train RMSE after (K)": v["train_rmse_after_K"],
                          "fitted factors": len(v["factors"])} for k, v in calib["sims"].items()}).T.round(2)

# %% [markdown]
# **Result.** Calibration brings the training RMSE down from 16 to 24 K to between 4.4 and 5.6 K. Simulator A fits best, partly because it has the most free parameters (17 against 11).

# %%
pd.DataFrame({LABELS[k]: v for k, v in factors.items() if k != "greybox4"}).round(3)

# %% [markdown]
# **What we see.**
# - The stator factors look reasonable: copper ×1.08 to 1.18, iron ×1.38 to 1.44, liner about ×0.9.
# - The rotor side doesn't: in both B and C, magnet losses hit the upper bound (×50) and end-winding cooling hits the lower bound (×0.02).
#
# We read this as the rotor temperature not being uniquely determined by these measurements, so the optimiser trades parameters against each other. The fitted values work, but they are effective numbers, not physical ones (more on this below).

# %% [markdown]
# **How to read the factors.** The stator factors stay plausible (copper, iron and liner losses
# within about ±40% of nominal, a weaker cooling-jacket path). The rotor factors do not: magnet
# losses and rotor end-space cooling both go to large values, and mechanical losses and stator
# end-space convection fall to the lower bound (0.02). Read these as **effective** values, not
# physical ones. The rotor heats up strongly with speed in the measurements, and a lumped network
# can only reproduce that by trading a large speed-dependent heat input against a large
# speed-dependent heat outlet. This is a known identifiability limit (the rotor has no sensor
# path other than the magnet itself). It is why the rotor is the least faithful part of every
# simulator below, and why we use three simulators rather than trusting one.
#
# ## 4. Simulator fidelity on held-out measured sessions
#
# Each simulator starts from the first measurement of a held-out session and then runs **open
# loop for the whole session** (up to several hours), seeing only the 7 inputs. Any error here is
# simulator error.

# %%
fid = {}
for k in SIMULATORS:
    fid[LABELS[k]] = cal_mod.fidelity(k, factors[k], hold, motor, loss)["rmse_K"]
fid = pd.DataFrame(fid).T.round(2)
fid.columns = [NAMES.get(c, "mean") for c in fid.columns]
fid

# %% [markdown]
# **Result.** Open-loop RMSE against held-out real sessions: 4.2 K (A), 5.0 K (B), 5.1 K (C). Stator yoke and tooth are the easiest (1.8 to 4.0 K); the rotor magnet is the hardest, at about 7 K for all three. Keep this number in mind for notebook 04: it is roughly the resolution of our test set.

# %%
pid = 60
s = hold[hold[GROUP] == pid]
t_min = np.arange(len(s)) * DT_S / 60
sims = {k: simulate_frame(SIMULATORS[k](), s, motor, loss, factors[k], init=initial_sensors(s), dt_sub=4)
        for k in SIMULATORS}
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
for ax, t in zip(axes.ravel(), TARGETS):
    ax.plot(t_min, s[t].to_numpy(), color="black", lw=1.6, label="measured")
    for k, p in sims.items():
        ax.plot(t_min, p[t].to_numpy(), color=SIM_COLORS[k], lw=1, label=LABELS[k])
    ax.set_title(NAMES[t]); ax.set_ylabel("°C")
axes[0, 0].legend(fontsize=8); axes[1, 0].set_xlabel("minutes"); axes[1, 1].set_xlabel("minutes")
fig.suptitle(f"Simulators vs measurement, held-out session {pid} (open loop)")
plt.tight_layout(); plt.savefig(FIG / "sim_fidelity_session60.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** All three simulators follow the stator temperatures closely. The rotor is the problem: between minutes 25 and 70 all three overshoot the measured magnet, by up to about 15 °C at the worst point. This runs open loop for 2 hours with no correction from measurements, so some drift is expected, but it's the main weakness of the test data and we say so in the report.

# %% [markdown]
# **Reading the fidelity numbers:** stator temperatures are reproduced within about 2–5 K RMSE
# over hours of open-loop simulation. The rotor magnet is harder (about 7 K), as for every model on
# this data: it is the part furthest from any sensor. The test set therefore represents a
# *plausible* motor close to the real one, not a perfect copy. We report all test results per
# simulator, and we draw conclusions only where all three agree.
#
# ## 5. Driving scenarios
#
# Drive cycles are the US EPA dynamometer schedules (public speed-versus-time traces, not ML
# datasets). A vehicle model (1,300 kg compact EV, single-speed gear 5:1) turns speed into motor
# speed and torque, including grade and towing mass. The identified motor model then gives the
# currents and voltages.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, c in zip(axes, ["udds", "hwfet", "us06"]):
    cyc, real = load_cycle(c)
    ax.plot(cyc["time_s"] / 60, cyc["speed_mps"] * 3.6, color="#2a6fdb")
    ax.set_title(f"{c.upper()} ({'EPA file' if real else 'APPROXIMATE'})"); ax.set_xlabel("minutes"); ax.set_ylabel("km/h")
plt.tight_layout(); plt.savefig(FIG / "sim_drive_cycles.png", dpi=150); plt.show()

cat = sc.catalog()
pd.DataFrame([{"scenario": s.name, "cycle": s.cycle or f"constant {s.const_speed_kmh} km/h", "repeats": s.repeats,
               "ambient °C": s.ambient_c, "coolant °C": s.coolant_c, "weak pump": s.weak_pump,
               "grade %": s.grade * 100, "mass kg": s.mass_kg or 1300, "idle after (min)": s.idle_after_min}
              for s in cat]).set_index("scenario")

# %% [markdown]
# **What we see.** Three EPA cycles (UDDS city, HWFET highway, US06 aggressive) crossed with four conditions (winter, mild, desert, weak pump), plus five stress scenarios (hill climbs, towing, cooldown, hot track). That gives 17 scenarios with ambient from 0 to 40 °C and coolant from 20 to 80 °C.

# %% [markdown]
# ## 6. Generate ThermoBench
#
# For each simulator: every scenario (tier `main`), plus 3 simulated motors "from the same
# production line" whose calibration factors vary by about 10% (tier `unit1..3`, on 3 scenarios).
# Sensor noise like the bench data's (0.5 A, 0.5 V, 2 rpm, 0.1 K) is added to the inputs only.
# The motor starts soaked at the coolant temperature.

# %%
bench, meta = testset.generate(CAL, seed=0, units=3)
Path("data/thermobench").mkdir(parents=True, exist_ok=True)
bench.to_parquet("data/thermobench/thermobench.parquet", index=False)
Path("data/thermobench/thermobench.json").write_text(json.dumps(meta, indent=2))
summary = bench.groupby(["simulator", "tier"]).agg(sessions=(GROUP, "nunique"), hours=(GROUP, lambda x: len(x) * DT_S / 3600))
print(f"{bench[GROUP].nunique()} sessions, {len(bench) * DT_S / 3600:.1f} h in total; warnings: {meta['warnings'] or 'none'}")
summary.round(1).unstack(0)

# %% [markdown]
# **Result.** 78 sessions and 75.4 h with no warnings. Per simulator: 17 main scenarios (16.7 h) plus 9 unit-variation sessions (3 simulated motors × 3 scenarios).

# %% [markdown]
# One scenario through the whole pipeline: the aggressive US06 cycle in desert heat.

# %%
one = bench[(bench.scenario == "us06_desert") & (bench.tier == "main")]
fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
for k in SIMULATORS:
    o = one[one.simulator == k]
    tm = np.arange(len(o)) * DT_S / 60
    if k == "greybox4":
        axes[0].plot(tm, o["vehicle_speed_kmh"], color="black", lw=0.8); axes[0].set_ylabel("vehicle km/h")
        axes[1].plot(tm, o["torque"], color="black", lw=0.6); axes[1].set_ylabel("motor torque Nm")
        axes[2].plot(tm, o["i_d"], lw=0.6, label="i_d"); axes[2].plot(tm, o["i_q"], lw=0.6, label="i_q")
        axes[2].set_ylabel("current A"); axes[2].legend(fontsize=8)
    axes[3].plot(tm, o["pm"], color=SIM_COLORS[k], label=f"magnet, {LABELS[k]}")
    axes[3].plot(tm, o["stator_winding"], color=SIM_COLORS[k], ls="--", lw=1)
axes[3].set_ylabel("°C (solid magnet, dashed winding)"); axes[3].legend(fontsize=8); axes[3].set_xlabel("minutes")
fig.suptitle("ThermoBench scenario us06_desert: drive cycle → torque → currents → temperatures")
plt.tight_layout(); plt.savefig(FIG / "sim_pipeline_us06_desert.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** One full chain, from US06 in desert heat to temperatures:
# - The aggressive cycle pushes torque between about −220 and +260 Nm.
# - The magnet climbs from 65 to about 92 °C over 50 minutes, and the winding peaks around 110 °C.
# - B and C give nearly identical temperatures; A is smoother and slightly cooler on the winding peaks.

# %% [markdown]
# ## 7. How much do the three simulators agree?
#
# RMSE between simulators on the same scenario. If they agreed perfectly the test would hinge on
# one model; if they disagreed wildly the ground truth would be meaningless.

# %%
m = bench[bench.tier == "main"]
rows = []
for a_, b_ in [("greybox4", "lptn8"), ("greybox4", "fv26"), ("lptn8", "fv26")]:
    A = m[m.simulator == a_].reset_index(drop=True); B = m[m.simulator == b_].reset_index(drop=True)
    rows.append({"pair": f"{a_} vs {b_}", **{NAMES[t]: float(np.sqrt(((A[t] - B[t]) ** 2).mean())) for t in TARGETS}})
pd.DataFrame(rows).set_index("pair").round(2)

# %% [markdown]
# **Result.**
# - B and C agree within 0.1 to 0.4 K, so in practice they are one "physics" opinion.
# - A differs from both by 2.2 to 3.5 K.
#
# That is why we report every result per simulator: a model can't look good just by matching one of them.

# %% [markdown]
# ## 8. Test data versus training data: what is new?
#
# A good test set should probe conditions the model has not seen. Below: the operating points
# (speed, torque) and the boundary temperatures of the training bench sessions versus ThermoBench.

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
tr_s = train.iloc[::40]; te_s = m.iloc[::10]
axes[0].scatter(tr_s["motor_speed"], tr_s["torque"], s=1, alpha=0.2, color="#9a9a9a", label="training (Kaggle bench)")
axes[0].scatter(te_s["motor_speed"], te_s["torque"], s=1, alpha=0.2, color="#2a6fdb", label="ThermoBench")
axes[0].set_xlabel("motor speed (rpm)"); axes[0].set_ylabel("torque (Nm)"); axes[0].legend(markerscale=10, fontsize=8)
for ax, c in zip(axes[1:], ["ambient", "coolant"]):
    ax.hist(train[c], bins=60, density=True, alpha=0.6, color="#9a9a9a", label="training")
    ax.hist(m[c], bins=60, density=True, alpha=0.6, color="#2a6fdb", label="ThermoBench")
    ax.set_xlabel(f"{c} (°C)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "sim_train_vs_test.png", dpi=150); plt.show()

lo, hi = train[INPUTS].min(), train[INPUTS].max()
tol = 0.01 * (hi - lo)  # 1% of the range, so sensor noise around 0 A does not count
outside = ((m[INPUTS] < lo - tol) | (m[INPUTS] > hi + tol)).mean() * 100
print("share of ThermoBench samples outside the training range, per input (%):")
print(outside.round(2).to_string())
print("\nsessions per condition (main tier):")
m.drop_duplicates(GROUP).groupby(["condition", "simulator"]).size().unstack()

# %% [markdown]
# **What we see.** ThermoBench's speed/torque points sit inside the training envelope; it's normal driving, mostly at moderate torque. What's new is the climate:
# - 51.5% of ThermoBench samples have ambient outside the training range (0 and 40 °C, against 8.8 to 30.7 °C on the bench).
# - Every other input stays almost entirely in range (i_q is out of range only 0.24% of the time).
#
# So we label the scenarios `in_range` (8) and `climate_extrapolation` (9) and report the two separately.

# %% [markdown]
# **Summary.** ThermoBench is 78 simulated sessions (25 h per simulator) built from public drive
# cycles, an electrical model identified from data (R² ≥ 0.99), and three independently
# structured, calibrated thermal simulators. It probes conditions absent from the training bench:
# realistic driving, 0 °C winter air and 40 °C desert air (outside the training range of 8.8–30.7 °C,
# reported separately as *climate extrapolation*), weak cooling, steep hills, towing and hot track
# laps. Notebook 04 evaluates the trained models on it.
