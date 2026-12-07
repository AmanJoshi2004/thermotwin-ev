# %% [markdown]
# # 01 · Training data: exploration
#
# **Source.** *Electric Motor Temperature* (Kaggle, CC BY-SA 4.0), recorded by W. Kirchgässner,
# O. Wallscheid and J. Böcker at Paderborn University: a 52 kW permanent magnet synchronous motor
# on a test bench, sampled at 2 Hz. Download it into `data/` (see README).
#
# We use this data **for training only**. The final evaluation uses ThermoBench, simulated data we
# generate ourselves (notebook 03), as the course requires.

# %%
import os, sys
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from thermotwin import data
from thermotwin.config import GROUP, HOLDOUT_PROFILES, INPUTS, TARGETS, DT_S

FIG = Path("docs/figures"); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
pq = Path("data/measures_v2.parquet")
if not pq.exists():
    data.to_parquet("data/measures_v2.csv", pq)  # one-time conversion: faster to load
df = data.load(pq)
print(f"{len(df):,} rows, {df[GROUP].nunique()} sessions, {len(df) * DT_S / 3600:.1f} h, columns: {list(df.columns)}")
df.describe().T.round(2)

# %% [markdown]
# **What we got.** 1.33 M rows from 69 sessions, about 185 h of data at 2 Hz. A few things stood out:
# - Ambient barely moves (std 1.9 °C, range 8.8 to 30.7 °C). This comes back twice later: feature selection drops it, and our test set deliberately goes to 0 °C and 40 °C.
# - Coolant covers a wide range (10.6 to 101.6 °C), so the bench does explore different cooling conditions.
# - The winding is the hottest part (up to 141 °C). The magnet peaks at 113.6 °C.

# %% [markdown]
# **Inputs** (what a production motor controller measures): ambient and coolant temperature,
# d/q voltages and currents, motor speed. **Targets:** permanent magnet (rotor), stator yoke,
# stator tooth and stator winding temperature. The `torque` column is **excluded**: it is derived
# from the currents and is not measured in a car.
#
# ## Sessions

# %%
summ = data.summary(df)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
ax[0].bar(summ.index.astype(str), summ["hours"], color=["#e07b39" if p in HOLDOUT_PROFILES else "#2a6fdb" for p in summ.index])
ax[0].set_xlabel("session id"); ax[0].set_ylabel("hours"); ax[0].set_title("Session lengths (orange: held out)")
ax[0].tick_params(axis="x", labelsize=5, rotation=90)
ax[1].hist(summ["hours"], bins=20, color="#2a6fdb"); ax[1].set_xlabel("hours"); ax[1].set_title("Distribution of session length")
plt.tight_layout(); plt.savefig(FIG / "eda_sessions.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** Sessions range from about 20 minutes to 6 hours, with most between 2 and 3 hours. The orange bars are the 6 sessions we lock away as a final real-data check (58, 60, 62, 65, 72, 74; 21.2 h in total). They range from 2 to 5.6 h, so the check isn't made up only of short or only of long runs.

# %%
s = df[df[GROUP] == 20]
t = np.arange(len(s)) * DT_S / 60
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
axes[0].plot(t, s["motor_speed"], lw=0.7); axes[0].set_ylabel("speed (rpm)")
axes[1].plot(t, s["i_d"], lw=0.6, label="i_d"); axes[1].plot(t, s["i_q"], lw=0.6, label="i_q"); axes[1].set_ylabel("current (A)"); axes[1].legend(fontsize=8)
for c in TARGETS + ["coolant"]:
    axes[2].plot(t, s[c], lw=1, label=c)
axes[2].set_ylabel("°C"); axes[2].set_xlabel("minutes"); axes[2].legend(fontsize=8, ncol=5)
fig.suptitle("Session 20: random-walk excitation on the test bench")
plt.tight_layout(); plt.savefig(FIG / "eda_session20.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** The bench holds speed and current in steps for several minutes, and the temperatures respond slowly:
# - The winding needs roughly 10 to 15 minutes to settle after a step.
# - The magnet is much slower (see the long decay between minutes 170 and 230).
# - Coolant sits at about 18 °C, then jumps to 65 °C around minute 240, and every temperature moves with it.
#
# This is the core of the problem: the temperature right now depends on the load over the last tens of minutes, not just the current sample.

# %% [markdown]
# The bench drives the motor with hand-designed random speed and torque steps, not with real
# driving. Temperatures react over minutes to hours: they integrate past losses.
#
# ## Distributions and correlations

# %%
fig, axes = plt.subplots(2, 6, figsize=(16, 5))
for ax, c in zip(axes.ravel(), INPUTS + TARGETS + ["torque"]):
    ax.hist(df[c].iloc[::10], bins=60, color="#2a6fdb"); ax.set_title(c, fontsize=9); ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(FIG / "eda_histograms.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** None of the inputs look Gaussian:
# - There is a big spike at zero speed and zero current (idle phases).
# - Coolant clusters at 18 to 20 °C with a long tail up to about 90 °C.
# - Ambient stays between roughly 20 and 28 °C for almost every sample.
#
# The targets are spread fairly evenly from 20 to 130 °C, which is good for regression.

# %%
corr = df[INPUTS + TARGETS].iloc[::10].corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im); ax.set_title("Pearson correlation (inputs and targets)")
plt.tight_layout(); plt.savefig(FIG / "eda_correlation.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.**
# - Coolant is the strongest single input (0.86 with stator yoke, 0.67 with tooth), which makes sense since it's the heat sink.
# - The magnet correlates most with ambient (0.51), coolant (0.47), speed (0.46) and i_d (−0.43). Negative i_d means field weakening at high speed, which adds iron losses.
# - Instantaneous currents and voltages correlate only weakly with the temperatures.
# - The four targets correlate strongly with each other (0.76 to 0.97), so predicting all four with one model is reasonable.

# %% [markdown]
# Instantaneous inputs correlate only moderately with the temperatures, except coolant (the heat
# sink). Notebook 02 shows that their **moving averages** carry most of the information.
#
# ## Facts that shape the method
# - Rows within a session are strongly autocorrelated, so validation must split **by session**.
# - The ambient temperature barely varies on the bench, so it cannot be learned reliably.
# - The rotor magnet (`pm`) is the least correlated with any input: expect it to be the hardest target.

# %%
lag = []
for c in ["pm", "stator_winding"]:
    x = s[c].to_numpy() - s[c].mean()
    ac = [np.corrcoef(x[:-k], x[k:])[0, 1] for k in [2, 20, 120, 600, 1200]]
    lag.append(pd.Series(ac, index=["1 s", "10 s", "1 min", "5 min", "10 min"], name=c))
print("Autocorrelation of temperatures in session 20 (why random row splits leak):")
pd.DataFrame(lag).round(3)

# %% [markdown]
# **What we see.** Neighbouring rows are practically identical: autocorrelation is 1.0 at 1 s and 10 s, and the magnet still has 0.93 after 5 minutes. With a random row split, the test rows would have near copies in the training set. That's why every split in this project is by whole session.
