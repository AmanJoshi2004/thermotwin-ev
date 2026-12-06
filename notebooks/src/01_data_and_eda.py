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
# The bench drives the motor with hand-designed random speed and torque steps, not with real
# driving. Temperatures react over minutes to hours: they integrate past losses.
#
# ## Distributions and correlations

# %%
fig, axes = plt.subplots(2, 6, figsize=(16, 5))
for ax, c in zip(axes.ravel(), INPUTS + TARGETS + ["torque"]):
    ax.hist(df[c].iloc[::10], bins=60, color="#2a6fdb"); ax.set_title(c, fontsize=9); ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(FIG / "eda_histograms.png", dpi=150); plt.show()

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
