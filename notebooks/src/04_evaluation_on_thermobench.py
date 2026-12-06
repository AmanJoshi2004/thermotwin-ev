# %% [markdown]
# # 04 · Final evaluation on ThermoBench (simulated test data)
#
# The models trained in notebook 02 (on Kaggle bench data only) are now tested on **ThermoBench**,
# the test set we designed and generated in notebook 03: realistic driving (EPA cycles), climates,
# hills, towing, weak cooling and track laps. Ground truth comes from three independently
# structured, calibrated thermal simulators.
#
# Models only see the 7 inputs. The ground-truth temperatures are hidden, so the sequence models
# start from the coolant temperature (the motor starts soaked, so that is also the true state).
#
# | Tier | What it tests |
# |---|---|
# | **B1** driving scenarios × 3 simulators | accuracy against simulated ground truth; physics property checks |
# | **B2** sensor faults | noise, frozen coolant sensor, dropped samples, ambient bias |
# | **B3** over-temperature alarms | recall, warning lead time, false alarms per hour |
# | **B4** unit variation | simulated motors whose losses and cooling differ by ~10% |

# %%
import os, sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))

import thermotwin  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thermotwin import conformal, metrics
from thermotwin.bench import evaluate as ev, property_tests
from thermotwin.config import GROUP, TARGETS, DT_S, DEFAULT_LIMITS
from thermotwin.headroom import HeadroomEngine
from thermotwin.models import BaseModel
from thermotwin.sim.simulators import LABELS

RUN = Path("runs/final")
FIG = Path("docs/figures")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, GREY, ORANGE = "#2a6fdb", "#9a9a9a", "#e07b39"

models = {p.stem: BaseModel.load(p) for p in sorted((RUN / "models").glob("*.joblib"))}
conf = json.loads((RUN / "conformal.json").read_text())
bench = pd.read_parquet("data/thermobench/thermobench.parquet")
main = bench[bench.tier == "main"].reset_index(drop=True)
units = bench[bench.tier != "main"].reset_index(drop=True)
print(f"models: {list(models)}")
print(f"ThermoBench main tier: {main[GROUP].nunique()} sessions, {len(main) * DT_S / 3600:.1f} h; "
      f"unit-variation tier: {units[GROUP].nunique()} sessions")

# %% [markdown]
# ## B1 · Accuracy against the simulated ground truth

# %%
preds = ev.predict_all(models, main)
errs = ev.session_errors(main, preds)
overall = ev.summary_table(errs).sort_values("mse_K2")
per_t = pd.DataFrame({n: metrics.regression_table(main, p)["mse_K2"] for n, p in preds.items()}).T.drop(columns="mean")
under = pd.Series({n: metrics.regression_table(main, p).loc["mean", "under_5K_pct"] for n, p in preds.items()})
overall = overall.join(per_t.add_prefix("mse_")).assign(under_5K_pct=under)
overall.round(2)

# %%
by_sim = ev.summary_table(errs, ["simulator"])["mse_K2"].unstack()[["greybox4", "lptn8", "fv26"]]
by_sim.columns = [LABELS[c] for c in by_sim.columns]
by_cond = ev.summary_table(errs, ["condition"])["mse_K2"].unstack()
pd.concat([by_sim, by_cond], axis=1).loc[overall.index].round(2)

# %% [markdown]
# **Is the ranking the same on every simulator?** If yes, the conclusion does not depend on which
# simulator produced the truth.

# %%
ranks = by_sim.rank(axis=0).astype(int)
ranks.columns = [c.split(":")[0] for c in ranks.columns]
ranks.loc[overall.index]

# %%
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(overall)); w = 0.27
for i, (col, c) in enumerate(zip(by_sim.columns, [BLUE, ORANGE, "#2ca02c"])):
    ax.bar(x + (i - 1) * w, by_sim.loc[overall.index, col], w, label=col, color=c)
ax.set_xticks(x); ax.set_xticklabels(overall.index); ax.set_yscale("log"); ax.set_ylabel("MSE (K²)")
ax.set_title("ThermoBench B1: error per model and simulator"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "test_mse_by_simulator.png", dpi=150); plt.show()

# %% [markdown]
# ### Statistical significance
# Per-session MSE (51 sessions: 17 scenarios × 3 simulators). Friedman test across all models,
# then paired Wilcoxon signed-rank tests of the best model against each other one, Holm-corrected
# for multiple comparisons, with bootstrap 95% confidence intervals of the mean difference.

# %%
best = overall.index[0]
fr = ev.friedman(errs)
print(f"Friedman: chi² = {fr['statistic']:.1f}, p = {fr['p_value']:.2e}; mean rank: {fr['mean_rank']}")
ev.paired_tests(errs, best).round(4)

# %% [markdown]
# ### Where do errors come from? Per scenario

# %%
piv = errs.groupby(["scenario", "model"])["mse_K2"].mean().unstack()[overall.index]
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(np.log10(piv.to_numpy()), cmap="viridis", aspect="auto")
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=30, ha="right")
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.iat[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                color="white" if np.log10(piv.iat[i, j]) < np.log10(piv.to_numpy()).mean() else "black")
fig.colorbar(im, label="log10 MSE (K²), mean over simulators")
ax.set_title("ThermoBench B1: MSE per scenario")
plt.tight_layout(); plt.savefig(FIG / "test_scenario_heatmap.png", dpi=150); plt.show()

# %%
show = [overall.index[0], overall.index[1], "linear_ewma"]
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
for ax, scen in zip(axes.ravel(), ["us06_desert", "us06_track_hot", "udds_winter", "steep_hill_8pct_then_idle"]):
    s = main[(main.scenario == scen) & (main.simulator == "lptn8")]
    tm = np.arange(len(s)) * DT_S / 60
    ax.plot(tm, s["pm"], color="black", lw=1.6, label="truth (simulator B)")
    for n, c in zip(show, [BLUE, ORANGE, GREY]):
        ax.plot(tm, preds[n].loc[s.index, "pm"], color=c, lw=1, label=n)
    ax.set_title(f"rotor magnet, {scen}"); ax.set_ylabel("°C")
axes[0, 0].legend(fontsize=8); axes[1, 0].set_xlabel("minutes"); axes[1, 1].set_xlabel("minutes")
plt.tight_layout(); plt.savefig(FIG / "test_examples_pm.png", dpi=150); plt.show()

# %% [markdown]
# ### Physics property tests (no ground truth needed)
# Pass/fail rules: warmer coolant gives a warmer motor (by about the same amount); more current never
# gives lower steady temperatures; a stopped motor cools towards the coolant; 6 hours of driving
# do not drift; same input gives same output.

# %%
props = pd.concat([property_tests.run_all(m).assign(model=n) for n, m in models.items()], ignore_index=True)
props.pivot(index="model", columns="test", values="passed").loc[overall.index]

# %% [markdown]
# ## B2 · Sensor faults

# %%
b2 = ev.fault_table(models, main)
b2.pivot(index="model", columns="fault", values="mse_K2").loc[overall.index].round(2)

# %% [markdown]
# ## B3 · Over-temperature alarms
# An event is the true temperature crossing a threshold (here the 95th percentile of each
# target's true temperature on ThermoBench). It is caught if the alarm signal crossed the same
# threshold within the previous 10 minutes. We compare raising the alarm on the **estimate** versus
# on the **conformal 95% upper bound** (estimate + offset learned from out-of-fold residuals).

# %%
b3 = ev.alarm_table(main, preds, conf)
b3.groupby(["model", "signal"])[["events", "recall", "median_lead_s", "false_alarms_per_h"]].mean().round(2)

# %%
cov = ev.coverage_table(main, preds, conf)
cov["mean"] = cov.mean(axis=1)
print("Share of time the true temperature stayed under the upper bound (target 0.95):")
cov.loc[overall.index]

# %% [markdown]
# ## B4 · Unit-to-unit variation
# Simulated motors from "the same production line" whose losses and cooling differ by about 10%
# from the calibrated motor. A model trained on one motor should degrade gracefully.

# %%
u_err = ev.session_errors(units, ev.predict_all(models, units))
b4 = ev.summary_table(u_err, ["simulator"])["mse_K2"].unstack()
same = ev.summary_table(errs[errs.scenario.isin(units.scenario.unique())], ["simulator"])["mse_K2"].unstack()
pd.DataFrame({"same scenarios, calibrated motor": same.mean(axis=1), "varied motors": b4.mean(axis=1)}).loc[overall.index].round(2)

# %% [markdown]
# ## Application: thermal headroom
# With a stateful model we can roll the state forward on hypothetical future inputs: *"if the
# driver keeps this load, when does a part reach its limit?"* and *"how much current can it
# take for the next 60 s?"*. Example: halfway through the hot track-day scenario.

# %%
seq_name = min([n for n in ["tnn", "gru"] if n in models], key=lambda n: overall.loc[n, "mse_K2"])
s = main[(main.scenario == "us06_track_hot") & (main.simulator == "lptn8")]
k = len(s) // 2
eng = HeadroomEngine(models[seq_name], q_upper=conf.get(seq_name, {}), limits=DEFAULT_LIMITS)
est = eng.sync(ev.inputs_only(s.iloc[:k]))
pd.DataFrame({"estimate °C": dict(zip(TARGETS, np.round(est, 1))), "truth °C": s[TARGETS].iloc[k - 1].round(1).to_dict(),
              "limit °C": DEFAULT_LIMITS,
              "time to limit at this load (min)": {t: (None if v is None else round(v / 60, 1)) for t, v in eng.time_to_limit().items()}}
             ).assign(**{"max current next 60 s (A)": eng.max_current()})

# %%
out = {"overall": overall.round(4).to_dict(orient="index"), "by_simulator": by_sim.round(4).to_dict(),
       "by_condition": by_cond.round(4).to_dict(), "best": best, "friedman_p": fr["p_value"]}
(RUN / "thermobench").mkdir(exist_ok=True)
(RUN / "thermobench" / "results.json").write_text(json.dumps(out, indent=2, default=float))
errs.to_csv(RUN / "thermobench" / "b1_session_errors.csv", index=False)
print("saved", RUN / "thermobench")
