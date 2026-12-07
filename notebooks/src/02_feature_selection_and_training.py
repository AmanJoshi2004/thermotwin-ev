# %% [markdown]
# # 02 · Feature engineering, feature selection, cross-validation and training
#
# **Task.** Regression: from 7 signals the motor controller already measures (`ambient, coolant,
# u_d, u_q, i_d, i_q, motor_speed`, 2 Hz), estimate 4 internal temperatures (`pm` rotor magnet,
# `stator_yoke`, `stator_tooth`, `stator_winding`). Metric: mean squared error in K² over the
# 4 targets (the metric used in the literature on this data), plus MAE and worst-case error.
#
# **Data.** Kaggle *Electric Motor Temperature* (Paderborn University test bench): 69 sessions,
# 185 h. We hold out 6 sessions (58, 60, 62, 65, 72, 74, the literature's test and validation
# sessions) as a final check on **real** data. All model selection uses the other 63 sessions.
# The **official test** is the simulated ThermoBench set (notebooks 03 and 04).
#
# **Plan**
# 1. Validation design: session-based k-fold cross-validation (and why random splits lie)
# 2. Feature engineering: physics features and causal exponentially weighted moving averages
# 3. Feature selection: filter (mutual information), wrapper (forward selection of time scales),
#    backward elimination of input groups, embedded (tree importance)
# 4. Hyperparameter tuning with grouped CV: ridge, LightGBM, MLP; sequence models (GRU, TNN)
# 5. Model comparison with out-of-fold errors and significance tests
# 6. Learning curve
# 7. Final training on all 63 sessions, held-out real-data check, conformal upper bounds, save

# %%
import gc, os, sys, json, time, itertools
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))

import thermotwin  # noqa: F401  (LightGBM/PyTorch threading fix on macOS)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import KFold

from thermotwin import conformal, metrics, models, splits
from thermotwin.bench import evaluate as ev
from thermotwin.config import GROUP, HOLDOUT_PROFILES, INPUTS, TARGETS, DT_S
from thermotwin.features import BASE, DERIVED, FeatureSpec, make_features

QUICK = False          # True: fewer folds/epochs/configs, for a fast end-to-end check
SEED = 0
K = 3 if QUICK else 5  # folds
FIT_STRIDE = 4         # fit tabular models on every 4th row (0.5 Hz): neighbours are near duplicates
SEQ_EPOCHS = 15 if QUICK else 100
OUT = Path("runs/final"); (OUT / "models").mkdir(parents=True, exist_ok=True)
FIG = Path("docs/figures"); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, GREY, ORANGE = "#2a6fdb", "#9a9a9a", "#e07b39"
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=ConvergenceWarning)  # MLP: early stopping ends training on purpose

df = pd.read_parquet("data/measures_v2.parquet")
dev = df[~df[GROUP].isin(HOLDOUT_PROFILES)].reset_index(drop=True)
hold = df[df[GROUP].isin(HOLDOUT_PROFILES)].reset_index(drop=True)
print(f"development: {dev[GROUP].nunique()} sessions, {len(dev) * DT_S / 3600:.0f} h | "
      f"held-out real check: {hold[GROUP].nunique()} sessions, {len(hold) * DT_S / 3600:.1f} h")

# %% [markdown]
# **What we got.** 63 sessions (164 h) for development and 6 sessions (21.2 h) held out. We don't touch the held-out sessions again until section 7.

# %% [markdown]
# ## 1. Validation design
#
# Consecutive rows are 0.5 s apart and nearly identical, so a random row split puts near-copies of
# test rows into training. We use **GroupKFold by session** (folds balanced by session length).
# First, a demonstration of how much a random split flatters a model.

# %%
folds = list(splits.group_kfold(dev, k=K, seed=SEED))
print("sessions per fold:", [len(v) for _, v in folds])
CAND_SPANS = [240, 600, 1200, 2400, 3600, 7200, 14400]  # 2, 5, 10, 20, 30, 60, 120 minutes at 2 Hz
t0 = time.time()
F_all = make_features(dev, FeatureSpec(spans=CAND_SPANS))
F_hold = make_features(hold, FeatureSpec(spans=CAND_SPANS))
print(f"candidate feature matrix: {F_all.shape} ({time.time() - t0:.1f} s)")


def mse(y, p):
    """Mean squared error over the rows that have a prediction (a search may use only some folds)."""
    e = (p[TARGETS].to_numpy() - y[TARGETS].to_numpy()) ** 2
    if np.isnan(e).all():
        raise ValueError("no predictions to score")
    return float(np.nanmean(e))


def cv_oof(make, spec=None, folds=folds, stride=FIT_STRIDE, seq=False, data=dev, feats=None):
    """Out-of-fold predictions for every development row. Tabular models get the precomputed
    features (sliced to `spec`), sequence models the raw session data."""
    feats = F_all if feats is None else feats
    oof = pd.DataFrame(np.nan, index=data.index, columns=TARGETS)
    for tr_ids, va_ids in folds:
        tr = data[GROUP].isin(tr_ids).to_numpy()
        va = data[GROUP].isin(va_ids).to_numpy()
        m = make()
        if seq:
            inner = splits.random_profiles(data[tr], 3, seed=SEED)  # early-stopping sessions inside the fold
            fit_df = data[tr & ~data[GROUP].isin(inner).to_numpy()]
            m.fit(fit_df, data[data[GROUP].isin(inner)])
            oof.loc[va] = m.predict(data[va]).to_numpy()
            continue
        fit_pos = np.flatnonzero(tr)[::stride]  # subsample rows first: never copy the full table
        va_pos = np.flatnonzero(va)
        if spec is None:
            m.fit(data.iloc[fit_pos])
            oof.iloc[va_pos] = m.predict(data.iloc[va_pos]).to_numpy()
        else:
            ci = feats.columns.get_indexer(spec.names())
            m.fit(data.iloc[fit_pos], feats=feats.iloc[fit_pos, ci])
            oof.iloc[va_pos] = m.predict(data.iloc[va_pos], feats=feats.iloc[va_pos, ci]).to_numpy()
    return oof


def cv_mse(make, spec=None, **kw):
    return mse(dev, cv_oof(make, spec, **kw))

# %% [markdown]
# **What we got.** 5 folds of 12 to 13 sessions each. Before any selection the candidate feature matrix is 1.18 M rows × 133 columns.

# %%
spec0 = FeatureSpec(spans=[240, 1200, 3600, 7200])
X = F_all[spec0.names()]
rows = []
for name, splitter in [("random rows (WRONG)", KFold(K, shuffle=True, random_state=SEED).split(X)),
                       ("whole sessions (GroupKFold)", ((dev[GROUP].isin(a).to_numpy().nonzero()[0],
                                                         dev[GROUP].isin(b).to_numpy().nonzero()[0]) for a, b in folds))]:
    oof = pd.DataFrame(np.nan, index=dev.index, columns=TARGETS)
    for tr, va in splitter:
        m = models.LinearModel("ewma", alpha=1.0, spec=spec0).fit(dev.iloc[tr[::FIT_STRIDE]], feats=X.iloc[tr[::FIT_STRIDE]])
        oof.iloc[va] = m.predict(dev.iloc[va], feats=X.iloc[va]).to_numpy()
    rows.append({"split": name, "CV MSE (K²)": mse(dev, oof)})
leak = pd.DataFrame(rows).set_index("split")
del X, oof; gc.collect()
leak

# %% [markdown]
# **Result.** We used the same ridge model and the same features both times:
# - Random row split: 3.76 K².
# - Split by whole sessions: 5.15 K².
#
# A random split would make the model look about 27% better than it really is. For this kind of data, how you split matters about as much as which model you pick.

# %% [markdown]
# The random split reports a far lower error than the honest session split, for the *same model*.
# Every number below uses session-based folds.
#
# ## 2. Feature engineering
#
# - **Physics features** (`DERIVED`): current magnitude |i| (and |i|², the copper-loss proxy),
#   voltage magnitude, apparent and electrical power, and current × speed and power × speed (iron-loss
#   proxies).
# - **Memory:** temperature integrates past heating, so each base signal gets **exponentially
#   weighted moving averages** (EWMA) over several time scales, and the currents, speed and voltage
#   get exponentially weighted standard deviations (load variability). All are **causal**: they
#   only use the past, and are reset per session, so they can run live in the car (`StreamingFeatures`
#   gives identical values one sample at a time; a unit test checks this).

# %%
s = dev[dev[GROUP] == dev[GROUP].iloc[0]]
f = F_all.loc[s.index]
t_min = np.arange(len(s)) * DT_S / 60
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].plot(t_min, f["i_s_sq"], color=GREY, lw=0.5, label="|i|² (instantaneous)")
for sp, c in zip([240, 1200, 7200], ["#9ecae1", "#3182bd", "#08519c"]):
    ax[0].plot(t_min, f[f"i_s_sq_ewma_{sp}"], color=c, lw=1.5, label=f"EWMA {sp // 120} min")
ax[0].set_xlabel("minutes"); ax[0].set_title("Copper-loss proxy and its moving averages"); ax[0].legend(fontsize=8)
ax[1].plot(t_min, s["stator_winding"], color="black", label="stator winding (measured)")
ax[1].set_xlabel("minutes"); ax[1].set_ylabel("°C"); ax[1].legend(fontsize=8); ax[1].set_title("Target")
plt.tight_layout(); plt.savefig(FIG / "train_ewma_features.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** The instantaneous |i|² jumps right away, but the winding temperature doesn't. The 2- and 10-minute averages follow the shape of the target much better. The 60-minute average is still rising when the load drops at minute 70. Each span captures a different time constant, which is why we try several and let selection decide.

# %% [markdown]
# ## 3. Feature selection
#
# ### 3a. Filter: mutual information with each target
# A model-free ranking: how much does each feature tell us about each target on its own? Computed
# on a random 20,000-row sample.

# %%
idx = np.random.default_rng(SEED).choice(len(dev), 20000, replace=False)
spec_mi = FeatureSpec(spans=[240, 1200, 3600, 7200])
Xs = F_all.iloc[idx][spec_mi.names()]
mi = pd.DataFrame({t: mutual_info_regression(Xs, dev[t].iloc[idx], random_state=SEED) for t in TARGETS},
                  index=Xs.columns)
mi["mean"] = mi.mean(axis=1)
top = mi.sort_values("mean", ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index[::-1], top["mean"][::-1], color=BLUE)
ax.set_xlabel("mutual information (nats), mean over targets"); ax.set_title("Top 20 features by mutual information")
plt.tight_layout(); plt.savefig(FIG / "train_mutual_information.png", dpi=150); plt.show()
print("best instantaneous (no memory) feature:", mi.loc[[c for c in BASE if c in mi.index], "mean"].idxmax(),
      "| rank of best raw feature among all:", int(mi["mean"].rank(ascending=False)[mi.loc[BASE, 'mean'].idxmax()]))

# %% [markdown]
# **Result.** 19 of the top 20 features are moving averages, mostly on the 10-minute span (1200 samples). The only raw signal in the top 20 is u_q, at rank 18.
#
# One thing we didn't expect: `ambient_ewma_7200` ranks 9th here, yet the backward elimination below shows ambient adds almost nothing. Mutual information scores each feature on its own, so a feature can look informative even when the other features already carry the same information. That's why we didn't select features on this ranking alone.

# %% [markdown]
# Moving averages dominate the ranking: memory matters more than the instantaneous signals. Mutual
# information is univariate, though, so it cannot say which *combination* of time scales is enough.
# For that we use a wrapper method.
#
# ### 3b. Wrapper: forward selection of EWMA time scales (ridge, grouped CV)
# Start with no moving averages; at each step add the time scale that lowers the CV error most;
# stop when the gain is under 2%. Ridge is fast enough for dozens of 5-fold CV runs. We first pick
# a reasonable alpha on the full candidate set (re-tuned in section 4).

# %%
def ridge(alpha, spec):
    return lambda: models.LinearModel("ewma", alpha=alpha, spec=spec)


alpha_grid0 = [1, 100, 1e4]
full = FeatureSpec(spans=CAND_SPANS)
a0 = min(alpha_grid0, key=lambda a: cv_mse(ridge(a, full), full))
print("alpha used during selection:", a0)

chosen, history = [], [{"spans": "none", "cv_mse": cv_mse(ridge(a0, FeatureSpec(spans=[])), FeatureSpec(spans=[]))}]
best = history[0]["cv_mse"]
while len(chosen) < len(CAND_SPANS):
    trials = {}
    for sp in [s for s in CAND_SPANS if s not in chosen]:
        spec = FeatureSpec(spans=sorted(chosen + [sp]))
        trials[sp] = cv_mse(ridge(a0, spec), spec)
    sp, val = min(trials.items(), key=lambda kv: kv[1])
    if val > best * 0.98:
        break
    chosen.append(sp); best = val
    history.append({"spans": "+".join(f"{x // 120}min" for x in sorted(chosen)), "cv_mse": val})
SPANS = sorted(chosen)
hist = pd.DataFrame(history)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(range(len(hist)), hist["cv_mse"], "o-", color=BLUE)
ax.set_xticks(range(len(hist))); ax.set_xticklabels(hist["spans"], rotation=20, ha="right", fontsize=8)
ax.set_ylabel("CV MSE (K²)"); ax.set_yscale("log"); ax.set_title("Forward selection of moving-average time scales")
plt.tight_layout(); plt.savefig(FIG / "train_span_selection.png", dpi=150); plt.show()
print("selected spans (samples):", SPANS)
hist

# %% [markdown]
# **Result.** Forward selection of time spans (ridge regression):
#
# | Spans | CV MSE (K²) |
# | --- | --- |
# | none | 125.7 |
# | + 10 min | 16.8 |
# | + 30 min | 7.09 |
# | + 5 min | 5.55 |
# | + 60 min | 4.95 |
# | + 2 min | 4.84 |
#
# Each extra span helps less than the one before. We stop once a step improves by less than 2%, so the 20-minute and 2-hour spans were never added. Final spans: 2, 5, 10, 30 and 60 minutes.

# %% [markdown]
# ### 3c. Backward elimination of input groups
# Which inputs earn their place? Remove one group at a time (with its derived features and moving
# averages) and measure the CV error. This also tests **robustness**: the bench's ambient
# temperature barely varies (24.6 ± 1.9 °C), so a model may learn spurious shortcuts from it.

# %%
GROUPS = {
    "ambient": ["ambient"],
    "coolant": ["coolant"],
    "voltages (u_d, u_q, |u|, powers)": ["u_d", "u_q", "u_s", "s_app", "p_el", "s_speed"],
    "physics features (DERIVED)": DERIVED,
    "EW standard deviations": [],
}


def spec_without(drop: list[str], ewstd: bool = True) -> FeatureSpec:
    base = [c for c in BASE if c not in drop]
    return FeatureSpec(spans=SPANS, base=base, ewstd_cols=[c for c in ["i_s", "motor_speed", "u_s"] if c in base] if ewstd else [])


ref_spec = spec_without([])
ref = cv_mse(ridge(a0, ref_spec), ref_spec)
rows = [{"removed": "nothing (reference)", "features": len(ref_spec.names()), "cv_mse": ref}]
for g, cols in GROUPS.items():
    sp = spec_without(cols, ewstd=(g != "EW standard deviations"))
    rows.append({"removed": g, "features": len(sp.names()), "cv_mse": cv_mse(ridge(a0, sp), sp)})
abl = pd.DataFrame(rows).set_index("removed")
abl["change_%"] = (abl["cv_mse"] / ref - 1) * 100
abl.round(3)

# %% [markdown]
# **Result.** Removing one input group at a time (change in CV MSE):
#
# | Group removed | Change |
# | --- | --- |
# | coolant | +2875% |
# | physics features | +371% |
# | EW standard deviations | +61% |
# | voltages | +30% |
# | ambient | +3.2% |
#
# So ambient carries almost no extra information on this data. That fits notebook 01: on the bench it barely varies.

# %% [markdown]
# Decision rule: drop a group if removing it costs less than 5% CV error (simpler and more
# robust), keep it otherwise. Coolant is the heat sink and is always kept.

# %%
DROP = [c for g, cols in GROUPS.items() if g != "coolant" and abl.loc[g, "change_%"] < 5 for c in cols]
DROP_EWSTD = abl.loc["EW standard deviations", "change_%"] < 5
SPEC = spec_without(DROP, ewstd=not DROP_EWSTD)
print("dropped:", DROP or "nothing", "| EW std dropped:", bool(DROP_EWSTD))
# keep only the selected columns from here on (saves memory for the slower models)
F_all = F_all[SPEC.names()].copy(); F_hold = F_hold[SPEC.names()].copy(); gc.collect()
print(f"final feature set: {len(SPEC.names())} features, spans {SPEC.spans}, base {SPEC.base}")

# %% [markdown]
# **Result.** Only ambient falls under the 5% rule, so we drop it, which leaves 93 features. We hesitated here because the test set includes winter and desert climates where ambient could matter. But the decision has to come from training data only, so we followed the rule we set before looking at test results.

# %% [markdown]
# ## 4. Hyperparameter tuning (grouped CV)
#
# ### Ridge regression: regularisation strength

# %%
alphas = np.logspace(-1, 6, 15)
curve = pd.Series({a: cv_mse(ridge(a, SPEC), SPEC) for a in alphas})
ALPHA = float(curve.idxmin())
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.semilogx(curve.index, curve.values, "o-", color=BLUE); ax.axvline(ALPHA, color=ORANGE, ls="--")
ax.set_xlabel("ridge alpha"); ax.set_ylabel("CV MSE (K²)"); ax.set_title(f"Ridge: best alpha = {ALPHA:.3g}")
plt.tight_layout(); plt.savefig(FIG / "train_ridge_alpha.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** The curve is flat from 0.1 up to about 1000. After that the error grows quickly, reaching 82 K² at 1e6. Alpha = 100 is the minimum, but anything below about 1000 would have performed almost the same.

# %% [markdown]
# ### LightGBM: randomised search
# Gradient-boosted trees, one model per target. We sample hyperparameter configurations at random
# (more efficient than a grid for many dimensions) and score each with grouped CV. For speed the
# search uses every 8th row and 3 folds; the winner is then re-scored with all folds.

# %%
rng = np.random.default_rng(SEED)
space = {"num_leaves": [15, 31, 63, 127], "learning_rate": [0.03, 0.05, 0.1], "min_child_samples": [20, 100, 400],
         "colsample_bytree": [0.5, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 10.0]}
n_cfg = 3 if QUICK else 10
configs = [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(n_cfg)]
search_folds = folds[:3]
res = []
for cfg in configs:
    t0 = time.time()
    score = cv_mse(lambda: models.LGBMModel(n_estimators=400, row_stride=1, seed=SEED, **cfg), SPEC,
                   folds=search_folds, stride=8)
    res.append({**cfg, "cv_mse": score, "seconds": round(time.time() - t0)})
lgb_search = pd.DataFrame(res).sort_values("cv_mse")
LGB_CFG = {k: (v.item() if hasattr(v, "item") else v) for k, v in lgb_search.iloc[0][list(space)].to_dict().items()}
LGB_CFG["num_leaves"] = int(LGB_CFG["num_leaves"]); LGB_CFG["min_child_samples"] = int(LGB_CFG["min_child_samples"])
print("best LightGBM configuration:", LGB_CFG)
lgb_search.round(3)

# %% [markdown]
# **Result.** The best of the 10 configurations reaches 7.37 K² and the worst 8.80 K², so tuning gained about 16%. The top three all use 63 leaves with at least 100 samples per leaf, so fairly regularised trees generalise best across sessions. To save time this search ran on 3 of the 5 folds.

# %% [markdown]
# ### MLP (feed-forward neural network on the same features)

# %%
mlp_space = [dict(hidden=(64,), alpha=1e-3), dict(hidden=(128, 64), alpha=1e-3), dict(hidden=(128, 64), alpha=1e-1),
             dict(hidden=(256, 128), alpha=1e-2)]
if QUICK:
    mlp_space = mlp_space[:2]
res = []
for cfg in mlp_space:
    t0 = time.time()
    score = cv_mse(lambda: models.MLPModel(row_stride=1, seed=SEED, max_iter=80, **cfg), SPEC, folds=search_folds, stride=8)
    res.append({"hidden": str(cfg["hidden"]), "alpha": cfg["alpha"], "cv_mse": score, "seconds": round(time.time() - t0)})
mlp_search = pd.DataFrame(res).sort_values("cv_mse")
MLP_CFG = mlp_space[int(mlp_search.index[0])]
print("best MLP configuration:", MLP_CFG)
mlp_search.round(3)

# %% [markdown]
# **Result.** Regularisation matters more than size here:
# - The (128, 64) network improves from 6.76 to 4.89 K² when alpha goes from 0.001 to 0.1.
# - The bigger (256, 128) network does worse (6.11 K²).
#
# Both point to overfitting to the training sessions, not to a lack of capacity.

# %% [markdown]
# ### Sequence models: GRU and thermal neural network (TNN)
#
# These learn memory themselves instead of using hand-made moving averages. The **TNN** (our
# proposed model, after Kirchgässner et al. 2023) is a recurrent network shaped like a thermal
# circuit: its state is the 4 temperatures; small networks output thermal conductances and power
# losses; learnable heat capacities integrate them. Both train with truncated backpropagation
# through time on 0.5 Hz windows, and early stopping picks the best epoch on 3 sessions held out
# *inside* each training fold. Epochs and architecture follow the paper (hidden size 16 for the
# TNN). Training curves of one fold:

# %%
inner = splits.random_profiles(dev[dev[GROUP].isin(folds[0][0])], 3, seed=SEED)
tr0 = dev[dev[GROUP].isin(folds[0][0]) & ~dev[GROUP].isin(inner)]
curves = {}
for name in ["gru", "tnn"]:
    m = models.make(name, epochs=SEQ_EPOCHS, verbose=False, seed=SEED).fit(tr0, dev[dev[GROUP].isin(inner)])
    curves[name] = pd.DataFrame(m.history_)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for ax, (name, h) in zip(axes, curves.items()):
    ax.plot(h["epoch"], h["train_mse_K2"], color=GREY, label="training"); ax.plot(h["epoch"], h["val_mse_K2"], color=BLUE, label="early-stopping sessions")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (K²)"); ax.set_title(name.upper()); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "train_seq_curves.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** Both models train without problems:
# - The GRU ends with a visible gap between training (about 1.8 K²) and validation (about 2.8 K²), so it fits the training sessions better than it generalises.
# - The TNN's validation curve stays at or below its training curve for most of the run.
# - Both have a spike around epochs 65 to 70 and recover from it. Early stopping keeps the best epoch, so the spike doesn't end up in the final model.

# %% [markdown]
# ## 5. Model comparison: out-of-fold predictions for every development session
#
# Each model is trained K times; every session is predicted by the model that did not see it.
# This gives one honest error per session and model: 63 paired observations for significance tests.

# %%
LADDER = {
    "coolant_floor": (lambda: models.CoolantFloor(), None, False),
    "linear_raw": (lambda: models.LinearModel("raw", alpha=ALPHA), None, False),
    "linear_ewma": (ridge(ALPHA, SPEC), SPEC, False),
    "lgbm": (lambda: models.LGBMModel(n_estimators=600, row_stride=1, seed=SEED, spec=SPEC, **LGB_CFG), SPEC, False),
    "mlp": (lambda: models.MLPModel(row_stride=1, seed=SEED, max_iter=150, spec=SPEC, **MLP_CFG), SPEC, False),
    "gru": (lambda: models.make("gru", epochs=SEQ_EPOCHS, verbose=False, seed=SEED), None, True),
    "tnn": (lambda: models.make("tnn", epochs=SEQ_EPOCHS, verbose=False, seed=SEED), None, True),
}
oof, timing = {}, {}
for name, (make, spec, seq) in LADDER.items():
    t0 = time.time()
    oof[name] = cv_oof(make, spec, seq=seq)
    timing[name] = time.time() - t0
    print(f"{name:14s} CV MSE {mse(dev, oof[name]):7.2f} K²   ({timing[name]:.0f} s)")

# %% [markdown]
# **Result.** Cross-validation MSE:
# - TNN 3.92, GRU 4.63, linear_ewma 5.00, MLP 5.89 and LightGBM 8.91 K².
# - The two baselines are far behind: linear_raw 144.1 and coolant_floor 407.1 K².
#
# The TNN is also the slowest to train (about 20 minutes over the 5 folds), which is still cheap.

# %%
cv_err = ev.session_errors(dev.assign(simulator="kaggle", scenario="bench", tier="cv", condition="cv"), oof)
cv_tab = ev.summary_table(cv_err)
per_t = pd.DataFrame({n: metrics.regression_table(dev, p)["mse_K2"] for n, p in oof.items()}).T
cv_tab = cv_tab.join(per_t.drop(columns="mean").add_prefix("mse_")).sort_values("mse_K2")
cv_tab.round(2)

# %% [markdown]
# **What we see.** Ranked by MAE instead of MSE, the order changes: MLP 1.28 K, linear_ewma 1.34, GRU 1.40, TNN 1.47. The TNN wins on MSE mainly because its worst case is much smaller (max error 19 K, against 80 K or more for linear_ewma, MLP and LightGBM). For a protection system the worst case matters most, which is why we kept MSE as the main metric. The rotor magnet (pm) is the hardest target for every model.

# %%
best_cv = cv_tab.index[0]
print(f"Friedman test (do the models differ?):", {k: v for k, v in ev.friedman(cv_err).items() if k != "mean_rank"})
print(f"Paired Wilcoxon tests against the best model '{best_cv}' (per-session MSE, Holm corrected):")
ev.paired_tests(cv_err, best_cv).round(4)

# %% [markdown]
# **Result.** Friedman confirms the models differ (p = 6.5e-54). But compared against the TNN, only LightGBM and the two baselines are significantly worse. The GRU (Holm p = 0.67), linear_ewma (0.62) and MLP (0.36) are statistically tied with it on bench data.
#
# The TNN actually has the lower error in only 27, 26 and 18 of the 63 sessions against those three. So on real bench data we can only say the TNN is in the top group, not that it's the best.

# %%
order = cv_tab.index.tolist()
fig, ax = plt.subplots(figsize=(10, 3.8))
data = [cv_err[cv_err.model == m]["mse_K2"].to_numpy() for m in order]
ax.boxplot(data, tick_labels=order, showfliers=True)
ax.set_yscale("log"); ax.set_ylabel("per-session MSE (K²)")
ax.set_title(f"Out-of-fold error per development session ({K}-fold, grouped by session)")
plt.tight_layout(); plt.savefig(FIG / "train_cv_boxplot.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** This explains the previous table. MLP and linear_ewma have lower medians than the TNN, but they also have a few disastrous sessions (up to about 300 to 400 K²). The TNN has the narrowest spread: every session falls between about 1 and 17 K². Its strength is consistency, not winning every session.

# %% [markdown]
# ## 6. Learning curve: how much bench data is needed?
# Ridge and LightGBM trained on growing random subsets of the development sessions, scored on the
# 6 held-out real sessions.

# %%
ids = np.random.default_rng(SEED).permutation(dev[GROUP].unique())
rows = []
for frac in [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]:
    take = ids[: max(2, int(round(frac * len(ids))))]
    m_ = dev[GROUP].isin(take).to_numpy()
    hours = m_.sum() * DT_S / 3600
    for name, make in [("linear_ewma", ridge(ALPHA, SPEC)),
                       ("lgbm", lambda: models.LGBMModel(n_estimators=300, row_stride=1, seed=SEED, spec=SPEC, **LGB_CFG))]:
        pos = np.flatnonzero(m_)[::FIT_STRIDE]
        mm = make().fit(dev.iloc[pos], feats=F_all.iloc[pos])
        rows.append({"model": name, "hours": hours, "holdout_mse": mse(hold, mm.predict(hold, feats=F_hold[SPEC.names()]))})
lc = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7, 3.4))
for name, g in lc.groupby("model"):
    ax.plot(g["hours"], g["holdout_mse"], "o-", label=name)
ax.set_xlabel("hours of training data"); ax.set_ylabel("held-out MSE (K²)"); ax.set_yscale("log"); ax.legend()
ax.set_title("Learning curve")
plt.tight_layout(); plt.savefig(FIG / "train_learning_curve.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.**
# - LightGBM keeps improving all the way to 164 h of data (from about 130 K² at 12 h down to 5.6 K²).
# - Ridge with moving averages levels off after about 35 h and then gets slightly worse (6.6 to 8.5 K²).
#
# So the linear model is limited by its form, not by the amount of data. More bench data would mainly help the tree model.

# %% [markdown]
# ## 7. Final models
#
# Refit every model on all 63 development sessions with the selected features and hyperparameters,
# then check them once on the 6 held-out **real** sessions. Conformal one-sided 95% upper bounds
# come from the out-of-fold residuals (honest, unlike training residuals).

# %%
final, final_time = {}, {}
for name, (make, spec, seq) in LADDER.items():
    t0 = time.time()
    m = make()
    if seq:
        inner = splits.random_profiles(dev, 3, seed=SEED)
        m.fit(dev[~dev[GROUP].isin(inner)], dev[dev[GROUP].isin(inner)])
    elif spec is None:
        m.fit(dev.iloc[::FIT_STRIDE])
    else:
        m.fit(dev.iloc[::FIT_STRIDE], feats=F_all.iloc[::FIT_STRIDE][spec.names()])
    final[name], final_time[name] = m, time.time() - t0
    m.save(OUT / "models" / f"{name}.joblib")

conf = {name: conformal.fit_upper(dev, oof[name], alpha=0.05) for name in final}
(OUT / "conformal.json").write_text(json.dumps(conf, indent=2))
hold_preds = {n: m.predict(hold) for n, m in final.items()}
hold_err = ev.session_errors(hold.assign(simulator="kaggle", scenario="holdout", tier="holdout", condition="real"), hold_preds)
hold_tab = ev.summary_table(hold_err)
hold_tab["params"] = pd.Series({n: m.n_params() for n, m in final.items()})
hold_tab["train_s"] = pd.Series(final_time).round(0)
hold_tab["upper_bound_coverage"] = pd.Series({n: float(metrics.coverage(hold, conformal.apply_upper(p, conf[n])).mean())
                                              for n, p in hold_preds.items()})
hold_tab = hold_tab.join(pd.DataFrame({n: metrics.regression_table(hold, p)["mse_K2"] for n, p in hold_preds.items()}).T
                         .drop(columns="mean").add_prefix("mse_")).sort_values("mse_K2")
hold_tab.round(3)

# %% [markdown]
# **Result on the 6 untouched sessions** (MSE in K²):
#
# | Model | MSE |
# | --- | --- |
# | TNN | 3.34 |
# | MLP | 3.53 |
# | GRU | 3.85 |
# | LightGBM | 5.55 |
# | linear_ewma | 8.49 |
#
# What this shows:
# - These are close to the cross-validation numbers, so model selection didn't overfit.
# - The TNN's worst error is 7.8 K, against 16.9 to 68 K for the others.
# - Its 95% upper bound holds 95.1% of the time, right on target.
# - By MAE the MLP is still slightly better (1.24 K vs 1.41 K).
# - Model size differs a lot: TNN 822 parameters, GRU 4,612, LightGBM about 300k.

# %%
pid = 60
s = hold[hold[GROUP] == pid]
t_min = np.arange(len(s)) * DT_S / 60
show = [hold_tab.index[0], "lgbm", "linear_ewma"]
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
for ax, t in zip(axes.ravel(), TARGETS):
    ax.plot(t_min, s[t], color="black", lw=1.6, label="measured")
    for n, c in zip(show, [BLUE, ORANGE, GREY]):
        ax.plot(t_min, hold_preds[n].loc[s.index, t], color=c, lw=1, label=n)
    ax.set_title(t); ax.set_ylabel("°C")
axes[0, 0].legend(fontsize=8); axes[1, 0].set_xlabel("minutes"); axes[1, 1].set_xlabel("minutes")
fig.suptitle(f"Held-out real session {pid}")
plt.tight_layout(); plt.savefig(FIG / "train_holdout_session60.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** All three models track the stator temperatures almost perfectly. The magnet is where they differ: the TNN runs 1 to 3 °C warm between minutes 10 and 45, and LightGBM is noisier and dips around minute 65. These errors are small, but the magnet is the temperature you can't measure in a car, so it matters most.

# %% [markdown]
# ### Embedded feature importance (LightGBM gain)

# %%
imp = final["lgbm"].importance()
imp = (imp / imp.sum()).mean(axis=1).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(imp.index[::-1], imp.values[::-1], color=BLUE); ax.set_xlabel("share of total gain (mean over targets)")
ax.set_title("LightGBM: most important features")
plt.tight_layout(); plt.savefig(FIG / "train_lgbm_importance.png", dpi=150); plt.show()

# %% [markdown]
# **What we see.** Coolant averages dominate (5-minute span 25% of the gain, 10-minute span 16%). Next come the i_d averages (12% and 9%), then a 60-minute speed feature. That matches the physics: coolant sets the baseline, and field-weakening current and speed drive the extra losses on top of it. Ambient doesn't appear because it was dropped in section 3.

# %%
summary = {
    "folds": K, "fit_stride": FIT_STRIDE, "seq_epochs": SEQ_EPOCHS, "spans": SPEC.spans, "base": SPEC.base,
    "ewstd_cols": SPEC.ewstd_cols, "n_features": len(SPEC.names()), "ridge_alpha": ALPHA, "lgbm": LGB_CFG,
    "mlp": {k: (list(v) if isinstance(v, tuple) else v) for k, v in MLP_CFG.items()},
    "cv_mse": cv_tab["mse_K2"].round(3).to_dict(), "holdout_mse": hold_tab["mse_K2"].round(3).to_dict(),
}
(OUT / "training_summary.json").write_text(json.dumps(summary, indent=2, default=float))
cv_err.to_csv(OUT / "cv_session_errors.csv", index=False)
hold_tab.to_csv(OUT / "holdout_real.csv")
print(json.dumps(summary, indent=2, default=float))

# %% [markdown]
# **Saved.** Spans, chosen hyperparameters and all scores go into `runs/final`. Notebook 04 loads the trained models from there and doesn't retrain anything.
