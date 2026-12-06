"""Scoring on ThermoBench (the simulated test set). Used by the CLI runner and the notebook.

Models only ever see the 7 inputs: the ground-truth temperatures are removed before
prediction, so the sequence models start from the coolant temperature (the motor starts
soaked, so that is also the true initial state).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import conformal, metrics
from ..config import GROUP, INPUTS, TARGETS
from . import faults

META = ["simulator", "scenario", "tier", "condition"]


def inputs_only(test: pd.DataFrame) -> pd.DataFrame:
    return test[INPUTS + [GROUP]].copy()


def predict_all(models: dict, test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    x = inputs_only(test)
    return {name: m.predict(x) for name, m in models.items()}


def session_errors(test: pd.DataFrame, preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (model, session): MSE, MAE and max abs error over all 4 targets, plus per target MSE."""
    rows = []
    keys = test[[GROUP] + META].drop_duplicates(GROUP).set_index(GROUP)
    for name, p in preds.items():
        e = p[TARGETS].to_numpy() - test[TARGETS].to_numpy()
        df = pd.DataFrame(e, columns=TARGETS)
        df[GROUP] = test[GROUP].to_numpy()
        g = df.groupby(GROUP)
        sq = (df[TARGETS] ** 2).groupby(df[GROUP])
        out = pd.DataFrame({
            "mse_K2": sq.mean().mean(axis=1),
            "mae_K": df[TARGETS].abs().groupby(df[GROUP]).mean().mean(axis=1),
            "max_abs_K": df[TARGETS].abs().groupby(df[GROUP]).max().max(axis=1),
            **{f"mse_{t}": sq.mean()[t] for t in TARGETS},
        })
        out["n"] = g.size()
        out["model"] = name
        rows.append(out.join(keys))
    return pd.concat(rows).reset_index()


def summary_table(errs: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Sample-weighted mean MSE, mean MAE and worst error, grouped by model (and `by`)."""
    by = ["model"] + (by or [])

    def agg(g):
        w = g["n"] / g["n"].sum()
        return pd.Series({"mse_K2": (g["mse_K2"] * w).sum(), "mae_K": (g["mae_K"] * w).sum(),
                          "max_abs_K": g["max_abs_K"].max(), "sessions": len(g)})

    return errs.groupby(by).apply(agg, include_groups=False)


def paired_tests(errs: pd.DataFrame, reference: str, metric: str = "mse_K2") -> pd.DataFrame:
    """Wilcoxon signed-rank test, reference model versus each other model, paired by session.

    Also a bootstrap 95% CI of the mean per-session difference (other - reference); positive
    means the reference is better.
    """
    piv = errs.pivot_table(index=GROUP, columns="model", values=metric)
    rng = np.random.default_rng(0)
    rows = []
    for m in piv.columns:
        if m == reference:
            continue
        d = (piv[m] - piv[reference]).dropna().to_numpy()
        w = stats.wilcoxon(d) if np.any(d != 0) else None
        boots = rng.choice(d, size=(5000, len(d))).mean(axis=1)
        rows.append({"model": m, "mean_diff": d.mean(), "ci_low": np.percentile(boots, 2.5),
                     "ci_high": np.percentile(boots, 97.5), "reference_better_in": f"{(d > 0).sum()}/{len(d)}",
                     "wilcoxon_p": float(w.pvalue) if w is not None else 1.0})
    out = pd.DataFrame(rows).set_index("model")
    # Holm correction for testing several models against the same reference
    p = out["wilcoxon_p"].to_numpy()
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    out["p_holm"] = adj
    out["significant_5pct"] = out["p_holm"] < 0.05
    return out.sort_values("mean_diff")


def friedman(errs: pd.DataFrame, metric: str = "mse_K2") -> dict:
    """Friedman test: do the models differ at all, ranking them within each session?"""
    piv = errs.pivot_table(index=GROUP, columns="model", values=metric).dropna()
    res = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
    ranks = piv.rank(axis=1).mean().sort_values()
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "mean_rank": ranks.round(2).to_dict()}


def fault_table(models: dict, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind in faults.FAULTS:
        d = faults.apply(inputs_only(test), kind)
        for name, m in models.items():
            tab = metrics.regression_table(test, m.predict(d))
            rows.append({"fault": kind, "model": name, "mse_K2": tab.loc["mean", "mse_K2"],
                         "max_abs_K": tab.loc[TARGETS, "max_abs_K"].max()})
    out = pd.DataFrame(rows)
    clean = out[out.fault == "clean"].set_index("model")["mse_K2"]
    out["mse_increase_K2"] = out["mse_K2"] - out["model"].map(clean)
    return out


def alarm_table(test: pd.DataFrame, preds: dict, conf: dict, quantile: float = 0.95) -> pd.DataFrame:
    """Over-temperature events: threshold = the `quantile` of the true temperature per target."""
    thr = {t: float(test[t].quantile(quantile)) for t in TARGETS}
    rows = []
    for name, p in preds.items():
        signals = {"estimate": p}
        if name in conf:
            signals["upper_bound"] = conformal.apply_upper(p, conf[name])
        for sig, s in signals.items():
            tab = metrics.alarm_metrics(test, s, test[GROUP], thr)
            rows.append(tab.assign(model=name, signal=sig).reset_index(names="target"))
    return pd.concat(rows, ignore_index=True)


def coverage_table(test: pd.DataFrame, preds: dict, conf: dict) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        if name in conf:
            cov = metrics.coverage(test, conformal.apply_upper(p, conf[name]))
            rows.append({"model": name, **cov.round(3).to_dict()})
    return pd.DataFrame(rows).set_index("model")
