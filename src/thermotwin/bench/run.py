"""Run ThermoBench (the simulated test set) on a trained run folder.

    python -m thermotwin.sim.calibrate                      # once: calibrate the 3 simulators
    python -m thermotwin.sim.testset                        # once: generate data/thermobench
    python -m thermotwin.bench.run --run runs/final

B1  driving scenarios from 3 simulators: accuracy against the simulated ground truth, plus
    physics property tests (no ground truth needed)
B2  sensor faults injected into the B1 inputs
B3  over-temperature alarm events
B4  unit variation: the same scenarios on simulated motors that differ by ~10%

Writes CSV tables and report.md into <run>/thermobench/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..models import BaseModel
from . import evaluate as ev
from . import property_tests


def _load_models(run: Path) -> dict[str, BaseModel]:
    return {p.stem: BaseModel.load(p) for p in sorted((run / "models").glob("*.joblib"))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder with models/*.joblib (and conformal.json)")
    ap.add_argument("--testset", default="data/thermobench/thermobench.parquet")
    ap.add_argument("--reference", default=None, help="model to test the others against (default: best on B1)")
    ap.add_argument("--skip-properties", action="store_true")
    a = ap.parse_args(argv)

    run = Path(a.run)
    out = run / "thermobench"
    out.mkdir(exist_ok=True)
    models = _load_models(run)
    if not models:
        raise SystemExit(f"no models in {run / 'models'}")
    conf = json.loads((run / "conformal.json").read_text()) if (run / "conformal.json").exists() else {}
    test = pd.read_parquet(a.testset)
    main_t = test[test.tier == "main"].reset_index(drop=True)
    units = test[test.tier != "main"].reset_index(drop=True)

    print("B1: driving scenarios")
    preds = ev.predict_all(models, main_t)
    errs = ev.session_errors(main_t, preds)
    errs.to_csv(out / "b1_session_errors.csv", index=False)
    overall = ev.summary_table(errs)
    by_sim = ev.summary_table(errs, ["simulator"])["mse_K2"].unstack()
    ref = a.reference or overall["mse_K2"].idxmin()
    tests = ev.paired_tests(errs, ref)
    fried = ev.friedman(errs)

    props = pd.DataFrame()
    if not a.skip_properties:
        print("B1: physics property tests")
        props = pd.concat([property_tests.run_all(m).assign(model=n) for n, m in models.items()], ignore_index=True)
        props.to_csv(out / "b1_properties.csv", index=False)

    print("B2: sensor faults")
    b2 = ev.fault_table(models, main_t)
    b2.to_csv(out / "b2_faults.csv", index=False)
    print("B3: alarm events")
    b3 = ev.alarm_table(main_t, preds, conf)
    b3.to_csv(out / "b3_alarms.csv", index=False)
    b4 = pd.DataFrame()
    if len(units):
        print("B4: unit variation")
        b4 = ev.summary_table(ev.session_errors(units, ev.predict_all(models, units)), ["simulator"])["mse_K2"].unstack()
        b4.to_csv(out / "b4_units.csv")

    lines = ["# ThermoBench report", "",
             f"{main_t['profile_id'].nunique()} simulated sessions, {len(main_t) / 7200:.1f} h, 3 simulators.", "",
             "## B1 accuracy against the simulated ground truth", "", overall.round(2).to_markdown(), "",
             "### Mean MSE (K²) per simulator", "", by_sim.round(2).to_markdown(), "",
             f"### Paired tests against `{ref}` (per-session MSE, Wilcoxon, Holm corrected)", "",
             tests.round(4).to_markdown(), "",
             f"Friedman test across all models: p = {fried['p_value']:.2e}; mean rank {fried['mean_rank']}", ""]
    if len(props):
        lines += ["## B1 physics property tests", "", props.pivot(index="model", columns="test", values="passed").to_markdown(), ""]
    lines += ["## B2 sensor faults: MSE (K²)", "", b2.pivot(index="model", columns="fault", values="mse_K2").round(2).to_markdown(), ""]
    piv = b3.groupby(["model", "signal"])[["recall", "median_lead_s", "false_alarms_per_h"]].mean().round(2)
    lines += ["## B3 alarm events (mean over targets)", "", piv.to_markdown(), ""]
    if len(b4):
        lines += ["## B4 unit variation: MSE (K²)", "", b4.round(2).to_markdown(), ""]
    if conf:
        lines += ["## Upper-bound coverage on ThermoBench (target 0.95)", "", ev.coverage_table(main_t, preds, conf).to_markdown(), ""]
    (out / "report.md").write_text("\n".join(lines))
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
