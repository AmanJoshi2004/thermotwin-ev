"""Generate ThermoBench, the simulated test set.

    python -m thermotwin.sim.testset --calibration data/sim/calibration.json --out data/thermobench

For every simulator (A, B, C) and every driving scenario:
  1. EPA drive cycle (or a constant hill climb) -> vehicle model -> motor speed and torque
  2. identified motor model -> i_d, i_q, u_d, u_q (the 7 model inputs, with coolant and ambient)
  3. calibrated thermal simulator -> the 4 ground-truth temperatures
  4. realistic sensor noise on the inputs only (the truth stays clean)
The motor starts soaked at the coolant temperature, so a model's initial state is known.

Tier "units": the same scenarios on 3 simulated motors whose losses and cooling differ by
about 10% (manufacturing spread), for each simulator.

Output: <out>/thermobench.parquet (one row per 0.5 s, `simulator` and `scenario` columns,
unique `profile_id` per simulated session) and <out>/thermobench.json (metadata).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DT_S, GROUP, INPUTS, TARGETS, TRAIN_AMBIENT_RANGE
from ..physics import MotorModel
from ..bench import scenarios as sc
from .network import LossModel, simulate_frame
from .simulators import LABELS, SIMULATORS, param_names_for

INPUT_NOISE = {"u_d": 0.5, "u_q": 0.5, "i_d": 0.5, "i_q": 0.5, "motor_speed": 2.0, "coolant": 0.1, "ambient": 0.1}
UNIT_SCENARIOS = ["us06_desert", "udds_mild", "hwfet_weak_pump"]


def load_calibration(path: str | Path | None) -> tuple[MotorModel, dict[str, dict]]:
    """Identified motor and calibrated factors. path None or "none": nominal (uncalibrated)
    simulators, only for smoke tests and CI where the training data is not available."""
    if path is None or str(path).lower() == "none":
        return MotorModel(), {k: {} for k in SIMULATORS}
    rep = json.loads(Path(path).read_text())
    motor = MotorModel(**rep["motor"])
    return motor, {k: v["factors"] for k, v in rep["sims"].items()}


def condition(ambient_c: float) -> str:
    lo, hi = TRAIN_AMBIENT_RANGE
    return "in_range" if lo <= ambient_c <= hi else "climate_extrapolation"


def unit_factors(name: str, base: dict[str, float], rng: np.random.Generator, spread: float = 0.10) -> dict:
    """A simulated motor from the same production line: each group factor varies by ~`spread`."""
    return {k: (v * float(np.exp(rng.normal(0, spread))) if k in param_names_for(name) else v)
            for k, v in base.items()}


def generate(calibration: str | Path | None, cycles_dir: str = "data/cycles", seed: int = 0,
             units: int = 3, sims: list[str] | None = None,
             scenario_names: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    motor, factors = load_calibration(calibration)
    loss = LossModel()
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        catalog = [x for x in sc.catalog() if scenario_names is None or x.name in scenario_names]
        inputs = {s.name: sc.build(s, 0, cycles_dir, motor=motor) for s in catalog}
        notes = sorted({str(x.message) for x in w})
    frames, meta = [], {"sessions": {}, "warnings": notes, "simulators": {k: LABELS[k] for k in SIMULATORS}}
    pid = 0
    for si, name in enumerate(sims or list(SIMULATORS)):
        net = SIMULATORS[name]()
        jobs = [(s, "main", factors[name]) for s in catalog]
        for u in range(units):
            uf = unit_factors(name, factors[name], rng)
            jobs += [(s, f"unit{u + 1}", uf) for s in catalog if s.name in UNIT_SCENARIOS]
        parts = []
        for s, tier, fac in jobs:
            pid += 1
            df, real = inputs[s.name]
            df = df.copy()
            df[GROUP] = pid
            parts.append((df, s, tier, fac, real))
        # simulate sessions that share calibration factors in one batch
        for key in sorted({p[2] for p in parts}):
            batch = [p for p in parts if p[2] == key]
            bdf = pd.concat([p[0] for p in batch], ignore_index=True)
            truth = simulate_frame(net, bdf, motor, loss, batch[0][3])
            bdf[TARGETS] = truth.to_numpy()
            for c, sd in INPUT_NOISE.items():
                bdf[c] = bdf[c] + rng.normal(0, sd, len(bdf))
            bdf["simulator"] = name
            frames.append(bdf)
            for df, s, tier, fac, real in batch:
                meta["sessions"][int(df[GROUP].iloc[0])] = {
                    "simulator": name, "scenario": s.name, "tier": tier, "tags": s.tags, "real_cycle": real,
                    "hours": round(len(df) * DT_S / 3600, 3), "ambient_c": s.ambient_c, "coolant_c": s.coolant_c,
                    "condition": condition(s.ambient_c)}
    out = pd.concat(frames, ignore_index=True)
    out["scenario"] = out[GROUP].map({k: v["scenario"] for k, v in meta["sessions"].items()})
    out["tier"] = out[GROUP].map({k: v["tier"] for k, v in meta["sessions"].items()})
    out["condition"] = out[GROUP].map({k: v["condition"] for k, v in meta["sessions"].items()})
    cols = INPUTS + TARGETS + ["torque", "vehicle_speed_kmh", GROUP, "simulator", "scenario", "tier", "condition"]
    out = out[cols]
    f32 = INPUTS + TARGETS + ["torque", "vehicle_speed_kmh"]
    out[f32] = out[f32].astype(np.float32)
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", default="data/sim/calibration.json",
                    help='calibration.json from thermotwin.sim.calibrate, or "none" for uncalibrated (CI only)')
    ap.add_argument("--cycles-dir", default="data/cycles")
    ap.add_argument("--out", default="data/thermobench")
    ap.add_argument("--units", type=int, default=3)
    ap.add_argument("--scenarios", default=None, help="comma-separated subset of scenario names")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [x.strip() for x in a.scenarios.split(",")] if a.scenarios else None
    df, meta = generate(a.calibration, a.cycles_dir, a.seed, a.units, scenario_names=names)
    df.to_parquet(out / "thermobench.parquet", index=False)
    (out / "thermobench.json").write_text(json.dumps(meta, indent=2))
    hours = df.groupby("simulator").size() * DT_S / 3600
    print(f"{df[GROUP].nunique()} sessions; hours per simulator: {hours.round(1).to_dict()}")
    if meta["warnings"]:
        print("WARNING:", meta["warnings"])
    print(f"saved {out / 'thermobench.parquet'}")


if __name__ == "__main__":
    main()
