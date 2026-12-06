"""Calibrate the simulators on measured training sessions, then check them on held-out ones.

Calibration is a least-squares fit of log multipliers (so every factor stays positive) on
the 4 measured temperatures, with all sessions simulated in parallel at 10 s steps.

    python -m thermotwin.sim.calibrate --data data/measures_v2.parquet --out data/sim
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .. import data as data_mod
from ..config import GROUP, HOLDOUT_PROFILES, TARGETS
from ..physics import MotorModel
from .network import LossModel, ThermalNetwork, initial_sensors, pad, session_drivers, simulate_frame
from .simulators import CALIB_PARAMS, GREYBOX_PARAMS, SIMULATORS

DS = 20  # 20 samples at 2 Hz = 10 s steps for calibration


def param_names(name: str) -> list[str]:
    return GREYBOX_PARAMS if name == "greybox4" else CALIB_PARAMS


def _targets(df: pd.DataFrame, ds: int) -> list[np.ndarray]:
    out = []
    for _, g in df.groupby(GROUP, sort=False):
        y = g[TARGETS].to_numpy(np.float64)
        n = (len(y) // ds) * ds
        out.append(y[:n].reshape(-1, ds, 4).mean(axis=1) if n else y[:1])
    return out


class _Problem:
    def __init__(self, net: ThermalNetwork, df: pd.DataFrame, motor: MotorModel, loss: LossModel, ds: int = DS):
        self.net = net
        self.names = param_names(net.name)
        drv = session_drivers(df, motor, loss, ds=ds)
        self.X, self.M = pad(drv)
        Y, _ = pad(_targets(df, ds))
        self.Y = Y
        self.T0 = net.initial_state(initial_sensors(df))
        self.dt = 0.5 * ds
        self.evals = 0

    def factors(self, theta: np.ndarray) -> dict[str, float]:
        return dict(zip(self.names, np.exp(theta)))

    def predict(self, theta: np.ndarray) -> np.ndarray:
        nodes = self.net.run(self.X, self.T0, self.dt, self.factors(theta))
        return self.net.read_sensors(nodes)  # [K, B, 4]

    def residuals(self, theta: np.ndarray) -> np.ndarray:
        self.evals += 1
        e = self.predict(theta) - self.Y
        return e[self.M].ravel()


def calibrate(name: str, train: pd.DataFrame, motor: MotorModel, loss: LossModel, ds: int = DS,
              max_nfev: int = 60, verbose: int = 1) -> dict:
    net = SIMULATORS[name]()
    prob = _Problem(net, train, motor, loss, ds)
    k = len(prob.names)
    lim = np.log(50.0)
    t0 = time.time()
    r0 = prob.residuals(np.zeros(k))
    res = least_squares(prob.residuals, np.zeros(k), bounds=(-lim, lim), x_scale=0.5, diff_step=1e-3,
                        max_nfev=max_nfev, verbose=verbose)
    fac = {n: round(float(v), 5) for n, v in prob.factors(res.x).items()}
    return {"simulator": name, "factors": fac, "train_rmse_before_K": float(np.sqrt(np.mean(r0**2))),
            "train_rmse_after_K": float(np.sqrt(np.mean(res.fun**2))), "evaluations": prob.evals,
            "seconds": round(time.time() - t0, 1), "sessions": int(train[GROUP].nunique())}


def fidelity(name: str, factors: dict, df: pd.DataFrame, motor: MotorModel, loss: LossModel,
             dt_sub: int = 4) -> pd.DataFrame:
    """Per target RMSE / MAE / max error of a simulator against measured sessions (started from the
    measured temperatures, then run open loop for the whole session)."""
    net = SIMULATORS[name]()
    p = simulate_frame(net, df, motor, loss, factors, init=initial_sensors(df), dt_sub=dt_sub)
    e = p - df[TARGETS]
    tab = pd.DataFrame({"rmse_K": np.sqrt((e**2).mean()), "mae_K": e.abs().mean(), "max_abs_K": e.abs().max()})
    tab.loc["mean"] = tab.mean()
    return tab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/measures_v2.parquet")
    ap.add_argument("--out", default="data/sim")
    ap.add_argument("--sims", default=",".join(SIMULATORS))
    ap.add_argument("--max-nfev", type=int, default=60)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = data_mod.load(a.data)
    train = df[~df[GROUP].isin(HOLDOUT_PROFILES)]
    hold = df[df[GROUP].isin(HOLDOUT_PROFILES)]
    motor, motor_fit = MotorModel.from_data(train)
    loss = LossModel()
    path = out / "calibration.json"
    old = json.loads(path.read_text())["sims"] if path.exists() else {}
    # keep simulators calibrated earlier that are not redone now
    report = {"motor": motor.__dict__, "motor_fit_r2": motor_fit, "holdout_profiles": HOLDOUT_PROFILES, "sims": old}
    for name in [s.strip() for s in a.sims.split(",") if s.strip()]:
        print(f"== calibrating {name}")
        cal = calibrate(name, train, motor, loss, max_nfev=a.max_nfev)
        tab = fidelity(name, cal["factors"], hold, motor, loss)
        cal["holdout"] = tab.round(3).to_dict(orient="index")
        report["sims"][name] = cal
        print(tab.round(2).to_string())
    report["sims"] = {k: report["sims"][k] for k in SIMULATORS if k in report["sims"]}
    path.write_text(json.dumps(report, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
