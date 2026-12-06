"""Simple PMSM electrical model and a 4-node lumped-parameter thermal network (LPTN).

Used for two things:
1. `synthetic_dataset()` makes fake data shaped like the Kaggle file, so tests and CI
   run without downloading anything.
2. The ThermoBench scenario generator turns speed/torque demands into d/q currents and
   voltages with `MotorModel`, whose parameters are identified from the training data.

The thermal parameters here (`ThermalParams`) are ILLUSTRATIVE and only feed the synthetic
smoke-test data. The calibrated test-data simulators live in `thermotwin.sim`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DT_S, GROUP, TARGETS


@dataclass
class MotorModel:
    """Steady-state d/q model of the motor: torque and speed demand -> i_d, i_q, u_d, u_q.

    Defaults were identified from the Kaggle training sessions with `from_data` (least squares
    on the voltage and torque equations, R^2 = 0.99 / 0.999), assuming 4 pole pairs (only the
    products p*L and p*psi are identifiable). Control: maximum torque per ampere (MTPA) below
    the voltage limit, field weakening above it, as in the measured data.
    """

    pole_pairs: int = 4
    psi_pm: float = 0.112  # Vs, flux linkage seen in the voltages
    l_d: float = 0.515e-3  # H
    l_q: float = 0.742e-3  # H
    r_s: float = 0.044  # Ohm, effective (includes inverter and cable drop)
    psi_torque: float = 0.120  # Vs, flux linkage seen in the torque equation
    dl_torque: float = 0.185e-3  # H, Lq - Ld seen in the torque equation
    u_max: float = 132.0  # V, largest |u| in the data
    i_max: float = 350.0  # A, largest |i| in the data (99.9th percentile 344 A)
    torque_min: float = -250.0
    torque_max: float = 260.0

    @classmethod
    def from_data(cls, df: pd.DataFrame, pole_pairs: int = 4) -> tuple["MotorModel", dict]:
        """Identify the electrical parameters from measured sessions. Returns (model, fit report)."""
        w = df["motor_speed"].to_numpy(np.float64) * 2 * np.pi / 60.0
        i_d, i_q = df["i_d"].to_numpy(np.float64), df["i_q"].to_numpy(np.float64)
        u_d, u_q = df["u_d"].to_numpy(np.float64), df["u_q"].to_numpy(np.float64)
        a1 = np.c_[i_d, -w * i_q]
        c1, *_ = np.linalg.lstsq(a1, u_d, rcond=None)
        a2 = np.c_[i_q, w * i_d, w]
        c2, *_ = np.linalg.lstsq(a2, u_q, rcond=None)
        rep = {"r2_u_d": 1 - np.var(u_d - a1 @ c1) / np.var(u_d), "r2_u_q": 1 - np.var(u_q - a2 @ c2) / np.var(u_q)}
        kw = dict(pole_pairs=pole_pairs, r_s=float((c1[0] + c2[0]) / 2), l_q=float(c1[1] / pole_pairs),
                  l_d=float(c2[1] / pole_pairs), psi_pm=float(c2[2] / pole_pairs))
        if "torque" in df:
            tq = df["torque"].to_numpy(np.float64)
            a3 = np.c_[i_q, i_d * i_q]
            c3, *_ = np.linalg.lstsq(a3, tq, rcond=None)
            rep["r2_torque"] = 1 - np.var(tq - a3 @ c3) / np.var(tq)
            kw["psi_torque"] = float(c3[0] / (1.5 * pole_pairs))
            kw["dl_torque"] = float(-c3[1] / (1.5 * pole_pairs))
            kw["torque_max"] = float(np.percentile(tq, 99.99))
            kw["torque_min"] = float(np.percentile(tq, 0.01))
        u_s, i_s = np.hypot(u_d, u_q), np.hypot(i_d, i_q)
        kw["u_max"] = float(np.percentile(u_s, 99.9))
        kw["i_max"] = float(np.percentile(i_s, 99.9))
        rep = {k: round(float(v), 4) for k, v in rep.items()}
        return cls(**kw), rep

    def _i_d_mtpa(self, i_q: np.ndarray) -> np.ndarray:
        dl = max(self.dl_torque, 1e-9)
        a = self.psi_torque / (4.0 * dl)
        return a - np.sqrt(a**2 + i_q**2 / 2.0)

    def operate(self, speed_rpm: np.ndarray, torque_nm: np.ndarray) -> pd.DataFrame:
        """Map speed and torque demand to i_d, i_q, u_d, u_q (steady state, per sample)."""
        n = np.asarray(speed_rpm, dtype=np.float64)
        t = np.clip(np.asarray(torque_nm, dtype=np.float64), self.torque_min, self.torque_max)
        w = n * 2.0 * np.pi / 60.0 * self.pole_pairs  # electrical rad/s
        aw = np.abs(w) + 1e-9
        k = 1.5 * self.pole_pairs
        i_d = np.zeros_like(t)
        i_q = t / (k * self.psi_torque)
        for _ in range(6):  # fixed point: MTPA, then the voltage limit, then the torque equation
            i_d_fw = (np.sqrt(np.maximum((self.u_max / aw) ** 2 - (self.l_q * i_q) ** 2, 0.0)) - self.psi_pm) / self.l_d
            i_d = np.clip(np.minimum(self._i_d_mtpa(i_q), i_d_fw), -0.85 * self.i_max, 0.0)
            i_q = t / (k * (self.psi_torque - self.dl_torque * i_d))
            i_q_lim = np.sqrt(np.maximum(self.i_max**2 - i_d**2, 0.0))
            i_q = np.clip(i_q, -i_q_lim, i_q_lim)
        u_d = self.r_s * i_d - w * self.l_q * i_q
        u_q = self.r_s * i_q + w * (self.l_d * i_d + self.psi_pm)
        # the inverter cannot exceed its voltage: scale down if the operating point is infeasible
        u_s = np.hypot(u_d, u_q)
        f = np.minimum(1.0, self.u_max / np.maximum(u_s, 1e-9))
        u_d, u_q = u_d * f, u_q * f
        return pd.DataFrame({"u_d": u_d, "u_q": u_q, "i_d": i_d, "i_q": i_q, "motor_speed": n})

    def torque(self, i_d: np.ndarray, i_q: np.ndarray) -> np.ndarray:
        return 1.5 * self.pole_pairs * (self.psi_torque - self.dl_torque * np.asarray(i_d)) * np.asarray(i_q)


@dataclass
class ThermalParams:
    # Heat capacities, J/K
    c_pm: float = 6000.0
    c_yoke: float = 20000.0
    c_tooth: float = 6000.0
    c_wind: float = 4000.0
    # Thermal conductances, W/K
    g_yoke_cool: float = 90.0
    g_tooth_yoke: float = 60.0
    g_wind_tooth: float = 30.0
    g_wind_yoke: float = 15.0
    g_pm_tooth0: float = 3.0
    g_pm_tooth_per_krpm: float = 1.0
    g_pm_cool: float = 1.5
    g_amb: float = 0.5
    # Loss coefficients
    r_s20: float = 0.008
    alpha_cu: float = 0.0039
    k_iron: float = 0.12  # W per Hz^1.5 (scaled by flux ratio^2)
    k_pm: float = 1.8e-3  # rotor eddy losses, W per Hz^2 at reference current
    i_ref: float = 300.0


def simulate_lptn(
    inputs: pd.DataFrame,
    init: np.ndarray | None = None,
    params: ThermalParams | None = None,
    motor: MotorModel | None = None,
    dt_s: float = DT_S,
) -> np.ndarray:
    """Integrate the 4-node network (forward Euler). Returns array [n, 4] in TARGETS order."""
    p = params or ThermalParams()
    m = motor or MotorModel()
    amb = inputs["ambient"].to_numpy(np.float64)
    cool = inputs["coolant"].to_numpy(np.float64)
    i_d = inputs["i_d"].to_numpy(np.float64)
    i_q = inputs["i_q"].to_numpy(np.float64)
    n = inputs["motor_speed"].to_numpy(np.float64)
    i_s2 = i_d**2 + i_q**2
    f_el = np.abs(n) / 60.0 * m.pole_pairs
    flux_ratio = np.clip((m.psi_pm + m.l_d * i_d) / m.psi_pm, 0.2, 1.2)
    p_iron = p.k_iron * f_el**1.5 * flux_ratio**2
    p_pm = p.k_pm * f_el**2 * (0.3 + i_s2 / p.i_ref**2)

    T = np.empty((len(inputs), 4))
    x = np.array(init, dtype=np.float64) if init is not None else np.full(4, cool[0])
    for k in range(len(inputs)):
        t_pm, t_y, t_t, t_w = x
        r = p.r_s20 * (1.0 + p.alpha_cu * (t_w - 20.0))
        p_cu = 1.5 * r * i_s2[k]
        g_air = p.g_pm_tooth0 + p.g_pm_tooth_per_krpm * abs(n[k]) / 1000.0
        q_pm = p_pm[k] + g_air * (t_t - t_pm) + p.g_pm_cool * (cool[k] - t_pm) + p.g_amb * (amb[k] - t_pm)
        q_y = (
            0.6 * p_iron[k]
            + p.g_yoke_cool * (cool[k] - t_y)
            + p.g_tooth_yoke * (t_t - t_y)
            + p.g_wind_yoke * (t_w - t_y)
            + p.g_amb * (amb[k] - t_y)
        )
        q_t = (
            0.4 * p_iron[k]
            + p.g_tooth_yoke * (t_y - t_t)
            + p.g_wind_tooth * (t_w - t_t)
            + g_air * (t_pm - t_t)
        )
        q_w = p_cu + p.g_wind_tooth * (t_t - t_w) + p.g_wind_yoke * (t_y - t_w) + p.g_amb * (amb[k] - t_w)
        x = x + dt_s * np.array([q_pm / p.c_pm, q_y / p.c_yoke, q_t / p.c_tooth, q_w / p.c_wind])
        T[k] = x
    return T


def random_walk_profile(
    hours: float, rng: np.random.Generator, dt_s: float = DT_S
) -> tuple[np.ndarray, np.ndarray]:
    """Speed/torque references as piecewise-constant random walks with ramps,
    like the hand-designed excitation of the Kaggle data."""
    n = int(hours * 3600 / dt_s)
    speed = np.empty(n)
    torque = np.empty(n)
    s, t = 0.0, 0.0
    k = 0
    while k < n:
        hold = int(rng.uniform(20, 400) / dt_s)
        s_target = float(rng.choice([0, rng.uniform(500, 6000)], p=[0.1, 0.9]))
        t_target = float(rng.uniform(-80, 240)) if s_target > 0 else 0.0
        ramp = max(1, int(rng.uniform(5, 40) / dt_s))
        for j in range(min(hold, n - k)):
            a = min(1.0, (j + 1) / ramp)
            speed[k] = s + a * (s_target - s)
            torque[k] = t + a * (t_target - t)
            k += 1
        s, t = speed[k - 1], torque[k - 1]
    return speed, torque


def synthetic_dataset(
    n_profiles: int = 8,
    hours: tuple[float, float] = (0.5, 1.0),
    seed: int = 0,
    noise: bool = True,
) -> pd.DataFrame:
    """Fake data with the same columns as measures_v2.csv. For tests and demos only."""
    rng = np.random.default_rng(seed)
    motor = MotorModel()
    frames = []
    for pid in range(1, n_profiles + 1):
        h = rng.uniform(*hours)
        speed, torque = random_walk_profile(h, rng)
        n = len(speed)
        el = motor.operate(speed, torque)
        steps = np.arange(n)
        amb = 22.0 + rng.uniform(-3, 5) + 1.5 * np.sin(steps / (n + 1) * np.pi)
        cool_base = rng.uniform(18, 60)
        cool = cool_base + 3.0 * np.sin(steps / 3000.0 + rng.uniform(0, 6))
        df = el.assign(ambient=amb, coolant=cool)
        temps = simulate_lptn(df, init=np.full(4, cool[0] + rng.uniform(0, 5)), motor=motor)
        df = df.assign(**{t: temps[:, j] for j, t in enumerate(TARGETS)})
        df["torque"] = torque
        df[GROUP] = pid
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if noise:
        for c, s in [("u_d", 0.5), ("u_q", 0.5), ("i_d", 0.5), ("i_q", 0.5), ("motor_speed", 2.0)]:
            out[c] += rng.normal(0, s, len(out))
        for c in TARGETS + ["coolant", "ambient"]:
            out[c] += rng.normal(0, 0.1, len(out))
    cols = ["u_q", "coolant", "stator_winding", "u_d", "stator_tooth", "motor_speed", "i_d", "i_q", "pm",
            "stator_yoke", "ambient", "torque", GROUP]
    out = out[cols]
    float_cols = [c for c in cols if c != GROUP]
    out[float_cols] = out[float_cols].astype(np.float32)
    return out
