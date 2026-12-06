"""A generic thermal network solver shared by all three test-data simulators.

A thermal network is a set of nodes with heat capacities C_i (J/K), linked by thermal
conductances G_ij (W/K), some linked to the coolant or the ambient air, and heated by the
motor's power losses. Its temperatures follow

    C dT/dt = P(t, T) - L(n) T + g_cool * T_coolant + g_amb * T_ambient

where L(n) is the (speed dependent) conductance Laplacian. We integrate with backward
(implicit) Euler, which is stable for any step size, and we run many sessions at once
(batched linear solves), so calibration on hours of data takes seconds.

The same engine runs a 4-node network, an 8-node network and a 26-cell finite-volume model:
they only differ in their nodes, links and where losses go.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import DT_S, GROUP, TARGETS
from ..physics import MotorModel

SENSOR_SOURCES = TARGETS + ["coolant"]  # what a node's initial temperature may be copied from


# --------------------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------------------
@dataclass
class LossModel:
    """Nominal power losses of the motor (W). Each simulator scales them with calibration factors.

    copper:  1.5 * R20 * (1 + alpha (T_cu - 20)) * |i|^2          (resistive, temperature dependent)
    iron:    (k_h f + k_e f^2) * (|psi_s| / psi_pm)^2              (hysteresis + eddy, Steinmetz style)
    magnet:  k_pm f^2 * (0.1 + (|i| / i_ref)^2)                     (eddy currents in the magnets)
    mech:    k_mech (n / 1000 rpm)^2                                (bearings and windage)
    """

    r20: float = 0.010
    alpha_cu: float = 0.00393
    k_h: float = 0.5
    k_e: float = 2.5e-3
    k_pm: float = 4e-4
    i_ref: float = 300.0
    k_mech: float = 6.0

    def drivers(self, df: pd.DataFrame, motor: MotorModel) -> dict[str, np.ndarray]:
        """Per-sample quantities that do not depend on temperature."""
        n = df["motor_speed"].to_numpy(np.float64)
        i_d = df["i_d"].to_numpy(np.float64)
        i_q = df["i_q"].to_numpy(np.float64)
        f = np.abs(n) / 60.0 * motor.pole_pairs
        i2 = i_d**2 + i_q**2
        flux = np.hypot(motor.psi_pm + motor.l_d * i_d, motor.l_q * i_q) / motor.psi_pm
        return {
            "speed": np.abs(n),
            "cu_base": 1.5 * self.r20 * i2,
            "iron": (self.k_h * f + self.k_e * f**2) * np.clip(flux, 0.0, 1.5) ** 2,
            "magnet": self.k_pm * f**2 * (0.1 + i2 / self.i_ref**2),
            "mech": self.k_mech * (np.abs(n) / 1000.0) ** 2,
        }


LOSS_KINDS = ["copper", "iron", "magnet", "mech"]
DRIVER_COLS = ["speed", "cu_base", "iron", "magnet", "mech", "coolant", "ambient"]


# --------------------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------------------
@dataclass
class ThermalNetwork:
    name: str
    nodes: list[str]
    cap: np.ndarray  # [N] J/K
    # every conductance carries a group tag; calibration multiplies whole groups
    links: list[tuple[int, int, float, str]] = field(default_factory=list)  # (i, j, G, group); j=-1 coolant, -2 ambient
    # speed dependent: (i, j, g0, g1, exponent, group), G = g0 + g1 * (n / 1000 rpm) ** exponent
    speed_links: list[tuple[int, int, float, float, float, str]] = field(default_factory=list)
    losses: dict[str, np.ndarray] = field(default_factory=dict)  # kind -> [N] weights summing to 1
    copper_nodes: np.ndarray | None = None  # [N] weights: which nodes set the copper resistance
    sensors: dict[str, np.ndarray] = field(default_factory=dict)  # target -> [N] weights
    init_map: np.ndarray | None = None  # [N, 5] weights over (pm, yoke, tooth, winding, coolant)
    rotor_nodes: list[str] = field(default_factory=list)  # their capacity also scales with factor cap_rotor

    @property
    def n(self) -> int:
        return len(self.nodes)

    def idx(self, name: str) -> int:
        return self.nodes.index(name)

    def vec(self, weights: dict[str, float]) -> np.ndarray:
        v = np.zeros(self.n)
        for k, w in weights.items():
            v[self.idx(k)] += w
        return v

    # ---------------------------------------------------------------- matrices
    def link(self, a: str, b: str, g: float, group: str = "cond") -> None:
        j = {"coolant": -1, "ambient": -2}.get(b)
        self.links.append((self.idx(a), self.idx(b) if j is None else j, float(g), group))

    def speed_link(self, a: str, b: str, g0: float, g1: float, ex: float, group: str) -> None:
        j = {"coolant": -1, "ambient": -2}.get(b)
        self.speed_links.append((self.idx(a), self.idx(b) if j is None else j, float(g0), float(g1), float(ex), group))

    def _fixed_laplacian(self, f: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        L = np.zeros((self.n, self.n))
        g_cool = np.zeros(self.n)
        g_amb = np.zeros(self.n)
        for i, j, g, grp in self.links:
            g = g * f.get(grp, 1.0)
            if j == -1:
                g_cool[i] += g
            elif j == -2:
                g_amb[i] += g
            else:
                L[i, i] += g
                L[j, j] += g
                L[i, j] -= g
                L[j, i] -= g
        L += np.diag(g_cool + g_amb)
        return L, g_cool, g_amb

    def initial_state(self, sensors: np.ndarray) -> np.ndarray:
        """sensors: [B, 5] = (pm, yoke, tooth, winding, coolant) -> node temperatures [B, N]."""
        return sensors @ self.init_map.T

    # ---------------------------------------------------------------- simulate
    def run(self, drv: np.ndarray, init: np.ndarray, dt: float, factors: dict[str, float] | None = None) -> np.ndarray:
        """Integrate B sessions in parallel.

        drv:  [K, B, 7] drivers in DRIVER_COLS order (speed, cu_base, iron, magnet, mech, coolant, ambient)
        init: [B, N] initial node temperatures
        Returns node temperatures [K, B, N] (after each step).
        """
        f = {"copper": 1.0, "iron": 1.0, "magnet": 1.0, "mech": 1.0, "cap": 1.0, "alpha_cu": 0.00393}
        f.update(factors or {})
        # loss weights may also be scaled per node: factors named <kind>@<node>
        K, B, _ = drv.shape
        N = self.n
        L0, g_cool, g_amb = self._fixed_laplacian(f)
        cdt = self.cap * f["cap"] * self.cap_scale(f) / dt
        w = {}
        for kind in LOSS_KINDS:
            v = self.losses.get(kind, np.zeros(N)) * f[kind]
            w[kind] = v * np.array([f.get(f"{kind}@{n}", 1.0) for n in self.nodes])
        cu_w = self.copper_nodes if self.copper_nodes is not None else w["copper"] / max(w["copper"].sum(), 1e-12)
        sl = [(i, j, g0 * f.get(grp, 1.0), g1 * f.get(grp, 1.0), ex) for i, j, g0, g1, ex, grp in self.speed_links]
        T = np.array(init, dtype=np.float64)
        out = np.empty((K, B, N))
        eye_b = np.broadcast_to(L0 + np.diag(cdt), (B, N, N))
        for k in range(K):
            d = drv[k]
            speed, cool, amb = d[:, 0], d[:, 5], d[:, 6]
            t_cu = T @ cu_w
            p_cu = d[:, 1] * (1.0 + f["alpha_cu"] * (t_cu - 20.0))
            P = (np.outer(p_cu, w["copper"]) + np.outer(d[:, 2], w["iron"]) + np.outer(d[:, 3], w["magnet"])
                 + np.outer(d[:, 4], w["mech"]))
            A = eye_b.copy()
            rhs = cdt * T + P + np.outer(cool, g_cool) + np.outer(amb, g_amb)
            for i, j, g0, g1, ex in sl:
                g = g0 + g1 * (speed / 1000.0) ** ex  # [B]
                A[:, i, i] += g
                if j >= 0:
                    A[:, j, j] += g
                    A[:, i, j] -= g
                    A[:, j, i] -= g
                elif j == -1:
                    rhs[:, i] += g * cool
                else:
                    rhs[:, i] += g * amb
            T = np.linalg.solve(A, rhs[..., None])[..., 0]
            out[k] = T
        return out

    def read_sensors(self, node_T: np.ndarray) -> np.ndarray:
        """[..., N] -> [..., 4] in TARGETS order."""
        W = np.stack([self.sensors[t] for t in TARGETS], axis=1)  # [N, 4]
        return node_T @ W

    def cap_scale(self, f: dict) -> np.ndarray:
        """Per-node capacity multipliers: cap_<node> (grey-box network) and cap_rotor (rotor parts)."""
        return np.array([f.get(f"cap_{n}", 1.0) * (f.get("cap_rotor", 1.0) if n in self.rotor_nodes else 1.0)
                         for n in self.nodes])


# --------------------------------------------------------------------------------------
# session helpers
# --------------------------------------------------------------------------------------
def session_drivers(df: pd.DataFrame, motor: MotorModel, loss: LossModel, ds: int = 1) -> list[np.ndarray]:
    """Per session: drivers [K, 7], averaged over windows of `ds` samples."""
    out = []
    for _, g in df.groupby(GROUP, sort=False):
        d = loss.drivers(g, motor)
        arr = np.column_stack([d[c] for c in DRIVER_COLS[:5]] + [g["coolant"].to_numpy(np.float64),
                                                                 g["ambient"].to_numpy(np.float64)])
        if ds > 1:
            n = (len(arr) // ds) * ds
            arr = arr[:n].reshape(-1, ds, arr.shape[1]).mean(axis=1) if n else arr[:1]
        out.append(arr)
    return out


def pad(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack variable-length [K_b, F] arrays into [K, B, F] (edge padded) and a mask [K, B]."""
    K = max(len(s) for s in seqs)
    B, F = len(seqs), seqs[0].shape[1]
    X = np.empty((K, B, F))
    M = np.zeros((K, B), dtype=bool)
    for b, s in enumerate(seqs):
        X[: len(s), b] = s
        X[len(s):, b] = s[-1]
        M[: len(s), b] = True
    return X, M


def initial_sensors(df: pd.DataFrame) -> np.ndarray:
    """[B, 5] = first measured (pm, yoke, tooth, winding, coolant) of each session."""
    rows = []
    for _, g in df.groupby(GROUP, sort=False):
        first = g.iloc[:4]
        rows.append([first[c].mean() if c in g else first["coolant"].mean() for c in SENSOR_SOURCES])
    return np.asarray(rows, dtype=np.float64)


def simulate_frame(net: ThermalNetwork, df: pd.DataFrame, motor: MotorModel, loss: LossModel,
                   factors: dict[str, float] | None = None, init: np.ndarray | None = None,
                   dt_sub: int = 1) -> pd.DataFrame:
    """Simulate every session in `df` (2 Hz inputs) and return the 4 sensor temperatures, row aligned.

    init: [B, 5] sensor-style initial temperatures; default = all at the first coolant value.
    dt_sub: integrate every `dt_sub` samples and interpolate back to 2 Hz.
    """
    drv = session_drivers(df, motor, loss, ds=dt_sub)
    X, M = pad(drv)
    if init is None:
        c0 = np.array([g["coolant"].iloc[0] for _, g in df.groupby(GROUP, sort=False)], dtype=np.float64)
        init = np.repeat(c0[:, None], 5, axis=1)
    T0 = net.initial_state(init)
    nodes = net.run(X, T0, DT_S * dt_sub, factors)
    temps = net.read_sensors(nodes)  # [K, B, 4]
    out = np.empty((len(df), 4))
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for b, (_, g) in enumerate(df.groupby(GROUP, sort=False)):
        k = len(drv[b])
        y = temps[:k, b]
        if dt_sub > 1:
            centers = np.minimum(np.arange(k) * dt_sub + dt_sub - 1, len(g) - 1)
            idx = np.arange(len(g))
            y = np.column_stack([np.interp(idx, centers, y[:, j]) for j in range(4)])
        out[pos.loc[g.index].to_numpy()] = y[: len(g)]
    return pd.DataFrame(out, columns=TARGETS, index=df.index)
