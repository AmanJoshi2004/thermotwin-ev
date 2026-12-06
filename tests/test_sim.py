import numpy as np
import pandas as pd

from thermotwin.bench import evaluate as ev
from thermotwin.bench.scenarios import constant_point
from thermotwin.config import GROUP, INPUTS, TARGETS
from thermotwin.physics import MotorModel
from thermotwin.sim import testset
from thermotwin.sim.network import LossModel, simulate_frame
from thermotwin.sim.simulators import SIMULATORS


def test_motor_identification_recovers_parameters():
    true = MotorModel(psi_pm=0.10, l_d=0.4e-3, l_q=0.7e-3, r_s=0.03, psi_torque=0.10, dl_torque=0.3e-3)
    rng = np.random.default_rng(0)
    n = rng.uniform(0, 6000, 5000)
    # stay inside the constant-power envelope, as real driving does (no voltage clipping)
    tq = rng.uniform(-1, 1, 5000) * 120 * np.minimum(1.0, 1500 / np.maximum(n, 1))
    el = true.operate(n, tq)
    el["torque"] = true.torque(el["i_d"], el["i_q"])
    fit, rep = MotorModel.from_data(el)
    assert abs(fit.psi_pm - 0.10) < 0.01 and abs(fit.l_q - 0.7e-3) < 0.1e-3
    assert rep["r2_torque"] > 0.999


def test_mtpa_respects_limits():
    m = MotorModel()
    el = m.operate(np.linspace(0, 6000, 200), np.full(200, 250.0))
    assert np.hypot(el.i_d, el.i_q).max() <= m.i_max + 1e-6
    assert np.hypot(el.u_d, el.u_q).max() <= m.u_max + 1e-6
    assert (el.i_d <= 0).all()


def test_no_load_stays_at_coolant():
    df = constant_point(0, 0, 30, ambient_c=40, coolant_c=40)
    for name, make in SIMULATORS.items():
        p = simulate_frame(make(), df, MotorModel(), LossModel())
        assert np.allclose(p.to_numpy(), 40.0, atol=1e-6), name


def test_more_current_is_hotter():
    for name, make in SIMULATORS.items():
        finals = []
        for tq in [50, 150, 250]:
            df = constant_point(2000, tq, 60, ambient_c=25, coolant_c=40)
            finals.append(simulate_frame(make(), df, MotorModel(), LossModel(), dt_sub=8).iloc[-1].to_numpy())
        assert np.all(np.diff(np.array(finals), axis=0) > 0), name


def test_testset_generation_and_scoring():
    df, meta = testset.generate(None, units=1, scenario_names=["udds_mild", "udds_winter"])
    assert set(INPUTS + TARGETS + [GROUP, "simulator", "scenario", "tier", "condition"]).issubset(df.columns)
    assert df[GROUP].nunique() == len(meta["sessions"]) == 3 * (2 + 1)
    assert set(df.condition) == {"in_range", "climate_extrapolation"}
    assert np.isfinite(df[TARGETS].to_numpy()).all()

    class Truth:  # a perfect model scores zero error
        def predict(self, x):
            return df.loc[x.index, TARGETS]

    errs = ev.session_errors(df, ev.predict_all({"truth": Truth()}, df))
    assert np.allclose(errs["mse_K2"], 0.0)
