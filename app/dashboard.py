"""ThermoTwin dashboard.

    streamlit run app/dashboard.py

Pick a trained run, a model and a session (a simulated ThermoBench scenario with its
ground truth, or a recorded bench session). Scrub through time or press Play, see the four temperatures with their
upper bounds and limits, a forecast of the next minutes if the load is held, the thermal headroom at that moment,
and try what-if changes.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermotwin import conformal, data  # noqa: E402
from thermotwin.bench import scenarios  # noqa: E402
from thermotwin.config import DEFAULT_LIMITS, DT_S, GROUP, HOLDOUT_PROFILES, TARGETS  # noqa: E402
from thermotwin.sim.simulators import LABELS as SIM_LABELS  # noqa: E402
from thermotwin.headroom import HeadroomEngine, _future  # noqa: E402
from thermotwin.models import BaseModel  # noqa: E402

LABELS = {"pm": "Rotor magnet", "stator_yoke": "Stator yoke", "stator_tooth": "Stator tooth",
          "stator_winding": "Stator winding"}

st.set_page_config(page_title="ThermoTwin", layout="wide")
st.title("ThermoTwin")
st.caption("Virtual temperature sensor and thermal headroom for an EV traction motor")


@st.cache_resource
def load_model(path: str) -> BaseModel:
    return BaseModel.load(path)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return data.load(path)


@st.cache_data
def scenario_frame(name: str) -> pd.DataFrame:
    sc = {s.name: s for s in scenarios.catalog()}[name]
    df, _ = scenarios.build(sc, pid=1)
    return df


@st.cache_data
def thermobench(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


TB = ROOT / "data" / "thermobench" / "thermobench.parquet"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    run = Path(st.text_input("Run folder", "runs/final"))
    found = sorted(p.stem for p in (run / "models").glob("*.joblib")) if (run / "models").exists() else []
    if not found:
        st.error(f"No models in {run / 'models'}. Run notebooks/02_feature_selection_and_training.ipynb first (it writes runs/final), or for a quick demo: python -m thermotwin.train --synthetic --quick "
                 f"--out {run}")
        st.stop()
    default = found.index("tnn") if "tnn" in found else 0
    model_name = st.selectbox("Model", found, index=default)
    conf = json.loads((run / "conformal.json").read_text()) if (run / "conformal.json").exists() else {}
    q = {t: float(conf.get(model_name, {}).get(t, 0.0)) for t in TARGETS}

    source = st.radio("Session", ["ThermoBench scenario", "Recorded session"])
    if source == "Recorded session":
        path = st.text_input("Data file", "data/measures_v2.parquet")
        if not Path(path).exists():
            st.warning("Data file not found")
            st.stop()
        df_all = load_data(path)
        ids = sorted(df_all[GROUP].unique())
        pid = st.selectbox("Session (held-out sessions first)", HOLDOUT_PROFILES + [i for i in ids if i not in HOLDOUT_PROFILES])
        df = df_all[df_all[GROUP] == pid].reset_index(drop=True)
    else:
        names = [s.name for s in scenarios.catalog()]
        scen = st.selectbox("Scenario", names, index=names.index("us06_desert"))
        if TB.exists():
            tb = thermobench(str(TB))
            sim = st.selectbox("Ground truth from simulator", list(SIM_LABELS), format_func=SIM_LABELS.get, index=1)
            df = tb[(tb.scenario == scen) & (tb.simulator == sim) & (tb.tier == "main")].reset_index(drop=True)
            # the model never sees the truth: start from the coolant temperature like on ThermoBench
            truth = df[TARGETS].copy()
            df = df.drop(columns=TARGETS)
        else:
            st.caption("Generate data/thermobench (notebook 03) to see the simulated ground truth.")
            df = scenario_frame(scen).copy()
            truth = None

    st.subheader("What if")
    d_amb = st.slider("Ambient change (°C)", -20, 20, 0)
    d_cool = st.slider("Coolant change (°C)", -20, 20, 0)
    load = st.slider("Current scale", 0.5, 1.5, 1.0, 0.05)

    st.subheader("Limits (°C)")
    limits = {t: st.number_input(LABELS[t], value=float(DEFAULT_LIMITS[t]), step=5.0) for t in TARGETS}

if source == "Recorded session":
    truth = df[TARGETS].copy()
has_truth = truth is not None and d_amb == 0 and d_cool == 0 and load == 1.0
x = df.copy()
x["ambient"] += d_amb
x["coolant"] += d_cool
x["i_d"] *= load
x["i_q"] *= load
x[GROUP] = 0
model = load_model(str(run / "models" / f"{model_name}.joblib"))


@st.cache_data(show_spinner="Running the model")
def run_model(_model, key: tuple, frame: pd.DataFrame) -> pd.DataFrame:
    # Sequence models start from the measured temperatures when the frame has them,
    # otherwise from the coolant temperature.
    return _model.predict(frame)


pred = run_model(model, (str(run), model_name, d_amb, d_cool, load, len(x), float(x["coolant"].iloc[0])), x)
upper = conformal.apply_upper(pred, q)
minutes = np.arange(len(x)) / 120.0

INPUT_COLS = ["ambient", "coolant", "u_d", "u_q", "i_d", "i_q", "motor_speed"]
FORECAST_MIN = 10          # forecast horizon shown after "now" (load held constant)
FPS = 5                    # playback frames per second
EST, TRUE, FC = f"Model estimate ({model_name})", "True temperature", "Forecast if load is held"
COLORS = {EST: "#ff7a00", TRUE: "#3b8bff", FC: "#ff7a00"}   # readable on light and dark themes
DASHES = {EST: [1, 0], TRUE: [1, 0], FC: [6, 4]}
WIDTHS = {EST: 3.2, TRUE: 2.0, FC: 2.4}
is_seq = model.kind == "seq"
step = max(1, len(x) // 1500)
x_max = float(minutes[-1]) + (FORECAST_MIN if is_seq else 0)
records = x[INPUT_COLS].to_dict("records")


def y_range(t: str) -> list[float]:
    vals = [pred[t].min(), upper[t].max(), limits[t]]
    if has_truth:
        vals += [truth[t].min(), truth[t].max()]
    return [float(min(vals)) - 3, float(max(vals)) + 3]


Y_RANGE = {t: y_range(t) for t in TARGETS}


def forecast(eng: HeadroomEngine | None) -> np.ndarray | None:
    """Estimate for the next FORECAST_MIN minutes if the present load is held (no upper bound added)."""
    if eng is None or eng.last_sample is None:
        return None
    state = copy.deepcopy(eng.streamer.state)
    return model.rollout(state, _future(eng.last_sample, FORECAST_MIN * 60))


def make_chart(t: str, pos: int, reveal: bool, fc: np.ndarray | None) -> alt.Chart:
    j = TARGETS.index(t)
    end = pos + 1 if reveal else len(x)
    idx = np.arange(0, end, step)
    if idx[-1] != end - 1:
        idx = np.append(idx, end - 1)
    m = minutes[idx]
    parts = [pd.DataFrame({"minute": m, "temp": pred[t].to_numpy()[idx], "series": EST})]
    if has_truth:
        parts.append(pd.DataFrame({"minute": m, "temp": truth[t].to_numpy()[idx], "series": TRUE}))
    if fc is not None:
        fm = minutes[pos] + np.arange(1, len(fc) + 1) * model.ds * DT_S / 60
        parts.append(pd.DataFrame({"minute": np.r_[minutes[pos], fm], "temp": np.r_[pred[t].iloc[pos], fc[:, j]],
                                   "series": FC}))
    long = pd.concat(parts, ignore_index=True)
    dom = [s for s in (EST, TRUE, FC) if s in set(long["series"])]
    xsc = alt.Scale(domain=[0, x_max], nice=False)
    ysc = alt.Scale(domain=Y_RANGE[t], nice=False)
    xs = alt.X("minute:Q", title="minutes", scale=xsc)
    ys = alt.Y("temp:Q", title="°C", scale=ysc)
    band = alt.Chart(pd.DataFrame({"minute": m, "lo": pred[t].to_numpy()[idx], "hi": upper[t].to_numpy()[idx]})
                     ).mark_area(opacity=0.18, color=COLORS[EST]).encode(x=xs, y=alt.Y("lo:Q", scale=ysc), y2="hi:Q")
    lines = alt.Chart(long).mark_line(clip=True).encode(
        x=xs, y=ys, detail="series:N",
        color=alt.Color("series:N", scale=alt.Scale(domain=dom, range=[COLORS[s] for s in dom]),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=12, symbolStrokeWidth=3)),
        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=dom, range=[DASHES[s] for s in dom]), legend=None),
        strokeWidth=alt.StrokeWidth("series:N", scale=alt.Scale(domain=dom, range=[WIDTHS[s] for s in dom]), legend=None))
    lim = pd.DataFrame({"lim": [limits[t]], "label": [f"limit {limits[t]:.0f} °C"], "minute": [x_max]})
    rule = alt.Chart(lim).mark_rule(color="#e5484d", strokeDash=[6, 4], strokeWidth=1.5).encode(y="lim:Q")
    rule_txt = alt.Chart(lim).mark_text(color="#e5484d", align="right", dy=-7, fontSize=11).encode(
        x=alt.X("minute:Q", scale=xsc), y="lim:Q", text="label:N")
    now = pd.DataFrame({"m": [minutes[pos]], "label": ["now"], "y": [Y_RANGE[t][1]]})
    now_rule = alt.Chart(now).mark_rule(color="#9a9a9a", strokeWidth=1.5).encode(x=alt.X("m:Q", scale=xsc))
    now_txt = alt.Chart(now).mark_text(color="#9a9a9a", align="left", dx=4, dy=8, fontSize=11).encode(
        x=alt.X("m:Q", scale=xsc), y=alt.Y("y:Q", scale=ysc), text="label:N")
    return alt.layer(band, lines, rule, rule_txt, now_rule, now_txt).properties(
        title=alt.TitleParams(LABELS[t], fontSize=15, anchor="start"), height=260)


def render(pos: int, eng: HeadroomEngine | None, reveal: bool):
    with metrics_ph.container():
        cols = st.columns(4)
        for c, t in zip(cols, TARGETS):
            est, up, lim = pred[t].iloc[pos], upper[t].iloc[pos], limits[t]
            c.metric(LABELS[t], f"{est:.1f} °C", f"{lim - up:+.1f} K to limit (upper bound)",
                     delta_color="normal" if up < lim else "inverse")
        if eng is not None:
            ttl, imax = eng.time_to_limit(), eng.max_current()
            h = st.columns(5)
            for c, t in zip(h, TARGETS):
                v = ttl[t]
                c.metric(f"{LABELS[t]}: time to limit", "> 30 min" if v is None else f"{v / 60:.1f} min")
            i_now = float(np.hypot(x["i_d"].iloc[pos], x["i_q"].iloc[pos]))
            h[4].metric("Max current for the next 60 s", f"{imax:.0f} A" if imax is not None else "n/a",
                        f"now {i_now:.0f} A", delta_color="off")
        else:
            st.info("Headroom and forecast need a sequence model (tnn, lptn or gru). Pick one in the sidebar.")
    fc = forecast(eng)
    clock_ph.markdown(f"**t = {minutes[pos]:.1f} min** of {minutes[-1]:.1f}")
    for ph, t in zip(chart_phs, TARGETS):
        ph.altair_chart(make_chart(t, pos, reveal, fc), width="stretch")


# ---------------------------------------------------------------- controls
pc = st.columns([1, 2, 3])
play = pc[0].toggle("▶ Play", value=False, help="Drive forward in time. The curves fill in up to 'now'; "
                                                 "the dashed line is the forecast if the present load is held.")
speed = pc[1].select_slider("Playback speed (minutes of driving per second)", options=[0.5, 1, 2, 5, 10], value=2)
pos_min = st.slider("Time (minutes)", 0.0, float(minutes[-1]), float(minutes[-1]) * 0.5, 0.5, disabled=play)
pos = int(min(len(x) - 1, pos_min * 120))
clock_ph = pc[2].empty()
metrics_ph = st.empty()
chart_phs = [st.empty() for _ in TARGETS]
st.caption("Orange: model estimate, shaded up to its one-sided 95% upper bound. Blue: true temperature (measured, or "
           "simulated on ThermoBench). Orange dashed: forecast for the next 10 minutes if the present load is held. "
           "Red dashed: limit. Grey line: now.")

eng = HeadroomEngine(model, q_upper=q, limits=limits) if is_seq else None
if not play:
    if eng is not None:
        eng.sync(x.iloc[: pos + 1])
    render(pos, eng, reveal=False)
else:
    p = 0 if pos >= len(x) - 2 else pos
    if eng is not None:
        eng.sync(x.iloc[: p + 1])
    adv = max(1, int(round(speed * 120 / FPS)))
    while True:
        t0 = time.time()
        render(p, eng, reveal=True)
        if p >= len(x) - 1:
            break
        nxt = min(len(x) - 1, p + adv)
        if eng is not None:
            for k in range(p + 1, nxt + 1):
                eng.step(records[k])
        p = nxt
        time.sleep(max(0.0, 1 / FPS - (time.time() - t0)))
    st.success("Playback finished. Switch Play off to scrub through time again.")

# ---------------------------------------------------------------- alarms and accuracy
over = pd.DataFrame({t: upper[t] >= limits[t] for t in TARGETS})
c1, c2 = st.columns(2)
with c1:
    st.subheader("Alarm time")
    st.dataframe(pd.DataFrame({"minutes over limit (upper bound)": over.sum() / 120.0}).round(1))
with c2:
    if has_truth:
        st.subheader("Accuracy on this session")
        e = pred[TARGETS].to_numpy() - truth[TARGETS].to_numpy()
        st.dataframe(pd.DataFrame({"MAE (K)": np.abs(e).mean(0), "max |error| (K)": np.abs(e).max(0)},
                                  index=[LABELS[t] for t in TARGETS]).round(2))
    else:
        st.caption("No ground truth for this view (what-if changes, or ThermoBench not generated).")
