"""The three test-data simulators. Same motor, three different ways of modelling its heat flow.

A  `greybox4`  4-node lumped network (one node per measured temperature), every capacity,
               conductance and loss share identified from the training sessions. The
               classic data-driven LPTN (Wallscheid & Boecker, 2015 style).
B  `lptn8`     8-node lumped network built from geometry and material properties: housing,
               yoke, teeth, slot winding, end winding, magnets, rotor core, shaft. Airgap and
               end-space convection depend on speed (Taylor-Couette and empirical correlations).
               Only 11 group multipliers are calibrated.
C  `fv26`      26-cell finite-volume model: radial heat conduction through shaft, rotor, magnets,
               airgap, teeth and slots (two parallel channels), yoke and housing, plus a
               3-cell end winding. Gradients inside each part are resolved, and sensors read
               single cells. Same 11 calibrated multipliers as B.

Geometry and materials are ASSUMPTIONS for a 52 kW automotive interior PM motor (the test
motor's drawings are not public); calibration on the training sessions corrects their
overall scale. State them in the report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .network import ThermalNetwork

# --------------------------------------------------------------------------------------
# geometry and materials (assumed)
# --------------------------------------------------------------------------------------
L_STACK = 0.15  # m, active length
L_EW = 0.035  # m, end-winding overhang per side
N_SLOTS = 48
R_SHAFT = 0.022
R_CORE = 0.050  # rotor core outer radius = magnet layer inner radius
R_ROTOR = 0.0565  # rotor outer radius
GAP = 0.0007
R_STATOR_IN = R_ROTOR + GAP
R_SLOT = 0.082  # slot bottom = yoke inner radius
R_STATOR_OUT = 0.100
R_HOUSING = 0.112
SLOT_FRAC = 0.5  # share of the tooth zone taken by slots
CU_FILL = 0.45  # copper share of a slot
MAGNET_FRAC = 0.6  # share of the magnet layer that is magnet (the rest is rotor steel)


@dataclass(frozen=True)
class Material:
    k: float  # W/(m K)
    rho_c: float  # J/(m^3 K)


STEEL = Material(28.0, 7650 * 460)  # electrical steel laminations, in-plane
SHAFT_STEEL = Material(45.0, 7850 * 460)
MAGNET = Material(8.0, 7500 * 440)  # NdFeB
SLOT = Material(1.2, CU_FILL * 8900 * 385 + (1 - CU_FILL) * 1400 * 1300)  # copper + resin, across strands
COPPER = Material(400.0, 8900 * 385)
ALU = Material(160.0, 2700 * 900)
AIR_K, AIR_NU = 0.027, 1.6e-5

H_JACKET = 2500.0  # W/(m^2 K), water jacket
H_CONTACT = 2000.0  # stator-housing shrink fit
H_LINER = 0.2 / 0.3e-3  # slot liner: k=0.2 W/mK, 0.3 mm thick
H_OUTSIDE = 8.0  # housing outer surface, natural convection
G_BEARINGS = 3.0  # W/K, shaft to housing through both bearings


def vol(r1: float, r2: float, length: float = L_STACK) -> float:
    return math.pi * (r2**2 - r1**2) * length


def r_shell(k: float, r1: float, r2: float, length: float = L_STACK) -> float:
    """Thermal resistance (K/W) of a cylindrical shell for radial conduction."""
    if r1 <= 0:
        r1 = r2 * 1e-3
    return math.log(r2 / r1) / (2 * math.pi * k * length)


def area(r: float, length: float = L_STACK) -> float:
    return 2 * math.pi * r * length


def airgap_coeffs() -> tuple[float, float, float]:
    """Airgap convection G = g0 + g1 (n/1000)^ex fitted to a Taylor-Couette correlation.

    Nu = 2 (laminar), 0.128 Ta^0.367 (Ta 1.7e3..1e4), 0.409 Ta^0.241 (above);
    h = Nu k_air / (2 gap); Ta = w^2 r gap^3 / nu^2.
    """
    rpm = np.linspace(0, 6000, 61)
    w = rpm * 2 * np.pi / 60
    ta = w**2 * R_ROTOR * GAP**3 / AIR_NU**2
    nu = np.where(ta < 1700, 2.0, np.where(ta < 1e4, 0.128 * ta**0.367, 0.409 * ta**0.241))
    nu = np.maximum(nu, 2.0)
    g = nu * AIR_K / (2 * GAP) * area(R_ROTOR)
    g0 = float(g[0])
    x = (rpm / 1000)[1:]
    y = (g - g0)[1:]
    ex = 0.75
    g1 = float(np.sum(y * x**ex) / np.sum(x ** (2 * ex)))
    return g0, g1, ex


def end_space_coeffs(a: float) -> tuple[float, float, float]:
    """End-space convection for a surface of area a: h = 15 + 6.5 v^0.65 (v = rotor tip speed),
    two films in series (surface -> end-space air -> housing), so G = a h / 2."""
    v_per_krpm = 1000 * 2 * np.pi / 60 * R_ROTOR
    return a * 15.0 / 2, a * 6.5 * v_per_krpm**0.65 / 2, 0.65


# --------------------------------------------------------------------------------------
# A: grey-box 4-node network (everything identified)
# --------------------------------------------------------------------------------------
GREYBOX_PARAMS = [
    "cap_pm", "cap_yoke", "cap_tooth", "cap_wind",
    "g_yoke_cool", "g_tooth_yoke", "g_wind_tooth", "g_wind_yoke", "g_pm_tooth", "g_pm_tooth_speed",
    "g_pm_cool", "g_amb",
    "copper", "iron@yoke", "iron@tooth", "magnet", "mech",
]


def greybox4() -> ThermalNetwork:
    net = ThermalNetwork("greybox4", ["pm", "yoke", "tooth", "wind"], cap=np.array([2500.0, 9000.0, 4000.0, 3000.0]))
    net.link("yoke", "coolant", 250.0, "g_yoke_cool")
    net.link("tooth", "yoke", 300.0, "g_tooth_yoke")
    net.link("wind", "tooth", 60.0, "g_wind_tooth")
    net.link("wind", "yoke", 10.0, "g_wind_yoke")
    net.link("pm", "tooth", 3.0, "g_pm_tooth")  # airgap at standstill
    net.speed_link("pm", "tooth", 0.0, 1.0, 0.75, "g_pm_tooth_speed")  # extra convection with speed
    net.link("pm", "coolant", 3.0, "g_pm_cool")
    for nd in net.nodes:
        net.link(nd, "ambient", 0.5, "g_amb")
    net.losses = {
        "copper": net.vec({"wind": 1.0}),
        "iron": net.vec({"yoke": 0.6, "tooth": 0.4}),
        "magnet": net.vec({"pm": 1.0}),
        "mech": net.vec({"pm": 1.0}),
    }
    net.copper_nodes = net.vec({"wind": 1.0})
    net.sensors = {"pm": net.vec({"pm": 1}), "stator_yoke": net.vec({"yoke": 1}),
                   "stator_tooth": net.vec({"tooth": 1}), "stator_winding": net.vec({"wind": 1})}
    net.init_map = np.eye(4, 5)
    return net


# --------------------------------------------------------------------------------------
# B: 8-node physics network
# --------------------------------------------------------------------------------------
CALIB_PARAMS = ["copper", "iron", "magnet", "mech", "jacket", "gap", "end", "end_rotor", "liner", "cap", "cap_rotor"]


def lptn8() -> ThermalNetwork:
    r_tooth_mid = (R_STATOR_IN + R_SLOT) / 2
    r_yoke_mid = (R_SLOT + R_STATOR_OUT) / 2
    r_h_mid = (R_STATOR_OUT + R_HOUSING) / 2
    r_core_mid = (R_SHAFT + R_CORE) / 2
    v_tooth = vol(R_STATOR_IN, R_SLOT)
    v_mag_layer = vol(R_CORE, R_ROTOR)
    v_ew = 2 * vol(R_STATOR_IN, R_SLOT, L_EW) * SLOT_FRAC
    caps = {
        "housing": vol(R_STATOR_OUT, R_HOUSING, L_STACK + 2 * L_EW + 0.03) * ALU.rho_c,
        "yoke": vol(R_SLOT, R_STATOR_OUT) * STEEL.rho_c,
        "tooth": v_tooth * (1 - SLOT_FRAC) * STEEL.rho_c,
        "slot": v_tooth * SLOT_FRAC * SLOT.rho_c,
        "endwind": v_ew * SLOT.rho_c,
        "magnet": v_mag_layer * (MAGNET_FRAC * MAGNET.rho_c + (1 - MAGNET_FRAC) * STEEL.rho_c),
        "rotor": vol(R_SHAFT, R_CORE) * STEEL.rho_c,
        "shaft": vol(0, R_SHAFT, 2 * L_STACK) * SHAFT_STEEL.rho_c,
    }
    net = ThermalNetwork("lptn8", list(caps), cap=np.array(list(caps.values())))
    # stator -> housing -> coolant
    g_y_h = 1 / (r_shell(STEEL.k, r_yoke_mid, R_STATOR_OUT) + 1 / (H_CONTACT * area(R_STATOR_OUT))
                 + r_shell(ALU.k, R_STATOR_OUT, r_h_mid))
    net.link("yoke", "housing", g_y_h)
    net.link("housing", "coolant", H_JACKET * area(r_h_mid, L_STACK + 2 * L_EW), "jacket")
    net.link("housing", "ambient", H_OUTSIDE * area(R_HOUSING, L_STACK + 2 * L_EW + 0.1))
    # teeth carry heat radially in their iron share
    g_t_y = 1 / (r_shell(STEEL.k * (1 - SLOT_FRAC), r_tooth_mid, R_SLOT) + r_shell(STEEL.k, R_SLOT, r_yoke_mid))
    net.link("tooth", "yoke", g_t_y)
    # slot copper -> teeth through the liner, sideways (both slot walls); -> yoke through the slot bottom
    a_side = 2 * N_SLOTS * (R_SLOT - R_STATOR_IN) * L_STACK
    w_slot = 2 * math.pi * r_tooth_mid * SLOT_FRAC / N_SLOTS
    h_side = 1 / (1 / H_LINER + (w_slot / 4) / SLOT.k)
    net.link("slot", "tooth", h_side * a_side, "liner")
    a_bottom = N_SLOTS * w_slot * L_STACK
    h_bottom = 1 / (1 / H_LINER + ((R_SLOT - R_STATOR_IN) / 4) / SLOT.k)
    net.link("slot", "yoke", h_bottom * a_bottom, "liner")
    # slot copper <-> end windings: conduction along the copper strands, both ends in parallel
    a_cu = vol(R_STATOR_IN, R_SLOT, 1.0) * SLOT_FRAC * CU_FILL
    net.link("slot", "endwind", 2 * COPPER.k * a_cu / (L_STACK / 2 + L_EW / 2))
    # end windings and rotor ends -> end-space air -> housing (speed dependent)
    a_ew = 2 * (area(R_STATOR_IN, L_EW) + area(R_SLOT, L_EW) + math.pi * (R_SLOT**2 - R_STATOR_IN**2))
    net.speed_link("endwind", "housing", *end_space_coeffs(a_ew), "end")
    a_rot_ends = 2 * math.pi * (R_ROTOR**2 - R_SHAFT**2)
    net.speed_link("rotor", "housing", *end_space_coeffs(a_rot_ends), "end_rotor")
    # airgap: magnet layer -> tooth tips
    net.speed_link("magnet", "tooth", *airgap_coeffs(), "gap")
    # rotor: magnets -> core -> shaft -> bearings -> housing
    g_m_r = 1 / (r_shell(MAGNET.k * MAGNET_FRAC + STEEL.k * (1 - MAGNET_FRAC), (R_CORE + R_ROTOR) / 2, R_CORE)
                 + r_shell(STEEL.k, r_core_mid, R_CORE))
    net.link("magnet", "rotor", g_m_r)
    net.link("rotor", "shaft", 1 / (r_shell(STEEL.k, R_SHAFT, r_core_mid) + r_shell(SHAFT_STEEL.k, R_SHAFT / 2, R_SHAFT)))
    net.link("shaft", "housing", G_BEARINGS)
    net.link("shaft", "ambient", 0.5)
    cu_slot = L_STACK / (L_STACK + 2 * L_EW * 1.6)
    net.losses = {
        "copper": net.vec({"slot": cu_slot, "endwind": 1 - cu_slot}),
        "iron": net.vec({"yoke": 0.5, "tooth": 0.42, "rotor": 0.05, "magnet": 0.03}),
        "magnet": net.vec({"magnet": 1.0}),
        "mech": net.vec({"shaft": 0.5, "magnet": 0.5}),
    }
    net.copper_nodes = net.vec({"slot": cu_slot, "endwind": 1 - cu_slot})
    net.sensors = {"pm": net.vec({"magnet": 1}), "stator_yoke": net.vec({"yoke": 1}),
                   "stator_tooth": net.vec({"tooth": 1}), "stator_winding": net.vec({"endwind": 1})}
    # initial state from the 5 sensor-style values (pm, yoke, tooth, winding, coolant)
    init = {"housing": [0, .5, 0, 0, .5], "yoke": [0, 1, 0, 0, 0], "tooth": [0, 0, 1, 0, 0],
            "slot": [0, 0, .5, .5, 0], "endwind": [0, 0, 0, 1, 0], "magnet": [1, 0, 0, 0, 0],
            "rotor": [1, 0, 0, 0, 0], "shaft": [.7, 0, 0, 0, .3]}
    net.init_map = np.array([init[n] for n in net.nodes], dtype=float)
    net.rotor_nodes = ["magnet", "rotor", "shaft"]
    return net


# --------------------------------------------------------------------------------------
# C: finite-volume model
# --------------------------------------------------------------------------------------
def fv26() -> ThermalNetwork:
    """Radial finite volumes. Each cell is an annulus of the full stack length."""
    cells: list[tuple[str, float, float, Material, float]] = []  # name, r_in, r_out, material, volume share

    def add(prefix: str, r1: float, r2: float, n: int, mat: Material, share: float = 1.0):
        edges = np.linspace(r1, r2, n + 1)
        for k in range(n):
            cells.append((f"{prefix}{k}", float(edges[k]), float(edges[k + 1]), mat, share))

    mag_mix = Material(MAGNET.k * MAGNET_FRAC + STEEL.k * (1 - MAGNET_FRAC),
                       MAGNET.rho_c * MAGNET_FRAC + STEEL.rho_c * (1 - MAGNET_FRAC))
    add("shaft", 0.0, R_SHAFT, 2, SHAFT_STEEL)
    add("core", R_SHAFT, R_CORE, 4, STEEL)
    add("mag", R_CORE, R_ROTOR, 2, mag_mix)
    add("tooth", R_STATOR_IN, R_SLOT, 5, STEEL, 1 - SLOT_FRAC)
    add("slot", R_STATOR_IN, R_SLOT, 5, SLOT, SLOT_FRAC)
    add("yoke", R_SLOT, R_STATOR_OUT, 3, STEEL)
    add("hous", R_STATOR_OUT, R_HOUSING, 2, ALU)
    names = [c[0] for c in cells] + ["ew0", "ew1", "ew2"]
    v_ew_cell = 2 * vol(R_STATOR_IN, R_SLOT, L_EW / 3) * SLOT_FRAC
    caps = [vol(r1, r2) * m.rho_c * s for _, r1, r2, m, s in cells] + [v_ew_cell * SLOT.rho_c] * 3
    caps[names.index("hous0")] *= (L_STACK + 2 * L_EW + 0.03) / L_STACK
    caps[names.index("hous1")] *= (L_STACK + 2 * L_EW + 0.03) / L_STACK
    net = ThermalNetwork("fv26", names, cap=np.array(caps))
    cell = {c[0]: c for c in cells}

    def half(name: str, outer: bool) -> float:
        _, r1, r2, m, s = cell[name]
        rm = (r1 + r2) / 2 if r1 > 0 else r2 / 2
        return r_shell(m.k * s, rm, r2) if outer else r_shell(m.k * s, r1 if r1 > 0 else rm * 1e-3, rm)

    def chain(prefix: str, n: int):
        for k in range(n - 1):
            a, b = f"{prefix}{k}", f"{prefix}{k + 1}"
            net.link(a, b, 1 / (half(a, True) + half(b, False)))

    for p, n in [("shaft", 2), ("core", 4), ("mag", 2), ("tooth", 5), ("slot", 5), ("yoke", 3), ("hous", 2)]:
        chain(p, n)
    net.link("shaft1", "core0", 1 / (half("shaft1", True) + half("core0", False)))
    net.link("core3", "mag0", 1 / (half("core3", True) + half("mag0", False)))
    # airgap: outer magnet cell -> first tooth cell (conduction inside the cells + convection)
    g0, g1, ex = airgap_coeffs()
    net.speed_link("mag1", "tooth0", g0, g1, ex, "gap")
    # tooth and slot channels -> yoke; slot bottom through the liner
    net.link("tooth4", "yoke0", 1 / (half("tooth4", True) + half("yoke0", False)))
    w_slot = 2 * math.pi * (R_STATOR_IN + R_SLOT) / 2 * SLOT_FRAC / N_SLOTS
    a_bottom = N_SLOTS * w_slot * L_STACK
    h_bottom = 1 / (1 / H_LINER + ((R_SLOT - R_STATOR_IN) / 10) / SLOT.k)
    net.link("slot4", "yoke0", h_bottom * a_bottom, "liner")
    # sideways slot -> tooth through the liner, per radial cell
    dr = (R_SLOT - R_STATOR_IN) / 5
    h_side = 1 / (1 / H_LINER + (w_slot / 4) / SLOT.k)
    for k in range(5):
        net.link(f"slot{k}", f"tooth{k}", h_side * 2 * N_SLOTS * dr * L_STACK, "liner")
    # yoke -> housing (shrink fit) -> coolant
    net.link("yoke2", "hous0", 1 / (half("yoke2", True) + 1 / (H_CONTACT * area(R_STATOR_OUT)) + half("hous0", False)))
    net.link("hous1", "coolant", H_JACKET * area(R_HOUSING - 0.003, L_STACK + 2 * L_EW), "jacket")
    net.link("hous1", "ambient", H_OUTSIDE * area(R_HOUSING, L_STACK + 2 * L_EW + 0.1))
    # end windings: copper strands from every slot cell into ew0, then ew0 - ew1 - ew2 along the overhang
    a_cu = vol(R_STATOR_IN, R_SLOT, 1.0) * SLOT_FRAC * CU_FILL
    for k in range(5):
        net.link(f"slot{k}", "ew0", 2 * COPPER.k * (a_cu / 5) / (L_STACK / 2 + L_EW / 6))
    for k in range(2):
        net.link(f"ew{k}", f"ew{k + 1}", 2 * COPPER.k * a_cu / (L_EW / 3))
    a_ew = 2 * (area(R_STATOR_IN, L_EW) + area(R_SLOT, L_EW) + math.pi * (R_SLOT**2 - R_STATOR_IN**2))
    e0, e1, eex = end_space_coeffs(a_ew)
    for k, share in enumerate([0.3, 0.3, 0.4]):  # the tip also has the end face
        net.speed_link(f"ew{k}", "hous0", e0 * share, e1 * share, eex, "end")
    # rotor end faces, per rotor cell, by face area
    for nm in ["core0", "core1", "core2", "core3", "mag0", "mag1"]:
        _, r1, r2, _, _ = cell[nm]
        c0, c1, cex = end_space_coeffs(2 * math.pi * (r2**2 - r1**2))
        net.speed_link(nm, "hous0", c0, c1, cex, "end_rotor")
    net.link("shaft1", "hous0", G_BEARINGS)
    net.link("shaft0", "ambient", 0.5)

    def by_volume(prefix: str, n: int) -> dict[str, float]:
        v = np.array([caps[names.index(f"{prefix}{k}")] for k in range(n)])
        return {f"{prefix}{k}": float(x) for k, x in enumerate(v / v.sum())}

    cu_slot = L_STACK / (L_STACK + 2 * L_EW * 1.6)
    cu = {k: v * cu_slot for k, v in by_volume("slot", 5).items()}
    cu.update({f"ew{k}": (1 - cu_slot) / 3 for k in range(3)})
    iron = {k: v * 0.5 for k, v in by_volume("yoke", 3).items()}
    # tooth flux density is highest near the tips: weight cells towards the airgap
    tw = np.array([1.4, 1.2, 1.0, 0.9, 0.8])
    iron.update({f"tooth{k}": 0.42 * w / tw.sum() for k, w in enumerate(tw)})
    iron.update({"core3": 0.05, "mag1": 0.03})
    net.losses = {
        "copper": net.vec(cu),
        "iron": net.vec(iron),
        "magnet": net.vec({"mag0": 0.4, "mag1": 0.6}),
        "mech": net.vec({"shaft1": 0.5, "mag1": 0.5}),
    }
    net.copper_nodes = net.vec(cu)
    net.sensors = {"pm": net.vec({"mag0": 0.5, "mag1": 0.5}), "stator_yoke": net.vec({"yoke1": 1}),
                   "stator_tooth": net.vec({"tooth2": 1}), "stator_winding": net.vec({"ew1": 1})}
    init = []
    for nm in names:
        if nm.startswith(("shaft", "core", "mag")):
            init.append([1, 0, 0, 0, 0])
        elif nm.startswith("tooth"):
            init.append([0, 0, 1, 0, 0])
        elif nm.startswith("slot"):
            init.append([0, 0, .5, .5, 0])
        elif nm.startswith("yoke"):
            init.append([0, 1, 0, 0, 0])
        elif nm.startswith("hous"):
            init.append([0, .5, 0, 0, .5])
        else:
            init.append([0, 0, 0, 1, 0])
    net.init_map = np.array(init, dtype=float)
    net.rotor_nodes = [n for n in names if n.startswith(("shaft", "core", "mag"))]
    return net


SIMULATORS = {"greybox4": greybox4, "lptn8": lptn8, "fv26": fv26}
LABELS = {"greybox4": "A: grey-box 4-node network", "lptn8": "B: physics 8-node network",
          "fv26": "C: finite-volume 26-cell model"}


def param_names_for(name: str) -> list[str]:
    """The calibrated factor names of a simulator."""
    return GREYBOX_PARAMS if name == "greybox4" else CALIB_PARAMS
