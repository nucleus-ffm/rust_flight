"""Dump RocketPy tank / liquid / hybrid motor internals for tests/tanks.rs.

Run from the project root:
    OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/make_tank_golden.py

Every case is described by the same JSON config the Rust test feeds to the
port (`tests/data/tank_cases.json`), so both sides build identical objects.
Array Functions are dumped exactly (x, y, interpolation, extrapolation);
callable ones are sampled at `SAMPLE_T`.
"""

import json
import os
import warnings

import sys

import numpy as np
from rocketpy import HybridMotor, LiquidMotor
from rocketpy.mathutils.function import Function
from rocketpy.mathutils.function import SourceType

sys.path.insert(0, os.path.dirname(__file__))
from run_rocketpy import build_tank as tank  # noqa: E402

warnings.simplefilter("ignore")
SAMPLE_T = [float(t) for t in np.linspace(-0.5, 7.0, 31)] + [0.0, 1.234, 3.0, 5.999]


def dump(f):
    if not isinstance(f, Function):
        return {"kind": "number", "value": float(f)}
    if f._source_type is SourceType.ARRAY:
        return {"kind": "array", "interp": f.__interpolation__, "extrap": f.__extrapolation__,
                "x": f.x_array.tolist(), "y": f.y_array.tolist()}
    if f._source_type is SourceType.SCALAR:
        return {"kind": "scalar", "value": float(f._scalar_value)}
    return {"kind": "callable", "values": [float(f.get_value_opt(t)) for t in SAMPLE_T]}


TANK_FIELDS = ["fluid_mass", "net_mass_flow_rate", "liquid_volume", "gas_volume", "liquid_height", "gas_height",
               "liquid_mass", "gas_mass", "liquid_center_of_mass", "gas_center_of_mass", "center_of_mass",
               "liquid_inertia", "gas_inertia", "inertia"]
MOTOR_FIELDS = ["propellant_mass", "total_mass_flow_rate", "mass_flow_rate", "center_of_propellant_mass",
                "propellant_I_11", "propellant_I_33", "total_mass", "center_of_mass", "I_11", "I_33"]

cases = json.load(open("tests/data/tank_cases.json"))
out = {"sample_t": SAMPLE_T, "tanks": {}, "motors": {}}
for name, c in cases["tanks"].items():
    t = tank(c)
    g = t.geometry
    out["tanks"][name] = {f: dump(getattr(t, f)) for f in TANK_FIELDS}
    out["tanks"][name]["geometry"] = {"radius": dump(g.radius), "area": dump(g.area), "volume": dump(g.volume),
                                      "inverse_volume": dump(g.inverse_volume), "total_volume": g.total_volume,
                                      "average_radius": g.average_radius}
for name, c in cases["motors"].items():
    common = dict(thrust_source=c["thrust_source"], dry_mass=c["dry_mass"], dry_inertia=tuple(c["dry_inertia"]),
                  nozzle_radius=c["nozzle_radius"], center_of_dry_mass_position=c["center_of_dry_mass_position"],
                  nozzle_position=c.get("nozzle_position", 0), burn_time=c["burn_time"],
                  interpolation_method=c.get("interpolation_method", "linear"))
    if c["type"] == "liquid":
        m = LiquidMotor(**common)
    else:
        m = HybridMotor(**common, grain_number=c["grain_number"], grain_density=c["grain_density"],
                        grain_outer_radius=c["grain_outer_radius"], grain_initial_inner_radius=c["grain_initial_inner_radius"],
                        grain_initial_height=c["grain_initial_height"], grain_separation=c["grain_separation"],
                        grains_center_of_mass_position=c["grains_center_of_mass_position"], throat_radius=c["throat_radius"])
    for pt in c["tanks"]:
        m.add_tank(tank(cases["tanks"][pt["tank"]]), pt["position"])
    d = {f: dump(getattr(m, f)) for f in MOTOR_FIELDS}
    d["propellant_initial_mass"] = float(m.propellant_initial_mass)
    d["total_impulse"] = float(m.total_impulse)
    if c["type"] == "hybrid":
        d["grain_burn_out"] = float(m.solid.grain_burn_out)
    out["motors"][name] = d

os.makedirs("tests/data", exist_ok=True)
json.dump(out, open("tests/data/tank_golden.json", "w"))
print("tanks:", list(out["tanks"]), "motors:", list(out["motors"]))
