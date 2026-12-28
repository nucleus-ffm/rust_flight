"""Convert a RocketPy simulation script into a rocketpy_rs scenario (TOML).

Usage:
    python tools/rocketpy_to_toml.py SCRIPT.py [-o OUT.toml] [--flight N]
                                     [--reference REF.json] [--solver NAME]

The script is executed unchanged (in its own directory, with plotting
disabled). While it runs, the arguments of every RocketPy constructor and
`add_*` call are recorded; afterwards the Flight it created (the last one, or
number N) is written out together with its environment, rocket and motor.

Data that RocketPy has already processed is taken from the objects
themselves, so the TOML file is self-contained and reproduces RocketPy
exactly:
  * thrust curves: RocketPy's final thrust table (files, arrays and Python
    callables alike, after discretization and clipping);
  * tank inputs: the discretized flow rates / masses / levels / ullage
    (Python lambdas included);
  * drag curves, airfoil lift curves: the tables RocketPy loaded.

Not convertible (the script is rejected with a message): controllers, air
brakes and sensors (their behaviour is Python code), parachute triggers written
as Python functions, parachute noise, fin airfoils other than tables,
drag/atmosphere/gravity given as Python functions, weather data files, motor
or tank types and options that rocketpy_rs does not support.

--reference REF.json additionally dumps the results of the script's own
Flight in the format of verify/run_rocketpy.py (for verify/compare.py); run
with OPENBLAS_CORETYPE=Prescott for bit-exact comparisons.
"""

import argparse
import importlib.metadata
import functools
import inspect
import json
import math
import os
import runpy
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rocketpy  # noqa: E402
from rocketpy.mathutils.function import Function, SourceType  # noqa: E402


class ConversionError(Exception):
    pass


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
FLIGHTS = []
_IN_ADD = [0]  # depth of recorded Rocket.add_* calls (to spot raw add_surfaces)


def _rec(obj):
    return obj.__dict__.setdefault("_rp2toml", {})


def _bound(sig, args, kwargs):
    b = sig.bind(*args, **kwargs)
    b.apply_defaults()
    out = dict(b.arguments)
    out.pop("self", None)
    out.update(out.pop("kwargs", {}) or {})
    return out


def _record_init(cls):
    orig = cls.__init__
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def init(self, *args, **kwargs):
        rec = _rec(self)
        if "init" not in rec:  # outermost class wins
            rec["init"] = _bound(sig, (self,) + args, kwargs)
        orig(self, *args, **kwargs)
        if isinstance(self, rocketpy.Flight):
            FLIGHTS.append(self)

    cls.__init__ = init


def _record_method(cls, name, key, append=False, surface=False):
    orig = getattr(cls, name)
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def method(self, *args, **kwargs):
        entry = _bound(sig, (self,) + args, kwargs)
        if surface:
            _IN_ADD[0] += 1
        try:
            result = orig(self, *args, **kwargs)
        finally:
            if surface:
                _IN_ADD[0] -= 1
        rec = _rec(self)
        if append:
            rec.setdefault(key, []).append((name, entry))
        else:
            rec[key] = entry
        return result

    setattr(cls, name, method)


def _reject_method(cls, name):
    """Record features the converter cannot express as data (controllers and
    sensors are Python code); conversion then fails instead of silently
    dropping them."""
    orig = getattr(cls, name)

    @functools.wraps(orig)
    def method(self, *args, **kwargs):
        _rec(self).setdefault("unsupported", []).append(name)
        return orig(self, *args, **kwargs)

    setattr(cls, name, method)


def _record_add_surfaces():
    orig = rocketpy.Rocket.add_surfaces

    @functools.wraps(orig)
    def add_surfaces(self, *args, **kwargs):
        if _IN_ADD[0] == 0:
            _rec(self)["raw_surfaces"] = True
        return orig(self, *args, **kwargs)

    rocketpy.Rocket.add_surfaces = add_surfaces


def _record_add_tank(cls):
    orig = cls.add_tank

    @functools.wraps(orig)
    def add_tank(self, tank, position):
        rec = _rec(self)
        attached = len(self.positioned_tanks)
        # cached between add_tank calls (e.g. by printing motor info)?
        if "initial_mass_tanks" not in rec and "propellant_initial_mass" in self.__dict__:
            rec["initial_mass_tanks"] = attached
        result = orig(self, tank, position)
        if "initial_mass_tanks" not in rec and "propellant_initial_mass" in self.__dict__:
            rec["initial_mass_tanks"] = attached + 1
        return result

    cls.add_tank = add_tank


def install_recorders():
    for cls in (rocketpy.Environment, rocketpy.Rocket, rocketpy.Flight, rocketpy.SolidMotor, rocketpy.GenericMotor,
                rocketpy.LiquidMotor, rocketpy.HybridMotor, rocketpy.MassFlowRateBasedTank, rocketpy.MassBasedTank,
                rocketpy.LevelBasedTank, rocketpy.UllageBasedTank, rocketpy.CylindricalTank, rocketpy.SphericalTank,
                rocketpy.Fluid):
        _record_init(cls)
    _record_method(rocketpy.Environment, "set_atmospheric_model", "atmosphere")
    _record_method(rocketpy.Rocket, "add_motor", "add_motor")
    _record_method(rocketpy.Rocket, "set_rail_buttons", "rail_buttons")
    for name in ("add_nose", "add_trapezoidal_fins", "add_elliptical_fins", "add_free_form_fins", "add_tail"):
        _record_method(rocketpy.Rocket, name, "surfaces", append=True, surface=True)
    _record_method(rocketpy.Rocket, "add_parachute", "parachutes", append=True)
    _reject_method(rocketpy.Rocket, "add_air_brakes")
    _reject_method(rocketpy.Rocket, "add_sensor")
    for name in ("add_cm_eccentricity", "add_cp_eccentricity", "add_thrust_eccentricity"):
        _record_method(rocketpy.Rocket, name, name)
    _record_add_surfaces()
    _record_add_tank(rocketpy.LiquidMotor)
    _record_add_tank(rocketpy.HybridMotor)


def disable_plotting():
    noop = lambda *a, **k: None  # noqa: E731
    plt.show = noop
    plt.savefig = noop
    matplotlib.figure.Figure.savefig = noop
    matplotlib.figure.Figure.show = noop


# --------------------------------------------------------------------------
# Conversion helpers
# --------------------------------------------------------------------------
def number(x, what):
    if isinstance(x, (bool, np.bool_)):
        raise ConversionError(f"{what}: expected a number, got {x!r}")
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x) if isinstance(x, (float, np.floating)) else int(x)
    raise ConversionError(f"{what}: expected a number, got {type(x).__name__} ({x!r})")


def opt_number(x, what):
    return None if x is None else number(x, what)


def points(arr):
    return [[float(a), float(b)] for a, b in np.asarray(arr, dtype=float)[:, :2]]


def table(f, what):
    """1-D array Function -> {points, interpolation, extrapolation}."""
    if not isinstance(f, Function) or f._source_type is not SourceType.ARRAY or f.__dom_dim__ != 1:
        raise ConversionError(f"{what}: only 1-D tabulated functions can be converted")
    return {"points": points(f.source), "interpolation": f.__interpolation__,
            "extrapolation": f.__extrapolation__}


def profile(x, what):
    """Atmosphere input: None, number or list of (height, value) pairs."""
    if x is None:
        return None
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        return number(x, what)
    if isinstance(x, (list, tuple, np.ndarray)) and np.ndim(x) == 2:
        return points(x)
    raise ConversionError(f"{what}: only numbers and (height, value) lists are supported, got {type(x).__name__}")


def csv_or_table(src, what, interpolation="linear", extrapolation="constant"):
    f = Function(src, interpolation=interpolation, extrapolation=extrapolation)
    return points(f.source)


def drag(x, what):
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        return number(x, what)
    if isinstance(x, os.PathLike):
        x = os.fspath(x)
    if isinstance(x, str):
        with open(x) as fh:
            first = fh.readline().strip().split(",")
        try:
            [float(c) for c in first]
            two_col = len(first) == 2
        except ValueError:
            two_col = False
        if not two_col:
            raise ConversionError(f"{what}: only headerless two-column (mach, cd) CSV files are supported")
        return {"points": csv_or_table(x, what), "interpolation": "linear", "extrapolation": "constant"}
    if isinstance(x, (list, tuple)) and all(len(r) == 2 for r in x):
        return points(x)
    if isinstance(x, Function):
        return table(x, what)
    raise ConversionError(f"{what}: Python functions and 7-D drag tables are not supported")


def airfoil(a, what):
    if a is None:
        return None
    src, unit = a[0], a[1]
    if isinstance(src, os.PathLike):
        src = os.fspath(src)
    if callable(src) and not isinstance(src, Function):
        raise ConversionError(f"{what}: airfoil given as a Python function")
    f = Function(src, interpolation="linear")
    if f._source_type is not SourceType.ARRAY:
        raise ConversionError(f"{what}: airfoil must be a table")
    return [points(f.source), str(unit)]


# --------------------------------------------------------------------------
# Object -> scenario dict
# --------------------------------------------------------------------------
def environment(env):
    args = _rec(env).get("init", {})
    elevation = args.get("elevation", 0)
    if isinstance(elevation, str):
        raise ConversionError("Environment: elevation from an online service is not supported")
    if args.get("gravity") is not None and not isinstance(args["gravity"], (int, float)):
        raise ConversionError("Environment: gravity given as a function is not supported")
    out = {"latitude": number(args.get("latitude", 0), "latitude"),
           "longitude": number(args.get("longitude", 0), "longitude"),
           "elevation": number(elevation, "elevation"),
           "datum": args.get("datum", "SIRGAS2000"),
           "max_expected_height": number(args.get("max_expected_height", 80000.0), "max_expected_height")}
    if args.get("gravity") is not None:
        out["gravity"] = number(args["gravity"], "gravity")
    atm = _rec(env).get("atmosphere")
    if atm is None or atm.get("type") == "standard_atmosphere":
        out["atmosphere"] = {"type": "standard_atmosphere"}
    elif atm.get("type") == "custom_atmosphere":
        a = {"type": "custom_atmosphere"}
        for key in ("pressure", "temperature", "wind_u", "wind_v"):
            v = profile(atm.get(key), f"custom_atmosphere.{key}")
            if v is not None:
                a[key] = v
        out["atmosphere"] = a
    else:
        raise ConversionError(f"atmospheric model type {atm.get('type')!r} is not supported "
                              "(only standard_atmosphere and custom_atmosphere)")
    return out


def tank(t):
    args = _rec(t).get("init", {})
    if args.get("temperature") is not None or args.get("pressure") is not None:
        raise ConversionError(f"tank {t.name}: temperature/pressure inputs are not supported")
    g = t.geometry
    if isinstance(g, rocketpy.CylindricalTank):
        geometry = {"type": "cylindrical", "radius": number(g.radius_function, "tank radius"),
                    "height": number(g.height, "tank height"), "spherical_caps": bool(g.has_caps)}
    elif isinstance(g, rocketpy.SphericalTank):
        geometry = {"type": "spherical", "radius": number(g.radius_function, "tank radius")}
    else:
        raise ConversionError(f"tank {t.name}: custom tank geometries are not supported")
    for fluid in (t.liquid, t.gas):
        if not isinstance(fluid.density, (int, float)):
            raise ConversionError(f"tank {t.name}: fluid {fluid.name} has a variable density (not supported)")
    disc = t.discretize
    out = {"name": t.name, "geometry": geometry, "flux_time": [float(v) for v in t.flux_time],
           "liquid_density": number(t.liquid.density, "liquid density"),
           "gas_density": number(t.gas.density, "gas density"),
           "discretize": int(disc) if disc else None}

    def tank_input(attr, raw):
        if disc:  # RocketPy's discretized samples (exact, Python callables included)
            return points(getattr(t, attr).source)
        if isinstance(raw, (int, float)):
            return number(raw, attr)
        if isinstance(raw, (list, tuple)):
            return points(raw)
        raise ConversionError(f"tank {t.name}: {attr} needs discretize to be set")

    if isinstance(t, rocketpy.MassFlowRateBasedTank):
        out.update(type="mass_flow_rate", initial_liquid_mass=number(t.initial_liquid_mass, "initial_liquid_mass"),
                   initial_gas_mass=number(t.initial_gas_mass, "initial_gas_mass"))
        for k in ("liquid_mass_flow_rate_in", "gas_mass_flow_rate_in", "liquid_mass_flow_rate_out",
                  "gas_mass_flow_rate_out"):
            out[k] = tank_input(k, args.get(k))
    elif isinstance(t, rocketpy.MassBasedTank):
        out.update(type="mass", liquid_mass=tank_input("liquid_mass", args.get("liquid_mass")),
                   gas_mass=tank_input("gas_mass", args.get("gas_mass")))
    elif isinstance(t, rocketpy.LevelBasedTank):
        out.update(type="level", liquid_height=tank_input("liquid_level", args.get("liquid_height")))
    elif isinstance(t, rocketpy.UllageBasedTank):
        out.update(type="ullage", ullage=tank_input("ullage", args.get("ullage")))
    else:
        raise ConversionError(f"tank type {type(t).__name__} is not supported")
    if disc:
        out["inputs_discretized"] = True
    if out["discretize"] is None:
        out["discretize"] = 0  # TOML has no null; 0 = no discretization
    return out


def motor(m):
    args = _rec(m).get("init", {})
    kind = {rocketpy.SolidMotor: "solid", rocketpy.GenericMotor: "generic", rocketpy.LiquidMotor: "liquid",
            rocketpy.HybridMotor: "hybrid"}.get(type(m))
    if kind is None:
        raise ConversionError(f"motor type {type(m).__name__} is not supported")
    out = {"type": kind,
           "thrust_source": {"points": points(m.thrust.source), "interpolation": m.thrust.__interpolation__,
                             "final": True},
           "burn_time": [float(v) for v in m.burn_time],
           "dry_mass": number(m.dry_mass, "dry_mass"),
           "dry_inertia": [number(v, "dry_inertia") for v in args.get("dry_inertia", (0, 0, 0))],
           "nozzle_radius": number(args["nozzle_radius"], "nozzle_radius"),
           "nozzle_position": number(args.get("nozzle_position", 0), "nozzle_position"),
           "interpolation_method": args.get("interpolation_method", "linear"),
           "coordinate_system_orientation": args.get("coordinate_system_orientation", "nozzle_to_combustion_chamber")}
    cdm = args.get("center_of_dry_mass_position")
    if cdm is not None:
        out["center_of_dry_mass_position"] = number(cdm, "center_of_dry_mass_position")
    if args.get("reference_pressure") is not None:
        out["reference_pressure"] = number(args["reference_pressure"], "reference_pressure")
    if kind in ("solid", "hybrid"):
        for k in ("grain_number", "grain_density", "grain_outer_radius", "grain_initial_inner_radius",
                  "grain_initial_height", "grain_separation", "grains_center_of_mass_position", "throat_radius"):
            out[k] = number(args[k], k)
        out["only_radial_burn"] = bool(args.get("only_radial_burn", kind == "hybrid"))
    if kind == "generic":
        for k in ("chamber_radius", "chamber_height", "chamber_position", "propellant_initial_mass"):
            out[k] = number(args[k], k)
    if kind in ("liquid", "hybrid"):
        out["tanks"] = [{"position": number(pt["position"], "tank position"), "tank": tank(pt["tank"])}
                        for pt in m.positioned_tanks]
        count = _rec(m).get("initial_mass_tanks")
        if count is not None:
            out["initial_mass_tank_count"] = count
    return out


def surface(kind, a):
    name = a.get("name")
    pos = a["position"]
    if not isinstance(pos, (int, float, np.integer, np.floating)):
        raise ConversionError(f"{kind}: only scalar positions are supported")
    if kind == "add_nose":
        s = {"type": "nose", "length": number(a["length"], "nose length"), "kind": a["kind"],
             "position": number(pos, "position"), "bluffness": number(a.get("bluffness") or 0, "bluffness")}
        if a.get("power") is not None:
            s["power"] = number(a["power"], "power")
        if a.get("base_radius") is not None:
            s["base_radius"] = number(a["base_radius"], "base_radius")
    elif kind == "add_trapezoidal_fins":
        s = {"type": "trapezoidal_fins", "n": number(a["n"], "n"), "root_chord": number(a["root_chord"], "root_chord"),
             "tip_chord": number(a["tip_chord"], "tip_chord"), "span": number(a["span"], "span"),
             "position": number(pos, "position"), "cant_angle": number(a.get("cant_angle", 0), "cant_angle")}
        for k in ("sweep_length", "sweep_angle", "radius"):
            if a.get(k) is not None:
                s[k] = number(a[k], k)
    elif kind == "add_elliptical_fins":
        s = {"type": "elliptical_fins", "n": number(a["n"], "n"), "root_chord": number(a["root_chord"], "root_chord"),
             "span": number(a["span"], "span"), "position": number(pos, "position"),
             "cant_angle": number(a.get("cant_angle", 0), "cant_angle")}
        if a.get("radius") is not None:
            s["radius"] = number(a["radius"], "radius")
    elif kind == "add_free_form_fins":
        s = {"type": "free_form_fins", "n": number(a["n"], "n"), "shape_points": points(a["shape_points"]),
             "position": number(pos, "position"), "cant_angle": number(a.get("cant_angle", 0), "cant_angle")}
        if a.get("radius") is not None:
            s["radius"] = number(a["radius"], "radius")
    else:  # add_tail
        s = {"type": "tail", "top_radius": number(a["top_radius"], "top_radius"),
             "bottom_radius": number(a["bottom_radius"], "bottom_radius"), "length": number(a["length"], "length"),
             "position": number(pos, "position")}
        if a.get("radius") is not None:
            s["radius"] = number(a["radius"], "radius")
    if kind != "add_nose" and kind != "add_tail" and a.get("airfoil") is not None:
        s["airfoil"] = airfoil(a["airfoil"], f"{kind}.airfoil")
    if name is not None:
        s["name"] = name
    return s


def parachute(a):
    trigger = a["trigger"]
    if callable(trigger):
        raise ConversionError(f"parachute {a['name']!r}: trigger functions written in Python cannot be converted "
                              "(use Trigger::custom from Rust instead)")
    if isinstance(trigger, str) and trigger.lower() != "apogee":
        raise ConversionError(f"parachute {a['name']!r}: unsupported trigger {trigger!r}")
    noise = tuple(a.get("noise") or (0, 0, 0))
    if any(v != 0 for v in noise):
        raise ConversionError(f"parachute {a['name']!r}: parachute noise is not supported")
    p = {"name": a["name"], "cd_s": number(a["cd_s"], "cd_s"),
         "trigger": trigger if isinstance(trigger, str) else number(trigger, "trigger"),
         "sampling_rate": number(a.get("sampling_rate", 100), "sampling_rate"),
         "lag": number(a.get("lag", 0), "lag"),
         "porosity": number(a.get("porosity", 0.0432), "porosity"),
         "drag_coefficient": number(a.get("drag_coefficient", 1.4), "drag_coefficient")}
    for k in ("radius", "height"):
        if a.get(k) is not None:
            p[k] = number(a[k], k)
    return p


def rocket(r):
    rec = _rec(r)
    if rec.get("raw_surfaces"):
        raise ConversionError("Rocket.add_surfaces with custom surface objects is not supported")
    if rec.get("unsupported"):
        names = ", ".join(f"Rocket.{n}" for n in dict.fromkeys(rec["unsupported"]))
        raise ConversionError(f"{names} is not supported by the converter (controllers, sensors and air "
                              "brakes are Python code)")
    args = rec["init"]
    out = {"radius": number(args["radius"], "radius"), "mass": number(args["mass"], "mass"),
           "inertia": [number(v, "inertia") for v in args["inertia"]],
           "power_off_drag": drag(args["power_off_drag"], "power_off_drag"),
           "power_on_drag": drag(args["power_on_drag"], "power_on_drag"),
           "center_of_mass_without_motor": number(args["center_of_mass_without_motor"], "center_of_mass_without_motor"),
           "coordinate_system_orientation": args.get("coordinate_system_orientation", "tail_to_nose"),
           "motor_position": number(rec["add_motor"]["position"], "motor position")}
    if "rail_buttons" in rec:
        rb = rec["rail_buttons"]
        out["rail_buttons"] = {"upper_button_position": number(rb["upper_button_position"], "rail button"),
                               "lower_button_position": number(rb["lower_button_position"], "rail button"),
                               "angular_position": number(rb.get("angular_position", 45), "rail button")}
    for key, name in (("add_cm_eccentricity", "cm_eccentricity"), ("add_cp_eccentricity", "cp_eccentricity"),
                      ("add_thrust_eccentricity", "thrust_eccentricity")):
        if key in rec:
            out[name] = [number(rec[key]["x"], name), number(rec[key]["y"], name)]
    out["surfaces"] = [surface(k, a) for k, a in rec.get("surfaces", [])]
    out["parachutes"] = [parachute(a) for _, a in rec.get("parachutes", [])]
    return out


def flight_spec(f):
    a = _rec(f)["init"]
    if not isinstance(a.get("ode_solver", "LSODA"), str):
        raise ConversionError("Flight: ode_solver must be given by name")
    if a.get("initial_solution") is not None and not isinstance(a["initial_solution"], (list, tuple, np.ndarray)):
        raise ConversionError("Flight: initial_solution from another Flight is not supported")
    out = {"rail_length": number(a["rail_length"], "rail_length"),
           "inclination": number(a.get("inclination", 80), "inclination"),
           "heading": number(a.get("heading", 90), "heading"),
           "terminate_on_apogee": bool(a.get("terminate_on_apogee", False)),
           "max_time": number(a.get("max_time", 600), "max_time"),
           "min_time_step": number(a.get("min_time_step", 0), "min_time_step"),
           "rtol": number(a.get("rtol", 1e-6), "rtol"),
           "time_overshoot": bool(a.get("time_overshoot", True)),
           "equations_of_motion": a.get("equations_of_motion", "standard"),
           "ode_solver": a.get("ode_solver", "LSODA")}
    mts = a.get("max_time_step", math.inf)
    if mts is not None and math.isfinite(mts):
        out["max_time_step"] = number(mts, "max_time_step")
    if a.get("atol") is not None:
        out["atol"] = [number(v, "atol") for v in np.atleast_1d(a["atol"])]
    if a.get("initial_solution") is not None:
        out["initial_solution"] = [number(v, "initial_solution") for v in a["initial_solution"]]
    return out


def scenario(name, f):
    return {"name": name, "environment": environment(f.env), "motor": motor(f.rocket.motor),
            "rocket": rocket(f.rocket), "flight": flight_spec(f)}


# --------------------------------------------------------------------------
# TOML writer (enough for scenario files)
# --------------------------------------------------------------------------
def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        r = repr(v)
        return r if ("." in r or "e" in r or "n" in r) else r + ".0"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items() if x is not None) + " }"
    raise TypeError(type(v))


def _toml_key(k):
    return k if k.replace("_", "").isalnum() else json.dumps(k)


def _is_table_list(v):
    return isinstance(v, list) and v and all(isinstance(x, dict) for x in v)


def _write_table(lines, path, d):
    simple = [(k, v) for k, v in d.items() if v is not None and not isinstance(v, dict) and not _is_table_list(v)]
    for k, v in simple:
        lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append("")
            lines.append(f"[{path + '.' if path else ''}{_toml_key(k)}]")
            _write_table(lines, f"{path + '.' if path else ''}{_toml_key(k)}", v)
        elif _is_table_list(v):
            for item in v:
                lines.append("")
                lines.append(f"[[{path + '.' if path else ''}{_toml_key(k)}]]")
                _write_table(lines, f"{path + '.' if path else ''}{_toml_key(k)}", item)


def to_toml(d, header=""):
    lines = [f"# {line}" for line in header.splitlines()] + [""] if header else []
    _write_table(lines, "", d)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
def run_script(path):
    install_recorders()
    disable_plotting()
    path = os.path.abspath(path)
    cwd = os.getcwd()
    os.chdir(os.path.dirname(path))
    sys.path.insert(0, os.path.dirname(path))
    try:
        runpy.run_path(path, run_name="__main__")
    finally:
        os.chdir(cwd)
        plt.close("all")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("script")
    ap.add_argument("-o", "--output", help="TOML file (default: SCRIPT.toml next to the script)")
    ap.add_argument("--flight", type=int, default=-1, help="which Flight to convert (index, default: last)")
    ap.add_argument("--reference", help="also dump the RocketPy results of that Flight (JSON)")
    args = ap.parse_args()

    script = run_script(args.script)
    if not FLIGHTS:
        sys.exit("error: the script did not create a rocketpy.Flight")
    flight = FLIGHTS[args.flight]
    name = os.path.splitext(os.path.basename(script))[0]
    try:
        cwd = os.getcwd()
        os.chdir(os.path.dirname(script))  # relative data paths in the script
        try:
            data = scenario(name, flight)
        finally:
            os.chdir(cwd)
    except ConversionError as e:
        sys.exit(f"error: cannot convert {script}: {e}")

    out = args.output or os.path.splitext(script)[0] + ".toml"
    header = (f"rocketpy_rs scenario converted from {os.path.basename(script)} "
              f"(Flight {args.flight if args.flight >= 0 else len(FLIGHTS) + args.flight} of {len(FLIGHTS)})\n"
              f"by tools/rocketpy_to_toml.py, RocketPy {importlib.metadata.version('rocketpy')}")
    with open(out, "w") as fh:
        fh.write(to_toml(data, header))
    print(f"wrote {out}")

    if args.reference:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verify"))
        from run_rocketpy import dump_results  # noqa: E402
        ref = dump_results(name, data["flight"]["ode_solver"], flight.env, flight.rocket.motor, flight.rocket,
                           flight, float("nan"))
        with open(args.reference, "w") as fh:
            json.dump(ref, fh, allow_nan=True)
        print(f"wrote {args.reference}")


if __name__ == "__main__":
    main()
