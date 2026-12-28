"""Compare Rust results against RocketPy reference results.

Usage: python verify/compare.py reference.json rust.json [--detail]
Prints the maximum relative/absolute deviation for every compared quantity.
"""

import json
import math
import sys

import numpy as np


def rel_err(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = np.maximum(np.abs(a), np.abs(b))
    diff = np.abs(a - b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(scale > 0, diff / scale, 0.0)
    both_nan = np.isnan(a) & np.isnan(b)
    r = np.where(both_nan, 0.0, r)
    diff = np.where(both_nan, 0.0, diff)
    return float(np.nanmax(r)) if r.size else 0.0, float(np.nanmax(diff)) if diff.size else 0.0


def section(name, ref, rs, keys, rows):
    for k in keys:
        if k not in ref or k not in rs:
            rows.append((f"{name}.{k}", None, None, "missing"))
            continue
        r, d = rel_err(ref[k], rs[k])
        rows.append((f"{name}.{k}", r, d, ""))


def compare(ref, rs, detail=False):
    rows = []
    section("env", ref["env"], rs["env"], [
        "pressure", "temperature", "density", "speed_of_sound", "dynamic_viscosity",
        "wind_velocity_x", "wind_velocity_y", "gravity", "barometric_height",
        "earth_radius", "earth_rotation_vector"], rows)
    section("motor", ref["motor"], rs["motor"], [
        "thrust", "total_mass", "propellant_mass", "total_mass_flow_rate", "center_of_mass",
        "I_11", "I_33", "total_impulse", "burn_out_time", "propellant_initial_mass"], rows)
    section("rocket", ref["rocket"], rs["rocket"], [
        "dry_mass", "center_of_dry_mass_position", "dry_I_11", "dry_I_33", "nozzle_to_cdm",
        "nozzle_position", "total_mass", "center_of_mass", "I_11", "I_33", "com_to_cdm",
        "static_margin", "cp_position", "total_lift_coeff_der", "power_off_drag", "power_on_drag"], rows)
    for i, (a, b) in enumerate(zip(ref["rocket"]["surfaces"], rs["rocket"]["surfaces"])):
        keys = [k for k in ("cpz", "position", "cp_to_cdm", "clalpha", "clf_delta", "cld_omega",
                            "coefficients") if k in a]
        section(f"surface[{i}]", a, b, keys, rows)
    for i, (a, b) in enumerate(zip(ref["rocket"].get("air_brakes", []), rs["rocket"].get("air_brakes", []))):
        section(f"air_brakes[{i}]", a, b, ["drag_coefficient", "reference_area"], rows)

    fr, fs = ref["flight"], rs["flight"]
    scalars = ["out_of_rail_time", "out_of_rail_velocity", "apogee", "apogee_time", "apogee_x",
               "apogee_y", "x_impact", "y_impact", "impact_velocity", "t_final", "max_speed",
               "max_speed_time", "max_mach_number", "max_acceleration", "initial_stability_margin",
               "out_of_rail_stability_margin", "max_dynamic_pressure", "angle_of_attack_max"]
    section("flight", fr, fs, scalars, rows)
    ev_r = [e[0] for e in fr["parachute_events"]]
    ev_s = [e[0] for e in fs["parachute_events"]]
    if len(ev_r) == len(ev_s):
        r, d = rel_err(ev_r, ev_s)
        rows.append(("flight.parachute_event_times", r, d, ""))
    else:
        rows.append(("flight.parachute_event_times", None, None, f"count {len(ev_r)} vs {len(ev_s)}"))

    cr = fr.get("controllers", [])
    cs = fs.get("controllers", [])
    if len(cr) != len(cs):
        rows.append(("flight.controllers", None, None, f"count {len(cr)} vs {len(cs)}"))
    else:
        for i, (a, b) in enumerate(zip(cr, cs)):
            if len(a["observed_variables"]) != len(b["observed_variables"]):
                rows.append((f"controller[{i}].calls", None, None,
                             f"{len(a['observed_variables'])} vs {len(b['observed_variables'])}"))
            elif a["observed_variables"]:
                section(f"controller[{i}]",
                        {"obs": np.array(a["observed_variables"])},
                        {"obs": np.array(b["observed_variables"])}, ["obs"], rows)

    sol_r = np.array(fr["solution"])
    sol_s = np.array(fs["solution"])
    rows.append(("flight.n_steps", None, None, f"{len(sol_r)} vs {len(sol_s)}"))
    # trajectory comparison: interpolate the Rust trajectory at RocketPy's times
    t_r, t_s = sol_r[:, 0], sol_s[:, 0]
    names = ["x", "y", "z", "vx", "vy", "vz", "e0", "e1", "e2", "e3", "w1", "w2", "w3"]
    t_common = t_r[(t_r >= t_s[0]) & (t_r <= t_s[-1])]
    for j, nm in enumerate(names, start=1):
        interp = np.interp(t_common, t_s, sol_s[:, j])
        ref_v = np.interp(t_common, t_r, sol_r[:, j])
        scale = max(np.max(np.abs(sol_r[:, j])), 1e-12)
        rows.append((f"traj.{nm} (max|Δ|/max|ref|)", float(np.max(np.abs(interp - ref_v)) / scale),
                     float(np.max(np.abs(interp - ref_v))), ""))
    # step-by-step identity (only meaningful when the step sequences agree)
    n = min(len(sol_r), len(sol_s))
    same = 0
    while same < n and np.allclose(sol_r[same], sol_s[same], rtol=1e-9, atol=1e-12):
        same += 1
    rows.append(("flight.identical_prefix_steps(rtol 1e-9)", None, None, f"{same} of {len(sol_r)}"))
    if detail and same < n:
        print("first differing step:", same)
        print(" ref:", sol_r[same].tolist())
        print(" rs :", sol_s[same].tolist())
    return rows


def main():
    ref = json.load(open(sys.argv[1]))
    rs = json.load(open(sys.argv[2]))
    rows = compare(ref, rs, detail="--detail" in sys.argv)
    w = max(len(r[0]) for r in rows)
    for name, r, d, note in rows:
        if r is None:
            print(f"{name:<{w}}  {note}")
        else:
            print(f"{name:<{w}}  rel={r:9.2e}  abs={d:9.2e} {note}")


if __name__ == "__main__":
    main()
