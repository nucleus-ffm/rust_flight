"""Build a scenario with the real RocketPy and dump reference results as JSON.

Usage: python verify/run_rocketpy.py scenarios/x.json SOLVER [out.json]
Run from the project root (paths in scenarios are relative to it).
"""

import json
import math
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from rocketpy import (CylindricalTank, Environment, Flight, Fluid, GenericMotor, HybridMotor,  # noqa: E402
                      LevelBasedTank, LiquidMotor, MassBasedTank, MassFlowRateBasedTank, Rocket,
                      SolidMotor, SphericalTank, UllageBasedTank)


def num_or_none(x):
    return None if x is None else float(x)


def build_environment(spec):
    env = Environment(
        gravity=spec.get("gravity"),
        latitude=spec.get("latitude", 0.0),
        longitude=spec.get("longitude", 0.0),
        elevation=spec.get("elevation", 0.0),
        datum=spec.get("datum", "SIRGAS2000"),
        max_expected_height=spec.get("max_expected_height", 80000.0),
    )
    atm = spec.get("atmosphere", {"type": "standard_atmosphere"})
    if atm["type"] == "custom_atmosphere":
        env.set_atmospheric_model(
            type="custom_atmosphere",
            pressure=atm.get("pressure"),
            temperature=atm.get("temperature"),
            wind_u=atm.get("wind_u", 0),
            wind_v=atm.get("wind_v", 0),
        )
    elif atm["type"] != "standard_atmosphere":
        raise ValueError(atm["type"])
    return env


def table(x, default_interp="spline", default_extrap="constant"):
    """Scenario data table {points, interpolation, extrapolation} -> Function;
    other values are passed through."""
    if isinstance(x, dict) and "points" in x:
        from rocketpy.mathutils.function import Function
        return Function([tuple(p) for p in x["points"]], interpolation=x.get("interpolation", default_interp),
                        extrapolation=x.get("extrapolation", default_extrap))
    return x


def tank_input(x):
    """Number or [[t, value], ...] points (a scenario tank input)."""
    return x if isinstance(x, (int, float)) else [tuple(p) for p in x]


def build_tank(c):
    """Tank from a scenario description (format: tests/data/tank_cases.json)."""
    g = c["geometry"]
    if g.get("type", "cylindrical") == "cylindrical":
        geometry = CylindricalTank(radius_function=g["radius"], height=g["height"],
                                   spherical_caps=g.get("spherical_caps", False))
    else:
        geometry = SphericalTank(radius_function=g["radius"])
    flux = c["flux_time"]
    common = dict(name=c.get("name", "Tank"), geometry=geometry,
                  flux_time=tuple(flux) if isinstance(flux, list) else flux,
                  liquid=Fluid("liquid", density=c["liquid_density"]), gas=Fluid("gas", density=c["gas_density"]),
                  discretize=c.get("discretize", 100))
    kind = c.get("type", "mass_flow_rate")
    if kind == "mass_flow_rate":
        return MassFlowRateBasedTank(
            **common, initial_liquid_mass=c["initial_liquid_mass"], initial_gas_mass=c["initial_gas_mass"],
            **{k: tank_input(c[k]) for k in ("liquid_mass_flow_rate_in", "gas_mass_flow_rate_in",
                                             "liquid_mass_flow_rate_out", "gas_mass_flow_rate_out")})
    if kind == "mass":
        return MassBasedTank(**common, liquid_mass=tank_input(c["liquid_mass"]), gas_mass=tank_input(c["gas_mass"]))
    if kind == "level":
        return LevelBasedTank(**common, liquid_height=tank_input(c["liquid_height"]))
    if kind == "ullage":
        return UllageBasedTank(**common, ullage=tank_input(c["ullage"]))
    raise ValueError(kind)


def build_motor(spec):
    spec = dict(spec)
    kind = spec.pop("type")
    tanks = spec.pop("tanks", [])
    spec.pop("initial_mass_tank_count", None)  # follows from the add_tank order here
    ts = spec.get("thrust_source")
    if isinstance(ts, dict):
        if ts.get("final"):
            raise ValueError("final thrust tables (converter output) cannot be rebuilt in RocketPy")
        spec["thrust_source"] = [tuple(p) for p in ts["points"]]
    if isinstance(spec.get("dry_inertia"), list):
        spec["dry_inertia"] = tuple(spec["dry_inertia"])
    if kind == "solid":
        return SolidMotor(**spec)
    if kind == "generic":
        return GenericMotor(**spec)
    motor = LiquidMotor(**spec) if kind == "liquid" else HybridMotor(**spec)
    for t in tanks:
        motor.add_tank(build_tank(t["tank"]), t["position"])
    return motor


def custom_trigger(spec):
    """Callable parachute triggers; twins of `custom_trigger` in src/scenario.rs.
    The parameter names matter: RocketPy picks the arguments it passes by them."""
    if not isinstance(spec, dict):
        return spec
    kind = spec["type"]
    if kind == "descent_rate":
        vz, height = spec["vz"], spec["height"]

        def trigger(p, h, y):
            return y[5] < vz and h < height
    elif kind == "pressure":
        pressure = spec["pressure"]

        def trigger(p, h, y, sensors):
            return y[5] < 0 and p > pressure
    elif kind == "acceleration":
        az = spec["az"]

        def trigger(p, h, y, u_dot):
            return y[5] < 0 and u_dot[5] > az
    else:
        raise ValueError(kind)
    return trigger


def build_rocket(spec, motor):
    rocket = Rocket(
        radius=spec["radius"],
        mass=spec["mass"],
        inertia=tuple(spec["inertia"]),
        power_off_drag=table(spec["power_off_drag"]),
        power_on_drag=table(spec["power_on_drag"]),
        center_of_mass_without_motor=spec["center_of_mass_without_motor"],
        coordinate_system_orientation=spec.get(
            "coordinate_system_orientation", "tail_to_nose"
        ),
    )
    rb = spec.get("rail_buttons")
    if rb:
        rocket.set_rail_buttons(
            rb["upper_button_position"],
            rb["lower_button_position"],
            rb.get("angular_position", 45),
        )
    rocket.add_motor(motor, position=spec["motor_position"])
    for s in spec.get("surfaces", []):
        s = dict(s)
        t = s.pop("type")
        if t == "nose":
            rocket.add_nose(**s)
        elif t == "trapezoidal_fins":
            rocket.add_trapezoidal_fins(**s)
        elif t == "elliptical_fins":
            rocket.add_elliptical_fins(**s)
        elif t == "free_form_fins":
            rocket.add_free_form_fins(**s)
        elif t == "tail":
            rocket.add_tail(**s)
        else:
            raise ValueError(t)
    for p in spec.get("parachutes", []):
        rocket.add_parachute(
            p["name"],
            cd_s=p["cd_s"],
            trigger=custom_trigger(p["trigger"]),
            sampling_rate=p.get("sampling_rate", 100),
            lag=p.get("lag", 0),
            noise=(0, 0, 0),
            radius=p.get("radius"),
            height=p.get("height"),
            porosity=p.get("porosity", 0.0432),
            drag_coefficient=p.get("drag_coefficient", 1.4),
        )
    if "cm_eccentricity" in spec:
        rocket.add_cm_eccentricity(*spec["cm_eccentricity"])
    if "cp_eccentricity" in spec:
        rocket.add_cp_eccentricity(*spec["cp_eccentricity"])
    if "thrust_eccentricity" in spec:
        rocket.add_thrust_eccentricity(*spec["thrust_eccentricity"])
    return rocket


def build_flight(spec, rocket, env, solver):
    kw = dict(spec)
    kw.pop("ode_solver", None)  # the solver argument wins
    if kw.get("max_time_step") is None:
        kw.pop("max_time_step", None)
    return Flight(rocket=rocket, environment=env, ode_solver=solver, **kw)


def sample(f, xs):
    return [float(f.get_value_opt(x)) for x in xs]


def dump_results(name, solver, env, motor, rocket, flight, wall):
    """All compared quantities of a RocketPy simulation (format read by
    verify/compare.py; the Rust twin is src/bin/verify_rs.rs)."""
    hs = list(np.linspace(-500, 82000, 331)) + [env.elevation + k for k in (0.5, 7.3, 123.4)]
    ps = list(np.linspace(500, 110000, 220))
    bt = motor.burn_out_time
    ts = sorted(set(list(np.linspace(-0.5, bt + 1.0, 241)) + [0.0, bt, bt / 3, bt / 7]))
    machs = list(np.linspace(0, 3, 61))

    surfaces = []
    for surf, pos in rocket.aerodynamic_surfaces:
        d = {
            "name": surf.name,
            "cpz": float(surf.cpz),
            "position": [float(pos.x), float(pos.y), float(pos.z)],
            "cp_to_cdm": [float(c) for c in rocket.surfaces_cp_to_cdm[surf]],
            "clalpha": sample(surf.clalpha, machs),
        }
        if hasattr(surf, "roll_parameters"):
            d["clf_delta"] = sample(surf.roll_parameters[0], machs)
            d["cld_omega"] = sample(surf.roll_parameters[1], machs)
        surfaces.append(d)

    return {
        "scenario": name,
        "solver": solver,
        "wall_time_s": wall,
        "env": {
            "heights": [float(h) for h in hs],
            "pressure": sample(env.pressure, hs),
            "temperature": sample(env.temperature, hs),
            "density": sample(env.density, hs),
            "speed_of_sound": sample(env.speed_of_sound, hs),
            "dynamic_viscosity": sample(env.dynamic_viscosity, hs),
            "wind_velocity_x": sample(env.wind_velocity_x, hs),
            "wind_velocity_y": sample(env.wind_velocity_y, hs),
            "gravity": sample(env.gravity, hs),
            "pressures": [float(p) for p in ps],
            "barometric_height": sample(env.barometric_height, ps),
            "earth_radius": float(env.earth_radius),
            "earth_rotation_vector": [float(v) for v in env.earth_rotation_vector],
        },
        "motor": {
            "times": [float(t) for t in ts],
            "thrust": sample(motor.thrust, ts),
            "total_mass": sample(motor.total_mass, ts),
            "propellant_mass": sample(motor.propellant_mass, ts),
            "total_mass_flow_rate": sample(motor.total_mass_flow_rate, ts),
            "center_of_mass": sample(motor.center_of_mass, ts),
            "I_11": sample(motor.I_11, ts),
            "I_33": sample(motor.I_33, ts),
            "total_impulse": float(motor.total_impulse),
            "burn_start_time": float(motor.burn_start_time),
            "burn_out_time": float(motor.burn_out_time),
            "propellant_initial_mass": float(motor.propellant_initial_mass),
        },
        "rocket": {
            "dry_mass": float(rocket.dry_mass),
            "center_of_dry_mass_position": float(rocket.center_of_dry_mass_position),
            "dry_I_11": float(rocket.dry_I_11),
            "dry_I_33": float(rocket.dry_I_33),
            "nozzle_to_cdm": float(rocket.nozzle_to_cdm),
            "nozzle_position": float(rocket.nozzle_position),
            "total_mass": sample(rocket.total_mass, ts),
            "center_of_mass": sample(rocket.center_of_mass, ts),
            "I_11": sample(rocket.I_11, ts),
            "I_33": sample(rocket.I_33, ts),
            "com_to_cdm": sample(rocket.com_to_cdm_function, ts),
            "static_margin": sample(rocket.static_margin, ts),
            "machs": [float(m) for m in machs],
            "cp_position": sample(rocket.cp_position, machs),
            "total_lift_coeff_der": sample(rocket.total_lift_coeff_der, machs),
            "power_off_drag": [float(rocket.power_off_drag_7d(0, 0, m, 0, 0, 0, 0)) for m in machs],
            "power_on_drag": [float(rocket.power_on_drag_7d(0, 0, m, 0, 0, 0, 0)) for m in machs],
            "surfaces": surfaces,
        },
        "flight": {
            "solution": [[float(v) for v in row] for row in flight.solution],
            "out_of_rail_time": float(flight.out_of_rail_time),
            "out_of_rail_velocity": float(flight.out_of_rail_velocity),
            "apogee": float(flight.apogee),
            "apogee_time": float(flight.apogee_time),
            "apogee_x": float(flight.apogee_x),
            "apogee_y": float(flight.apogee_y),
            "x_impact": float(flight.x_impact),
            "y_impact": float(flight.y_impact),
            "impact_velocity": float(flight.impact_velocity),
            "t_final": float(flight.t_final),
            "parachute_events": [[float(t), p.name] for t, p in flight.parachute_events],
            "max_speed": float(flight.max_speed),
            "max_speed_time": float(flight.max_speed_time),
            "max_mach_number": float(flight.max_mach_number),
            "max_acceleration": float(flight.max_acceleration),
            "initial_stability_margin": float(flight.initial_stability_margin),
            "out_of_rail_stability_margin": float(flight.out_of_rail_stability_margin),
            "max_dynamic_pressure": float(flight.max_dynamic_pressure),
            "angle_of_attack_max": float(np.max(flight.angle_of_attack[:, 1])),
        },
    }



def main():
    scen_path, solver = sys.argv[1], sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else None
    with open(scen_path) as fh:
        scen = json.load(fh)

    env = build_environment(scen["environment"])
    motor = build_motor(scen["motor"])
    rocket = build_rocket(scen["rocket"], motor)

    t0 = time.time()
    flight = build_flight(scen["flight"], rocket, env, solver)
    wall = time.time() - t0
    ref = dump_results(scen["name"], solver, env, motor, rocket, flight, wall)

    text = json.dumps(ref, allow_nan=True)
    if out_path:
        with open(out_path, "w") as fh:
            fh.write(text)
    fl = ref["flight"]
    print(
        f"{scen['name']} [{solver}] steps={len(fl['solution'])} apogee={fl['apogee']:.6f} "
        f"t_ap={fl['apogee_time']:.6f} rail_v={fl['out_of_rail_velocity']:.6f} "
        f"impact=({fl['x_impact']:.4f},{fl['y_impact']:.4f}) t_final={fl['t_final']:.6f} "
        f"wall={wall:.2f}s"
    )


if __name__ == "__main__":
    main()
