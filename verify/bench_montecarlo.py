"""Monte Carlo run time: RocketPy's MonteCarlo vs the Rust `montecarlo` binary.

Usage (after `cargo build --release`):
    .venv/bin/python verify/bench_montecarlo.py [--runs N] [--workers W]

Both sides fly the Calisto of examples/montecarlo_calisto.toml with the same
dispersions (RocketPy: Stochastic* classes; Rust: the TOML `montecarlo`
section). The random samples differ, so only the run times and the spread of
the results are comparable (each Rust run is bit-identical to RocketPy for its
own sample, see docs/verification.md).
"""

import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from run_rocketpy import build_environment, build_motor, build_rocket  # noqa: E402
from rocketpy import (Flight, MonteCarlo, StochasticEnvironment, StochasticFlight,  # noqa: E402
                      StochasticNoseCone, StochasticParachute, StochasticRocket, StochasticSolidMotor,
                      StochasticTail, StochasticTrapezoidalFins)

TOML = "examples/montecarlo_calisto.toml"


def rocketpy_montecarlo(spec, runs, workers):
    env = build_environment(spec["environment"])
    motor = build_motor(spec["motor"])
    rocket = build_rocket(spec["rocket"], motor)
    flight = Flight(rocket=rocket, environment=env, rail_length=spec["flight"]["rail_length"],
                    inclination=spec["flight"]["inclination"], heading=spec["flight"]["heading"])
    s_env = StochasticEnvironment(env, wind_velocity_x_factor=(1.0, 0.3), wind_velocity_y_factor=(1.0, 0.3))
    s_motor = StochasticSolidMotor(motor, grain_density=50, grain_outer_radius=0.000375,
                                   grain_initial_inner_radius=0.000375, grain_initial_height=0.001,
                                   nozzle_radius=0.0005, throat_radius=0.0005)
    r = spec["rocket"]
    s_rocket = StochasticRocket(rocket, mass=0.5, inertia_11=0.05 * r["inertia"][0], inertia_22=0.05 * r["inertia"][1],
                                radius=0.0005, power_off_drag_factor=(1, 0.033), power_on_drag_factor=(1, 0.033))
    s_rocket.add_motor(s_motor, position=(r["motor_position"], 0.0))  # (nominal, std)
    for surf, pos in rocket.aerodynamic_surfaces:
        kind = type(surf).__name__
        stochastic = {"NoseCone": StochasticNoseCone, "TrapezoidalFins": StochasticTrapezoidalFins,
                      "Tail": StochasticTail}[kind](surf)
        getattr(s_rocket, {"NoseCone": "add_nose", "TrapezoidalFins": "add_trapezoidal_fins",
                           "Tail": "add_tail"}[kind])(stochastic, position=(pos.z, 0.0))
    for chute in rocket.parachutes:
        s_rocket.add_parachute(StochasticParachute(chute, cd_s=0.1 * chute.cd_s, lag=0.1))
    buttons, pos = rocket.rail_buttons[0]
    s_rocket.set_rail_buttons(buttons, lower_button_position=(pos.z, 0.0))
    s_flight = StochasticFlight(flight, inclination=1.0, heading=2.0, rail_length=0.0005)
    out = tempfile.mkdtemp()
    mc = MonteCarlo(os.path.join(out, "mc"), s_env, s_rocket, s_flight)
    t0 = time.perf_counter()
    if workers > 1:
        mc.simulate(runs, parallel=True, n_workers=workers)
    else:
        mc.simulate(runs)
    wall = time.perf_counter() - t0
    return wall, np.array(mc.results["apogee"], dtype=float)


def rust_montecarlo(runs, threads):
    out = subprocess.run(["./target/release/montecarlo", TOML, "--runs", str(runs), "--threads", str(threads)],
                         check=True, capture_output=True, text=True).stdout
    wall = float(re.search(r"runs in ([0-9.]+) s", out).group(1))
    m = re.search(r"^apogee\s+([-0-9.]+)\s+([-0-9.]+)", out, re.M)
    return wall, float(m.group(1)), float(m.group(2))


def main():
    runs = int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 40
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else os.cpu_count()
    spec = tomllib.load(open(TOML, "rb"))
    rows = []
    for w in (1, workers):
        wall, ap = rocketpy_montecarlo(spec, runs, w)
        rows.append(("RocketPy MonteCarlo", w, runs, wall, ap.mean() if ap.size else float("nan"),
                     ap.std(ddof=1) if ap.size > 1 else float("nan")))
        print(f"RocketPy {w} worker(s): {runs} runs in {wall:.1f} s", file=sys.stderr)
    for t in (1, workers):
        n = max(runs, 1000)
        wall, mean, std = rust_montecarlo(n, t)
        rows.append(("rust_flight montecarlo", t, n, wall, mean, std))
    print("| implementation | threads/workers | runs | wall time [s] | per run [ms] | apogee mean [m] | apogee std [m] |")
    print("|---|---|---|---|---|---|---|")
    for name, w, n, wall, mean, std in rows:
        print(f"| {name} | {w} | {n} | {wall:.2f} | {wall / n * 1e3:.1f} | {mean:.1f} | {std:.1f} |")


if __name__ == "__main__":
    main()
