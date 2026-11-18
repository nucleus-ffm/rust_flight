"""Compare run times of RocketPy and the Rust port on every scenario/solver.

Usage (from project root, after `cargo build --release`):
    .venv/bin/python verify/benchmark.py [--repeats N] [--markdown] [--json out.json]

Both sides time the same spans, in one process each, repeated N times:
  setup  = build Environment + Motor (incl. SolidMotor grain-burn ODE) + Rocket
  flight = Flight(...) construction, i.e. the full trajectory integration
RocketPy runs with this machine's default OpenBLAS kernel (what users get).
"""

import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time

t_import = time.perf_counter()
sys.path.insert(0, os.path.dirname(__file__))
from run_rocketpy import build_environment, build_flight, build_motor, build_rocket  # noqa: E402

t_import = time.perf_counter() - t_import


def bench_python(scen, solver, repeats):
    t0 = time.perf_counter()
    env = build_environment(scen["environment"])
    motor = build_motor(dict(scen["motor"]))
    rocket = build_rocket(scen["rocket"], motor)
    setup = time.perf_counter() - t0
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        flight = build_flight(scen["flight"], rocket, env, solver)
        runs.append(time.perf_counter() - t0)
    return {"setup_s": setup, "flight_s": runs, "steps": len(flight.solution)}


def bench_rust(path, solver, repeats):
    out = subprocess.run(["./target/release/bench_rs", path, solver, str(repeats)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def main():
    repeats = int(sys.argv[sys.argv.index("--repeats") + 1]) if "--repeats" in sys.argv else 5
    md = "--markdown" in sys.argv
    rows, raw = [], []
    for path in sorted(glob.glob("scenarios/*.json")):
        scen = json.load(open(path))
        for solver in ("LSODA", "RK45", "DOP853", "RK23"):
            py = bench_python(scen, solver, repeats)
            rs = bench_rust(path, solver, repeats)
            p, r = statistics.median(py["flight_s"]), statistics.median(rs["flight_s"])
            rows.append((scen["name"], solver, rs["steps"], p, r, p / r, py["setup_s"], rs["setup_s"]))
            raw.append({"scenario": scen["name"], "solver": solver, "python": py, "rust": rs})
            print(f"  {scen['name']} {solver}: {p:.3f} s vs {r * 1e3:.1f} ms", file=sys.stderr)

    hdr = ("scenario", "solver", "steps", "RocketPy flight [s]", "Rust flight [ms]", "speed-up",
           "RocketPy setup [s]", "Rust setup [ms]")
    fmt = lambda x: (f"{x[0]}", x[1], str(x[2]), f"{x[3]:.3f}", f"{x[4] * 1e3:.1f}", f"{x[5]:.0f}x",
                     f"{x[6]:.3f}", f"{x[7] * 1e3:.2f}")
    tot_p, tot_r = sum(x[3] for x in rows), sum(x[4] for x in rows)
    speedups = sorted(x[5] for x in rows)
    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for x in rows:
            print("| " + " | ".join(fmt(x)) + " |")
    else:
        w = [max(len(h), 10) for h in hdr]
        print("  ".join(h.ljust(n) for h, n in zip(hdr, w)))
        for x in rows:
            print("  ".join(c.ljust(n) for c, n in zip(fmt(x), w)))
    print(f"\nmedian of {repeats} runs each; all {len(rows)} flights: RocketPy {tot_p:.1f} s, "
          f"Rust {tot_r:.2f} s ({tot_p / tot_r:.0f}x); per-flight speed-up "
          f"{speedups[0]:.0f}x-{speedups[-1]:.0f}x (median {statistics.median(speedups):.0f}x)")
    print(f"RocketPy import time {t_import:.2f} s; CPU: {platform.processor() or platform.machine()}, "
          f"Python {platform.python_version()}")
    if "--json" in sys.argv:
        json.dump({"repeats": repeats, "import_s": t_import, "results": raw},
                  open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
