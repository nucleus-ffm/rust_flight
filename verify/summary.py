"""Run the Rust port on every scenario/solver and summarize agreement with
RocketPy references.

Usage (from project root): python verify/summary.py [--markdown]

Reference sets:
  reference/nofma/   RocketPy with OPENBLAS_CORETYPE=Prescott (no FMA in BLAS)
  reference/native/  RocketPy with this machine's default OpenBLAS kernel
"""

import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from compare import compare  # noqa: E402

FLIGHT_KEYS = ["out_of_rail_velocity", "apogee", "apogee_time", "x_impact", "y_impact",
               "t_final", "max_speed", "max_mach_number", "max_acceleration",
               "max_dynamic_pressure"]


def run_rust(scenario, solver):
    out = f"out/{os.path.basename(scenario)[:-5]}__{solver}.json"
    subprocess.run(["./target/release/rust_flight", scenario, solver, out], check=True,
                   capture_output=True)
    return json.load(open(out))


def summarize(ref, rs):
    rows = compare(ref, rs)
    comp = [r for r in rows if r[0].split(".")[0] in ("env", "motor", "rocket")
            or r[0].startswith(("surface", "air_brakes"))]
    comp_max = max((r[1] for r in comp if r[1] is not None), default=0.0)
    flight = {r[0].split(".", 1)[1]: r for r in rows if r[0].startswith("flight.")}
    fl_max = max(flight[k][1] for k in FLIGHT_KEYS)
    # controller call schedules / observed variables (when the scenario has any)
    ctrl_max = max((r[1] for r in rows if r[0].startswith("controller[") and r[1] is not None), default=0.0)
    fl_max = max(fl_max, ctrl_max)
    steps = flight["n_steps"][3]
    prefix = flight["identical_prefix_steps(rtol 1e-9)"][3]
    ap = abs(ref["flight"]["apogee"] - rs["flight"]["apogee"])
    return comp_max, fl_max, ap, steps, prefix


def main():
    md = "--markdown" in sys.argv
    hdr = ("scenario", "solver", "reference", "components max rel", "flight outputs max rel",
           "Δ apogee [m]", "steps (ref vs rust)", "identical steps")
    lines = []
    for scen in sorted(glob.glob("scenarios/*.json")):
        name = os.path.basename(scen)[:-5]
        for solver in ("LSODA", "RK45", "DOP853", "RK23"):
            rs = run_rust(scen, solver)
            for refset in ("nofma", "native"):
                path = f"reference/{refset}/{name}__{solver}.json"
                if not os.path.exists(path):
                    continue
                ref = json.load(open(path))
                c, f, ap, steps, prefix = summarize(ref, rs)
                lines.append((name, solver, refset, f"{c:.1e}", f"{f:.1e}", f"{ap:.2e}", steps, prefix))
    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for l in lines:
            print("| " + " | ".join(str(x) for x in l) + " |")
    else:
        w = [max(len(str(x)) for x in col) for col in zip(hdr, *lines)]
        for l in [hdr] + lines:
            print("  ".join(str(x).ljust(wi) for x, wi in zip(l, w)))


if __name__ == "__main__":
    main()
