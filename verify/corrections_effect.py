"""Effect of the opt-in RocketPy corrections on flight results.

Usage (after `cargo build --release`):
    .venv/bin/python verify/corrections_effect.py [--markdown] [SCENARIO ...]

Runs every scenario (default: scenarios/*.json, LSODA unless the scenario sets
`ode_solver`) with the exact RocketPy behaviour, with each correction alone and
with all corrections, and reports the changes of the main flight results.
"""

import glob
import json
import os
import subprocess
import sys
import tempfile

FLAGS = ["solid_propulsion_omega", "smooth_r_cm_ddot", "rail_exit_offset", "isa_site_radius", "cm_eccentricity_cp",
         "clip_burn_time", "explicit_zero", "apogee_root", "rail_power_off_drag", "bluffness_kind_case",
         "tank_initial_mass", "no_parachutes_on_rail"]


def run(path, corrections=None):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        out = fh.name
    cmd = ["./target/release/rust_flight", path, "auto", out]
    if corrections:
        cmd.append(f"--corrections={corrections}")
    subprocess.run(cmd, check=True, capture_output=True)
    res = json.load(open(out))["flight"]
    os.unlink(out)
    return res


def summary(base, other):
    d = {
        "apogee": other["apogee"] - base["apogee"],
        "apogee_time": other["apogee_time"] - base["apogee_time"],
        "rail_v": other["out_of_rail_velocity"] - base["out_of_rail_velocity"],
        "impact": ((other["x_impact"] - base["x_impact"]) ** 2 + (other["y_impact"] - base["y_impact"]) ** 2) ** 0.5,
    }
    ev_b = [(round(t, 3), n) for t, n in base["parachute_events"]]
    ev_o = [(round(t, 3), n) for t, n in other["parachute_events"]]
    d["events"] = "" if ev_b == ev_o else f"{ev_b} -> {ev_o}"
    return d


def fmt(d):
    if all(abs(d[k]) == 0 for k in ("apogee", "apogee_time", "rail_v", "impact")) and not d["events"]:
        return None
    return (f"Δapogee {d['apogee']:+.3g} m, Δt_apogee {d['apogee_time']:+.3g} s, Δrail_v {d['rail_v']:+.3g} m/s, "
            f"Δimpact {d['impact']:.3g} m" + (f", events {d['events']}" if d["events"] else ""))


def main():
    md = "--markdown" in sys.argv
    paths = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(glob.glob("scenarios/*.json"))
    rows = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        base = run(path)
        changes = []
        for flag in FLAGS:
            text = fmt(summary(base, run(path, flag)))
            if text:
                changes.append((flag, text))
        all_text = fmt(summary(base, run(path, "all"))) or "no change"
        rows.append((name, changes, all_text))
        print(f"{name}: all -> {all_text}", file=sys.stderr)
    for name, changes, all_text in rows:
        if md:
            print(f"| {name} | **all** | {all_text} |")
            for flag, text in changes:
                print(f"| | `{flag}` | {text} |")
        else:
            print(f"{name}\n  all: {all_text}")
            for flag, text in changes:
                print(f"  {flag}: {text}")


if __name__ == "__main__":
    main()
