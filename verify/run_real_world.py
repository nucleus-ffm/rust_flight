"""Convert and re-run real-world RocketPy scripts, compare with RocketPy.

Usage (from the project root, after `cargo build --release`):
    OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/run_real_world.py CHECKOUT [--markdown]

CHECKOUT is a clone of https://github.com/tudsat-rocket/sim_scripts (not
included in this repository; it has no license). The scripts are copied to a
temporary directory and run unchanged, except for one compatibility fix: the
Hyacinth scripts pass `pathlib.Path` objects as drag curves, which RocketPy
1.13 rejects, so those paths are wrapped in `str()`.

For each script: tools/rocketpy_to_toml.py runs it (RocketPy simulates its
Flight and the reference results are dumped), the TOML is flown by the Rust
port, and verify/compare.py compares both.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

SCRIPTS = ["FrodoM/rocketpy-sim.py", "Zephyr/rocketpy/initial_sim.py", "Zephyr/rocketpy/Team21_RocketPy_v2.py",
           "Hyacinth/rocketpy/preliminary_sim.py", "Hyacinth/rocketpy/final_sim.py"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def patch_paths(path):
    """Hyacinth: `x = Path(__file__).parent / "data/..."` -> str(...)."""
    text = open(path).read()
    new = re.sub(r'^(\w+) = (Path\(__file__\)\.parent / "data/[^"]+\.(csv|eng)")$', r"\1 = str(\2)", text, flags=re.M)
    if new != text:
        open(path, "w").write(new)
        return True
    return False


def main():
    checkout = os.path.abspath(sys.argv[1])
    md = "--markdown" in sys.argv
    work = tempfile.mkdtemp(prefix="sim_scripts_")
    for top in {s.split("/")[0] for s in SCRIPTS}:
        shutil.copytree(os.path.join(checkout, top), os.path.join(work, top))
    rows = []
    for rel in SCRIPTS:
        script = os.path.join(work, rel)
        name = rel.replace("/", "_").removesuffix(".py")
        patched = patch_paths(script)
        toml, ref, rs = (os.path.join(work, f"{name}{ext}") for ext in (".toml", "_ref.json", "_rs.json"))
        conv = subprocess.run([PY, os.path.join(ROOT, "tools/rocketpy_to_toml.py"), script, "-o", toml,
                               "--reference", ref], capture_output=True, text=True, cwd=ROOT)
        if conv.returncode != 0:
            rows.append((rel, patched, "conversion failed: " + conv.stderr.strip().splitlines()[-1], "", "", "", ""))
            continue
        subprocess.run([os.path.join(ROOT, "target/release/rust_flight"), toml, "auto", rs], check=True,
                       capture_output=True, cwd=ROOT)
        cmp = subprocess.run([PY, os.path.join(ROOT, "verify/compare.py"), ref, rs], capture_output=True, text=True,
                             cwd=ROOT).stdout
        diffs = [line for line in cmp.splitlines()
                 if "rel=" in line and not re.search(r"rel= 0\.00e\+00\s+abs= 0\.00e\+00", line)]
        steps = re.search(r"identical_prefix_steps\(rtol 1e-9\)\s+(\d+) of (\d+)", cmp)
        r = json.load(open(ref))
        kind = re.search(r'^\[motor\]\n(?:[^\[].*\n)*?type = "(\w+)"', open(toml).read(), re.M).group(1)
        rows.append((rel, patched, kind, f"{steps.group(1)} of {steps.group(2)}",
                     "bit-identical" if not diffs else f"{len(diffs)} quantities differ",
                     f"{r['flight']['apogee'] - r['flight']['solution'][0][3]:.1f}",
                     f"{r['motor']['propellant_initial_mass']:.3f}"))
    hdr = ("script", "patched", "motor", "identical steps", "result", "apogee AGL [m]", "propellant m0 [kg]")
    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
    for row in rows:
        cells = [row[0], "yes" if row[1] else "no", *row[2:]]
        print(("| " + " | ".join(cells) + " |") if md else "  ".join(cells))
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
