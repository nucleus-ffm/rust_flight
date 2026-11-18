"""Generate exact expected values for the Rust golden tests (tests/golden.rs).

Run from the project root with the no-FMA OpenBLAS kernel:
    OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/make_golden.py

Inputs are built from libm `sin` with a fixed formula that tests/golden.rs
reproduces, so only the outputs are stored (tests/data/golden.json).
"""

import json
import math
import os
import warnings

import numpy as np
from rocketpy import Function, NoseCone
from rocketpy.rocket.aero_surface import FreeFormFins
from scipy.integrate import LSODA
from scipy.linalg import lapack
from scipy.optimize import fsolve

assert os.environ.get("OPENBLAS_CORETYPE") == "Prescott", "run with OPENBLAS_CORETYPE=Prescott"


def gen(rows, cols, seed):
    """Deterministic matrix with entries spanning several magnitudes."""
    return [[math.sin(seed * 1.37 + i * 0.731 + j * 0.419) * 10.0 ** ((i * 3 + j * 5 + seed) % 7 - 3)
             for j in range(cols)] for i in range(rows)]


out = {}

# np.dot(A, x) for C-ordered A (LSODA dense output)
out["gemv_t"] = []
for n in range(2, 14):
    for m in range(1, 14):
        A = np.array(gen(n, m, n * 17 + m))
        x = np.array(gen(1, m, n + 3 * m)[0])
        out["gemv_t"].append({"n": n, "m": m, "y": np.dot(A, x).tolist()})

# blas ddot (np.linalg.norm path) for many lengths
out["ddot"] = []
for n in range(1, 40):
    x = np.array(gen(1, n, n)[0])
    y = np.array(gen(1, n, n + 100)[0])
    out["ddot"].append({"n": n, "dot": float(np.dot(x, y)), "norm": float(np.linalg.norm(x))})

# LAPACK dgetrf as called by LSODA
out["dgetrf"] = []
for n in range(1, 14):
    A = np.asfortranarray(gen(n, n, 1000 + n))
    lu, piv, info = lapack.dgetrf(A)
    out["dgetrf"].append({"n": n, "lu_colmajor": lu.flatten(order="F").tolist(),
                          "ipiv": (piv + 1).tolist(), "info": int(info)})

# RocketPy Function: interpolation / extrapolation / derivative / integral
xs = [0.0, 0.3, 0.7, 1.2, 2.0, 2.5, 3.1, 4.0, 4.4, 5.0, 6.2, 7.0]
ys = [math.sin(1.3 * x) + 0.1 * x * x for x in xs]
qs = [-1.0, -0.2, 0.0, 0.15, 0.5, 1.0, 1.95, 2.0, 3.3, 4.2, 5.55, 6.9, 7.0, 7.5, 9.0]
out["function"] = []
for interp in ("linear", "spline", "akima", "pchip", "polynomial"):
    for extrap in ("constant", "natural", "zero"):
        f = Function(list(zip(xs, ys)), interpolation=interp, extrapolation=extrap)
        out["function"].append({
            "interp": interp, "extrap": extrap,
            "get": [float(f.get_value_opt(q)) for q in qs],
            "diff": [float(f.differentiate(q, dx=1e-6, order=1)) for q in qs[3:12]],
            "integral": [float(f.integral(a, b)) for a, b in ((0.0, 7.0), (0.5, 3.3), (1.0, 6.5))],
        })
out["function_x"] = xs
out["function_q"] = qs


# Stiff Robertson problem with SciPy's LSODA (finite-difference Jacobian)
def robertson(t, y):
    return np.array([-0.04 * y[0] + 1.0e4 * y[1] * y[2],
                     0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
                     3.0e7 * y[1] * y[1]])


solver = LSODA(robertson, 0.0, [1.0, 0.0, 0.0], 1.0e3, rtol=1e-6, atol=[1e-8, 1e-12, 1e-8])
ts, ys_ = [0.0], [[1.0, 0.0, 0.0]]
while solver.status == "running":
    solver.step()
    ts.append(float(solver.t))
    ys_.append([float(v) for v in solver.y])
dense = solver.dense_output()
tm = 0.5 * (solver.t_old + solver.t)
out["lsoda_robertson"] = {"t": ts, "y": ys_, "dense_t": float(tm), "dense_y": dense(tm).tolist()}

# NoseCone with bluffness (fsolve on the tip-sphere tangency, complex-step slopes)
out["nose_bluffness"] = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for kind in ("conical", "ogive", "tangent", "lvhaack", "elliptical", "vonkarman", "parabolic"):
        for b in (0.0, 0.05, 0.1, 0.3, 0.6, 0.9):
            nose = NoseCone(0.55829, kind, base_radius=0.0635, rocket_radius=0.0635, bluffness=b)
            out["nose_bluffness"].append({"kind": kind, "bluffness": b, "length": float(nose.length),
                                          "cpz": float(nose.cpz)})

# FreeFormFins geometry -> CP, lift and roll coefficient derivatives
machs = [0.0, 0.3, 0.75, 0.95, 1.3, 2.0]
shapes = {
    "trapezoid": [(0, 0), (0.08, 0.1), (0.12, 0.1), (0.12, 0)],
    "swept6": [(0, 0), (0.05, 0.06), (0.09, 0.11), (0.13, 0.11), (0.14, 0.05), (0.15, 0)],
    "clipped_delta": [(0, 0), (0.2, 0.08), (0.22, 0.08), (0.25, 0)],
    "jagged": [(0, 0), (0.03, 0.05), (0.06, 0.02), (0.09, 0.07), (0.12, 0)],
}
out["free_form_fins"] = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name, pts in shapes.items():
        for n, cant, radius in ((3, 0.0, 0.0635), (4, 0.5, 0.0635), (6, 1.0, 0.04)):
            fins = FreeFormFins(n, pts, radius, cant_angle=cant)
            out["free_form_fins"].append({
                "shape": name, "points": [list(map(float, p)) for p in pts], "n": n, "cant": cant,
                "radius": radius, "cpz": float(fins.cpz),
                "clalpha": [float(fins.clalpha.get_value_opt(m)) for m in machs],
                "clf_delta": [float(fins.roll_parameters[0].get_value_opt(m)) for m in machs],
                "cld_omega": [float(fins.roll_parameters[1].get_value_opt(m)) for m in machs],
            })
out["fin_machs"] = machs

# scipy.optimize.fsolve (MINPACK hybrd)
fsolve_problems = {
    "cosx": (lambda x: [math.cos(x[0]) - x[0]], [1.0]),
    "cubic": (lambda x: [x[0] ** 3 - 2.0], [1.0]),
    "sys2": (lambda x: [x[0] + 0.5 * (x[0] - x[1]) ** 3 - 1.0, 0.5 * (x[1] - x[0]) ** 3 + x[1]], [0.0, 0.0]),
    "sys3": (lambda x: [x[0] ** 2 + x[1] ** 2 + x[2] ** 2 - 3.0, x[0] * x[1] - x[2],
                        math.sin(x[0]) + x[2] - 1.0], [0.5, 1.5, 0.3]),
}
out["fsolve"] = {}
for name, (fun, x0) in fsolve_problems.items():
    x, info, ier, _ = fsolve(fun, x0, full_output=True)
    out["fsolve"][name] = {"x": x.tolist(), "ier": int(ier)}

os.makedirs("tests/data", exist_ok=True)
with open("tests/data/golden.json", "w") as fh:
    json.dump(out, fh)
print("wrote tests/data/golden.json:", {k: len(v) if isinstance(v, list) else "" for k, v in out.items()})
