"""Generate exact expected values for the Rust golden tests (tests/golden.rs).

Run from the project root with the no-FMA OpenBLAS kernel:
    OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/make_golden.py

Inputs are built from libm `sin` with a fixed formula that tests/golden.rs
reproduces, so only the outputs are stored (tests/data/golden.json).
"""

import json
import math
import os

import numpy as np
from scipy.integrate import LSODA
from scipy.linalg import lapack
from rocketpy import Function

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

os.makedirs("tests/data", exist_ok=True)
with open("tests/data/golden.json", "w") as fh:
    json.dump(out, fh)
print("wrote tests/data/golden.json:", {k: len(v) if isinstance(v, list) else "" for k, v in out.items()})
