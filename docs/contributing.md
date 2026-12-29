# Contributing

Rust flight is a port, so “correct” has a precise meaning here: with the
default configuration, every integration step and every output must match
RocketPy 1.13.0 run with the no-FMA OpenBLAS kernel. Everything else — features,
performance, API, docs — is built around that invariant.

> The project was created with agentic AI. If your contribution was generated
> or substantially written by an AI agent, say so in the pull request and list
> the commands and tests you ran.

## 1. Development setup

Rust 1.89+ is required. Python is only needed for the reference harness.

```sh
git clone <repository-url> rust_flight
cd rust_flight

cargo build --release
cargo test --release

python -m venv .venv
.venv/bin/pip install -r verify/requirements.txt
```

The Python environment installs RocketPy 1.13.0, NumPy, SciPy, Matplotlib,
PyYAML and multiprocess. It is development-only and is not needed to fly
scenarios.

## 2. Checks that must pass

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

For changes that touch physics, solvers, scenarios or outputs, also run:

```sh
cargo build --release
.venv/bin/python verify/summary.py
```

`verify/summary.py` flies every `scenarios/*.json` with all four solvers and
compares against `reference/nofma/` and `reference/native/`. It writes
intermediate JSON to `out/`.

For timing changes:

```sh
.venv/bin/python verify/benchmark.py --markdown
.venv/bin/python verify/bench_montecarlo.py
```

For correction changes:

```sh
.venv/bin/python verify/corrections_effect.py --markdown
```

## 3. Add a scenario

1. Copy a similar file in `scenarios/` and change the inputs.
2. Keep the name stable: the reference files are named
   `<scenario>__<SOLVER>.json`.
3. Generate all four no-FMA references:

   ```sh
   for solver in LSODA RK45 DOP853 RK23; do
     OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/run_rocketpy.py \
       scenarios/my_case.json "$solver" "reference/nofma/my_case__${solver}.json"
   done
   ```

   Optionally generate `reference/native/` the same way without
   `OPENBLAS_CORETYPE`.
4. Run `verify/summary.py`; the new scenario must be bit-identical for the
   no-FMA reference.
5. Document what the scenario exercises in `docs/verification.md` and, if it is
   user-facing, in `docs/scenarios.md`.

Use the shared data in `data/` where possible. Do not add large one-off files
without a reason.

## 4. Add a golden test or regenerate golden data

Golden data pins exact values of numerical building blocks:

```sh
OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/make_golden.py
OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/make_tank_golden.py
```

This rewrites `tests/data/golden.json` and `tests/data/tank_golden.json`. Review
the diff: a change in these files is a change in the reference behaviour, not
just a test update. Regenerate only with the correct RocketPy/SciPy versions and
the no-FMA kernel.

## 5. Implement a ported feature

1. Read the RocketPy 1.13.0 source and note defaults, argument order and edge
   cases. Do not simplify formulas.
2. Add the Rust types and functions in the module that mirrors RocketPy.
3. Wire the feature into `src/scenario.rs` if it has a data representation.
4. Add a scenario that exercises it and a reference as described above.
5. Add focused unit tests (for arithmetic) and let the scenario comparison cover
   the integration.
6. Update `docs/features.md` and `docs/status.md`.

If a feature cannot be reproduced bit-exactly, stop and document why rather
than silently approximating it. The project prefers an explicit limitation over
a result that looks right but diverges from RocketPy.

## 6. Code style

- Run `cargo fmt` before committing. The repository uses default rustfmt.
- `cargo clippy --all-targets -- -D warnings` must be clean. Existing
  `#[expect(...)]` attributes explain deliberate deviations; do not add blanket
  allows.
- Keep numerical code close to the Python/C original, including naming where it
  helps a reviewer compare the two.
- Comments should explain *why* an operation order or a shortcut is safe, not
  restate the code.
- Prefer typed configuration structs and `serde` values at the boundary; keep
  `f64` arithmetic in the core.

## 7. Documentation

| Change | Update |
|---|---|
| User-visible workflow, CLI, options | `README.md`, `docs/user-guide.md` |
| Scenario keys, units, examples | `docs/scenarios.md` |
| Feature coverage or limitation | `docs/features.md`, `docs/status.md` |
| Verification result, benchmark | `docs/verification.md` |
| Reproduced RocketPy bug / correction | `docs/known-rocketpy-bugs.md` |
| Module boundaries or invariants | `docs/architecture.md` |
| Agent workflow / guardrails | `AGENT.md` |

Check links after moving files. Documentation claims about exactness must name
the comparison command and the reference set (`reference/nofma`).

## 8. Pull request checklist

- [ ] `cargo fmt --check` passes.
- [ ] `cargo clippy --all-targets -- -D warnings` passes.
- [ ] `cargo test --release` passes.
- [ ] `verify/summary.py` passes for changed scenarios (no-FMA references).
- [ ] New or changed scenario has all four solver references, if applicable.
- [ ] Golden data was regenerated only if intended and reviewed.
- [ ] Docs and examples use `rust_flight`, not the old names.
- [ ] The calculation disclaimer is still present in `README.md`.
- [ ] AI involvement and the tests run are stated in the PR description.

## 9. License

By contributing, you agree that your contribution is licensed under the MIT
License (see [LICENSE](../LICENSE)). Vendored reference sources under
`third_party/` retain their original licenses; see [NOTICE](../NOTICE).
