# RocketPy 1.13.0 issues reproduced by this port

`rust_flight` targets bit-for-bit agreement with RocketPy, so it deliberately
reproduces the behaviour below. All items were found by reading the RocketPy source
during the port. None has been reported upstream or confirmed with a dedicated
reproduction script yet.

Severity: **high** = affects results of normal use, **medium** = affects results in
specific configurations, **low** = cosmetic or edge case.

## Likely bugs

### 1. Legacy `solid_propulsion` equations ignore angular velocity (high, when used)
- **Where:** `Flight.u_dot` (`rocketpy/simulation/flight.py`); Rust: `Dynamics::u_dot` in `src/flight.rs`.
- **What:** right after unpacking `omega1, omega2, omega3` from the state, the code does
  `omega1, omega2, omega3 = 0, 0, 0`.
- **Effect:** gyroscopic coupling, jet damping, the angular-velocity contribution to
  component velocities and the fin roll damping always see zero rotation. Only affects
  `equations_of_motion="solid_propulsion"`; the default `"standard"` path is unaffected.
- **Correction:** `solid_propulsion_omega`

### 2. `r_CM_ddot` is a noisy finite-difference second derivative (medium)
- **Where:** `Flight.u_dot_generalized`:
  `r_CM_ddot = Vector([0, 0, r_CM_z.differentiate(t, order=2)])` with default `dx=1e-6`;
  Rust: `u_dot_generalized` in `src/flight.rs`.
- **What:** for callable Functions (e.g. GenericMotor CoM offset) this is
  `(f(t+dx) - 2 f(t) + f(t-dx)) / dx²`, which amplifies 1-ulp rounding by ~1e12.
- **Effect:** ~1e-5 m/s² of numerical noise in the acceleration; results depend on the
  BLAS kernel/CPU. Observed: RocketPy's own apogee changes by up to 3 cm (3e-5 relative)
  between OpenBLAS Haswell and Prescott kernels on the same machine.
- **Fix idea:** analytic second derivative for array Functions, or a complex-step
  derivative of `r_CM_dot` (RocketPy already uses complex step for the first derivative).
- **Correction:** `smooth_r_cm_ddot`

### 3. Arbitrary offset in the rail-exit root finding (medium)
- **Where:** `Flight.__handle_out_of_rail_event`: `a += 1e-5  # TODO: why??`;
  Rust: `Flight::handle_out_of_rail` in `src/flight.rs`.
- **What:** a constant is added to the cubic coefficient of the Hermite polynomial before
  solving for the rail-exit time.
- **Effect:** biases the rail-exit time/state, increasingly with larger steps. This likely
  contributes to the solver-dependent rail-exit velocity (26.21 m/s LSODA/RK45 vs
  26.27 m/s DOP853 for the Calisto example).
- **Correction:** `rail_exit_offset`

## Inconsistencies and order-dependent behaviour

### 4. ISA atmosphere uses a placeholder Earth radius (low)
- **Where:** `Environment.__init__` sets `standard_atmosphere` (caching `pressure_ISA` /
  `temperature_ISA`, both funcified) before `__initialize_earth_geometry` computes the
  datum/latitude radius; Rust: `Environment::new` in `src/environment.rs`.
- **Effect:** the ISA geopotential↔geometric conversion always uses 6.3781e6 m instead of
  the site radius. The same cached functions are reused by `custom_atmosphere` when
  pressure/temperature are omitted.
- **Correction:** `isa_site_radius`

### 5. `add_cm_eccentricity` does not update surface CP positions (medium)
- **Where:** `Rocket.add_cm_eccentricity` / `__evaluate_single_surface_cp_to_cdm`;
  Rust: `Rocket::add_cm_eccentricity` in `src/rocket.rs`.
- **What:** `surfaces_cp_to_cdm` uses `cm_eccentricity_x/y`, but is only recomputed when
  surfaces or the motor are added.
- **Effect:** results depend on call order: eccentricity set after adding surfaces is
  ignored for the surfaces' CP positions (cp/thrust eccentricities still apply).
- **Correction:** `cm_eccentricity_cp`

### 6. `clip_thrust` does not update `burn_time` (low)
- **Where:** `Motor.__init__` → `Motor.clip_thrust`; Rust: `clip_thrust` in `src/motor.rs`.
- **What:** if the requested `burn_time` exceeds the thrust data range, the curve is
  clipped to the data range (with a warning), but `burn_out_time` keeps the requested value.
- **Effect:** `burn_out_time` can lie beyond the thrust data. Power-on drag and other
  burn-time checks then run past the end of the curve.
- **Correction:** `clip_burn_time`

### 7. Zero treated as "not provided" (low)
- **Where:** `GenericMotor.__init__`:
  `center_of_dry_mass_position if center_of_dry_mass_position else chamber_position`;
  `Parachute.__resolve_height`: `height or radius`.
  Rust: `Motor::new` (`src/motor.rs`), `Parachute::new` (`src/rocket.rs`).
- **Effect:** an explicit `center_of_dry_mass_position=0` is replaced by
  `chamber_position`; `height=0` is replaced by the radius.
- **Correction:** `explicit_zero` (GenericMotor `center_of_dry_mass_position=0` only; a parachute `height=0` keeps
  RocketPy's meaning "same as the radius")

## Minor

### 8. Apogee located by linear interpolation of `vz` (low)
- **Where:** `Flight.__handle_apogee_event` (`find_root_linear_interpolation`, plus
  `# TODO: negative vz doesn't really mean apogee`); Rust: `Flight::handle_apogee`.
- **Effect:** apogee time is approximate between steps (the state is then taken from dense
  output, so altitude error is small).
- **Correction:** `apogee_root`

### 9. Node parachute triggers evaluated twice (low)
- **Where:** `Flight.__simulate` runs an inline parachute loop over `node.parachutes` and
  then `__check_and_handle_parachute_triggers` over the same list (relevant with
  `time_overshoot=False`).
- **Effect:** duplicate entries in the parachute pressure-signal history; the second pass
  finds the parachute already removed. A user trigger function is therefore called twice
  per node (visible if it has side effects, e.g. counters or logging). The Rust port
  evaluates once; its `Trigger::custom` closures are `Fn`, so the outcome is the same.

### 10. Rail phase always uses power-on drag (low)
- **Where:** `Flight.udot_rail1` uses `power_on_drag_7d` unconditionally; Rust:
  `Dynamics::udot_rail1`.
- **Effect:** wrong drag curve only if the motor burns out before the rocket leaves the rail.
- **Correction:** `rail_power_off_drag`

### 11. Bluffness "too small" check is case-sensitive (low)
- **Where:** `NoseCone.evaluate_nose_shape` checks `self.kind == "elliptical"` with the raw
  string, while the shape itself is chosen from the normalized kind (spaces removed,
  lowercase); Rust: `aero::bluff_nose_length`.
- **Effect:** for `kind="Elliptical"`, a bluffness too small to touch the curve is not caught,
  and fsolve runs on a tangency problem without a solution.
- **Correction:** `bluffness_kind_case`

### 12. FreeFormFins mix two spanwise station formulas (low)
- **Where:** `_FreeFormGeometry.evaluate_geometrical_parameters` places stations at
  `i * span / 39` when sweeping the outline but at `i * dy` (`dy = span / 39`) when
  integrating; Rust: `aero::free_form_geometry`.
- **Effect:** the two can differ by 1 ulp. Harmless numerically, but any port has to keep both.

### 13. Liquid/hybrid motors cache `propellant_initial_mass` while tanks are being added (high, for hybrids)
- **Where:** `HybridMotor.add_tank` computes `self.total_mass_flow_rate`, which evaluates the
  `cached_property` `propellant_initial_mass` (and the LiquidMotor's) with the tanks attached
  *so far*. `reset_funcified_methods` only clears Function caches, not `cached_property`
  values, so later tanks are never counted. Rust: `MotorKind::Hybrid` /
  `initial_mass_tank_count` in `src/motor.rs`.
- **Effect:** with an oxidizer tank and a pressurant tank (the common layout), the
  pressurant's gas mass is missing from the initial propellant mass. That mass sets the
  average exhaust velocity, hence the total mass flow rate and the grain mass flow
  (`total - liquid`). In the tudsat-rocket hybrid scripts the apogee changes by 6–31 m
  (0.2–1 %) when corrected; in a test case the solid grain burned out after 2.4 s of a 6 s
  burn. A pure LiquidMotor is only affected if `propellant_initial_mass` is accessed between
  `add_tank` calls.
- **Correction:** `tank_initial_mass` (count every tank).

### 14. Parachutes can deploy on the launch rail (high, when it happens)
- **Where:** `Flight.__simulate` / `__check_overshootable_parachute_triggers` evaluate
  parachute triggers on the dense-output state at the parachute sampling times, also during
  the rail phase. Rust: `Flight::process_overshootable_nodes`.
- **What:** if the thrust ramps up slowly from 0 N, the integrator takes a long first step
  across the moment thrust exceeds weight; RK45's interpolating polynomial then undershoots
  to a slightly negative vertical velocity (-3e-4 m/s in the example) at a sampling time,
  so "apogee" (vz < 0) and height triggers (h < trigger and vz < 0) fire on the rail.
- **Effect:** both parachutes deploy at t = 0.02 s; the "flight" reaches 66 m instead of
  3100 m (synthetic hybrid motor with a thrust curve starting at 0 N, RK45).
- **Correction:** `no_parachutes_on_rail`.

### 15. Drag curves cannot be given as `pathlib.Path` (low)
- **Where:** `Rocket.__process_drag_input` accepts `str` paths only; thrust curves and
  airfoils accept `Path` objects.
- **Effect:** `TypeError: Invalid input for Drag Coefficient with Power Off` (the
  tudsat-rocket Hyacinth scripts fail with RocketPy 1.13 for this reason;
  `verify/run_real_world.py` wraps the paths in `str()`).

## Notes
- Items 13, 14 and 1–3 are the strongest candidates for upstream reports. Minimal
  reproduction scripts are still to be written.
- Every item with a **Correction** flag can be fixed in rust_flight
  (`rust_flight::corrections`, scenario key `corrections = "all"` or per flag); the default
  keeps RocketPy's behaviour. `verify/corrections_effect.py` measures the effect of each flag.
- Not a RocketPy bug but relevant: RocketPy results are only reproducible to ~1e-4–1e-3
  across CPUs/BLAS builds (see item 2 and verification.md). Exact comparisons in `verify/` therefore use
  `OPENBLAS_CORETYPE=Prescott`.
