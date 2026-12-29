//! Build and fly a Calisto-like rocket directly from Rust (no JSON).
//! Same rocket as `scenarios/calisto_solid.json`.
//!
//! Run: cargo run --release --example quickstart

use rust_flight::aero::SurfaceConfig;
use rust_flight::environment::{Environment, EnvironmentConfig};
use rust_flight::flight::{Flight, FlightConfig};
use rust_flight::function::Interp;
use rust_flight::motor::{Motor, MotorConfig, MotorKind, ThrustSource};
use rust_flight::ode::Method;
use rust_flight::rocket::{DragSource, Parachute, Rocket, RocketConfig, Trigger};

fn main() {
    // Environment: ISA standard atmosphere, Somigliana gravity (the defaults).
    let env = Environment::new(&EnvironmentConfig {
        latitude: 32.990254,
        longitude: -106.974998,
        elevation: 1400.0,
        ..Default::default()
    });

    // SolidMotor: the grain-burn ODE is solved with the LSODA port here.
    let motor = Motor::new(&MotorConfig {
        thrust_source: ThrustSource::EngFile("data/Cesaroni_M1670.eng".into()),
        dry_mass: Some(1.815),
        dry_inertia: vec![0.125, 0.125, 0.002],
        nozzle_radius: 0.033,
        center_of_dry_mass_position: Some(0.317),
        nozzle_position: 0.0,
        burn_time: Some((0.0, 3.9)),
        interpolation: Interp::Linear,
        csys: 1.0, // nozzle_to_combustion_chamber
        reference_pressure: None,
        kind: MotorKind::Solid {
            grain_number: 5,
            grain_density: 1815.0,
            grain_outer_radius: 0.033,
            grain_initial_inner_radius: 0.015,
            grain_initial_height: 0.12,
            grain_separation: 0.005,
            grains_center_of_mass_position: 0.397,
            throat_radius: 0.011,
            only_radial_burn: false,
        },
    });

    let mut rocket = Rocket::new(
        &RocketConfig {
            radius: 0.0635,
            mass: 14.426,
            inertia: vec![6.321, 6.321, 0.034],
            power_off_drag: DragSource::CsvFile("data/powerOffDragCurve.csv".into()),
            power_on_drag: DragSource::CsvFile("data/powerOnDragCurve.csv".into()),
            center_of_mass_without_motor: 0.0,
            csys: 1.0, // tail_to_nose
        },
        motor,
        -1.255, // motor position
    );
    rocket.set_rail_buttons(0.0818, -0.618, 45.0);
    rocket.add_surface(&SurfaceConfig::NoseCone {
        length: 0.55829,
        kind: "vonKarman".into(),
        position: 1.278,
        base_radius: None,
        bluffness: None,
        power: None,
        name: "Nose Cone".into(),
    });
    rocket.add_surface(&SurfaceConfig::TrapezoidalFins {
        n: 4,
        root_chord: 0.12,
        tip_chord: 0.06,
        span: 0.11,
        position: -1.04956,
        cant_angle: 0.5,
        sweep_length: None,
        sweep_angle: None,
        radius: None,
        airfoil: None,
        name: "Fins".into(),
    });
    rocket.add_surface(&SurfaceConfig::Tail {
        top_radius: 0.0635,
        bottom_radius: 0.0435,
        length: 0.06,
        position: -1.194656,
        radius: None,
        name: "Tail".into(),
    });
    // name, cd_s, trigger, sampling_rate, lag, radius, height, porosity, drag_coefficient
    rocket.add_parachute(Parachute::new(
        "Main",
        10.0,
        Trigger::Height(800.0),
        105.0,
        1.5,
        None,
        None,
        0.0432,
        1.4,
    ));
    rocket.add_parachute(Parachute::new(
        "Drogue",
        1.0,
        Trigger::Apogee,
        105.0,
        1.5,
        None,
        None,
        0.0432,
        1.4,
    ));

    let flight = Flight::new(
        &rocket,
        &env,
        FlightConfig {
            rail_length: 5.2,
            inclination: 85.0,
            heading: 0.0,
            ode_solver: Method::LSODA, // RocketPy's default; also RK45, DOP853, RK23
            ..Default::default()
        },
    );

    println!(
        "static margin at t=0     {:.3} cal",
        rocket.static_margin.get(0.0)
    );
    println!(
        "out-of-rail velocity     {:.3} m/s",
        flight.out_of_rail_velocity()
    );
    println!(
        "apogee (ASL)             {:.2} m at t = {:.3} s",
        flight.apogee, flight.apogee_time
    );
    println!("max Mach number          {:.4}", flight.max_mach_number());
    println!(
        "impact point (x, y)      ({:.2}, {:.2}) m at t = {:.2} s",
        flight.x_impact, flight.y_impact, flight.t_final
    );
    for (t, i) in &flight.parachute_events {
        println!(
            "parachute {:<8}       deployed at t = {:.3} s",
            rocket.parachutes[*i].name, t
        );
    }
}
