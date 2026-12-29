//! Tanks, liquid and hybrid motors against RocketPy (bit-exact).
//! Expected values: `verify/make_tank_golden.py` (cases in tests/data/tank_cases.json).

use rust_flight::function::{Extrap, Function, Interp};
use rust_flight::scenario::tank_config;
use rust_flight::tank::Tank;
use serde_json::Value;

fn load(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(format!("tests/data/{name}")).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn interp_name(i: Interp) -> &'static str {
    match i {
        Interp::Linear => "linear",
        Interp::Spline => "spline",
        Interp::Akima => "akima",
        Interp::Pchip => "pchip",
        Interp::Polynomial => "polynomial",
    }
}

fn extrap_name(e: Extrap) -> &'static str {
    match e {
        Extrap::Constant => "constant",
        Extrap::Natural => "natural",
        Extrap::Zero => "zero",
    }
}

/// Compare a Function with a dumped RocketPy Function; returns error text.
pub fn check(tag: &str, f: &Function, want: &Value, sample_t: &[f64]) -> Option<String> {
    let kind = want["kind"].as_str().unwrap();
    match (kind, f) {
        ("array", Function::Array(a)) => {
            let (wi, we) = (
                want["interp"].as_str().unwrap(),
                want["extrap"].as_str().unwrap(),
            );
            if interp_name(a.interp) != wi || extrap_name(a.extrap) != we {
                return Some(format!(
                    "{tag}: interp/extrap {}/{} vs {wi}/{we}",
                    interp_name(a.interp),
                    extrap_name(a.extrap)
                ));
            }
            for (name, got, exp) in [
                ("x", &a.x, floats(&want["x"])),
                ("y", &a.y, floats(&want["y"])),
            ] {
                if got.len() != exp.len() {
                    return Some(format!(
                        "{tag}: {name} length {} vs {}",
                        got.len(),
                        exp.len()
                    ));
                }
                for (i, (g, e)) in got.iter().zip(&exp).enumerate() {
                    if g.to_bits() != e.to_bits() && !(g.is_nan() && e.is_nan()) {
                        return Some(format!(
                            "{tag}: {name}[{i}] {g:e} vs {e:e} (rel {:.1e})",
                            ((g - e) / e).abs()
                        ));
                    }
                }
            }
            None
        }
        ("scalar", Function::Scalar(v)) | ("number", Function::Scalar(v)) => {
            let e = want["value"].as_f64().unwrap();
            (v.to_bits() != e.to_bits()).then(|| format!("{tag}: {v:e} vs {e:e}"))
        }
        ("callable", _) | ("array", _) | ("scalar", _) => {
            if kind != "callable" {
                return Some(format!("{tag}: kind mismatch, RocketPy {kind}"));
            }
            for (i, (&t, e)) in sample_t.iter().zip(floats(&want["values"])).enumerate() {
                let g = f.get(t);
                if g.to_bits() != e.to_bits() && !(g.is_nan() && e.is_nan()) {
                    return Some(format!(
                        "{tag}: f({t})[{i}] {g:e} vs {e:e} (rel {:.1e})",
                        ((g - e) / e).abs()
                    ));
                }
            }
            None
        }
        _ => Some(format!("{tag}: unexpected kind {kind}")),
    }
}

#[test]
fn tanks_match_rocketpy() {
    let cases = load("tank_cases.json");
    let golden = load("tank_golden.json");
    let sample_t = floats(&golden["sample_t"]);
    let mut errors = vec![];
    for (name, spec) in cases["tanks"].as_object().unwrap() {
        let tank = Tank::new(&tank_config(spec));
        let want = &golden["tanks"][name];
        let g = &tank.geometry;
        for (field, f) in [
            ("radius", &g.radius),
            ("area", &g.area),
            ("volume", &g.volume),
            ("inverse_volume", &g.inverse_volume),
        ] {
            errors.extend(check(
                &format!("{name}.geometry.{field}"),
                f,
                &want["geometry"][field],
                &sample_t,
            ));
        }
        for (field, f) in [
            ("fluid_mass", &tank.fluid_mass),
            ("net_mass_flow_rate", &tank.net_mass_flow_rate),
            ("liquid_volume", &tank.liquid_volume),
            ("gas_volume", &tank.gas_volume),
            ("liquid_height", &tank.liquid_height),
            ("gas_height", &tank.gas_height),
            ("liquid_mass", &tank.liquid_mass),
            ("gas_mass", &tank.gas_mass),
            ("liquid_center_of_mass", &tank.liquid_center_of_mass),
            ("gas_center_of_mass", &tank.gas_center_of_mass),
            ("center_of_mass", &tank.center_of_mass),
            ("liquid_inertia", &tank.liquid_inertia),
            ("gas_inertia", &tank.gas_inertia),
            ("inertia", &tank.inertia),
        ] {
            errors.extend(check(
                &format!("{name}.{field}"),
                f,
                &want[field],
                &sample_t,
            ));
        }
    }
    assert!(
        errors.is_empty(),
        "{} mismatches:\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn liquid_and_hybrid_motors_match_rocketpy() {
    use rust_flight::motor::Motor;
    use rust_flight::scenario::motor_config;
    let cases = load("tank_cases.json");
    let golden = load("tank_golden.json");
    let sample_t = floats(&golden["sample_t"]);
    let mut errors = vec![];
    for (name, spec) in cases["motors"].as_object().unwrap() {
        // inline the referenced tank descriptions
        let mut spec = spec.clone();
        for t in spec["tanks"].as_array_mut().unwrap() {
            let key = t["tank"].as_str().unwrap().to_string();
            t["tank"] = cases["tanks"][&key].clone();
        }
        let m = Motor::new(&motor_config(&spec));
        let want = &golden["motors"][name];
        for (field, f) in [
            ("propellant_mass", &m.propellant_mass),
            ("total_mass_flow_rate", &m.total_mass_flow_rate),
            ("mass_flow_rate", &m.mass_flow_rate),
            ("center_of_propellant_mass", &m.center_of_propellant_mass),
            ("propellant_I_11", &m.propellant_i[0]),
            ("propellant_I_33", &m.propellant_i[2]),
            ("total_mass", &m.total_mass),
            ("center_of_mass", &m.center_of_mass),
            ("I_11", &m.inertia[0]),
            ("I_33", &m.inertia[2]),
        ] {
            errors.extend(check(
                &format!("{name}.{field}"),
                f,
                &want[field],
                &sample_t,
            ));
        }
        for (field, v) in [
            ("propellant_initial_mass", m.propellant_initial_mass),
            ("total_impulse", m.total_impulse),
        ] {
            let e = want[field].as_f64().unwrap();
            if v.to_bits() != e.to_bits() {
                errors.push(format!("{name}.{field}: {v:e} vs {e:e}"));
            }
        }
        if let Some(e) = want.get("grain_burn_out").and_then(Value::as_f64) {
            let v = m.grain_burn_out.unwrap();
            if v.to_bits() != e.to_bits() {
                errors.push(format!("{name}.grain_burn_out: {v:e} vs {e:e}"));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "{} mismatches:\n{}",
        errors.len(),
        errors.join("\n")
    );
}
