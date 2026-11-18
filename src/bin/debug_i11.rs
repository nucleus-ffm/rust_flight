use rocketpy_rs::scenario;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let m = rocketpy_rs::motor::Motor::new(&scenario::motor_config(&v["motor"]));
    let t: f64 = a[2].parse().unwrap();
    println!("propellant_I_11 {:?}", m.propellant_i[0].get(t));
    println!("propellant_mass {:?}", m.propellant_mass.get(t));
    println!("center_of_propellant_mass {:?}", m.center_of_propellant_mass.get(t));
    println!("center_of_mass {:?}", m.center_of_mass.get(t));
    println!("I_11 {:?}", m.inertia[0].get(t));
    println!("total_mass {:?}", m.total_mass.get(t));
    let pt = m.center_of_propellant_mass.get(t) - m.center_of_mass.get(t);
    println!("prop_to_cm {:?} sq {:?}", pt, pt.powf(2.0));
}
