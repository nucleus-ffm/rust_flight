use rocketpy_rs::complex::C;
use rocketpy_rs::scenario;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let sc = scenario::load(&a[1]);
    let t: f64 = a[2].parse().unwrap();
    let r = &sc.rocket;
    let z = C::new(t, 1e-200);
    let x = r.center_of_propellant_position.subs(r.center_of_dry_mass_position).muls(r.csys).rmuls(-1.0);
    let (av, pv, qv) = (x.get_c(z), r.motor.propellant_mass.get_c(z), r.total_mass.get_c(z));
    println!("A {:?}\npm {:?}\ntm {:?}\nA*pm {:?}\n(A*pm)/tm {:?}", av, pv, qv, av * pv, (av * pv) / qv);
    println!("full {:?}", r.com_to_cdm_function.get_c(z));
}
