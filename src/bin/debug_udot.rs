//! Debug helper: print u_dot_generalized intermediates at (t, u) from argv.
use rocketpy_rs::flight::Dynamics;
use rocketpy_rs::scenario;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let sc = scenario::load(&a[1]);
    let v: Vec<f64> = serde_json::from_str(&a[2]).unwrap();
    let (t, u) = (v[0], &v[1..]);
    let r = &sc.rocket;
    let c = &r.com_to_cdm_function;
    println!("total_mass {:?}", r.total_mass.get(t));
    println!("mdot {:?}", r.total_mass_flow_rate.get(t));
    println!("mddot {:?}", r.total_mass_flow_rate.differentiate_complex_step(t));
    println!("rcm {:?}", c.get(t));
    println!("rcm_dot {:?}", c.differentiate_complex_step(t));
    println!("rcm_ddot {:?}", c.differentiate(t, 1e-6, 2));
    println!("rcm(t+dx) {:?} rcm(t-dx) {:?}", c.get(t + 1e-6), c.get(t - 1e-6));
    println!("I {:?}", r.inertia_tensor_at(t).m);
    println!("Idot {:?}", r.inertia_tensor_derivative_at(t).m);
    let d = Dynamics { rocket: r, env: &sc.env, chute: Default::default() };
    println!("udot {:?}", d.u_dot_generalized(t, u, None));
}
