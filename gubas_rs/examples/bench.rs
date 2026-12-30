//! Timing and reference-value check for the hot paths.
//!
//! ```bash
//! python example/run_example.py      # writes example/run/ic_input.txt + inertia files
//! cd gubas_rs
//! cargo run --release --example bench -- ../example/run        # time
//! cargo run --release --example bench -- ../example/run dump   # also print values
//! ```
//!
//! Reads `ic_input.txt` and the inertia files it names from the given
//! directory (default `../example/run`), then times one right-hand side, one exact Jacobian, one
//! augmented Jacobian (degree-2 integrals of both bodies) and a two-hour
//! RK8(7) propagation of the state and the STM.

use std::path::Path;
use std::time::Instant;

use gubas_rs::dual::Dual;
use gubas_rs::dynamics::{augmented_ode, hou_ode};
use gubas_rs::integrators::Rk87Options;
use gubas_rs::stm::{jacobian_ad, jacobian_aug_ad, propagate_stm_rk87_ad, solve_augmented, solve_state, solve_stm};
use gubas_rs::stokes::inertia_indices;
use gubas_rs::types::{promote_params, Initialization, Params};

fn time<R>(label: &str, reps: usize, mut f: impl FnMut() -> R) -> R {
    let mut out = f();
    let start = Instant::now();
    for _ in 0..reps { out = f(); }
    let per = start.elapsed().as_secs_f64() / reps as f64;
    println!("{label:<34} {:>12.3} µs", per * 1e6);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or("../example/run"));
    let dump = args.get(2).map(String::as_str) == Some("dump");
    let ics = Initialization::read(dir).expect("ic_input.txt");
    let params = Params::load(dir, &ics).expect("inertia files");
    let pd = promote_params::<Dual>(&params);
    println!("order {}, x0 from {}", params.n, dir.display());

    let x0 = ics.x0;
    let f = time("hou_ode f64", 2000, || hou_ode(x0, 0.0, &params));
    let a = time("jacobian_ad (30 columns)", 100, || jacobian_ad(&x0, 0.0, &|x, t| hou_ode(x, t, &pd)));

    let idx = inertia_indices(2, 2);
    let theta: Vec<f64> = idx.iter().map(|&(i, j, k)| params.ta.get(i, j, k))
        .chain(idx.iter().map(|&(i, j, k)| params.tb.get(i, j, k))).collect();
    let aug = |z: &[Dual], t: f64| augmented_ode(z, t, &pd, &idx, &idx);
    let (_, b) = time("jacobian_aug_ad (deg 2, both)", 50, || jacobian_aug_ad(&x0, &theta, 0.0, &aug));

    let start = Instant::now();
    let (ts, xs, phis) = propagate_stm_rk87_ad(
        x0, 0.0, 7200.0, 1e-12, |x, t| hou_ode(x, t, &params), |x, t| hou_ode(x, t, &pd), 1);
    println!("{:<34} {:>12.3} s  ({} steps)", "STM 2 h, RK8(7) tol 1e-12", start.elapsed().as_secs_f64(), ts.len() - 1);

    let t_eval: Vec<f64> = (0..=120).map(|k| 60.0 * k as f64).collect();
    let opts = Rk87Options::default();
    let start = Instant::now();
    let (xs_only, st) = solve_state(x0, &t_eval, &opts, |x, t| hou_ode(x, t, &params)).unwrap();
    println!("{:<34} {:>12.3} s  ({} steps)", "state 2 h, 121 outputs", start.elapsed().as_secs_f64(), st.accepted);
    let start = Instant::now();
    let (_, phis2, st) = solve_stm(x0, &t_eval, &opts, |x, t| hou_ode(x, t, &pd)).unwrap();
    println!("{:<34} {:>12.3} s  ({} steps)", "STM 2 h, 121 outputs", start.elapsed().as_secs_f64(), st.accepted);
    let start = Instant::now();
    let (_, _, st) = solve_augmented(x0, &theta, &t_eval, &opts, &aug).unwrap();
    println!("{:<34} {:>12.3} s  ({} steps)", "aug STM (42) 2 h, 121 outputs", start.elapsed().as_secs_f64(), st.accepted);
    let dx = xs.last().unwrap().iter().zip(xs_only.last().unwrap()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let dphi = phis.last().unwrap().iter().flatten().zip(phis2.last().unwrap().iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!("final state: legacy vs t_eval max|Δx| = {dx:.2e}, max|ΔΦ| = {dphi:.2e}");

    if dump {
        let show = |name: &str, v: &[f64]| println!("{name} {}", v.iter().map(|u| format!("{u:.17e}")).collect::<Vec<_>>().join(" "));
        show("xdot", &f);
        show("A", &a.iter().flatten().copied().collect::<Vec<_>>());
        show("B", &b.iter().flatten().copied().collect::<Vec<_>>());
        show("xf", xs.last().unwrap());
        show("phif", &phis.last().unwrap().iter().flatten().copied().collect::<Vec<_>>());
        show("tf", &[*ts.last().unwrap(), ts.len() as f64]);
    }
}
