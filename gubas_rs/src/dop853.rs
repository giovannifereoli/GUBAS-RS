//! DOP853: explicit Runge–Kutta 8(5,3) of Dormand & Prince with the
//! 7th-order dense output of Hairer, Nørsett & Wanner (1993, Sec. II.10).
//!
//! The integrator behind the "output at chosen times" API
//! ([`crate::stm::solve_at_times`] and the Python `propagate` methods): it
//! takes the steps its error control allows and evaluates the dense output at
//! each requested time, so closely spaced outputs (measurement epochs) cost
//! three extra right-hand sides per step instead of one forced step each.
//! The step logic follows `scipy.integrate.DOP853`, so results agree with
//! `solve_ivp(method="DOP853")` to within the tolerances.

use crate::integrators::{Rk87Options, Rk87Stats};

mod coef {
    // Generated from scipy.integrate._ivp.dop853_coefficients (BSD-3-Clause),
    // which transcribes Hairer's DOP853 (Hairer, Nørsett & Wanner 1993).
    pub(crate) const C: [f64; 16] = [0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274, 0.2816496580927726, 0.3333333333333333, 0.25, 0.3076923076923077, 0.6512820512820513, 0.6, 0.8571428571428571, 1.0, 1.0, 0.1, 0.2, 0.7777777777777778];
    pub(crate) const A: [[f64; 16]; 16] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.05260015195876773, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0197250569845379, 0.0591751709536137, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.02958758547680685, 0.0, 0.08876275643042054, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.2413651341592667, 0.0, -0.8845494793282861, 0.924834003261792, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.037037037037037035, 0.0, 0.0, 0.17082860872947386, 0.12546768756682242, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.037109375, 0.0, 0.0, 0.17025221101954405, 0.06021653898045596, -0.017578125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.03709200011850479, 0.0, 0.0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.008273789163814023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.6241109587160757, 0.0, 0.0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894, -43.48988418106996, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.47766253643826434, 0.0, 0.0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423, -33.28821096898486, -0.020331201708508627, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.9371424300859873, 0.0, 0.0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696, 22.739487099350505, 2.4936055526796523, -3.0467644718982196, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [2.273310147516538, 0.0, 0.0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996, -2.8589982771350235, -8.87285693353063, 12.360567175794303, 0.6433927460157636, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.054293734116568765, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259, 0.0, 0.0, 0.0, 0.0],
        [0.056167502283047954, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25350021021662483, -0.2462390374708025, -0.12419142326381637, 0.15329179827876568, 0.00820105229563469, 0.007567897660545699, -0.008298, 0.0, 0.0, 0.0],
        [0.03183464816350214, 0.0, 0.0, 0.0, 0.0, 0.028300909672366776, 0.053541988307438566, -0.05492374857139099, 0.0, 0.0, -0.00010834732869724932, 0.0003825710908356584, -0.00034046500868740456, 0.1413124436746325, 0.0, 0.0],
        [-0.42889630158379194, 0.0, 0.0, 0.0, 0.0, -4.697621415361164, 7.683421196062599, 4.06898981839711, 0.3567271874552811, 0.0, 0.0, 0.0, -0.0013990241651590145, 2.9475147891527724, -9.15095847217987, 0.0],
    ];
    pub(crate) const B: [f64; 12] = [0.054293734116568765, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259];
    pub(crate) const E3: [f64; 13] = [-0.18980075407240762, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, -0.4226823213237919, -0.1521609496625161, 0.20136540080403034, 0.02265179219836082, 0.0];
    pub(crate) const E5: [f64; 13] = [0.01312004499419488, 0.0, 0.0, 0.0, 0.0, -1.2251564463762044, -0.4957589496572502, 1.6643771824549864, -0.35032884874997366, 0.3341791187130175, 0.08192320648511571, -0.022355307863886294, 0.0];
    pub(crate) const D: [[f64; 16]; 4] = [
        [-8.428938276109013, 0.0, 0.0, 0.0, 0.0, 0.5667149535193777, -3.0689499459498917, 2.38466765651207, 2.117034582445028, -0.871391583777973, 2.2404374302607883, 0.6315787787694688, -0.08899033645133331, 18.148505520854727, -9.194632392478356, -4.436036387594894],
        [10.427508642579134, 0.0, 0.0, 0.0, 0.0, 242.28349177525817, 165.20045171727028, -374.5467547226902, -22.113666853125306, 7.733432668472264, -30.674084731089398, -9.332130526430229, 15.697238121770845, -31.139403219565178, -9.35292435884448, 35.81684148639408],
        [19.985053242002433, 0.0, 0.0, 0.0, 0.0, -387.0373087493518, -189.17813819516758, 527.8081592054236, -11.57390253995963, 6.8812326946963, -1.0006050966910838, 0.7777137798053443, -2.778205752353508, -60.19669523126412, 84.32040550667716, 11.99229113618279],
        [-25.69393346270375, 0.0, 0.0, 0.0, 0.0, -154.18974869023643, -231.5293791760455, 357.6391179106141, 93.40532418362432, -37.45832313645163, 104.0996495089623, 29.8402934266605, -43.53345659001114, 96.32455395918828, -39.17726167561544, -149.72683625798564],
    ];
}
use coef::{A, B, C, D, E3, E5};

const N_STAGES: usize = 12;
const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;
const ERROR_EXPONENT: f64 = -1.0 / 8.0;

/// Integrate y' = f(t, y) from `t0`, calling `on_output(i, y)` with the
/// solution at each `outputs[i]` (monotonic in one direction, beyond `t0`).
///
/// Only the first `err_dim` components set the step (an STM rides along).
/// The error norm is the RMS of `err / (atol + rtol·max(|y|, |y_new|))`.
pub fn dop853_solve<F, O>(
    mut f: F, t0: f64, y0: &[f64], outputs: &[f64], err_dim: usize,
    opts: &Rk87Options, mut on_output: O,
) -> Result<Rk87Stats, String>
where
    F: FnMut(f64, &[f64], &mut [f64]),
    O: FnMut(usize, &[f64]),
{
    let mut stats = Rk87Stats::default();
    let Some(&tf) = outputs.last() else { return Ok(stats) };
    if !(opts.rtol >= 0.0 && opts.atol >= 0.0 && opts.rtol + opts.atol > 0.0) {
        return Err(format!("tolerances must be non-negative and not both zero (rtol {}, atol {})", opts.rtol, opts.atol));
    }
    if !t0.is_finite() || outputs.iter().any(|t| !t.is_finite()) {
        return Err("times must be finite".into());
    }
    let n = y0.len();
    let m = err_dim.min(n).max(1);
    let dir = if tf >= t0 { 1.0 } else { -1.0 };
    if outputs.windows(2).any(|w| (w[1] - w[0]) * dir < 0.0) || (outputs[0] - t0) * dir < 0.0 {
        return Err("output times must be monotonic and not before the start".into());
    }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut fy = vec![0.0; n];
    f(t, &y, &mut fy);
    stats.rhs_evals += 1;

    // Outputs at the start time itself.
    let mut next = 0;
    while next < outputs.len() && outputs[next] == t0 { on_output(next, &y); next += 1; }
    if next == outputs.len() { return Ok(stats); }

    let rms = |v: &dyn Fn(usize) -> f64| ((0..m).map(|i| v(i) * v(i)).sum::<f64>() / m as f64).sqrt();
    let mut h_abs = {
        // Hairer's starting step (scipy `select_initial_step`).
        let span = (tf - t0).abs();
        let scale: Vec<f64> = (0..m).map(|i| opts.atol + opts.rtol * y[i].abs()).collect();
        let d0 = rms(&|i| y[i] / scale[i]);
        let d1 = rms(&|i| fy[i] / scale[i]);
        let h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 }.min(span);
        let y1: Vec<f64> = (0..n).map(|i| y[i] + h0 * dir * fy[i]).collect();
        let mut f1 = vec![0.0; n];
        f(t + h0 * dir, &y1, &mut f1);
        stats.rhs_evals += 1;
        let d2 = rms(&|i| (f1[i] - fy[i]) / scale[i]) / h0;
        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 { (h0 * 1e-3).max(1e-6) }
                 else { (0.01 / d1.max(d2)).powf(1.0 / 8.0) };
        (100.0 * h0).min(h1).min(span)
    };

    let mut k = vec![vec![0.0; n]; 16];
    let mut ys = vec![0.0; n];
    let mut y_new = vec![0.0; n];
    let mut f_new = vec![0.0; n];
    let mut dense: Vec<Vec<f64>> = vec![vec![0.0; n]; 7];

    while (tf - t) * dir > 0.0 {
        let min_step = 10.0 * (next_after(t, dir) - t).abs();
        h_abs = h_abs.min(opts.hmax).max(min_step);
        let mut rejected = false;
        let (t_new, h) = loop {
            if stats.accepted + stats.rejected >= opts.max_steps {
                return Err(format!("dop853: {} steps reached at t = {t}", opts.max_steps));
            }
            if h_abs < min_step {
                return Err(format!("dop853: step size underflow at t = {t}"));
            }
            let mut t_new = t + h_abs * dir;
            if (t_new - tf) * dir > 0.0 { t_new = tf; }
            let h = t_new - t;
            h_abs = h.abs();

            k[0].copy_from_slice(&fy);
            for s in 1..N_STAGES {
                ys.copy_from_slice(&y);
                for j in 0..s {
                    let a = A[s][j];
                    if a != 0.0 { for q in 0..n { ys[q] += h * a * k[j][q]; } }
                }
                f(t + C[s] * h, &ys, &mut k[s]);
            }
            y_new.copy_from_slice(&y);
            for j in 0..N_STAGES {
                let b = B[j];
                if b != 0.0 { for q in 0..n { y_new[q] += h * b * k[j][q]; } }
            }
            f(t_new, &y_new, &mut f_new);
            k[N_STAGES].copy_from_slice(&f_new);
            stats.rhs_evals += N_STAGES;

            let (mut e5, mut e3) = (0.0, 0.0);
            for q in 0..m {
                let sc = opts.atol + opts.rtol * y[q].abs().max(y_new[q].abs());
                let (mut a5, mut a3) = (0.0, 0.0);
                for j in 0..=N_STAGES { a5 += E5[j] * k[j][q]; a3 += E3[j] * k[j][q]; }
                e5 += (a5 / sc).powi(2);
                e3 += (a3 / sc).powi(2);
            }
            let err = if e5 == 0.0 && e3 == 0.0 { 0.0 } else { h.abs() * e5 / ((e5 + 0.01 * e3) * m as f64).sqrt() };
            if !err.is_finite() {
                return Err(format!("dop853: non-finite state or error estimate at t = {t}"));
            }
            if err < 1.0 {
                let mut factor = if err == 0.0 { MAX_FACTOR } else { MAX_FACTOR.min(SAFETY * err.powf(ERROR_EXPONENT)) };
                if rejected { factor = factor.min(1.0); }
                h_abs *= factor;
                stats.accepted += 1;
                break (t_new, h);
            }
            h_abs *= MIN_FACTOR.max(SAFETY * err.powf(ERROR_EXPONENT));
            rejected = true;
            stats.rejected += 1;
        };

        // Dense output for the requested times inside (t, t_new].
        let mut have_dense = false;
        while next < outputs.len() && (outputs[next] - t_new) * dir <= 0.0 {
            if outputs[next] == t_new {
                on_output(next, &y_new);
            } else {
                if !have_dense {
                    for s in N_STAGES + 1..16 {
                        ys.copy_from_slice(&y);
                        for j in 0..s {
                            let a = A[s][j];
                            if a != 0.0 { for q in 0..n { ys[q] += h * a * k[j][q]; } }
                        }
                        f(t + C[s] * h, &ys, &mut k[s]);
                    }
                    stats.rhs_evals += 3;
                    for q in 0..n {
                        let dy = y_new[q] - y[q];
                        dense[0][q] = dy;
                        dense[1][q] = h * fy[q] - dy;
                        dense[2][q] = 2.0 * dy - h * (f_new[q] + fy[q]);
                        for r in 0..4 {
                            let mut acc = 0.0;
                            for j in 0..16 { acc += D[r][j] * k[j][q]; }
                            dense[3 + r][q] = h * acc;
                        }
                    }
                    have_dense = true;
                }
                let x = (outputs[next] - t) / h;
                for q in 0..n {
                    let mut v = 0.0;
                    for (i, fi) in dense.iter().rev().enumerate() {
                        v += fi[q];
                        v *= if i % 2 == 0 { x } else { 1.0 - x };
                    }
                    ys[q] = y[q] + v;
                }
                on_output(next, &ys);
            }
            next += 1;
        }

        t = t_new;
        std::mem::swap(&mut y, &mut y_new);
        std::mem::swap(&mut fy, &mut f_new);
    }
    Ok(stats)
}

/// The next representable f64 after `t` in direction `dir` (±1).
fn next_after(t: f64, dir: f64) -> f64 {
    if t == 0.0 { return dir * f64::from_bits(1); }
    let bits = t.to_bits();
    let up = (t > 0.0) == (dir > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_oscillator_dense_output() {
        let f = |_t: f64, y: &[f64], dy: &mut [f64]| { dy[0] = y[1]; dy[1] = -y[0]; };
        let opts = Rk87Options { rtol: 1e-12, atol: 1e-12, ..Default::default() };
        for dir in [1.0, -1.0] {
            let outputs: Vec<f64> = (0..=200).map(|i| dir * 0.05 * i as f64).collect();
            let mut got = vec![f64::NAN; outputs.len()];
            let stats = dop853_solve(f, 0.0, &[1.0, 0.0], &outputs, 2, &opts, |i, y| got[i] = y[0]).unwrap();
            assert!(stats.accepted < 200, "dense output should not force steps: {stats:?}");
            for (t, g) in outputs.iter().zip(&got) {
                assert!((g - t.cos()).abs() < 2e-10, "t = {t}: {g} vs {}", t.cos());
            }
        }
    }

    #[test]
    fn matches_scipy_step_count_order_of_magnitude() {
        // Kepler orbit, e = 0.5, one period: DOP853 at 1e-10 takes O(100) steps.
        let f = |_t: f64, y: &[f64], dy: &mut [f64]| {
            let r3 = (y[0] * y[0] + y[1] * y[1]).powf(1.5);
            dy[0] = y[2]; dy[1] = y[3]; dy[2] = -y[0] / r3; dy[3] = -y[1] / r3;
        };
        let e: f64 = 0.5;
        let y0 = [1.0 - e, 0.0, 0.0, ((1.0 + e) / (1.0 - e)).sqrt()];
        let period = 2.0 * std::f64::consts::PI;
        let opts = Rk87Options { rtol: 1e-10, atol: 1e-10, ..Default::default() };
        let mut end = [0.0; 4];
        let stats = dop853_solve(f, 0.0, &y0, &[period], 4, &opts, |_, y| end.copy_from_slice(y)).unwrap();
        assert!((end[0] - y0[0]).abs() < 1e-7 && end[1].abs() < 1e-7, "{end:?}");
        assert!(stats.accepted > 20 && stats.accepted < 400, "{stats:?}");
    }
}
