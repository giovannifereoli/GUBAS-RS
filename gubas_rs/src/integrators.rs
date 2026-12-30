//! Fixed-step RK4 / ABM, adaptive RK7(8), and LGVI integrators.
//!
//! Each integrator writes native-endian `f64` binary files:
//! - `output_t/t_out.bin`    — one `f64` per step (time)
//! - `output_x/x_out.bin`    — 30 `f64`s per step (state, row-major)
//!
//! RK4 and ABM also write perturber positions when the flyby / heliocentric
//! toggles are active (`output_h/` and `output_sun/`).
//!
//! | Function | Method | Step control | Notes |
//! |---|---|---|---|
//! | [`rk4_stack`] | Classical RK4 | fixed | 4 ODE evaluations/step |
//! | [`abm`] | Adams-Bashforth-Moulton 4th order | fixed | 3-step RK4 bootstrap |
//! | [`rk87`] | Prince-Dormand 8(7) | adaptive | mixed rtol/atol error control, see [`rk87_solve`] |
//! | [`lgvi_integ`] | Lie Group Variational Integrator | fixed | SO(3)-preserving |

use std::fs::{self, File};
use std::io::{BufWriter, Write};

use crate::dynamics::hou_ode;
use crate::lgvi::{hamiltonian_map, map_potential_partials_lgvi};
use crate::math3::{state_add_scaled, state_combine};
use crate::orbit::{kepler, kepler2cart};
use crate::types::Params;

// ── binary I/O helpers ────────────────────────────────────────────────────────

type Bw = BufWriter<File>;

#[inline]
fn wt(f: &mut Bw, t: f64) {
    f.write_all(&t.to_ne_bytes()).expect("write t");
}

#[inline]
fn wx(f: &mut Bw, x: &[f64; 30]) {
    for &v in x { f.write_all(&v.to_ne_bytes()).expect("write x"); }
}

#[inline]
fn w6(f: &mut Bw, xs: &[f64; 6]) {
    for &v in xs { f.write_all(&v.to_ne_bytes()).expect("write 6"); }
}

fn open_bw(path: &str) -> Bw {
    BufWriter::new(File::create(path).expect(path))
}

/// Create the output folders if they are missing.  They are not deleted and
/// recreated: on a synced folder (OneDrive, Dropbox) that makes the client
/// rename the new folder ("output_t 2") and then drop the original.  Every
/// output file is truncated when it is opened, so nothing stale is read.
fn recreate(dirs: &[&str]) {
    for &d in dirs {
        fs::create_dir_all(d).expect(d);
    }
}

// ── perturber helpers ─────────────────────────────────────────────────────────

fn flyby_pos(p: &Params, t: f64) -> [f64; 6] {
    let f0 = kepler(p.n_hyp, t, p.e_hyp, p.tau_hyp);
    kepler2cart(p.a_hyp, p.e_hyp, p.i_hyp, p.raan_hyp, p.om_hyp, f0, p.g, p.mplanet)
}

fn solar_pos(p: &Params, t: f64) -> [f64; 6] {
    let f0 = kepler(p.n_helio, t, p.e_helio, p.tau_helio);
    kepler2cart(p.a_helio, p.e_helio, p.i_helio, p.raan_helio, p.om_helio, f0, p.g, p.msolar)
}

// ── RK4 (fixed step) ──────────────────────────────────────────────────────────

/// Number of fixed steps of size `h` that cover [t0, tf]: the last one is
/// shortened to end on tf, and a remainder below 1e-9·h is not a step.
pub fn fixed_step_count(t0: f64, tf: f64, h: f64) -> usize {
    assert!(h > 0.0 && h.is_finite(), "the fixed time step must be positive, got {h}");
    let span = tf - t0;
    if span <= 0.0 { return 0; }
    let n = (span / h).floor();
    (if span - n * h > 1e-9 * h { n + 1.0 } else { n }) as usize
}

/// Time after `k` of the `n` fixed steps: t0 + k·h, exactly tf after the last.
fn fixed_step_time(t0: f64, tf: f64, h: f64, k: usize, n: usize) -> f64 {
    if k == n { tf } else { t0 + k as f64 * h }
}

/// One classical RK4 step of size `h` from (t, x).
fn rk4_step(x: [f64; 30], t: f64, h: f64, params: &Params) -> [f64; 30] {
    let k1 = hou_ode(x, t, params);
    let k2 = hou_ode(state_add_scaled(x, h / 2.0, k1), t + h / 2.0, params);
    let k3 = hou_ode(state_add_scaled(x, h / 2.0, k2), t + h / 2.0, params);
    let k4 = hou_ode(state_add_scaled(x, h, k3), t + h, params);
    state_combine(x, &[(&k1, h / 6.0), (&k2, h / 3.0), (&k3, h / 3.0), (&k4, h / 6.0)])
}

/// Write the perturber positions at `t` when their toggles are on.
fn write_perturbers(hf: &mut Bw, sunf: &mut Bw, params: &Params, t: f64) {
    if params.flyby_toggle == 1 { w6(hf, &flyby_pos(params, t)); }
    if params.helio_toggle == 1 { w6(sunf, &solar_pos(params, t)); }
}

/// Fixed-step 4th-order Runge-Kutta integrator.
/// Mirrors `void rk4_stack(...)`.  The last step is shortened to end on `tf`.
pub fn rk4_stack(t0: f64, tf: f64, x0: [f64; 30], h: f64, params: &Params) {
    recreate(&["output_t", "output_x", "output_h", "output_sun"]);
    let mut tf_  = open_bw("output_t/t_out.bin");
    let mut xf   = open_bw("output_x/x_out.bin");
    let mut hf   = open_bw("output_h/h_out.bin");
    let mut sunf = open_bw("output_sun/sun_out.bin");

    let mut x = x0;
    wt(&mut tf_, t0);  wx(&mut xf, &x);
    write_perturbers(&mut hf, &mut sunf, params, t0);

    let n = fixed_step_count(t0, tf, h);
    for k in 1..=n {
        let t_cur = fixed_step_time(t0, tf, h, k - 1, n);
        let t     = fixed_step_time(t0, tf, h, k, n);
        x = rk4_step(x, t_cur, t - t_cur, params);
        wt(&mut tf_, t);  wx(&mut xf, &x);
        write_perturbers(&mut hf, &mut sunf, params, t);
    }
}

// ── Adams-Bashforth-Moulton (fixed step, 4th order) ──────────────────────────

/// 4th-order Adams-Bashforth-Moulton predictor-corrector.
/// First 3 steps are bootstrapped with RK4.  Mirrors `void ABM(...)`.
///
/// The multistep formulas need equal steps, so the run stops at the last
/// multiple of `h` that does not pass `tf`.
pub fn abm(t0: f64, tf: f64, x0: [f64; 30], h: f64, params: &Params) {
    recreate(&["output_t", "output_x", "output_h", "output_sun"]);
    let mut tf_  = open_bw("output_t/t_out.bin");
    let mut xf   = open_bw("output_x/x_out.bin");
    let mut hf   = open_bw("output_h/h_out.bin");
    let mut sunf = open_bw("output_sun/sun_out.bin");

    let mut x = x0;
    wt(&mut tf_, t0);  wx(&mut xf, &x);
    write_perturbers(&mut hf, &mut sunf, params, t0);

    // hist_f[0] = f at the previous step, [1] two steps back, [2] three back.
    let mut hist_f: [[f64; 30]; 3] = [[0.0; 30]; 3];
    let n = ((tf - t0) / h * (1.0 + 1e-12)).floor().max(0.0) as usize;
    for k in 0..n {
        let t_cur = t0 + k as f64 * h;
        let f0 = hou_ode(x, t_cur, params);
        x = if k < 3 {
            // Bootstrap with RK4
            rk4_step(x, t_cur, h, params)
        } else {
            // Predictor (4-step Adams-Bashforth)
            let y_pred = state_combine(x, &[
                (&f0,        h * 55.0 / 24.0),
                (&hist_f[0], h * -59.0 / 24.0),
                (&hist_f[1], h *  37.0 / 24.0),
                (&hist_f[2], h *  -9.0 / 24.0),
            ]);
            // Corrector (4-step Adams-Moulton)
            let fp = hou_ode(y_pred, t_cur + h, params);
            state_combine(x, &[
                (&fp,        h *  9.0 / 24.0),
                (&f0,        h * 19.0 / 24.0),
                (&hist_f[0], h * -5.0 / 24.0),
                (&hist_f[1], h *  1.0 / 24.0),
            ])
        };
        hist_f = [f0, hist_f[0], hist_f[1]];
        let t = t0 + (k + 1) as f64 * h;
        wt(&mut tf_, t);  wx(&mut xf, &x);
        write_perturbers(&mut hf, &mut sunf, params, t);
    }
}

// ── RK 7(8) Dormand-Prince (adaptive step) ───────────────────────────────────

// Butcher tableau: `a_i_j.col(j)` in the C++ translates to STAGE_A[j][i] here.
// STAGE_A[j][i] = coefficient for stage i when computing stage j+1 (0-indexed j = 0..11).
#[rustfmt::skip]
const STAGE_A: [[f64; 13]; 12] = [
    // j=0 → stage 1
    [1./18., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    // j=1 → stage 2
    [1./48., 1./16., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    // j=2 → stage 3
    [1./32., 0., 3./32., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    // j=3 → stage 4
    [5./16., 0., -75./64., 75./64., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    // j=4 → stage 5
    [3./80., 0., 0., 3./16., 3./20., 0., 0., 0., 0., 0., 0., 0., 0.],
    // j=5 → stage 6
    [29443841./614563906., 0., 0.,
     77736538./692538347., -28693883./1125000000., 23124283./1800000000.,
     0., 0., 0., 0., 0., 0., 0.],
    // j=6 → stage 7
    [16016141./946692911., 0., 0.,
     61564180./158732637., 22789713./633445777., 545815736./2771057229.,
     -180193667./1043307555., 0., 0., 0., 0., 0., 0.],
    // j=7 → stage 8
    [39632708./573591083., 0., 0.,
     -433636366./683701615., -421739975./2616292301., 100302831./723423059.,
     790204164./839813087., 800635310./3783071287., 0., 0., 0., 0., 0.],
    // j=8 → stage 9
    [246121993./1340847787., 0., 0.,
     -37695042795./15268766246., -309121744./1061227803., -12992083./490766935.,
     6005943493./2108947869., 393006217./1396673457., 123872331./1001029789.,
     0., 0., 0., 0.],
    // j=9 → stage 10
    [-1028468189./846180014., 0., 0.,
     8478235783./508512852., 1311729495./1432422823., -10304129995./1701304382.,
     -48777925059./3047939560., 15336726248./1032824649., -45442868181./3398467696.,
     3065993473./597172653., 0., 0., 0.],
    // j=10 → stage 11
    [185892177./718116043., 0., 0.,
     -3185094517./667107341., -477755414./1098053517., -703635378./230739211.,
     5731566787./1027545527., 5232866602./850066563., -4093664535./808688257.,
     3962137247./1805957418., 65686358./487910083., 0., 0.],
    // j=11 → stage 12
    [403863854./491063109., 0., 0.,
     -5068492393./434740067., -411421997./543043805., 652783627./914296604.,
     11173962825./925320556., -13158990841./6184727034., 3936647629./1978049680.,
     -160528059./685178525., 248638103./1413531060., 0., 0.],
];

// c_i nodes (12 entries; loop over j=0..11)
const C_NODES: [f64; 12] = [
    1./18., 1./12., 1./8., 5./16., 3./8., 59./400.,
    93./200., 5490023248./9719169821., 13./20.,
    1201146811./1299019798., 1., 1.,
];

// 8th-order weights (13 entries)
const B8: [f64; 13] = [
    14005451./335480064., 0., 0., 0., 0.,
    -59238493./1068277825., 181606767./758867731., 561292985./797845732.,
    -1041891430./1371343529., 760417239./1151165299., 118820643./751138087.,
    -528747749./2220607170., 1./4.,
];

// 7th-order weights (13 entries — used as the accepted step)
const B7: [f64; 13] = [
    13451932./455176623., 0., 0., 0., 0.,
    -808719846./976000145., 1757004468./5645159321., 656045339./265891186.,
    -3867574721./1518517206., 465885868./322736535., 53011238./667516719.,
    2./45., 0.,
];

/// Options of the adaptive RK8(7) integrator [`rk87_solve`].
#[derive(Clone, Copy, Debug)]
pub struct Rk87Options {
    /// Relative tolerance on each controlled component.
    pub rtol: f64,
    /// Absolute tolerance on each controlled component (state units).
    pub atol: f64,
    /// First trial step (s); estimated from the initial derivative if `None`.
    pub h0: Option<f64>,
    /// Largest step (s).
    pub hmax: f64,
    /// Give up after this many attempted steps.
    pub max_steps: usize,
}

impl Default for Rk87Options {
    fn default() -> Self {
        Self { rtol: 1e-12, atol: 1e-12, h0: None, hmax: f64::INFINITY, max_steps: 10_000_000 }
    }
}

impl Rk87Options {
    /// The tolerances of the legacy `tol` input (`ic_input.txt`): rtol = atol = tol.
    pub fn from_tol(tol: f64) -> Self { Self { rtol: tol, atol: tol, ..Self::default() } }
}

/// Counters of one [`rk87_solve`] run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rk87Stats {
    pub accepted: usize,
    pub rejected: usize,
    pub rhs_evals: usize,
}

/// Adaptive Prince–Dormand RK8(7)13M integration of y' = f(t, y).
///
/// * `f(t, y, dy)` writes the derivative into `dy`.
/// * Integrates from `t0` to `tf` (forward or backward) and lands exactly on
///   every time in `stops` (same direction, between `t0` and `tf`).
/// * The error of the first `err_dim` components is controlled with
///   `|y8 − y7|_i ≤ atol + rtol·max(|y_i|, |y8_i|)`; the others (an STM, say)
///   ride along.  The 8th-order solution is kept (local extrapolation).
/// * `on_step(t, y, at_stop)` is called after every accepted step.
pub fn rk87_solve<F, S>(
    mut f: F, t0: f64, y0: &[f64], tf: f64, stops: &[f64], err_dim: usize,
    opts: &Rk87Options, mut on_step: S,
) -> Result<Rk87Stats, String>
where
    F: FnMut(f64, &[f64], &mut [f64]),
    S: FnMut(f64, &[f64], bool),
{
    let n = y0.len();
    let err_dim = err_dim.min(n);
    let dir = if tf >= t0 { 1.0 } else { -1.0 };
    let mut stats = Rk87Stats::default();
    if !(opts.rtol >= 0.0 && opts.atol >= 0.0 && opts.rtol + opts.atol > 0.0) {
        return Err(format!("tolerances must be non-negative and not both zero (rtol {}, atol {})", opts.rtol, opts.atol));
    }
    if !t0.is_finite() || !tf.is_finite() {
        return Err("start and end times must be finite".into());
    }
    if tf == t0 { return Ok(stats); }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k = vec![vec![0.0; n]; 13];
    let mut ys = vec![0.0; n];
    let mut y8 = vec![0.0; n];
    f(t, &y, &mut k[0]);
    stats.rhs_evals += 1;

    let scale = |a: f64, b: f64| opts.atol + opts.rtol * a.abs().max(b.abs());
    let span = (tf - t0).abs();
    let mut h = match opts.h0 {
        Some(h0) => h0.abs(),
        None => {
            let d0 = (0..err_dim).map(|i| y[i].abs() / scale(y[i], y[i])).fold(0.0, f64::max);
            let d1 = (0..err_dim).map(|i| k[0][i].abs() / scale(y[i], y[i])).fold(0.0, f64::max);
            if d0 < 1e-5 || d1 < 1e-5 { 1e-6 * span.max(1.0) } else { 0.01 * d0 / d1 }
        }
    }.min(opts.hmax).min(span).max(1e-12 * span);

    let mut next_stop = stops.iter().position(|&s| (s - t0) * dir > 0.0).unwrap_or(stops.len());
    while (tf - t) * dir > 0.0 {
        if stats.accepted + stats.rejected >= opts.max_steps {
            return Err(format!("rk87: {} steps reached at t = {t}", opts.max_steps));
        }
        let target = if next_stop < stops.len() && (stops[next_stop] - tf) * dir < 0.0 { stops[next_stop] } else { tf };
        let to_target = (target - t) * dir;
        let (hh, lands) = if h >= to_target * (1.0 - 1e-12) { (to_target, true) } else { (h, false) };
        let hs = hh * dir;

        for j in 1..13 {
            ys.copy_from_slice(&y);
            for i in 0..j {
                let a = STAGE_A[j - 1][i];
                if a != 0.0 { for q in 0..n { ys[q] += hs * a * k[i][q]; } }
            }
            f(t + C_NODES[j - 1] * hs, &ys, &mut k[j]);
        }
        stats.rhs_evals += 12;

        y8.copy_from_slice(&y);
        for i in 0..13 {
            let b8 = B8[i];
            if b8 != 0.0 { for q in 0..n { y8[q] += hs * b8 * k[i][q]; } }
        }
        let mut err = 0.0_f64;
        for q in 0..err_dim {
            let mut d = 0.0;
            for i in 0..13 { d += (B8[i] - B7[i]) * k[i][q]; }
            err = err.max((hs * d).abs() / scale(y[q], y8[q]));
        }
        if !err.is_finite() {
            return Err(format!("rk87: non-finite state or error estimate at t = {t}"));
        }

        if err <= 1.0 {
            t = if lands { target } else { t + hs };
            std::mem::swap(&mut y, &mut y8);
            stats.accepted += 1;
            let at_stop = lands && next_stop < stops.len() && target == stops[next_stop];
            if at_stop { next_stop += 1; }
            on_step(t, &y, at_stop);
            if (tf - t) * dir > 0.0 {
                f(t, &y, &mut k[0]);
                stats.rhs_evals += 1;
            }
            let fac = if err == 0.0 { 5.0 } else { (0.9 * err.powf(-1.0 / 8.0)).clamp(0.2, 5.0) };
            // A step cut short to land on a stop says nothing about the next one.
            h = if lands { h.max(hh * fac) } else { hh * fac };
        } else {
            stats.rejected += 1;
            h = hh * (0.9 * err.powf(-1.0 / 8.0)).clamp(0.2, 1.0);
        }
        h = h.min(opts.hmax);
        if h <= 4.0 * f64::EPSILON * t.abs().max(span) {
            return Err(format!("rk87: step size underflow at t = {t}"));
        }
    }
    Ok(stats)
}

/// Prince–Dormand RK8(7) adaptive integrator, writing every accepted step.
/// Mirrors `void rk87(...)`, with the shared [`rk87_solve`] (rtol = atol = `tol`).
pub fn rk87(t0: f64, tf: f64, x0: [f64; 30], tol: f64, params: &Params) {
    recreate(&["output_t", "output_x"]);
    let mut tf_ = open_bw("output_t/t_out.bin");
    let mut xf  = open_bw("output_x/x_out.bin");
    wt(&mut tf_, t0);  wx(&mut xf, &x0);
    let ode = |t: f64, y: &[f64], dy: &mut [f64]| {
        dy.copy_from_slice(&hou_ode(y.try_into().unwrap(), t, params));
    };
    let result = rk87_solve(ode, t0, &x0, tf, &[], 30, &Rk87Options::from_tol(tol), |t, y, _| {
        wt(&mut tf_, t);
        wx(&mut xf, y.try_into().unwrap());
    });
    match result {
        Ok(stats) => println!("  {} accepted + {} rejected steps", stats.accepted, stats.rejected),
        Err(e) => eprintln!("{e}"),
    }
}

// ── LGVI (Lie Group Variational Integrator, fixed step) ──────────────────────

/// Symplectic LGVI fixed-step integrator.
/// Mirrors `void LGVI_integ(...)`.
pub fn lgvi_integ(t0: f64, tf: f64, x0: [f64; 30], h: f64, params: &Params) {
    recreate(&["output_t", "output_x"]);
    let mut tf_ = open_bw("output_t/t_out.bin");
    let mut xf  = open_bw("output_x/x_out.bin");

    let mut t = t0;
    let mut x = x0;

    // Initial potential partials
    let c0: crate::math3::Mat3 = [[x[21], x[22], x[23]],
                                   [x[24], x[25], x[26]],
                                   [x[27], x[28], x[29]]];
    let r0: crate::math3::Vec3 = [x[0], x[1], x[2]];
    let (mut du_dr, mut m_grav) = map_potential_partials_lgvi(c0, r0, params);

    wt(&mut tf_, t);  wx(&mut xf, &x);

    let n = fixed_step_count(t0, tf, h);
    for k in 1..=n {
        let t_next = fixed_step_time(t0, tf, h, k, n);
        let (x_new, du_dr_new, m_new) = hamiltonian_map(t_next - t, params, x, x0, du_dr, m_grav);
        x       = x_new;
        du_dr   = du_dr_new;
        m_grav  = m_new;
        t       = t_next;

        wt(&mut tf_, t);  wx(&mut xf, &x);
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coefficients::{a_calc, b_calc, tk_calc};
    use crate::types::{Cube, Params};
    use std::fs;
    use std::io::Read;
    use std::sync::Mutex;

    // All four integrators write to the same output_t / output_x directories.
    // This mutex ensures the tests do not clobber each other when run in parallel.
    static INTEG_LOCK: Mutex<()> = Mutex::new(());

    // ── shared test fixtures ──────────────────────────────────────────────────

    fn monopole_params(ma: f64, mb: f64) -> Params {
        let g = 6.674e-20_f64;
        let n = 0usize;
        let mut ta = Cube::new(n);  ta.set(0, 0, 0, ma);
        let mut tb = Cube::new(n);  tb.set(0, 0, 0, mb);
        let mut p = Params {
            g, m: ma*mb/(ma+mb), nu: mb/(ma+mb),
            ta, tb,
            ia: crate::math3::eye(), ib: crate::math3::eye(),
            n, tk: tk_calc(n).into(), a: a_calc(n).into(), b: b_calc(n).into(),
            flyby_toggle: 0, helio_toggle: 0, sg_toggle: 0, tt_toggle: 0,
            mplanet: 0.0, a_hyp: -1.0, e_hyp: 1.5,
            i_hyp: 0.0, raan_hyp: 0.0, om_hyp: 0.0, tau_hyp: 0.0, n_hyp: 0.0,
            msolar: 0.0, a_helio: 1.0, e_helio: 0.0,
            i_helio: 0.0, raan_helio: 0.0, om_helio: 0.0, tau_helio: 0.0, n_helio: 0.0,
            sol_rad: 0.0, au_def: 1.496e8, mean_motion: 0.0,
            love1: 0.0, love2: 0.0, refrad1: 1.0, refrad2: 1.0,
            rho_a: 1e12, rho_b: 1e12, eps1: 0.0, eps2: 0.0,
            ida: [[0.0; 3]; 3], idb: [[0.0; 3]; 3],
            msun: 2e30,
        };
        p.compute_lgvi_inertia();
        p
    }

    fn circular_state(a: f64, v: f64) -> [f64; 30] {
        let e = [1.0_f64, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0]; // row-major I₃
        [a, 0.0, 0.0,  0.0, v, 0.0,
         0.0, 0.0, 0.0,  0.0, 0.0, 0.0,
         e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8],
         e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8]]
    }

    /// Read every f64 from a binary file (native-endian).
    fn read_f64s(path: &str) -> Vec<f64> {
        let mut bytes = Vec::new();
        fs::File::open(path).unwrap().read_to_end(&mut bytes).unwrap();
        bytes.chunks_exact(8)
             .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
             .collect()
    }

    fn cleanup() {
        for dir in &["output_t", "output_x", "output_h", "output_sun"] {
            let _ = fs::remove_dir_all(dir);
        }
    }

    // ── RK4 ──────────────────────────────────────────────────────────────────

    #[test]
    fn rk4_one_step_file_size_and_non_nan() {
        let _g = INTEG_LOCK.lock().unwrap();
        let ma = 5e11_f64;
        let mb = 2e11_f64;
        let g  = 6.674e-20_f64;
        let a  = 10.0_f64;
        let v  = (g * (ma + mb) / a).sqrt();
        let h  = 1.0_f64;

        rk4_stack(0.0, h, circular_state(a, v), h, &monopole_params(ma, mb));

        let times  = read_f64s("output_t/t_out.bin");
        let states = read_f64s("output_x/x_out.bin");

        // Initial record + 1 step → 2 records
        assert_eq!(times.len(), 2, "expected 2 time records");
        assert_eq!(states.len(), 2 * 30, "expected 60 state values");
        assert!((times[0]).abs() < 1e-14);
        assert!((times[1] - h).abs() < 1e-14);
        for &val in &states { assert!(!val.is_nan(), "NaN in state"); }
        // Orbit moves in +y: r_y of second record should be positive
        assert!(states[30 + 1] > 0.0, "r_y should be positive after 1 step");

        cleanup();
    }

    // ── ABM ──────────────────────────────────────────────────────────────────

    #[test]
    fn abm_four_steps_file_size_and_non_nan() {
        let _g = INTEG_LOCK.lock().unwrap();
        let ma = 5e11_f64;
        let mb = 2e11_f64;
        let g  = 6.674e-20_f64;
        let a  = 10.0_f64;
        let v  = (g * (ma + mb) / a).sqrt();
        let h  = 1.0_f64;

        // 3-step bootstrap + 1 ABM step = 4 steps, 5 records
        abm(0.0, 4.0 * h, circular_state(a, v), h, &monopole_params(ma, mb));

        let times  = read_f64s("output_t/t_out.bin");
        let states = read_f64s("output_x/x_out.bin");

        assert_eq!(times.len(), 5, "expected 5 time records");
        assert_eq!(states.len(), 5 * 30);
        for &val in &states { assert!(!val.is_nan(), "NaN in state"); }
        // r_y of the final record should be positive
        assert!(states[4 * 30 + 1] > 0.0, "r_y should be positive after 4 steps");

        cleanup();
    }

    // ── RK7(8) ───────────────────────────────────────────────────────────────

    #[test]
    fn rk87_adaptive_non_nan_consistent_sizes() {
        let _g = INTEG_LOCK.lock().unwrap();
        let ma = 5e11_f64;
        let mb = 2e11_f64;
        let g  = 6.674e-20_f64;
        let a  = 10.0_f64;
        let v  = (g * (ma + mb) / a).sqrt();

        rk87(0.0, 10.0, circular_state(a, v), 1e-6, &monopole_params(ma, mb));

        let times  = read_f64s("output_t/t_out.bin");
        let states = read_f64s("output_x/x_out.bin");

        assert!(times.len() >= 2, "expected at least initial + 1 accepted step");
        assert_eq!(states.len(), times.len() * 30, "time and state record counts must match");
        for &val in &states { assert!(!val.is_nan(), "NaN in state"); }

        cleanup();
    }

    // ── LGVI ─────────────────────────────────────────────────────────────────

    #[test]
    fn lgvi_one_step_file_size_and_non_nan() {
        let _g = INTEG_LOCK.lock().unwrap();
        let ma = 5e11_f64;
        let mb = 2e11_f64;
        let g  = 6.674e-20_f64;
        let a  = 10.0_f64;
        let v  = (g * (ma + mb) / a).sqrt();
        let h  = 1.0_f64;

        lgvi_integ(0.0, h, circular_state(a, v), h, &monopole_params(ma, mb));

        let times  = read_f64s("output_t/t_out.bin");
        let states = read_f64s("output_x/x_out.bin");

        assert_eq!(times.len(), 2, "expected 2 time records");
        assert_eq!(states.len(), 2 * 30);
        for &val in &states { assert!(!val.is_nan(), "NaN in state"); }

        cleanup();
    }
}
