// stm.rs — generic State Transition Matrix propagator
//
// Computes Φ(t, t₀) = ∂x(t)/∂x₀  (30×30) alongside the state trajectory.
// The ODE closure is fully generic — the integrator is selectable:
//
//   solve_stm / solve_augmented (preferred) — Prince–Dormand RK8(7) adaptive
//                           (integrators::rk87_solve), exact AD Jacobian at
//                           every stage, output exactly at the requested times.
//   propagate_stm_rk87_ad  — same integrator, output at the integrator steps
//                           (the files of `run_stm`).
//
//   propagate_stm_ad        — fixed-step RK4 + AD (simpler, kept for testing)
//   propagate_stm           — fixed-step RK4 + FD (for comparison / debugging)
//
// Two Jacobian strategies:
//   • AD  (preferred) — exact, via dual numbers; 30 dual ODE calls per sub-step
//   • FD  (verifier)  — forward differences; same call count but O(ε) error
//
// STM update: Φ̇ = A·Φ,  Φ(t₀,t₀) = I₃₀

use crate::dual::Dual;
use crate::integrators::{rk87_solve, Rk87Options, Rk87Stats};
use std::io::Write;

pub type Phi = [[f64; 30]; 30];

// ── Phi helpers ───────────────────────────────────────────────────────────────

#[inline]
pub fn phi_zero() -> Phi { [[0.0; 30]; 30] }

#[inline]
pub fn phi_eye() -> Phi {
    let mut p = phi_zero();
    for i in 0..30 { p[i][i] = 1.0; }
    p
}

#[inline]
fn phi_scale(s: f64, p: &Phi) -> Phi {
    let mut out = phi_zero();
    for i in 0..30 { for j in 0..30 { out[i][j] = s * p[i][j]; } }
    out
}

#[inline]
fn phi_add(a: &Phi, b: &Phi) -> Phi {
    let mut out = phi_zero();
    for i in 0..30 { for j in 0..30 { out[i][j] = a[i][j] + b[i][j]; } }
    out
}

/// Matrix product A · B  (row i, col j via shared index k).
#[inline]
fn phi_mul(a: &Phi, b: &Phi) -> Phi {
    let mut out = phi_zero();
    for i in 0..30 {
        for k in 0..30 {
            if a[i][k] == 0.0 { continue; }
            for j in 0..30 {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

// ── Finite-difference Jacobian ────────────────────────────────────────────────

/// A(x, t) = ∂f/∂x  via forward differences.
///
/// `f0` = f(x, t) pre-computed, so we call `ode` 30 more times (not 31).
pub fn jacobian_fd<F>(x: &[f64; 30], t: f64, f0: &[f64; 30], ode: &F) -> Phi
where
    F: Fn([f64; 30], f64) -> [f64; 30],
{
    let mut a  = phi_zero();
    let mut xp = *x;
    for j in 0..30 {
        let eps = 1.5e-8 * x[j].abs().max(1.0);
        xp[j]  = x[j] + eps;
        let fp = ode(xp, t);
        for i in 0..30 {
            a[i][j] = (fp[i] - f0[i]) / eps;
        }
        xp[j] = x[j];
    }
    a
}

// ── RK4 step for (x, Φ) ──────────────────────────────────────────────────────

/// Advance (x, Φ) by one RK4 step of size h.
///
/// Φ̇ = A(x,t)·Φ  where A is re-evaluated at each of the four sub-steps.
fn step_rk4<F>(
    x:   [f64; 30],
    phi: &Phi,
    t:   f64,
    h:   f64,
    ode: &F,
) -> ([f64; 30], Phi)
where
    F: Fn([f64; 30], f64) -> [f64; 30],
{
    let add_scaled = |base: &[f64; 30], k: &[f64; 30], s: f64| -> [f64; 30] {
        let mut out = *base;
        for i in 0..30 { out[i] += s * k[i]; }
        out
    };

    // k1
    let k1x = ode(x, t);
    let a1  = jacobian_fd(&x, t, &k1x, ode);
    let k1p = phi_mul(&a1, phi);

    // k2
    let x2  = add_scaled(&x,  &k1x, 0.5 * h);
    let p2  = phi_add(phi, &phi_scale(0.5 * h, &k1p));
    let k2x = ode(x2, t + 0.5 * h);
    let a2  = jacobian_fd(&x2, t + 0.5 * h, &k2x, ode);
    let k2p = phi_mul(&a2, &p2);

    // k3
    let x3  = add_scaled(&x,  &k2x, 0.5 * h);
    let p3  = phi_add(phi, &phi_scale(0.5 * h, &k2p));
    let k3x = ode(x3, t + 0.5 * h);
    let a3  = jacobian_fd(&x3, t + 0.5 * h, &k3x, ode);
    let k3p = phi_mul(&a3, &p3);

    // k4
    let x4  = add_scaled(&x,  &k3x, h);
    let p4  = phi_add(phi, &phi_scale(h, &k3p));
    let k4x = ode(x4, t + h);
    let a4  = jacobian_fd(&x4, t + h, &k4x, ode);
    let k4p = phi_mul(&a4, &p4);

    // combine
    let mut xn = x;
    for i in 0..30 {
        xn[i] += h / 6.0 * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]);
    }
    let mut pn = phi_zero();
    for i in 0..30 { for j in 0..30 {
        pn[i][j] = phi[i][j]
            + h / 6.0 * (k1p[i][j] + 2.0 * k2p[i][j] + 2.0 * k3p[i][j] + k4p[i][j]);
    }}

    (xn, pn)
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Propagate state + STM from t₀ to tf with fixed step h.
///
/// * `ode`      — any `Fn([f64;30], f64) -> [f64;30]` closure (wrap `hou_ode`
///                with a captured `&Params` reference, or any other ODE)
/// * `out_freq` — record every `out_freq` steps (1 = every step)
///
/// Returns `(times, states, phis)`.
///
/// # Example
/// ```rust,ignore
/// use gubas_rs::stm::propagate_stm;
/// use gubas_rs::dynamics::hou_ode;
///
/// let ode = |x, t| hou_ode(x, t, &params);
/// let (ts, xs, phis) = propagate_stm(x0, t0, tf, h, ode, 1);
/// ```
pub fn propagate_stm<F>(
    x0:       [f64; 30],
    t0:       f64,
    tf:       f64,
    h:        f64,
    ode:      F,
    out_freq: usize,
) -> (Vec<f64>, Vec<[f64; 30]>, Vec<Phi>)
where
    F: Fn([f64; 30], f64) -> [f64; 30],
{
    let out_freq = out_freq.max(1);
    let nsteps   = ((tf - t0) / h).ceil() as usize;
    let cap      = nsteps / out_freq + 2;

    let mut times  = Vec::with_capacity(cap);
    let mut states = Vec::with_capacity(cap);
    let mut phis   = Vec::with_capacity(cap);

    let mut x   = x0;
    let mut phi = phi_eye();
    let mut t   = t0;

    times.push(t);
    states.push(x);
    phis.push(phi);

    for step in 1..=nsteps {
        let h_actual = h.min(tf - t);
        if h_actual <= 0.0 { break; }

        let (xn, pn) = step_rk4(x, &phi, t, h_actual, &ode);
        x   = xn;
        phi = pn;
        t   = (t0 + step as f64 * h).min(tf);

        if step % out_freq == 0 || (tf - t).abs() < 1e-14 * h {
            times.push(t);
            states.push(x);
            phis.push(phi);
        }
    }

    (times, states, phis)
}

// ── Auto-diff Jacobian ────────────────────────────────────────────────────────

/// A(x, t) = ∂f/∂x  via forward-mode automatic differentiation (exact).
///
/// Column j: seed `x_dual[j].eps = 1`, call ode_dual, read output `.eps`.
/// No step-size to tune; no truncation error beyond f64 rounding.
pub fn jacobian_ad<FD>(x: &[f64; 30], t: f64, ode_dual: &FD) -> Phi
where
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let mut a = phi_zero();
    let mut xd: [Dual; 30] = x.map(Dual::from_re);
    for j in 0..30 {
        xd[j].eps = 1.0;
        let fd = ode_dual(xd, t);
        for i in 0..30 { a[i][j] = fd[i].eps; }
        xd[j].eps = 0.0;
    }
    a
}

/// Advance (x, Φ) by one RK4 step using the AD Jacobian.
fn step_rk4_ad<F, FD>(
    x:        [f64; 30],
    phi:      &Phi,
    t:        f64,
    h:        f64,
    ode:      &F,
    ode_dual: &FD,
) -> ([f64; 30], Phi)
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let add_scaled = |base: &[f64; 30], k: &[f64; 30], s: f64| -> [f64; 30] {
        let mut out = *base;
        for i in 0..30 { out[i] += s * k[i]; }
        out
    };

    let k1x = ode(x, t);
    let a1  = jacobian_ad(&x, t, ode_dual);
    let k1p = phi_mul(&a1, phi);

    let x2  = add_scaled(&x, &k1x, 0.5 * h);
    let p2  = phi_add(phi, &phi_scale(0.5 * h, &k1p));
    let k2x = ode(x2, t + 0.5 * h);
    let a2  = jacobian_ad(&x2, t + 0.5 * h, ode_dual);
    let k2p = phi_mul(&a2, &p2);

    let x3  = add_scaled(&x, &k2x, 0.5 * h);
    let p3  = phi_add(phi, &phi_scale(0.5 * h, &k2p));
    let k3x = ode(x3, t + 0.5 * h);
    let a3  = jacobian_ad(&x3, t + 0.5 * h, ode_dual);
    let k3p = phi_mul(&a3, &p3);

    let x4  = add_scaled(&x, &k3x, h);
    let p4  = phi_add(phi, &phi_scale(h, &k3p));
    let k4x = ode(x4, t + h);
    let a4  = jacobian_ad(&x4, t + h, ode_dual);
    let k4p = phi_mul(&a4, &p4);

    let mut xn = x;
    for i in 0..30 {
        xn[i] += h / 6.0 * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]);
    }
    let mut pn = phi_zero();
    for i in 0..30 { for j in 0..30 {
        pn[i][j] = phi[i][j]
            + h / 6.0 * (k1p[i][j] + 2.0 * k2p[i][j] + 2.0 * k3p[i][j] + k4p[i][j]);
    }}
    (xn, pn)
}

/// Propagate state + STM using the **exact AD Jacobian**.
///
/// Requires two closures wrapping the same underlying ODE at f64 and Dual
/// precision.  Build them with [`crate::types::promote_params`]:
///
/// ```rust,ignore
/// use gubas_rs::dual::Dual;
/// use gubas_rs::types::promote_params;
///
/// let pd = promote_params::<Dual>(&params);          // one-time clone
/// let ode      = |x, t| hou_ode(x, t, &params);
/// let ode_dual = |x, t| hou_ode(x, t, &pd);
/// let (ts, xs, phis) = propagate_stm_ad(x0, t0, tf, h, ode, ode_dual, 1);
/// ```
pub fn propagate_stm_ad<F, FD>(
    x0:       [f64; 30],
    t0:       f64,
    tf:       f64,
    h:        f64,
    ode:      F,
    ode_dual: FD,
    out_freq: usize,
) -> (Vec<f64>, Vec<[f64; 30]>, Vec<Phi>)
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let out_freq = out_freq.max(1);
    let nsteps   = ((tf - t0) / h).ceil() as usize;
    let cap      = nsteps / out_freq + 2;

    let mut times  = Vec::with_capacity(cap);
    let mut states = Vec::with_capacity(cap);
    let mut phis   = Vec::with_capacity(cap);

    let mut x   = x0;
    let mut phi = phi_eye();
    let mut t   = t0;

    times.push(t); states.push(x); phis.push(phi);

    for step in 1..=nsteps {
        let h_actual = h.min(tf - t);
        if h_actual <= 0.0 { break; }

        let (xn, pn) = step_rk4_ad(x, &phi, t, h_actual, &ode, &ode_dual);
        x   = xn;
        phi = pn;
        t   = (t0 + step as f64 * h).min(tf);

        if step % out_freq == 0 || (tf - t).abs() < 1e-14 * h {
            times.push(t);
            states.push(x);
            phis.push(phi);
        }
    }
    (times, states, phis)
}

// ── Adaptive RK8(7) propagation of the state and the STM ─────────────────────

/// ẋ = f(x, t) and A = ∂f/∂x from the same 30 dual evaluations: the real
/// parts of the dual outputs are f, so no separate f64 call is needed.
pub fn eval_with_jacobian_ad<FD>(x: &[f64; 30], t: f64, ode_dual: &FD) -> ([f64; 30], Phi)
where
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let mut a = phi_zero();
    let mut f = [0.0; 30];
    let mut xd: [Dual; 30] = x.map(Dual::from_re);
    for j in 0..30 {
        xd[j].eps = 1.0;
        let fd = ode_dual(xd, t);
        for i in 0..30 { a[i][j] = fd[i].eps; }
        if j == 0 { for i in 0..30 { f[i] = fd[i].re; } }
        xd[j].eps = 0.0;
    }
    (f, a)
}

/// Right-hand side of y = [x(30); Φ(900), row-major] with Φ̇ = A·Φ.
fn stm_rhs<FD>(t: f64, y: &[f64], dy: &mut [f64], ode_dual: &FD)
where
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let x: [f64; 30] = y[..30].try_into().unwrap();
    let (f, a) = eval_with_jacobian_ad(&x, t, ode_dual);
    dy[..30].copy_from_slice(&f);
    mat_mul_flat(&a, &y[30..], 30, &mut dy[30..]);
}

/// out (30×m) = A (30×30) · b (30×m), all row-major.
fn mat_mul_flat(a: &Phi, b: &[f64], m: usize, out: &mut [f64]) {
    out[..30 * m].iter_mut().for_each(|v| *v = 0.0);
    for i in 0..30 {
        let row = &mut out[i * m..(i + 1) * m];
        for k in 0..30 {
            let aik = a[i][k];
            if aik == 0.0 { continue; }
            let bk = &b[k * m..(k + 1) * m];
            for j in 0..m { row[j] += aik * bk[j]; }
        }
    }
}

/// Check that `t_eval` is non-empty, finite and monotonic, and return the
/// distinct times after the first, which the integrator must land on.
fn output_stops(t_eval: &[f64]) -> Result<Vec<f64>, String> {
    let (&t0, rest) = t_eval.split_first().ok_or("t_eval is empty")?;
    if t_eval.iter().any(|t| !t.is_finite()) { return Err("t_eval has a non-finite time".into()); }
    let dir = rest.iter().map(|&t| t - t0).find(|&d| d != 0.0).map_or(1.0, f64::signum);
    if t_eval.windows(2).any(|w| (w[1] - w[0]) * dir < 0.0) {
        return Err("t_eval must be monotonic (all increasing or all decreasing)".into());
    }
    let mut stops: Vec<f64> = rest.to_vec();
    stops.dedup();
    stops.retain(|&t| t != t0);
    Ok(stops)
}

/// Integrate `y0` with [`crate::dop853::dop853_solve`] and return y at every
/// time of `t_eval` (the first is the initial time), from the dense output.
/// `err_dim` leading components set the step.
pub fn solve_at_times<F>(
    f: F, y0: &[f64], t_eval: &[f64], err_dim: usize, opts: &Rk87Options,
) -> Result<(Vec<Vec<f64>>, Rk87Stats), String>
where
    F: FnMut(f64, &[f64], &mut [f64]),
{
    output_stops(t_eval)?;
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); t_eval.len()];
    let stats = crate::dop853::dop853_solve(f, t_eval[0], y0, t_eval, err_dim, opts,
                                            |i, y| out[i] = y.to_vec())?;
    Ok((out, stats))
}

/// State at every time of `t_eval`, by adaptive DOP853 (f64 dynamics only).
pub fn solve_state<F>(x0: [f64; 30], t_eval: &[f64], opts: &Rk87Options, ode: F)
    -> Result<(Vec<[f64; 30]>, Rk87Stats), String>
where
    F: Fn([f64; 30], f64) -> [f64; 30],
{
    let rhs = |t: f64, y: &[f64], dy: &mut [f64]| dy.copy_from_slice(&ode(y.try_into().unwrap(), t));
    let (ys, stats) = solve_at_times(rhs, &x0, t_eval, 30, opts)?;
    Ok((ys.iter().map(|y| y[..30].try_into().unwrap()).collect(), stats))
}

/// State and STM Φ(t, t₀) at every time of `t_eval`, by adaptive DOP853 with
/// the exact AD Jacobian at every stage.  Only the state sets the step.
pub fn solve_stm<FD>(x0: [f64; 30], t_eval: &[f64], opts: &Rk87Options, ode_dual: FD)
    -> Result<(Vec<[f64; 30]>, Vec<Phi>, Rk87Stats), String>
where
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let mut y0 = vec![0.0; 930];
    y0[..30].copy_from_slice(&x0);
    for i in 0..30 { y0[30 + 31 * i] = 1.0; }
    let rhs = |t: f64, y: &[f64], dy: &mut [f64]| stm_rhs(t, y, dy, &ode_dual);
    let (ys, stats) = solve_at_times(rhs, &y0, t_eval, 30, opts)?;
    let xs = ys.iter().map(|y| y[..30].try_into().unwrap()).collect();
    let phis = ys.iter().map(|y| {
        let mut p = phi_zero();
        for i in 0..30 { p[i].copy_from_slice(&y[30 + 30 * i..60 + 30 * i]); }
        p
    }).collect();
    Ok((xs, phis, stats))
}

/// State and augmented STM Φ_aug (row-major, (30+N)²) at every time of
/// `t_eval`, for the augmented state z = [x; θ] with θ̇ = 0.
pub fn solve_augmented<FD>(
    x0: [f64; 30], theta: &[f64], t_eval: &[f64], opts: &Rk87Options, aug_ode_dual: FD,
) -> Result<(Vec<[f64; 30]>, Vec<Vec<f64>>, Rk87Stats), String>
where
    FD: Fn(&[Dual], f64) -> Vec<Dual>,
{
    let n_theta = theta.len();
    let mut y0 = vec![0.0; 930 + 30 * n_theta];
    y0[..30].copy_from_slice(&x0);
    for i in 0..30 { y0[30 + 31 * i] = 1.0; }
    let rhs = |t: f64, y: &[f64], dy: &mut [f64]| {
        let x: [f64; 30] = y[..30].try_into().unwrap();
        let (f, a, b) = eval_aug_jacobian_ad(&x, theta, t, &aug_ode_dual);
        dy[..30].copy_from_slice(&f);
        mat_mul_flat(&a, &y[30..930], 30, &mut dy[30..930]);
        if n_theta > 0 {
            mat_mul_flat(&a, &y[930..], n_theta, &mut dy[930..]);
            for i in 0..30 { for k in 0..n_theta { dy[930 + i * n_theta + k] += b[k][i]; } }
        }
    };
    let (ys, stats) = solve_at_times(rhs, &y0, t_eval, 30, opts)?;
    let xs = ys.iter().map(|y| y[..30].try_into().unwrap()).collect();
    let phis = ys.iter().map(|y| {
        let mut pxx = phi_zero();
        for i in 0..30 { pxx[i].copy_from_slice(&y[30 + 30 * i..60 + 30 * i]); }
        assemble_phi_aug(&pxx, &y[930..], n_theta)
    }).collect();
    Ok((xs, phis, stats))
}

/// Run `rk87_solve` from t0 to tf, keeping every `out_freq`-th accepted step
/// and the last one (the output of the legacy propagators).
fn solve_every_step<F>(f: F, y0: &[f64], t0: f64, tf: f64, tol: f64, out_freq: usize, label: &str)
    -> (Vec<f64>, Vec<Vec<f64>>)
where
    F: FnMut(f64, &[f64], &mut [f64]),
{
    let out_freq = out_freq.max(1);
    let mut times = vec![t0];
    let mut ys = vec![y0.to_vec()];
    let mut count = 0usize;
    let result = rk87_solve(f, t0, y0, tf, &[], 30, &Rk87Options::from_tol(tol), |t, y, _| {
        count += 1;
        if count % out_freq == 0 || t == tf {
            times.push(t);
            ys.push(y.to_vec());
        }
    });
    match result {
        Ok(stats) => eprintln!("  {label}: {} accepted + {} rejected steps", stats.accepted, stats.rejected),
        Err(e) => eprintln!("  {label}: {e}"),
    }
    (times, ys)
}

/// Propagate state + STM with the **adaptive Prince–Dormand RK8(7)** and the
/// exact AD Jacobian at every stage (see [`rk87_solve`]).
///
/// * `tol`      — rtol = atol = `tol` on the state (as in `ic_input.txt`)
/// * `out_freq` — record every `out_freq` *accepted* steps (1 = every step);
///   the final time is always recorded
///
/// Step size is controlled by the state only.  `_ode` is kept for
/// compatibility: ẋ comes from the real parts of the dual evaluations.  For
/// output at chosen times use [`solve_stm`].
///
/// ```rust,ignore
/// let pd = promote_params::<Dual>(&params);
/// let ode      = |x, t| hou_ode(x, t, &params);
/// let ode_dual = |x, t| hou_ode(x, t, &pd);
/// let (ts, xs, phis) = propagate_stm_rk87_ad(x0, t0, tf, 1e-12, ode, ode_dual, 1);
/// ```
pub fn propagate_stm_rk87_ad<F, FD>(
    x0:       [f64; 30],
    t0:       f64,
    tf:       f64,
    tol:      f64,
    _ode:     F,
    ode_dual: FD,
    out_freq: usize,
) -> (Vec<f64>, Vec<[f64; 30]>, Vec<Phi>)
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let mut y0 = vec![0.0; 930];
    y0[..30].copy_from_slice(&x0);
    for i in 0..30 { y0[30 + 31 * i] = 1.0; }
    let rhs = |t: f64, y: &[f64], dy: &mut [f64]| stm_rhs(t, y, dy, &ode_dual);
    let (times, ys) = solve_every_step(rhs, &y0, t0, tf, tol, out_freq, "rk87_stm");
    let states = ys.iter().map(|y| y[..30].try_into().unwrap()).collect();
    let phis = ys.iter().map(|y| {
        let mut p = phi_zero();
        for i in 0..30 { p[i].copy_from_slice(&y[30 + 30 * i..60 + 30 * i]); }
        p
    }).collect();
    (times, states, phis)
}

// ── OD interface — point evaluation ──────────────────────────────────────────

/// Evaluate the dynamics and exact Jacobian at a single (x, t).
///
/// Returns `(ẋ, A)` where:
/// * `ẋ = f(x, t)`          — ODE right-hand side (force model)
/// * `A = ∂f/∂x`            — 30×30 Jacobian matrix
///
/// External OD filters use `A` to:
/// * Propagate the STM:        `Φ̇ = A · Φ`
/// * Propagate the covariance: `Ṗ = A·P + P·Aᵀ + Q`
pub fn eval_dynamics_and_jacobian<F, FD>(
    x:        [f64; 30],
    t:        f64,
    ode:      &F,
    ode_dual: &FD,
) -> ([f64; 30], Phi)
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let xdot = ode(x, t);
    let a    = jacobian_ad(&x, t, ode_dual);
    (xdot, a)
}

/// Augmented-state ODE for external numerical integration.
///
/// State layout (930 elements, little-endian f64):
/// ```text
/// xphi[0  .. 30 ] = x         (30-element state)
/// xphi[30 .. 930] = Φ         (30×30 STM, row-major: xphi[30 + 30·i + j] = Φ[i][j])
/// ```
///
/// Returns `[ẋ; vec(Φ̇)]` in the same layout, so any external integrator can call
/// this function as-is.  Initialize with `xphi = [x₀; vec(I₃₀)]`.
///
/// # Python / scipy usage
/// ```python
/// def aug_ode(t, xphi):
///     return rust_eval_augmented_ode(xphi, t)  # via PyO3 or ctypes
///
/// phi0 = np.eye(30).ravel()
/// sol  = scipy.integrate.solve_ivp(
///     aug_ode, [t0, tf], np.concatenate([x0, phi0]),
///     method="DOP853", rtol=1e-12)
/// phis = sol.y[30:].reshape(30, 30, -1)  # (30, 30, nsteps)
/// ```
pub fn augmented_ode_rhs<F, FD>(
    xphi:     [f64; 930],
    t:        f64,
    ode:      &F,
    ode_dual: &FD,
) -> [f64; 930]
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    // Unpack x and Φ
    let x: [f64; 30] = xphi[..30].try_into().unwrap();
    let mut phi = phi_zero();
    for i in 0..30 { for j in 0..30 {
        phi[i][j] = xphi[30 + 30 * i + j];
    }}

    // Compute RHS
    let xdot   = ode(x, t);
    let a      = jacobian_ad(&x, t, ode_dual);
    let phidot = phi_mul(&a, &phi);

    // Pack output in the same [x; Φ] layout
    let mut out = [0.0_f64; 930];
    out[..30].copy_from_slice(&xdot);
    for i in 0..30 { for j in 0..30 {
        out[30 + 30 * i + j] = phidot[i][j];
    }}
    out
}

/// Write state trajectory to `{dir}/x_out.bin` (little-endian f64).
/// Shape: (nsteps, 30).  Read in Python: `np.fromfile(..., "<f8").reshape(-1, 30)`.
pub fn write_x_bin(dir: &str, xs: &[[f64; 30]]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(format!("{}/x_out.bin", dir))?);
    for x in xs {
        for &v in x { f.write_all(&v.to_le_bytes())?; }
    }
    Ok(())
}

/// Write `ẋ` time series to `{dir}/xdot_out.bin` (little-endian f64).
/// Shape: (nsteps, 30).  Read in Python: `np.fromfile(..., "<f8").reshape(-1, 30)`.
pub fn write_xdot_bin(dir: &str, xdots: &[[f64; 30]]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(format!("{}/xdot_out.bin", dir))?);
    for xd in xdots {
        for &v in xd { f.write_all(&v.to_le_bytes())?; }
    }
    Ok(())
}

/// Write Jacobian `A = ∂f/∂x` time series to `{dir}/A_out.bin` (little-endian f64).
/// Shape: (nsteps, 30, 30), row-major.
/// Read in Python: `np.fromfile(..., "<f8").reshape(-1, 30, 30)`.
#[allow(non_snake_case)]
pub fn write_A_bin(dir: &str, As: &[Phi]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(format!("{}/A_out.bin", dir))?);
    for phi in As {
        for row in phi.iter() {
            for &v in row.iter() { f.write_all(&v.to_le_bytes())?; }
        }
    }
    Ok(())
}

// ── Jacobian verification ─────────────────────────────────────────────────────

/// Compute the max |AD − FD| over all 900 Jacobian entries at point (x, t).
///
/// Typical result: ~1e-7 to 1e-9 (FD truncation) when the ODE is smooth.
/// Values much larger than 1e-5 suggest a bug in the dual-number physics.
pub fn verify_jacobian<F, FD>(
    x:        &[f64; 30],
    t:        f64,
    ode:      &F,
    ode_dual: &FD,
) -> f64
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn([Dual; 30], f64) -> [Dual; 30],
{
    let f0     = ode(*x, t);
    let jac_fd = jacobian_fd(x, t, &f0, ode);
    let jac_ad = jacobian_ad(x, t, ode_dual);
    let mut max_err = 0.0_f64;
    for i in 0..30 { for j in 0..30 {
        let err = (jac_ad[i][j] - jac_fd[i][j]).abs();
        if err > max_err { max_err = err; }
    }}
    max_err
}

// ── Binary output ─────────────────────────────────────────────────────────────

/// Write the STM history to `{dir}/phi_out.bin`  (little-endian f64, row-major).
///
/// Layout per recorded step: 900 f64 values = `Φ[0][0]` … `Φ[29][29]`.
///
/// Read in Python:
/// ```python
/// import numpy as np
/// phis = np.fromfile("output_phi/phi_out.bin", dtype="<f8").reshape(-1, 30, 30)
/// ```
pub fn write_phi_bin(dir: &str, phis: &[Phi]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = format!("{}/phi_out.bin", dir);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    for phi in phis {
        for row in phi.iter() {
            for &v in row.iter() {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// Write the time vector to `{dir}/phi_t_out.bin`  (little-endian f64).
///
/// Read in Python:
/// ```python
/// import numpy as np
/// ts = np.fromfile("output_phi/phi_t_out.bin", dtype="<f8")
/// ```
pub fn write_phi_t_bin(dir: &str, times: &[f64]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = format!("{}/phi_t_out.bin", dir);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    for &t in times {
        f.write_all(&t.to_le_bytes())?;
    }
    Ok(())
}

// ── Augmented STM propagator ─────────────────────────────────────────────────
//
// Propagates the full (30+N)×(30+N) augmented STM Φ_aug alongside the
// trajectory.  State z = [x(30); θ(N)], θ̇ = 0 (constant parameters).
//
// Φ_aug structure (written to phi_aug_out.bin):
//   ┌─────────────────────────────────┐
//   │  Φ_xx (30×30)  │  Φ_xθ (30×N) │
//   │─────────────────│──────────────│
//   │  0     (N×30)  │  I_N  (N×N)  │
//   └─────────────────────────────────┘
// Top rows are propagated; bottom rows are trivially [0|I] (θ̇=0).
//
// Point-evaluation interface (for external OD filters / scipy):
//   eval_aug_dynamics_and_jacobian(x, θ, t, aug_ode_dual) → (ż, A_aug_flat)
//   augmented_state_ode_rhs(z_phi_flat, t, aug_ode_dual)  → full ODE RHS

/// Compute [A (30×30), B (30×N)] from one augmented dual-ODE call per column.
/// `A[i][j]` = ∂f_i/∂x_j,   `B[i][k]` = ∂f_i/∂θ_k.
pub fn jacobian_aug_ad<FD>(
    x:             &[f64; 30],
    theta:         &[f64],       // N parameters
    t:             f64,
    aug_ode_dual:  &FD,
) -> (Phi, Vec<[f64; 30]>)       // (A, B) — B[k] is a 30-vector, the k-th column
where
    FD: Fn(&[Dual], f64) -> Vec<Dual>,
{
    let (_, a, b) = eval_aug_jacobian_ad(x, theta, t, aug_ode_dual);
    (a, b)
}

/// ẋ, A = ∂f/∂x and the columns `B[k]` = ∂f/∂θ_k from 30 + N dual calls of the
/// augmented ODE (ẋ is the real part of the first).
pub fn eval_aug_jacobian_ad<FD>(
    x: &[f64; 30], theta: &[f64], t: f64, aug_ode_dual: &FD,
) -> ([f64; 30], Phi, Vec<[f64; 30]>)
where
    FD: Fn(&[Dual], f64) -> Vec<Dual>,
{
    let n_theta = theta.len();
    let mut zd: Vec<Dual> = x.iter().chain(theta).map(|&v| Dual::from_re(v)).collect();
    let mut f = [0.0; 30];
    let mut a = phi_zero();
    let mut b = vec![[0.0_f64; 30]; n_theta];
    for j in 0..30 + n_theta {
        zd[j].eps = 1.0;
        let fd = aug_ode_dual(&zd, t);
        if j == 0 { for i in 0..30 { f[i] = fd[i].re; } }
        if j < 30 {
            for i in 0..30 { a[i][j] = fd[i].eps; }
        } else {
            for i in 0..30 { b[j - 30][i] = fd[i].eps; }
        }
        zd[j].eps = 0.0;
    }
    (f, a, b)
}

/// Propagate state + full augmented STM Φ_aug with adaptive RK8(7).
///
/// Φ_aug is (30+N)×(30+N): top rows [Φ_xx | Φ_xθ] are propagated;
/// bottom rows [0 | I_N] are trivial (θ̇ = 0) and restored at output.
/// `_ode` is kept for compatibility (ẋ comes from the dual evaluations).
///
/// # Returns
/// `(times, x_states, phi_aug_flat_history)` where
/// `phi_aug_flat[step]` has (30+N)² elements, row-major, so in Python:
/// `phi_aug = np.fromfile(...).reshape(-1, 30+N, 30+N)`
pub fn propagate_augmented_rk87_ad<F, FD>(
    x0:           [f64; 30],
    theta0:       Vec<f64>,
    t0:           f64,
    tf:           f64,
    tol:          f64,
    _ode:         F,
    aug_ode_dual: FD,
    out_freq:     usize,
) -> (Vec<f64>, Vec<[f64; 30]>, Vec<Vec<f64>>)  // (times, states, phi_aug_flat)
where
    F:  Fn([f64; 30], f64) -> [f64; 30],
    FD: Fn(&[Dual], f64) -> Vec<Dual>,
{
    let n_theta = theta0.len();
    let mut y0 = vec![0.0; 930 + 30 * n_theta];
    y0[..30].copy_from_slice(&x0);
    for i in 0..30 { y0[30 + 31 * i] = 1.0; }
    let rhs = |t: f64, y: &[f64], dy: &mut [f64]| {
        let x: [f64; 30] = y[..30].try_into().unwrap();
        let (f, a, b) = eval_aug_jacobian_ad(&x, &theta0, t, &aug_ode_dual);
        dy[..30].copy_from_slice(&f);
        mat_mul_flat(&a, &y[30..930], 30, &mut dy[30..930]);
        if n_theta > 0 {
            mat_mul_flat(&a, &y[930..], n_theta, &mut dy[930..]);
            for i in 0..30 { for k in 0..n_theta { dy[930 + i * n_theta + k] += b[k][i]; } }
        }
    };
    let label = format!("rk87_aug (N_aug = {})", 30 + n_theta);
    let (times, ys) = solve_every_step(rhs, &y0, t0, tf, tol, out_freq, &label);
    let states = ys.iter().map(|y| y[..30].try_into().unwrap()).collect();
    let phis = ys.iter().map(|y| {
        let mut pxx = phi_zero();
        for i in 0..30 { pxx[i].copy_from_slice(&y[30 + 30 * i..60 + 30 * i]); }
        assemble_phi_aug(&pxx, &y[930..], n_theta)
    }).collect();
    (times, states, phis)
}

/// Assemble the full (30+N)×(30+N) Φ_aug from Φ_xx and Φ_xθ.
/// Bottom rows are [0 | I_N] (trivial since θ̇ = 0).
pub fn assemble_phi_aug(phi_xx: &Phi, phi_xt: &[f64], n_theta: usize) -> Vec<f64> {
    let n_aug = 30 + n_theta;
    let mut out = vec![0.0_f64; n_aug * n_aug];
    // Top-left: Φ_xx
    for i in 0..30 { for j in 0..30 { out[i * n_aug + j] = phi_xx[i][j]; } }
    // Top-right: Φ_xθ  (phi_xt[i*n_theta + k] = Φ_xθ[i][k])
    for i in 0..30 { for k in 0..n_theta { out[i * n_aug + 30 + k] = phi_xt[i * n_theta + k]; } }
    // Bottom-right: I_N
    for k in 0..n_theta { out[(30 + k) * n_aug + 30 + k] = 1.0; }
    out
}

// ── Point-evaluation interface for external OD filters ────────────────────────

/// Evaluate augmented dynamics ż and Jacobian A_aug at (z, t).
/// z = [x(30); θ(N)].  Returns:
///   - ż        : Vec of length 30+N   (θ̇ = 0 for last N entries)
///   - A_aug_flat: Vec of length (30+N)²  (row-major)
///     A_aug = | A  B |   `A[i][j]`=∂f_i/∂x_j,   `B[i][k]`=∂f_i/∂θ_k
///             | 0  0 |
pub fn eval_aug_dynamics_and_jacobian<FD>(
    x:            &[f64; 30],
    theta:        &[f64],
    t:            f64,
    aug_ode_dual: &FD,
) -> (Vec<f64>, Vec<f64>)
where
    FD: Fn(&[Dual], f64) -> Vec<Dual>,
{
    let n_theta = theta.len();
    let n_aug   = 30 + n_theta;

    // ż = [ẋ; 0] and the Jacobians A and B
    let (f, a, b_cols) = eval_aug_jacobian_ad(x, theta, t, aug_ode_dual);
    let mut zdot = f.to_vec();
    zdot.resize(n_aug, 0.0);

    // Assemble A_aug (n_aug × n_aug, row-major)
    let mut a_aug = vec![0.0_f64; n_aug * n_aug];
    for i in 0..30 {
        for j in 0..30 { a_aug[i * n_aug + j]      = a[i][j]; }
        for k in 0..n_theta { a_aug[i * n_aug + 30 + k] = b_cols[k][i]; }
    }
    (zdot, a_aug)
}

/// Augmented state + STM ODE RHS for external numerical integration (scipy etc.).
///
/// Input `z_phi_flat` has (30+N) + (30+N)² elements:
///   z_phi_flat[..30+N]   = z = [x; θ]
///   z_phi_flat[30+N..]   = Φ_aug flattened row-major, (30+N)×(30+N)
///
/// Returns same layout: [ż; A_aug · Φ_aug].
/// Initialize with z=[x₀; θ₀] and Φ_aug = I_{30+N}.
pub fn augmented_state_ode_rhs<FD>(
    z_phi_flat:   &[f64],
    t:            f64,
    aug_ode_dual: &FD,
) -> Vec<f64>
where
    FD: Fn(&[Dual], f64) -> Vec<Dual>,
{
    // Recover n_aug: n_aug² + n_aug = len → n_aug = (√(1+4·len) - 1)/2
    let len = z_phi_flat.len();
    let n_aug = (((-1.0 + (1.0 + 4.0 * len as f64).sqrt()) / 2.0).round()) as usize;
    let _n_theta = n_aug - 30;

    let z        = &z_phi_flat[..n_aug];
    let phi_flat = &z_phi_flat[n_aug..];
    let x: [f64; 30] = z[..30].try_into().unwrap();
    let theta = &z[30..];

    let (zdot, a_aug) = eval_aug_dynamics_and_jacobian(&x, theta, t, aug_ode_dual);

    // Φ̇_aug = A_aug · Φ_aug  (n_aug × n_aug matmul)
    let mut phi_dot = vec![0.0_f64; n_aug * n_aug];
    for i in 0..n_aug {
        for k in 0..n_aug {
            if a_aug[i * n_aug + k] == 0.0 { continue; }
            for j in 0..n_aug {
                phi_dot[i * n_aug + j] += a_aug[i * n_aug + k] * phi_flat[k * n_aug + j];
            }
        }
    }

    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(&zdot);
    out.extend_from_slice(&phi_dot);
    out
}

// ── Binary I/O for augmented output ──────────────────────────────────────────

/// Write Φ_aug history to `{dir}/phi_aug_out.bin` (little-endian f64).
/// Shape: (nsteps, 30+N, 30+N), row-major.
/// Read in Python: `np.fromfile(..., "<f8").reshape(-1, n_aug, n_aug)`.
pub fn write_phi_aug_bin(dir: &str, phi_augs: &[Vec<f64>]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(format!("{}/phi_aug_out.bin", dir))?);
    for pa in phi_augs {
        for &v in pa { f.write_all(&v.to_le_bytes())?; }
    }
    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::Dual;
    use crate::math3::Scalar;

    // Generic linear ODE:  ẋ[0] = x[1],  ẋ[1] = -x[0],  ẋ[i] = x[i] (i≥2)
    // Jacobian is constant:  A[0][1]=1, A[1][0]=-1, A[i][i]=1 (i≥2)
    fn linear_ode<T: Scalar>(x: [T; 30], _t: f64) -> [T; 30] {
        let mut out = [T::zero(); 30];
        out[0] = x[1];
        out[1] = -x[0];
        for i in 2..30 { out[i] = x[i]; }
        out
    }

    fn exact_jac() -> Phi {
        let mut a = phi_zero();
        a[0][1] =  1.0;
        a[1][0] = -1.0;
        for i in 2..30 { a[i][i] = 1.0; }
        a
    }

    #[test]
    fn ad_jacobian_is_exact() {
        let mut x0 = [1.0f64; 30];
        x0[0] = 1.23; x0[1] = -0.77;

        let jac = jacobian_ad(&x0, 0.0, &|x, t| linear_ode::<Dual>(x, t));
        let exact = exact_jac();

        let max_err = (0..30).flat_map(|i| (0..30).map(move |j| (jac[i][j] - exact[i][j]).abs()))
                             .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-14, "AD error = {max_err:.2e}  (should be ~machine eps)");
    }

    /// Ellipsoid binary (order 2) in a slightly eccentric, inclined orbit with
    /// tilted, spinning bodies: every block of the dynamics is non-trivial.
    fn binary() -> (crate::types::Params, [f64; 30]) {
        use crate::coefficients::{a_calc, b_calc, tk_calc};
        use crate::inertia::ell_mass_params_met;
        use crate::math3::{diag, mat_mul};
        let (ia, ta) = ell_mass_params_met(2, 2, 2.2e12, 420.0, 400.0, 380.0);
        let (ib, tb) = ell_mass_params_met(2, 2, 2.2e12, 100.0, 80.0, 66.0);
        let (ma, mb) = (ta.get(0, 0, 0), tb.get(0, 0, 0));
        let mut p = crate::types::Params {
            g: 6.674e-20, m: ma * mb / (ma + mb), nu: mb / (ma + mb),
            ta, tb, ia: diag(ia), ib: diag(ib),
            n: 2, tk: tk_calc(2).into(), a: a_calc(2).into(), b: b_calc(2).into(),
            flyby_toggle: 0, helio_toggle: 0, sg_toggle: 0, tt_toggle: 0,
            mplanet: 0.0, a_hyp: -1.0, e_hyp: 1.5, i_hyp: 0.0, raan_hyp: 0.0,
            om_hyp: 0.0, tau_hyp: 0.0, n_hyp: 0.0, msolar: 0.0,
            a_helio: 1.0, e_helio: 0.0, i_helio: 0.0, raan_helio: 0.0,
            om_helio: 0.0, tau_helio: 0.0, n_helio: 0.0,
            sol_rad: 0.0, au_def: 1.496e8, mean_motion: 0.0,
            love1: 0.0, love2: 0.0, refrad1: 1.0, refrad2: 1.0,
            rho_a: 1e12, rho_b: 1e12, eps1: 0.0, eps2: 0.0,
            ida: [[0.0; 3]; 3], idb: [[0.0; 3]; 3], msun: 2e30,
        };
        p.compute_lgvi_inertia();
        let rot = |axis: usize, a: f64| {
            let (s, c) = a.sin_cos();
            let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut m = crate::math3::IDENTITY;
            m[i][i] = c; m[i][j] = -s; m[j][i] = s; m[j][j] = c;
            m
        };
        let c = mat_mul(rot(2, 0.25), rot(0, 0.1));
        let mut x = [0.0; 30];
        x[..12].copy_from_slice(&[1.2, 0.05, 0.02, -1e-6, 1.6e-4, 1e-5,
                                  1e-6, -2e-6, 7.7e-4, 2e-6, 1e-6, 1.5e-4]);
        x[12] = 1.0; x[16] = 1.0; x[20] = 1.0;
        for r in 0..3 { x[21 + 3 * r..24 + 3 * r].copy_from_slice(&c[r]); }
        (p, x)
    }

    #[test]
    fn rk87_solve_lands_on_stops_both_directions() {
        // y'' = −y, y(0) = 1, y'(0) = 0  →  y = cos t.
        let f = |_t: f64, y: &[f64], dy: &mut [f64]| { dy[0] = y[1]; dy[1] = -y[0]; };
        let opts = Rk87Options { rtol: 1e-13, atol: 1e-13, ..Default::default() };
        for (t_eval, sign) in [(vec![0.0, 0.3, 0.3, 2.0, 7.5], 1.0), (vec![0.0, -1.0, -4.0], -1.0)] {
            let (ys, stats) = solve_at_times(f, &[1.0, 0.0], &t_eval, 2, &opts).unwrap();
            assert_eq!(ys.len(), t_eval.len());
            assert!(stats.accepted > 3, "{sign}: {stats:?}");
            for (y, &t) in ys.iter().zip(&t_eval) {
                assert!((y[0] - t.cos()).abs() < 1e-11, "t = {t}: {} vs {}", y[0], t.cos());
                assert!((y[1] + t.sin()).abs() < 1e-11, "t = {t}");
            }
        }
        assert!(solve_at_times(f, &[1.0, 0.0], &[0.0, 2.0, 1.0], 2, &opts).is_err());
    }

    #[test]
    fn solve_stm_matches_finite_differences_of_solve_state() {
        use crate::dynamics::hou_ode;
        use crate::types::promote_params;
        let (p, x0) = binary();
        let pd = promote_params::<Dual>(&p);
        let t_eval = [0.0, 1800.0, 5400.0];
        let opts = Rk87Options { rtol: 1e-13, atol: 1e-13, ..Default::default() };
        let (xs, phis, _) = solve_stm(x0, &t_eval, &opts, |x, t| hou_ode(x, t, &pd)).unwrap();
        let (xs_f64, _) = solve_state(x0, &t_eval, &opts, |x, t| hou_ode(x, t, &p)).unwrap();
        for k in 0..3 { for i in 0..30 { assert!((xs[k][i] - xs_f64[k][i]).abs() < 1e-11); } }

        // Columns of Φ at the last time against central differences.
        for (j, h) in [(0usize, 1e-5), (4, 1e-9), (8, 1e-9), (10, 1e-9)] {
            let shifted = |s: f64| {
                let mut x = x0; x[j] += s;
                solve_state(x, &t_eval, &opts, |x, t| hou_ode(x, t, &p)).unwrap().0[2]
            };
            let (up, down) = (shifted(h), shifted(-h));
            for i in 0..12 {
                let fd = (up[i] - down[i]) / (2.0 * h);
                let col_scale = (0..12).map(|r| phis[2][r][j].abs()).fold(0.0_f64, f64::max);
                assert!((phis[2][i][j] - fd).abs() < 1e-5 * col_scale,
                        "Φ[{i}][{j}] = {:.6e}, FD {fd:.6e}", phis[2][i][j]);
            }
        }
    }

    #[test]
    fn solve_augmented_matches_finite_differences_in_theta() {
        use crate::dynamics::{augmented_ode, hou_ode};
        use crate::math3::{add_m, diag};
        use crate::types::promote_params;
        let (p, x0) = binary();
        let pd = promote_params::<Dual>(&p);
        let idx = [(2usize, 0usize, 0usize), (0, 0, 2)];
        let theta: Vec<f64> = idx.iter().map(|&(i, j, k)| p.tb.get(i, j, k)).collect();
        let t_eval = [0.0, 3600.0];
        let opts = Rk87Options { rtol: 1e-13, atol: 1e-13, ..Default::default() };
        let (_, phis, _) = solve_augmented(x0, &theta, &t_eval, &opts,
            |z: &[Dual], t: f64| augmented_ode(z, t, &pd, &[], &idx)).unwrap();
        let n_aug = 32;
        // ∂x(t)/∂T_200 of the secondary: T_200 enters I_yy and I_zz.
        let h = 1e-6 * theta[0];
        let shifted = |s: f64| {
            let mut q = p.clone();
            q.tb.set(2, 0, 0, theta[0] + s);
            q.ib = add_m(q.ib, diag([0.0, s, s]));
            solve_state(x0, &t_eval, &opts, |x, t| hou_ode(x, t, &q)).unwrap().0[1]
        };
        let (up, down) = (shifted(h), shifted(-h));
        let col: Vec<f64> = (0..12).map(|i| phis[1][i * n_aug + 30]).collect();
        let scale = col.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(scale > 0.0);
        for i in 0..12 {
            let fd = (up[i] - down[i]) / (2.0 * h);
            assert!((col[i] - fd).abs() < 1e-5 * scale, "∂x[{i}]/∂T_200 = {:.6e}, FD {fd:.6e}", col[i]);
        }
        // Bottom rows are [0 | I].
        assert_eq!(phis[1][30 * n_aug + 30], 1.0);
        assert_eq!(phis[1][31 * n_aug + 0], 0.0);
    }

    #[test]
    fn fd_jacobian_close_to_ad() {
        let mut x0 = [1.0f64; 30];
        x0[0] = 1.23; x0[1] = -0.77;

        let ode      = |x, t| linear_ode::<f64>(x, t);
        let ode_dual = |x, t| linear_ode::<Dual>(x, t);
        let err = verify_jacobian(&x0, 0.0, &ode, &ode_dual);

        // FD truncation is O(h) ≈ 1.5e-8; AD is exact; difference is ~1e-8..1e-7
        assert!(err < 1e-5, "AD vs FD max diff = {err:.2e}  (expected < 1e-5)");
        println!("AD vs FD max |Δ| = {err:.3e}");
    }
}