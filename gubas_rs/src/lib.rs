//! # GUBAS-RS — General Use Binary Asteroid Simulator (Rust)
//!
//! ---
//!
//! ## Statement of Need
//!
//! Binary asteroid systems — two gravitationally bound rocky bodies — are among
//! the most informative objects for planetary science: their mutual orbit encodes
//! both masses, while the coupled spin–orbit evolution constrains the internal
//! mass distribution of each body.  Modelling this system accurately requires the
//! **Full Two-Body Problem (F2BP)**, in which both bodies are treated as extended,
//! non-spherical masses with arbitrary gravity fields.
//!
//! Existing open tools either approximate one or both bodies as point masses, or
//! lack the sensitivity analysis machinery needed for **orbit determination (OD)**
//! from spacecraft tracking data.  GUBAS-RS fills this gap by providing:
//!
//! 1. **High-fidelity F2BP dynamics** — mutual gravitational potential evaluated
//!    as a Hou 2016 series in inertia integrals T\_{ijk}, valid for any body shape.
//! 2. **Exact State Transition Matrix** — forward-mode automatic differentiation
//!    ([`dual`]) replaces finite differences; no step-size tuning, no truncation error.
//! 3. **Parameter sensitivity for gravity field estimation** — the augmented STM
//!    propagates ∂x/∂T\_{ijk} simultaneously for *both* bodies ([`stm`]), enabling
//!    direct use in batch least-squares or Kalman filters.
//! 4. **Stokes coefficient conversion** — the linear map
//!    ∂x/∂T\_{ijk} → ∂x/∂C\_{lm}/S\_{lm} ([`stokes`]) delivers partials in the
//!    spherical harmonic basis used by standard geodesy tools.
//! 5. **Python interface** — compiled via PyO3/maturin so that any Python OD
//!    framework can call the Rust core with zero subprocess overhead.
//!
//! ### Target audience
//!
//! - **Planetary scientists** modelling binary asteroid dynamics (e.g. Didymos–
//!   Dimorphos post-DART, binary near-Earth asteroids).
//! - **Astrodynamicists** building OD pipelines that need trajectory + STM from
//!   a single consistent F2BP model.
//! - **Researchers** studying DART/Hera mission science: gravity field recovery
//!   from radiometric tracking.
//!
//! ---
//!
//! ## Installation
//!
//! ### Prerequisites
//!
//! | Tool | Minimum version |
//! |---|---|
//! | Rust toolchain | ≥ 1.75 — install via [rustup.rs](https://rustup.rs) |
//! | Python | ≥ 3.8 |
//!
//! Python packages (`numpy`, `scipy`, `matplotlib`, `maturin`, `pytest`) are
//! listed in `requirements.txt` and installed automatically by `initialize.py`.
//!
//! ### Recommended: one-command setup
//!
//! Run `initialize.py` from the **repository root** once after cloning:
//!
//! ```bash
//! # Binary + Python extension (needed for OD / Python use):
//! python initialize.py --maturin
//!
//! # Binary only (no Python extension):
//! python initialize.py
//! ```
//!
//! This creates `.venv`, installs all Python dependencies from `requirements.txt`,
//! builds `gubas_rs/target/release/hou_cpp_final`, and (with `--maturin`) runs
//! `maturin develop --release` so that `import gubas_rs` works inside `.venv`.
//!
//! ### Manual setup
//!
//! ```bash
//! # 1. Python environment
//! python -m venv .venv && source .venv/bin/activate
//! pip install -r requirements.txt          # numpy scipy matplotlib maturin pytest
//!
//! # 2. Rust binary
//! cd gubas_rs && cargo build --release
//! # → gubas_rs/target/release/hou_cpp_final
//!
//! # 3. Python extension (for OD use)
//! maturin develop --release
//! python -c "import gubas_rs; print('ok')"
//! ```
//!
//! ---
//!
//! ## Module Overview
//!
//! | Module | Role |
//! |---|---|
//! | [`dynamics`] | F2BP ODE right-hand side (`hou_ode`) — 30-element state |
//! | [`integrators`] | RK4, Adams-Bashforth-Moulton, adaptive RK7(8), LGVI |
//! | [`dop853`] | Adaptive Dormand–Prince 8(5,3) with 7th-order dense output |
//! | [`series`] | Fused mutual-potential series: U, ∂U/∂r, ∂U/∂C in one pass |
//! | [`stm`] | STM and augmented-STM propagators (∂x/∂x₀ and ∂x/∂θ) |
//! | [`stokes`] | N\_{ijk} → C\_{lm}/S\_{lm} Stokes matrix (Tricarico 2008) |
//! | [`potential`] | Mutual gravitational potential and all partial derivatives |
//! | [`coefficients`] | Hou 2016 expansion coefficients (t\_k, a\_k, b\_k) |
//! | [`inertia`] | Inertia integrals T\_{ijk} from ellipsoid or polyhedron |
//! | [`orbit`] | Kepler's equation solver (elliptic + hyperbolic), elements → Cartesian |
//! | [`dual`] | Forward-mode dual number: `Dual = a + bε`, ε² = 0 |
//! | [`math3`] | 3-vector / 3×3-matrix primitives (`cross`, `inv`, `tilde`, …) |
//! | [`types`] | `Cube<T>`, `Params<T>` — generic simulation data structures |
//!
//! Every public function is documented with its arguments, return value, units,
//! and mathematical background.  See the sidebar for the full API reference.
//!
//! ---
//!
//! ## Example Usage
//!
//! ### Minimal Rust example — one RK4 step with point masses
//!
//! All physical units are **km / kg / s**.
//!
//! ```rust,ignore
//! use gubas_rs::{
//!     coefficients::{a_calc, b_calc, tk_calc},
//!     integrators::rk4_stack,
//!     math3::diag,
//!     types::{Cube, Params},
//! };
//!
//! // Body masses (Didymos system, kg)
//! let ma: f64 = 5.32e11;
//! let mb: f64 = 4.94e9;
//! let g:  f64 = 6.674e-20; // km³/(kg·s²)
//!
//! // Zeroth-order expansion: point masses
//! let n = 0usize;
//! let mut ta = Cube::new(n);  ta.set(0, 0, 0, ma);
//! let mut tb = Cube::new(n);  tb.set(0, 0, 0, mb);
//!
//! let mut params = Params {
//!     g, m: ma * mb / (ma + mb), nu: mb / (ma + mb),
//!     ta, tb,
//!     ia: diag([3.01e19, 3.01e19, 3.01e19]), // primary inertia tensor (kg·km²)
//!     ib: diag([5.0e16,  5.0e16,  5.0e16]),  // secondary inertia tensor
//!     n, tk: tk_calc(n).into(), a: a_calc(n).into(), b: b_calc(n).into(),
//!     flyby_toggle: 0, helio_toggle: 0, sg_toggle: 0, tt_toggle: 0,
//! #   mplanet: 0.0, a_hyp: -1.0, e_hyp: 1.5,
//! #   i_hyp: 0.0, raan_hyp: 0.0, om_hyp: 0.0, tau_hyp: 0.0, n_hyp: 0.0,
//! #   msolar: 0.0, a_helio: 1.0, e_helio: 0.0,
//! #   i_helio: 0.0, raan_helio: 0.0, om_helio: 0.0, tau_helio: 0.0, n_helio: 0.0,
//! #   sol_rad: 0.0, au_def: 1.496e8, mean_motion: 0.0,
//! #   love1: 0.0, love2: 0.0, refrad1: 1.0, refrad2: 1.0,
//! #   rho_a: 1e12, rho_b: 1e12, eps1: 0.0, eps2: 0.0,
//! #   ida: [[0.0; 3]; 3], idb: [[0.0; 3]; 3], msun: 2e30,
//! };
//! params.compute_lgvi_inertia();
//!
//! // Circular orbit initial state: r = [1.19 km, 0, 0], Cc = C = I₃
//! let a_orb = 1.19_f64;
//! let v_c   = (g * (ma + mb) / a_orb).sqrt();
//! let eye   = [1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
//! let x0: [f64; 30] = [
//!     a_orb, 0.0, 0.0,  0.0, v_c, 0.0,       // r (km), v (km/s)
//!     0.0, 0.0, 0.0,    0.0, 0.0, 0.0,        // ωc, ωs (rad/s)
//!     eye[0], eye[1], eye[2], eye[3], eye[4],
//!     eye[5], eye[6], eye[7], eye[8],          // Cc (row-major)
//!     eye[0], eye[1], eye[2], eye[3], eye[4],
//!     eye[5], eye[6], eye[7], eye[8],          // C  (row-major)
//! ];
//!
//! // Integrate 100 s at h = 1 s — writes output_t/ and output_x/
//! rk4_stack(0.0, 100.0, x0, 1.0, &params);
//! ```
//!
//! ### Full OD pipeline in Python
//!
//! After building the extension with `maturin develop --release`:
//!
//! ```python
//! import gubas, numpy as np
//! from gubas.stokes import convert_phi_xt_to_cs, cs_labels
//!
//! # 1. Build the augmented model (degree-2 gravity for both bodies) from the
//! #    example config; ic_input.txt and the inertia files go to example/run/
//! model = gubas.load_model(
//!     "example/data/hou_config.cfg", work_dir="example/run", augmented=True,
//!     min_degree_a=2, max_degree_a=2, min_degree_b=2, max_degree_b=2,
//! )
//! N_AUG = model.n_aug      # 30 + N_a + N_b  (e.g. 42 for deg-2 both)
//! theta0 = np.array(model.theta_nominal)
//! idx_a  = model.theta_indices_a  # list of (i,j,k) for primary T_{ijk}
//! idx_b  = model.theta_indices_b
//!
//! # 2. Build augmented initial conditions
//! x0  = ...  # 30-element state (km, km/s, rad/s, rotation matrices)
//! z0  = np.concatenate([x0, theta0])
//! y0  = np.concatenate([z0, np.eye(N_AUG).ravel()])   # state + Φ_aug
//!
//! # 3. Propagate in Rust (DOP853, exact AD Jacobian, dense output) ...
//! t = np.linspace(0.0, 7200.0, 121)
//! xs, phi_aug = model.propagate(t, x0=x0)          # (121, 30), (121, N_AUG, N_AUG)
//!
//! #    ... or with scipy on the same right-hand side
//! from scipy.integrate import solve_ivp
//! sol = solve_ivp(lambda t, y: model.eval_stm(y, t), [0.0, 7200.0], y0,
//!                 method="DOP853", rtol=1e-10, atol=1e-13)
//!
//! # 4. Convert inertia-integral partials to spherical harmonic C/S partials
//! #    (the body's mass in kg and reference radius in km make them physical)
//! phi_xta = phi_aug[:, :30, 30:30+model.n_theta_a]
//! phi_xcs_a, _, _ = convert_phi_xt_to_cs(phi_xta, idx_a, 2, 2, mass=model.mass_a, r0=0.660)
//! # phi_xcs_a[k]: (30, 5) — ∂x(tₖ)/∂[C20,C21,S21,C22,S22] primary
//! ```
//!
//! More complete examples are in `example/` (inputs in `example/data/`,
//! generated files in `example/run/`, figures in `example/figures/`):
//!
//! | Script | Demonstrates |
//! |---|---|
//! | `run_example.py` | Trajectory, energy and angular momentum conservation |
//! | `run_example_OD.py` | STM propagation, `DynamicsModel.eval` |
//! | `run_example_OD_stokes.py` | Single-body C/S partials |
//! | `run_example_OD_stokes_2.py` | **Both-body C/S partials**, validation vs Rust reference |
//! | `run_example_sensitivities_OD.py` | STM blocks, AD vs FD Jacobian |
//!
//! The Python package `gubas` builds a model from a config file in one call
//! (`gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")`),
//! `gubas.stokes` converts inertia-integral partials to C/S partials, and `gubas.scb` serves the
//! binary to the Scarabaeus OD framework as an ephemeris and a
//! `CustomDynamicModel` of its gravity.
//!
//! ---
//!
//! ## Automated Tests
//!
//! The test suite verifies every module against analytic reference values —
//! no floating-point tolerances are loosened beyond what the physics demands.
//!
//! ### Rust tests — 132 tests across all 13 modules
//!
//! ```bash
//! cd gubas_rs
//! cargo test
//! ```
//!
//! Expected:
//! ```text
//! running 132 tests
//! test coefficients::tests::a_calc_n0_monopole ... ok
//! ...
//! test result: ok. 132 passed; 0 failed; 0 ignored
//! ```
//!
//! Filter by module or test name:
//! ```bash
//! cargo test potential::     # only potential module
//! cargo test oblate_c20      # any test whose name contains "oblate_c20"
//! ```
//!
//! Key analytic checks performed (132 tests across all 13 modules):
//!
//! | Module | Tests | Representative checks |
//! |---|---:|---|
//! | [`coefficients`] | 20 | `factorial`, `t_ind` indexing, `tk_calc` analytic values, `a_calc`/`b_calc` seeds |
//! | [`dual`] | 16 | sin′ = cos, product/chain/quotient rules, powi at zero |
//! | [`math3`] | 17 | i×j = k, tilde↔cross, det(I) = 1, inv · self = I, norm, trace |
//! | [`stokes`] | 12 | sphere C₂ₘ = 0; oblate C₂₀ = −3/5; triaxial C₂₂ = 3; M·N = direct |
//! | [`inertia`] | 9 | Ellipsoid mass, T₂₀₀/T₀₂₀/T₀₀₂ analytic, sphere MOI equal, q\_ijk symmetry, inertia CSV formats |
//! | [`potential`] | 7 | order-0 recovers −G·M₁M₂/r and G·M₁M₂/r² force; transverse force = 0 |
//! | [`orbit`] | 10 | vis-viva; r·v = 0 at periapsis; circular |r| = a; Kepler residual < 1e-12 (elliptic and hyperbolic) |
//! | [`types`] | 19 | `Cube<T>` set/get/add/zeros; `compute_lgvi_inertia`; `ic_input.txt` and CSV parsing errors; ellipsoid integrals imply its inertia; `with_theta` updates inertia and masses |
//! | [`dynamics`] | 4 | centripetal acceleration = −G(M₁+M₂)/r²; zero torques for n=0; free rotation with products of inertia conserves energy and \|L\|; AD ∂ẋ/∂T₂₀₀ matches FD through potential and inertia |
//! | [`lgvi`] | 3 | outer product values and antisymmetry; monopole radial force |
//! | [`integrators`] | 4 | all four integrators produce non-NaN output of correct size |
//! | [`series`] | 4 | fused U, ∂U/∂r, ∂U/∂C = reference series (orders 0–5, also on duals); Newtonian point mass; J2 of a spheroid |
//! | [`dop853`] | 2 | dense output of a harmonic oscillator both ways; Kepler e = 0.5 |
//! | [`stm`] | 5 | AD Jacobian exact to machine eps; max\|AD−FD\| < 1e-5; outputs land on the requested times; Φ and Φ_xθ match finite differences |
//!
//! ### Python tests — 32 tests
//!
//! ```bash
//! # from the repo root
//! python3 -m pytest
//! ```
//!
//! `tests/test_stokes.py` (24 tests, `gubas.stokes`) needs only numpy;
//! `tests/test_python_api.py` (8 tests: config → `ic_input.txt`, `load_model`,
//! `gubas.scb`) skips the tests that build a model when the extension is not
//! installed.
//!
//! ```text
//! collected 32 items
//! ...
//! 32 passed in 0.6s
//! ```
//!
//! Filter by class or keyword:
//! ```bash
//! python3 -m pytest -k "TestStokesMatrix"
//! python3 -m pytest -k "oblate_c20"
//! ```
//!
//! `tests/conftest.py` adds the repository root to `sys.path` automatically —
//! no manual path setup is required.
//!
//! ### Rebuild and view the HTML documentation
//!
//! ```bash
//! cd gubas_rs
//! cargo doc --no-deps --open
//! # opens: gubas_rs/target/doc/gubas_rs/index.html
//! ```
//!
//! ---
//!
//! ## Contributing and Support
//!
//! See [`CONTRIBUTING.md`](https://github.com/giovannifereoli/GUBAS-RS/blob/master/CONTRIBUTING.md)
//! in the repository root for full guidelines.  In brief:
//!
//! - **Bug reports** — open a GitHub Issue with a minimal reproducible example.
//! - **Feature requests** — open an Issue describing the use-case.
//! - **Pull requests** — fork the repo, create a branch, add tests for any new
//!   code, run `cargo test` and `python3 -m pytest`, then open a PR against
//!   `master`.
//! - **Questions / support** — open a GitHub Discussion or contact the
//!   maintainer at `giovafere@gmail.com`.

#![allow(dead_code)]

pub mod coefficients;
pub mod dop853;
pub mod dual;
pub mod dynamics;
pub mod inertia;
pub mod integrators;
pub mod lgvi;
pub mod math3;
pub mod orbit;
pub mod potential;
pub mod series;
pub mod stm;
pub mod stokes;
pub mod types;

use std::path::Path;

use dynamics::augmented_ode;
use integrators::{abm, lgvi_integ, rk4_stack, rk87};
use types::{check_theta_indices, Initialization, Params};

#[cfg(feature = "extension-module")]
use pyo3::prelude::*;

// ── ic_read ───────────────────────────────────────────────────────────────────

/// Read `ic_input.txt` from the current working directory.
///
/// # Panics
/// If the file is missing or malformed.  [`Initialization::read`] returns the
/// error instead.
pub fn ic_read() -> Initialization {
    Initialization::read(Path::new(".")).unwrap_or_else(|e| panic!("{e}"))
}

/// Load the parameters from the inertia files named in `ics`, in the current
/// working directory, or panic with the reason.
fn load_params(ics: &Initialization) -> Params<f64> {
    Params::load(Path::new("."), ics).unwrap_or_else(|e| match e.kind() {
        std::io::ErrorKind::NotFound => panic!("{e}; run with Tgen = 1 to generate it"),
        _ => panic!("{e}"),
    })
}

// ── run_simulation ────────────────────────────────────────────────────────────

/// Run a full GUBAS simulation. Reads `ic_input.txt` from the current working
/// directory and writes binary output to `output_t/t_out.bin` and
/// `output_x/x_out.bin` in the same directory.
///
/// With `Tgen = 1` the inertia integrals and moments are computed from the
/// body shapes and saved to the files named in `ic_input.txt`; otherwise they
/// are loaded from those files.
pub fn run_simulation() {
    let ics = ic_read();
    let params = if ics.tgen == 1 {
        println!("Generating Inertia Integrals");
        Params::generate(Path::new("."), &ics).unwrap_or_else(|e| panic!("{e}"))
    } else {
        load_params(&ics)
    };

    println!("Integrating");
    match ics.integ {
        1 => { println!("RK4");     rk4_stack(ics.t0, ics.tf, ics.x0, ics.h, &params); }
        2 => { println!("LGVI");    lgvi_integ(ics.t0, ics.tf, ics.x0, ics.h, &params); }
        3 => { println!("RK 7(8)"); rk87(ics.t0, ics.tf, ics.x0, ics.tol, &params); }
        4 => { println!("ABM");     abm(ics.t0, ics.tf, ics.x0, ics.h, &params); }
        other => eprintln!("Unknown integrator flag: {}", other),
    }
}

// ── run_stm ───────────────────────────────────────────────────────────────────

/// Propagate the STM alongside the trajectory using forward-mode AD Jacobians.
///
/// Reads `ic_input.txt`, builds `Params<f64>` identically to `run_simulation`,
/// then:
///   1. Prints max |AD − FD| for the Jacobian at t₀ (sanity check).
///   2. Runs `propagate_stm_ad` (RK4 + exact dual-number Jacobian).
///   3. Writes binary output to `output_phi/`:
///      - `phi_out.bin`   — STM history Φ(t),  shape (nsteps, 30, 30) f64 LE
///      - `phi_t_out.bin` — times,              shape (nsteps,)        f64 LE
///      - `jac_ad.bin`    — Jacobian A at t₀ from AD, shape (30, 30)   f64 LE
///      - `jac_fd.bin`    — Jacobian A at t₀ from FD, shape (30, 30)   f64 LE
pub fn run_stm() {
    use dual::Dual;
    use dynamics::hou_ode;
    use stm::{
        eval_dynamics_and_jacobian, jacobian_ad, jacobian_fd,
        propagate_stm_rk87_ad, write_A_bin, write_phi_bin, write_phi_t_bin,
        write_x_bin, write_xdot_bin,
    };
    use types::promote_params;

    let ics = ic_read();
    let params = load_params(&ics);

    // promote once — all eps = 0 (params are constants, not differentiated)
    let params_dual = promote_params::<Dual>(&params);

    let ode      = |x: [f64;  30], t: f64| hou_ode(x, t, &params);
    let ode_dual = |x: [Dual; 30], t: f64| hou_ode(x, t, &params_dual);

    // ── Jacobian sanity check at t₀ ───────────────────────────────────────────
    println!("Computing Jacobian at t₀ via AD and FD ...");
    let f0     = hou_ode(ics.x0, ics.t0, &params);
    let jac_fd = jacobian_fd(&ics.x0, ics.t0, &f0, &ode);
    let jac_ad = jacobian_ad(&ics.x0, ics.t0, &ode_dual);

    let max_err = (0..30).flat_map(|i| (0..30).map(move |j|
        (jac_ad[i][j] - jac_fd[i][j]).abs()
    )).fold(0.0_f64, f64::max);
    println!("  Max |AD − FD| = {:.3e}  (FD truncation, expect ~1e-7..1e-8)", max_err);

    std::fs::create_dir_all("output_phi").unwrap();
    write_phi_bin("output_phi", &[jac_ad]).expect("write jac_ad");
    // re-use write_phi_bin for jac_fd by writing to a different file
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create("output_phi/jac_fd.bin").unwrap());
        for row in jac_fd.iter() {
            for &v in row.iter() { f.write_all(&v.to_le_bytes()).unwrap(); }
        }
    }
    // rename phi_out.bin → jac_ad.bin
    std::fs::rename("output_phi/phi_out.bin", "output_phi/jac_ad.bin").unwrap();

    // ── STM propagation — RK7(8) adaptive ────────────────────────────────────
    println!("Propagating STM: RK7(8) Dormand-Prince adaptive, tol={:.0e} ...",
             ics.tol);
    println!("  [13 stages per step, each with 1 f64 + 30 dual ODE evals]");

    let (ts, xs, phis) = propagate_stm_rk87_ad(
        ics.x0, ics.t0, ics.tf, ics.tol, ode, ode_dual, 1,
    );

    write_phi_bin("output_phi", &phis).expect("write phi");
    write_phi_t_bin("output_phi", &ts).expect("write phi_t");
    write_x_bin("output_phi", &xs).expect("write x");
    println!("  Written {} STM snapshots to output_phi/", phis.len());

    // ── Mode 2: evaluate (ẋ, A) at each recorded epoch ───────────────────────
    // Closures were moved into propagate_stm_rk87_ad; rebuild from still-live refs.
    println!("Evaluating dynamics and exact Jacobian at {} epochs ...", xs.len());
    let ode2      = |x: [f64;  30], t: f64| dynamics::hou_ode(x, t, &params);
    let ode_dual2 = |x: [Dual; 30], t: f64| dynamics::hou_ode(x, t, &params_dual);

    let mut xdots:  Vec<[f64; 30]> = Vec::with_capacity(xs.len());
    let mut jacobs: Vec<stm::Phi>  = Vec::with_capacity(xs.len());
    for (&xi, &ti) in xs.iter().zip(ts.iter()) {
        let (xdot, a) = eval_dynamics_and_jacobian(xi, ti, &ode2, &ode_dual2);
        xdots.push(xdot);
        jacobs.push(a);
    }

    write_xdot_bin("output_phi", &xdots).expect("write xdot");
    write_A_bin("output_phi", &jacobs).expect("write A");
    println!("  Written xdot_out.bin and A_out.bin to output_phi/");
}

// ── run_stm_augmented ─────────────────────────────────────────────────────────

/// Propagate trajectory + STM (Φ_xx) + inertia-parameter sensitivity (Φ_xθ).
///
/// θ = all T_{ijk} entries for the selected body at degrees [min_degree, max_degree].
/// The augmented state is z = [x(30); θ(N)], with θ̇ = 0 (parameters constant).
///
/// # Arguments
/// * `min_degree`, `max_degree` — harmonic degree range (e.g. 2, 2 for degree-2 only)
/// * `which_body`               — 0 = primary T_a,  1 = secondary T_b
///
/// Changing a degree-2 entry also changes the body's inertia tensor in the
/// rotational equations (see [`Params::with_theta`]), so Φ_xθ includes that
/// path.  Degree-1 entries are rejected (see [`check_theta_indices`]).
///
/// # Output — written to `output_phi_aug/`
/// * `phi_out.bin`     — Φ_xx (30×30) STM history,   (nsteps, 30, 30) f64 LE
/// * `phi_xt_out.bin`  — Φ_xθ (30×N) sensitivity,    (nsteps, 30, N)  f64 LE
/// * `phi_t_out.bin`   — times,                       (nsteps,)        f64 LE
/// * `x_out.bin`       — state trajectory,            (nsteps, 30)     f64 LE
/// * `theta_indices.txt` — (i j k) lines for column ordering of Φ_xθ
/// * `stokes_out.txt`    — C/S Stokes coefficients at t₀ (for reference radius r0)
pub fn run_stm_augmented(min_degree: usize, max_degree: usize, which_body: usize) {
    use dual::Dual;
    use dynamics::hou_ode;
    use stm::{propagate_augmented_rk87_ad, write_phi_aug_bin, write_phi_bin,
              write_phi_t_bin, write_x_bin};
    use stokes::{inertia_indices, nijk_to_clm_slm, Normalization};
    use types::promote_params;

    assert!(which_body <= 1, "which_body must be 0 (primary) or 1 (secondary), got {which_body}");
    let ics = ic_read();
    let params = load_params(&ics);

    // ── Select θ indices: all T_{ijk} at the requested degrees ───────────────
    let theta_indices = inertia_indices(min_degree, max_degree);
    check_theta_indices(&theta_indices, params.n).unwrap_or_else(|e| panic!("{e}"));
    let n_theta = theta_indices.len();

    let body = if which_body == 0 { &params.ta } else { &params.tb };
    let theta0: Vec<f64> = theta_indices.iter().map(|&(i, j, k)| body.get(i, j, k)).collect();

    println!("Augmented STM propagation:");
    println!("  Body: {}, degrees [{}, {}], N_theta = {}",
             if which_body == 0 { "primary" } else { "secondary" },
             min_degree, max_degree, n_theta);
    println!("  [Each stage: {} dual ODE evals for augmented Jacobian]", 30 + n_theta);

    // ── Augmented dual ODE: θ = z[30..] patched into the parameters ──────────
    let params_dual_base = promote_params::<Dual>(&params);
    let (idx_a, idx_b) = if which_body == 0 {
        (theta_indices.clone(), Vec::new())
    } else {
        (Vec::new(), theta_indices.clone())
    };
    let aug_ode_dual = move |z: &[Dual], t: f64| {
        augmented_ode(z, t, &params_dual_base, &idx_a, &idx_b)
    };

    // f64 ODE (trajectory only — theta is constant)
    let ode = |x: [f64; 30], t: f64| hou_ode(x, t, &params);

    // ── Propagate ─────────────────────────────────────────────────────────────
    let (ts, xs, phi_augs) = propagate_augmented_rk87_ad(
        ics.x0, theta0, ics.t0, ics.tf, ics.tol,
        ode, aug_ode_dual, 1,
    );
    println!("  {} snapshots, Φ_aug shape ({}, {})", ts.len(), 30+n_theta, 30+n_theta);

    // ── Write output ──────────────────────────────────────────────────────────
    let dir = "output_phi_aug";
    write_phi_aug_bin(dir, &phi_augs).expect("write phi_aug");
    write_phi_t_bin(dir, &ts).expect("write phi_t");
    write_x_bin(dir, &xs).expect("write x");
    // Also write Φ_xx (top-left 30×30 block) as standard phi_out.bin for compatibility
    let phi_xxs: Vec<stm::Phi> = phi_augs.iter().map(|pa| {
        let n_aug = 30 + n_theta;
        let mut pxx = stm::phi_zero();
        for i in 0..30 { for j in 0..30 { pxx[i][j] = pa[i * n_aug + j]; } }
        pxx
    }).collect();
    write_phi_bin(dir, &phi_xxs).expect("write phi_xx");

    // theta index legend
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(format!("{}/theta_indices.txt", dir)).unwrap());
        writeln!(f, "# k  i  j  k_idx  (T_a[i][j][k_idx] entries, degree l=i+j+k)").unwrap();
        for (k, &(ii, jj, kk)) in theta_indices.iter().enumerate() {
            writeln!(f, "{} {} {} {}", k, ii, jj, kk).unwrap();
        }
    }

    // Stokes at t₀
    let (body_ta, body_mass, r0) = if which_body == 0 {
        (&params.ta, params.ta.get(0,0,0), params.refrad1)
    } else {
        (&params.tb, params.tb.get(0,0,0), params.refrad2)
    };
    let cs = nijk_to_clm_slm(body_ta, body_mass, r0, max_degree, Normalization::Unnormalized);
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(format!("{}/stokes_out.txt", dir)).unwrap());
        writeln!(f, "# Unnormalized Stokes coefficients at t0, r0={:.4} km", r0).unwrap();
        writeln!(f, "# l  m  C_lm  S_lm").unwrap();
        for l in 0..=max_degree {
            for mm in 0..=l {
                writeln!(f, "{} {} {:.15e} {:.15e}",
                    l, mm, cs.c[l][mm], cs.s[l][mm]).unwrap();
            }
        }
    }
    println!("  Output written to {}/", dir);
    cs.print();
}

// ── run_stm_augmented_both ────────────────────────────────────────────────────

/// Same as `run_stm_augmented` but estimates inertia integrals for **both** bodies
/// simultaneously.  The augmented state is z = [x(30); θ_a(N_a); θ_b(N_b)].
///
/// * `min_degree_a/max_degree_a` — harmonic degree range for primary   T_a
/// * `min_degree_b/max_degree_b` — harmonic degree range for secondary T_b
///
/// Output (`output_phi_aug/`): same files as `run_stm_augmented`, but Φ_aug is
/// now (30+N_a+N_b)×(30+N_a+N_b).  `theta_indices.txt` has a `body` column
/// ('A' or 'B') so Python can split the Φ_xθ block back into Φ_xθ_a / Φ_xθ_b.
pub fn run_stm_augmented_both(
    min_degree_a: usize, max_degree_a: usize,
    min_degree_b: usize, max_degree_b: usize,
) {
    use dual::Dual;
    use dynamics::hou_ode;
    use stm::{propagate_augmented_rk87_ad, write_phi_aug_bin, write_phi_bin,
              write_phi_t_bin, write_x_bin};
    use stokes::{inertia_indices, nijk_to_clm_slm, Normalization};
    use types::promote_params;

    let ics = ic_read();
    let params = load_params(&ics);

    let theta_indices_a = inertia_indices(min_degree_a, max_degree_a);
    let theta_indices_b = inertia_indices(min_degree_b, max_degree_b);
    for (label, idx) in [("primary", &theta_indices_a), ("secondary", &theta_indices_b)] {
        check_theta_indices(idx, params.n).unwrap_or_else(|e| panic!("{label}: {e}"));
    }
    let n_a = theta_indices_a.len();
    let n_b = theta_indices_b.len();
    let n_theta = n_a + n_b;

    let mut theta0: Vec<f64> = theta_indices_a.iter()
        .map(|&(i,j,k)| params.ta.get(i,j,k)).collect();
    theta0.extend(theta_indices_b.iter().map(|&(i,j,k)| params.tb.get(i,j,k)));

    println!("Augmented STM propagation (both bodies):");
    println!("  Primary   degrees [{}, {}], N_a = {}", min_degree_a, max_degree_a, n_a);
    println!("  Secondary degrees [{}, {}], N_b = {}", min_degree_b, max_degree_b, n_b);
    println!("  N_theta = {},  N_aug = {}", n_theta, 30 + n_theta);

    let params_dual_base = promote_params::<Dual>(&params);
    let (idx_a, idx_b) = (theta_indices_a.clone(), theta_indices_b.clone());
    let aug_ode_dual = move |z: &[Dual], t: f64| {
        augmented_ode(z, t, &params_dual_base, &idx_a, &idx_b)
    };

    let ode = |x: [f64; 30], t: f64| hou_ode(x, t, &params);

    let (ts, xs, phi_augs) = propagate_augmented_rk87_ad(
        ics.x0, theta0, ics.t0, ics.tf, ics.tol, ode, aug_ode_dual, 1,
    );
    println!("  {} snapshots, Φ_aug ({}, {})", ts.len(), 30+n_theta, 30+n_theta);

    let dir = "output_phi_aug";
    write_phi_aug_bin(dir, &phi_augs).expect("write phi_aug");
    write_phi_t_bin(dir, &ts).expect("write phi_t");
    write_x_bin(dir, &xs).expect("write x");
    let phi_xxs: Vec<stm::Phi> = phi_augs.iter().map(|pa| {
        let n_aug = 30 + n_theta;
        let mut pxx = stm::phi_zero();
        for i in 0..30 { for j in 0..30 { pxx[i][j] = pa[i * n_aug + j]; } }
        pxx
    }).collect();
    write_phi_bin(dir, &phi_xxs).expect("write phi_xx");

    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(format!("{}/theta_indices.txt", dir)).unwrap());
        writeln!(f, "# col  body  i  j  k").unwrap();
        for (k, &(ii,jj,kk)) in theta_indices_a.iter().enumerate() {
            writeln!(f, "{}  A  {} {} {}", k, ii, jj, kk).unwrap();
        }
        for (k, &(ii,jj,kk)) in theta_indices_b.iter().enumerate() {
            writeln!(f, "{}  B  {} {} {}", n_a + k, ii, jj, kk).unwrap();
        }
    }

    let cs_a = nijk_to_clm_slm(&params.ta, params.ta.get(0,0,0), params.refrad1,
                                max_degree_a, Normalization::Unnormalized);
    let cs_b = nijk_to_clm_slm(&params.tb, params.tb.get(0,0,0), params.refrad2,
                                max_degree_b, Normalization::Unnormalized);
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(format!("{}/stokes_out.txt", dir)).unwrap());
        writeln!(f, "# Stokes at t0, r0_A={:.4} km, r0_B={:.4} km.  Body A then B.",
                 params.refrad1, params.refrad2).unwrap();
        writeln!(f, "# body  l  m  C_lm  S_lm").unwrap();
        for l in 0..=max_degree_a {
            for mm in 0..=l {
                writeln!(f, "A {} {} {:.15e} {:.15e}", l, mm, cs_a.c[l][mm], cs_a.s[l][mm]).unwrap();
            }
        }
        for l in 0..=max_degree_b {
            for mm in 0..=l {
                writeln!(f, "B {} {} {:.15e} {:.15e}", l, mm, cs_b.c[l][mm], cs_b.s[l][mm]).unwrap();
            }
        }
    }
    println!("  Output written to {}/", dir);
}

// ── Python module (only compiled with --features extension-module) ────────────

/// Changes the working directory for the life of the guard and restores the
/// previous one when dropped, also when the run panics, so a `work_dir`
/// argument does not leak into the calling Python process.
#[cfg(feature = "extension-module")]
struct WorkDir {
    previous: Option<std::path::PathBuf>,
}

#[cfg(feature = "extension-module")]
impl WorkDir {
    fn enter(dir: Option<&str>) -> PyResult<Self> {
        let Some(dir) = dir else { return Ok(Self { previous: None }) };
        let previous = std::env::current_dir()?;
        std::env::set_current_dir(dir)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{dir}: {e}")))?;
        Ok(Self { previous: Some(previous) })
    }
}

#[cfg(feature = "extension-module")]
impl Drop for WorkDir {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            let _ = std::env::set_current_dir(previous);
        }
    }
}

/// Run a GUBAS simulation from Python.
///
/// Reads `ic_input.txt` from `work_dir` (defaults to the current working
/// directory) and writes output binary files to the same location.  The
/// working directory is restored afterwards.
///
/// ```python
/// import gubas_rs
/// gubas_rs.run()                   # use Python's current working directory
/// gubas_rs.run("/path/to/run_dir") # run in a specific directory
/// ```
#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (work_dir=None))]
fn run(work_dir: Option<&str>) -> PyResult<()> {
    let _cwd = WorkDir::enter(work_dir)?;
    run_simulation();
    Ok(())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (work_dir=None))]
fn run_stm_py(work_dir: Option<&str>) -> PyResult<()> {
    let _cwd = WorkDir::enter(work_dir)?;
    run_stm();
    Ok(())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (min_degree=2, max_degree=2, which_body=0, work_dir=None))]
fn run_stm_augmented_py(
    min_degree: usize,
    max_degree: usize,
    which_body: usize,
    work_dir:   Option<&str>,
) -> PyResult<()> {
    if which_body > 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "which_body must be 0 (primary) or 1 (secondary), got {which_body}")));
    }
    let _cwd = WorkDir::enter(work_dir)?;
    run_stm_augmented(min_degree, max_degree, which_body);
    Ok(())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (min_degree_a=2, max_degree_a=2, min_degree_b=2, max_degree_b=2, work_dir=None))]
fn run_stm_augmented_both_py(
    min_degree_a: usize, max_degree_a: usize,
    min_degree_b: usize, max_degree_b: usize,
    work_dir: Option<&str>,
) -> PyResult<()> {
    let _cwd = WorkDir::enter(work_dir)?;
    run_stm_augmented_both(min_degree_a, max_degree_a, min_degree_b, max_degree_b);
    Ok(())
}

// ── Python helpers ────────────────────────────────────────────────────────────

/// Perturbation switches of `ic_input.txt` (0 = off, 1 = on), by name.
#[cfg(feature = "extension-module")]
fn toggle_map<T>(p: &Params<T>) -> std::collections::BTreeMap<&'static str, i32> {
    [("flyby", p.flyby_toggle), ("helio", p.helio_toggle),
     ("solar_gravity", p.sg_toggle), ("tidal_torque", p.tt_toggle)]
        .into_iter()
        .collect()
}

#[cfg(feature = "extension-module")]
mod py_util {
    use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    /// A 1-D float vector from a numpy array (no copy of the Python object
    /// graph) or any sequence of numbers.
    pub fn vec_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
        if let Ok(a) = obj.extract::<PyReadonlyArray1<f64>>() {
            return Ok(a.as_slice().map(<[f64]>::to_vec).unwrap_or_else(|_| a.as_array().to_vec()));
        }
        if let Ok(a) = obj.downcast::<numpy::PyUntypedArray>() {
            if a.ndim() != 1 {
                return Err(PyValueError::new_err(format!("{name} must be one-dimensional, got shape {:?}", a.shape())));
            }
        }
        obj.extract::<Vec<f64>>()
            .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D sequence of numbers")))
    }

    /// A vector of exactly `n` floats.
    pub fn vec_n(obj: &Bound<'_, PyAny>, n: usize, name: &str) -> PyResult<Vec<f64>> {
        let v = vec_f64(obj, name)?;
        if v.len() != n {
            return Err(PyValueError::new_err(format!("{name} must have {n} elements, got {}", v.len())));
        }
        Ok(v)
    }

    pub fn state(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 30]> {
        Ok(vec_n(obj, 30, name)?.try_into().unwrap())
    }

    pub fn arr1<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, v)
    }

    pub fn arr2<'py>(py: Python<'py>, v: Vec<f64>, rows: usize, cols: usize) -> Bound<'py, PyArray2<f64>> {
        PyArray1::from_vec_bound(py, v).reshape([rows, cols]).expect("rows·cols elements")
    }

    pub fn arr3<'py>(py: Python<'py>, v: Vec<f64>, d0: usize, d1: usize, d2: usize) -> Bound<'py, PyArray3<f64>> {
        PyArray1::from_vec_bound(py, v).reshape([d0, d1, d2]).expect("d0·d1·d2 elements")
    }

    pub fn value_error(e: impl std::fmt::Display) -> PyErr { PyValueError::new_err(e.to_string()) }
}

/// Parameters of a run directory: from the inertia files, or computed from
/// the body shapes (and written to those files) when `generate` is true.
#[cfg(feature = "extension-module")]
fn load_run(work_dir: Option<&str>, generate: bool) -> PyResult<(Initialization, Params<f64>)> {
    let dir = Path::new(work_dir.unwrap_or("."));
    let ics = Initialization::read(dir)?;
    let params = if generate { Params::generate(dir, &ics)? } else {
        Params::load(dir, &ics).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => pyo3::exceptions::PyFileNotFoundError::new_err(
                format!("{e}; pass generate=True to compute the inertia integrals from the shapes")),
            _ => e.into(),
        })?
    };
    Ok((ics, params))
}

/// Total energy E (kg·km²/s²) and inertial angular momentum H (kg·km²/s, N
/// frame) of the binary at state `x`.
fn energy_momentum(x: &[f64; 30], p: &Params<f64>) -> (f64, [f64; 3]) {
    use math3::*;
    let r  = [x[0], x[1], x[2]];
    let v  = [x[3], x[4], x[5]];
    let wc = [x[6], x[7], x[8]];
    let cc = [[x[12], x[13], x[14]], [x[15], x[16], x[17]], [x[18], x[19], x[20]]];
    let c  = [[x[21], x[22], x[23]], [x[24], x[25], x[26]], [x[27], x[28], x[29]]];
    let ws_b = mat_vec(transpose(c), [x[9], x[10], x[11]]);
    let u = series::mutual_partials(p.g, &series::series(p.n), r, c, &p.ta, &p.tb).u;
    let kin = 0.5 * p.m * dot(v, v) + 0.5 * dot(wc, mat_vec(p.ia, wc)) + 0.5 * dot(ws_b, mat_vec(p.ib, ws_b));
    let (r_n, v_n) = (mat_vec(cc, r), mat_vec(cc, v));
    let h = add_v(add_v(scale_v(p.m, cross(r_n, v_n)), mat_vec(cc, mat_vec(p.ia, wc))),
                  mat_vec(mat_mul(cc, c), mat_vec(p.ib, ws_b)));
    (u + kin, h)
}

/// Gravity acceleration (km/s²) at body-frame point `r` (km) of one body of
/// the parameters (0 = primary, 1 = secondary) and its gradient ∂a/∂r (1/s²).
fn body_field(p: &Params<f64>, body: usize, r: [f64; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    use dual::Dual;
    let t = if body == 0 { &p.ta } else { &p.tb };
    let a = series::field_acceleration(p.g, p.n, t, r);
    let td = t.promote::<Dual>();
    let mut grad = [[0.0; 3]; 3];
    for j in 0..3 {
        let mut rd = r.map(Dual::from_re);
        rd[j].eps = 1.0;
        let ad = series::field_acceleration(Dual::from_re(p.g), p.n, &td, rd);
        for i in 0..3 { grad[i][j] = ad[i].eps; }
    }
    (a, grad)
}

// ── DynamicsModel — callable OD interface ─────────────────────────────────────

/// F2BP dynamics of a binary, loaded once from a run directory.
///
/// ```python
/// import gubas_rs, numpy as np
///
/// model = gubas_rs.DynamicsModel("example/run")   # ic_input.txt + inertia files
///
/// xdot, A = model.eval(model.x0, 0.0)         # ẋ (30,), A = ∂f/∂x (30, 30), exact AD
/// t = np.linspace(0.0, 7200.0, 121)
/// x = model.propagate(t)                      # (121, 30), adaptive DOP853 in Rust
/// x, phi = model.propagate(t, stm=True)       # + Φ(t, t0) (121, 30, 30)
/// ```
///
/// Units are km, kg, s and rad.  State layout (30): r, v (A frame), ω_A,
/// ω_B (A frame), C_A→N and C_B→A (row-major).
#[cfg(feature = "extension-module")]
#[pyclass(frozen)]
pub struct DynamicsModel {
    params:      Params<f64>,
    params_dual: Params<dual::Dual>,
    ics:         Initialization,
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl DynamicsModel {
    /// Load the model from `ic_input.txt` and the inertia files it names, in
    /// `work_dir` (default: the current directory).  With `generate=True` the
    /// inertia integrals and moments are first computed from the body shapes
    /// and written to those files.  The process working directory is not changed.
    #[new]
    #[pyo3(signature = (work_dir=None, generate=false))]
    fn new(work_dir: Option<&str>, generate: bool) -> PyResult<Self> {
        let (ics, params) = load_run(work_dir, generate)?;
        let params_dual = types::promote_params::<dual::Dual>(&params);
        Ok(DynamicsModel { params, params_dual, ics })
    }

    fn __repr__(&self) -> String {
        format!("DynamicsModel(order={}, mass_a={:.6e} kg, mass_b={:.6e} kg)",
                self.params.n, self.params.ta.get(0, 0, 0), self.params.tb.get(0, 0, 0))
    }

    /// Gravitational constant G (km³/(kg·s²)).
    #[getter]
    fn g(&self) -> f64 { self.params.g }

    /// Expansion order of the mutual potential.
    #[getter]
    fn order(&self) -> usize { self.params.n }

    /// Primary mass T_a[0,0,0] (kg).
    #[getter]
    fn mass_a(&self) -> f64 { self.params.ta.get(0, 0, 0) }

    /// Secondary mass T_b[0,0,0] (kg).
    #[getter]
    fn mass_b(&self) -> f64 { self.params.tb.get(0, 0, 0) }

    /// Primary inertia tensor in its body frame (kg·km²), as rows.
    #[getter]
    fn inertia_a(&self) -> [[f64; 3]; 3] { self.params.ia }

    /// Secondary inertia tensor in its body frame (kg·km²), as rows.
    #[getter]
    fn inertia_b(&self) -> [[f64; 3]; 3] { self.params.ib }

    /// Initial state of `ic_input.txt` (30,).
    #[getter]
    fn x0<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> { py_util::arr1(py, self.ics.x0.to_vec()) }

    /// Start time of `ic_input.txt` (s).
    #[getter]
    fn t0(&self) -> f64 { self.ics.t0 }

    /// Final time of `ic_input.txt` (s).
    #[getter]
    fn tf(&self) -> f64 { self.ics.tf }

    /// Perturbation switches of `ic_input.txt`: `flyby`, `helio`,
    /// `solar_gravity`, `tidal_torque` (0 = off, 1 = on).
    #[getter]
    fn toggles(&self) -> std::collections::BTreeMap<&'static str, i32> { toggle_map(&self.params) }

    /// Inertia integrals T_ijk of the primary (0) or secondary (1), as an
    /// (n+1, n+1, n+1) array indexed [i, j, k] (kg·km^(i+j+k)).
    fn inertia_integrals<'py>(&self, py: Python<'py>, body: usize) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
        let t = match body { 0 => &self.params.ta, 1 => &self.params.tb,
            _ => return Err(py_util::value_error("body must be 0 (primary) or 1 (secondary)")) };
        let s = t.order + 1;
        let mut v = Vec::with_capacity(s * s * s);
        for i in 0..s { for j in 0..s { for k in 0..s { v.push(t.get(i, j, k)); } } }
        Ok(py_util::arr3(py, v, s, s, s))
    }

    /// Reference radius of the primary (0) or secondary (1) from
    /// `ic_input.txt` (km).
    fn reference_radius(&self, body: usize) -> PyResult<f64> {
        match body { 0 => Ok(self.params.refrad1), 1 => Ok(self.params.refrad2),
            _ => Err(py_util::value_error("body must be 0 (primary) or 1 (secondary)")) }
    }

    /// Spherical-harmonic Stokes coefficients of one body (Tricarico 2008).
    ///
    /// Args:
    ///     body: 0 = primary, 1 = secondary.
    ///     max_degree: highest degree l (≤ the expansion order).
    ///     r0: reference radius (km); default: that of `ic_input.txt`.
    ///     normalized: fully normalized (4π, geodesy) instead of unnormalized.
    ///
    /// Returns (C, S), each (max_degree+1, max_degree+1) with [l, m] for m ≤ l.
    #[pyo3(signature = (body, max_degree=2, r0=None, normalized=false))]
    fn stokes<'py>(&self, py: Python<'py>, body: usize, max_degree: usize, r0: Option<f64>, normalized: bool)
        -> PyResult<(Bound<'py, numpy::PyArray2<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let r0 = match r0 { Some(r) => r, None => self.reference_radius(body)? };
        let t = if body == 0 { &self.params.ta } else { &self.params.tb };
        if max_degree > t.order {
            return Err(py_util::value_error(format!("max_degree {max_degree} exceeds the integrals' order {}", t.order)));
        }
        let norm = if normalized { stokes::Normalization::FullyNormalized } else { stokes::Normalization::Unnormalized };
        let cs = stokes::nijk_to_clm_slm(t, t.get(0, 0, 0), r0, max_degree, norm);
        let s = max_degree + 1;
        let (mut c, mut sv) = (vec![0.0; s * s], vec![0.0; s * s]);
        for l in 0..s { for m in 0..=l { c[l * s + m] = cs.c[l][m]; sv[l * s + m] = cs.s[l][m]; } }
        Ok((py_util::arr2(py, c, s, s), py_util::arr2(py, sv, s, s)))
    }

    /// Evaluate ẋ = f(x, t) and A = ∂f/∂x at one point via exact AD.
    ///
    /// Returns `(xdot, A)`: arrays of shape (30,) and (30, 30).
    fn eval<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>, t: f64)
        -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let xa = py_util::state(x, "x")?;
        let ode_dual = |xi: [dual::Dual; 30], ti: f64| dynamics::hou_ode(xi, ti, &self.params_dual);
        let (xdot, a) = stm::eval_with_jacobian_ad(&xa, t, &ode_dual);
        Ok((py_util::arr1(py, xdot.to_vec()), py_util::arr2(py, a.concat(), 30, 30)))
    }

    /// ẋ = f(x, t) only (f64, no Jacobian).  Shape (30,).
    fn rhs<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>, t: f64) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let xa = py_util::state(x, "x")?;
        Ok(py_util::arr1(py, dynamics::hou_ode(xa, t, &self.params).to_vec()))
    }

    /// Augmented ODE RHS for external integrators (scipy, MATLAB, etc.).
    ///
    /// State layout (930,): xphi[0:30] = x, xphi[30:] = Φ row-major.
    /// Returns [ẋ; vec(A·Φ)] in the same layout.
    fn eval_augmented<'py>(&self, py: Python<'py>, xphi: &Bound<'py, PyAny>, t: f64)
        -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let xa: [f64; 930] = py_util::vec_n(xphi, 930, "xphi")?.try_into().unwrap();
        let ode      = |xi: [f64;        30], ti: f64| dynamics::hou_ode(xi, ti, &self.params);
        let ode_dual = |xi: [dual::Dual; 30], ti: f64| dynamics::hou_ode(xi, ti, &self.params_dual);
        Ok(py_util::arr1(py, stm::augmented_ode_rhs(xa, t, &ode, &ode_dual).to_vec()))
    }

    /// Propagate with the adaptive Dormand–Prince 8(5,3) integrator (DOP853)
    /// in Rust.  Steps are chosen by the error control alone and the states at
    /// `t_eval` (s, monotonic, forward or backward; the first is the initial
    /// epoch) come from its 7th-order dense output, so dense output grids
    /// cost no extra steps.
    ///
    /// Args:
    ///     t_eval: output times; `t_eval[0]` is the epoch of `x0`.
    ///     x0: initial state (30,); default: that of `ic_input.txt`.
    ///     stm: also propagate Φ(t, t_eval[0]) with the exact AD Jacobian.
    ///     rtol, atol: tolerances on each state component (km, km/s, rad/s, -).
    ///
    /// Returns:
    ///     x (n, 30), or (x, phi) with phi (n, 30, 30) when `stm=True`.
    #[pyo3(signature = (t_eval, x0=None, stm=false, rtol=1e-12, atol=1e-12))]
    fn propagate<'py>(&self, py: Python<'py>, t_eval: &Bound<'py, PyAny>, x0: Option<&Bound<'py, PyAny>>,
                      stm: bool, rtol: f64, atol: f64) -> PyResult<PyObject> {
        let t_eval = py_util::vec_f64(t_eval, "t_eval")?;
        let x0 = match x0 { Some(x) => py_util::state(x, "x0")?, None => self.ics.x0 };
        let opts = integrators::Rk87Options { rtol, atol, ..Default::default() };
        let n = t_eval.len();
        if stm {
            let (xs, phis, _) = py.allow_threads(|| stm::solve_stm(x0, &t_eval, &opts,
                |x, t| dynamics::hou_ode(x, t, &self.params_dual))).map_err(py_util::value_error)?;
            let x = py_util::arr2(py, xs.concat(), n, 30);
            let phi = py_util::arr3(py, phis.iter().flat_map(|p| p.concat()).collect(), n, 30, 30);
            Ok((x, phi).into_py(py))
        } else {
            let (xs, _) = py.allow_threads(|| stm::solve_state(x0, &t_eval, &opts,
                |x, t| dynamics::hou_ode(x, t, &self.params))).map_err(py_util::value_error)?;
            Ok(py_util::arr2(py, xs.concat(), n, 30).into_py(py))
        }
    }

    /// Total energy E (kg·km²/s²) and inertial angular momentum H (kg·km²/s)
    /// of states `x` (30,) or (n, 30).  Returns (E, H) with shapes () and (3,)
    /// or (n,) and (n, 3).
    fn energy_momentum<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        if let Ok(rows) = x.extract::<numpy::PyReadonlyArray2<f64>>() {
            let a = rows.as_array();
            if a.ncols() != 30 { return Err(py_util::value_error("x must have 30 columns")); }
            let (mut e, mut h) = (Vec::with_capacity(a.nrows()), Vec::with_capacity(3 * a.nrows()));
            for row in a.rows() {
                let xi: [f64; 30] = std::array::from_fn(|i| row[i]);
                let (ei, hi) = energy_momentum(&xi, &self.params);
                e.push(ei);
                h.extend_from_slice(&hi);
            }
            let n = e.len();
            return Ok((py_util::arr1(py, e), py_util::arr2(py, h, n, 3)).into_py(py));
        }
        let (e, h) = energy_momentum(&py_util::state(x, "x")?, &self.params);
        Ok((e, py_util::arr1(py, h.to_vec())).into_py(py))
    }

    /// Gravity of one body alone at points `r` given in that body's frame.
    ///
    /// Args:
    ///     r: point (3,) or points (n, 3), km, in the body frame.
    ///     body: 0 = primary, 1 = secondary.
    ///
    /// Returns (a, da_dr): acceleration (km/s²) and its gradient (1/s²), of
    /// shapes (3,) and (3, 3), or (n, 3) and (n, 3, 3).  The series is that
    /// of the mutual potential with a point mass, to the model's order; it
    /// holds outside the body's circumscribing sphere.
    #[pyo3(signature = (r, body=0))]
    fn field_acceleration<'py>(&self, py: Python<'py>, r: &Bound<'py, PyAny>, body: usize) -> PyResult<PyObject> {
        if body > 1 { return Err(py_util::value_error("body must be 0 (primary) or 1 (secondary)")); }
        if let Ok(rows) = r.extract::<numpy::PyReadonlyArray2<f64>>() {
            let a = rows.as_array();
            if a.ncols() != 3 { return Err(py_util::value_error("r must have 3 columns")); }
            let (mut acc, mut grad) = (Vec::new(), Vec::new());
            for row in a.rows() {
                let (ai, gi) = body_field(&self.params, body, [row[0], row[1], row[2]]);
                acc.extend_from_slice(&ai);
                grad.extend(gi.concat());
            }
            let n = a.nrows();
            return Ok((py_util::arr2(py, acc, n, 3), py_util::arr3(py, grad, n, 3, 3)).into_py(py));
        }
        let ri: [f64; 3] = py_util::vec_n(r, 3, "r")?.try_into().unwrap();
        let (a, g) = body_field(&self.params, body, ri);
        Ok((py_util::arr1(py, a.to_vec()), py_util::arr2(py, g.concat(), 3, 3)).into_py(py))
    }
}

// ── AugmentedDynamicsModel ───────────────────────────────────────────────────

/// Augmented dynamics model for simultaneous OD of both bodies.
///
/// Exposes the augmented system z = [x(30); θ_a(N_a); θ_b(N_b)] where:
///   - x      : standard 30-element F2BP state (pos, vel, attitude, angular vel)
///   - θ_a    : primary   inertia integrals T_a[i,j,k] at selected degrees
///   - θ_b    : secondary inertia integrals T_b[i,j,k] at selected degrees
///
/// **Augmented Jacobian block structure** (n_aug = 30 + N_a + N_b):
///
/// ```text
///   A_aug = | A   B_a  B_b |    A[i,j]  = ∂f_i/∂x_j
///           | 0   0    0   |    B_a[i,k] = ∂f_i/∂θ_a_k
///           | 0   0    0   |    B_b[i,k] = ∂f_i/∂θ_b_k
/// ```
///
/// **Φ_aug block structure:**
///
/// ```text
///   Φ_aug = | Φ_xx   Φ_xθ_a   Φ_xθ_b |   ← 30 rows (propagated)
///           | 0      I_Na     0       |   ← N_a rows (trivial: θ̇=0)
///           | 0      0        I_Nb    |   ← N_b rows (trivial: θ̇=0)
/// ```
///
/// # Example
///
/// ```python
/// import gubas_rs, numpy as np
///
/// model = gubas_rs.AugmentedDynamicsModel(2, 2, 2, 2, work_dir="example/run")
/// t = np.linspace(0.0, 7200.0, 121)
/// x, phi_aug = model.propagate(t)                 # (121, 30), (121, n_aug, n_aug)
/// phi_xta = phi_aug[:, :30, 30:30 + model.n_theta_a]   # ∂x/∂θ_a
/// phi_xtb = phi_aug[:, :30, 30 + model.n_theta_a:]     # ∂x/∂θ_b
/// ```
#[cfg(feature = "extension-module")]
#[pyclass(frozen)]
pub struct AugmentedDynamicsModel {
    params_dual_base: Params<dual::Dual>,
    theta_indices_a:  Vec<(usize, usize, usize)>,
    theta_indices_b:  Vec<(usize, usize, usize)>,
    ics:              Initialization,
    pub n_aug:        usize,
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl AugmentedDynamicsModel {
    /// Build model from `ic_input.txt` and the inertia files it names, in
    /// `work_dir` (default: the current directory); `generate=True` first
    /// computes them from the shapes.  The working directory is not changed.
    ///
    /// State layout: z = [x(30); θ_a(N_a); θ_b(N_b)]
    ///   θ_a = primary   T_a integrals at degrees [min_degree_a, max_degree_a]
    ///   θ_b = secondary T_b integrals at degrees [min_degree_b, max_degree_b]
    ///
    /// Raises ValueError if a degree range includes degree 1 or exceeds the
    /// expansion order (see `check_theta_indices`).
    #[new]
    #[pyo3(signature = (min_degree_a=2, max_degree_a=2, min_degree_b=2, max_degree_b=2, work_dir=None, generate=false))]
    fn new(
        min_degree_a: usize, max_degree_a: usize,
        min_degree_b: usize, max_degree_b: usize,
        work_dir: Option<&str>, generate: bool,
    ) -> PyResult<Self> {
        let (ics, params) = load_run(work_dir, generate)?;
        let theta_indices_a = stokes::inertia_indices(min_degree_a, max_degree_a);
        let theta_indices_b = stokes::inertia_indices(min_degree_b, max_degree_b);
        for (label, idx) in [("primary", &theta_indices_a), ("secondary", &theta_indices_b)] {
            check_theta_indices(idx, params.n).map_err(|e|
                pyo3::exceptions::PyValueError::new_err(format!("{label}: {e}")))?;
        }
        let n_aug = 30 + theta_indices_a.len() + theta_indices_b.len();
        let params_dual_base = types::promote_params::<dual::Dual>(&params);

        Ok(Self { params_dual_base, theta_indices_a, theta_indices_b, ics, n_aug })
    }

    fn __repr__(&self) -> String {
        format!("AugmentedDynamicsModel(order={}, n_theta_a={}, n_theta_b={}, n_aug={})",
                self.params_dual_base.n, self.theta_indices_a.len(), self.theta_indices_b.len(), self.n_aug)
    }

    /// Gravitational constant G (km³/(kg·s²)).
    #[getter]
    fn g(&self) -> f64 { self.params_dual_base.g.re }

    /// Expansion order of the mutual potential.
    #[getter]
    fn order(&self) -> usize { self.params_dual_base.n }

    /// Nominal primary mass T_a[0,0,0] (kg).
    #[getter]
    fn mass_a(&self) -> f64 { self.params_dual_base.ta.get(0, 0, 0).re }

    /// Nominal secondary mass T_b[0,0,0] (kg).
    #[getter]
    fn mass_b(&self) -> f64 { self.params_dual_base.tb.get(0, 0, 0).re }

    /// Nominal primary inertia tensor in its body frame (kg·km²), as rows.
    /// [`eval`] and [`eval_stm`] use the tensor implied by the θ in z.
    #[getter]
    fn inertia_a(&self) -> [[f64; 3]; 3] { self.params_dual_base.ia.map(|r| r.map(|v| v.re)) }

    /// Nominal secondary inertia tensor in its body frame (kg·km²), as rows.
    #[getter]
    fn inertia_b(&self) -> [[f64; 3]; 3] { self.params_dual_base.ib.map(|r| r.map(|v| v.re)) }

    /// Initial state of `ic_input.txt` (30,).
    #[getter]
    fn x0<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> { py_util::arr1(py, self.ics.x0.to_vec()) }

    /// Start time of `ic_input.txt` (s).
    #[getter]
    fn t0(&self) -> f64 { self.ics.t0 }

    /// Final time of `ic_input.txt` (s).
    #[getter]
    fn tf(&self) -> f64 { self.ics.tf }

    /// Perturbation switches of `ic_input.txt`: `flyby`, `helio`,
    /// `solar_gravity`, `tidal_torque` (0 = off, 1 = on).
    #[getter]
    fn toggles(&self) -> std::collections::BTreeMap<&'static str, i32> { toggle_map(&self.params_dual_base) }

    /// Total augmented state dimension: 30 + N_a + N_b.
    #[getter]
    fn n_aug(&self) -> usize { self.n_aug }

    /// Number of primary θ_a parameters.
    #[getter]
    fn n_theta_a(&self) -> usize { self.theta_indices_a.len() }

    /// Number of secondary θ_b parameters.
    #[getter]
    fn n_theta_b(&self) -> usize { self.theta_indices_b.len() }

    /// (i,j,k) tuples for primary θ_a — columns 30..30+N_a of z.
    #[getter]
    fn theta_indices_a(&self) -> Vec<(usize,usize,usize)> { self.theta_indices_a.clone() }

    /// (i,j,k) tuples for secondary θ_b — columns 30+N_a..30+N_a+N_b of z.
    #[getter]
    fn theta_indices_b(&self) -> Vec<(usize,usize,usize)> { self.theta_indices_b.clone() }

    /// Nominal θ = [θ_a; θ_b] (N_a + N_b,).  Use as θ₀ when building z₀ = [x₀; θ₀].
    #[getter]
    fn theta_nominal<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        py_util::arr1(py, self.nominal_theta())
    }

    /// Nominal T_a values for primary θ_a only.
    #[getter]
    fn theta_nominal_a<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        let mut v = self.nominal_theta();
        v.truncate(self.theta_indices_a.len());
        py_util::arr1(py, v)
    }

    /// Nominal T_b values for secondary θ_b only.
    #[getter]
    fn theta_nominal_b<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        py_util::arr1(py, self.nominal_theta().split_off(self.theta_indices_a.len()))
    }

    /// Point evaluation of augmented dynamics and Jacobian (for EKF / UKF).
    ///
    /// Args:
    ///     z: augmented state (n_aug,) = [x(30); θ_a; θ_b].
    ///     t: epoch (s).
    ///
    /// Returns:
    ///     (zdot, A_aug): (n_aug,) — ẋ, then 0 for θ — and (n_aug, n_aug).
    ///     Use A_aug to propagate covariance:  Ṗ = A·P + P·Aᵀ + Q.
    fn eval<'py>(&self, py: Python<'py>, z: &Bound<'py, PyAny>, t: f64)
        -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let n_aug = self.n_aug;
        let z = py_util::vec_n(z, n_aug, "z")?;
        let x: [f64; 30] = z[..30].try_into().unwrap();
        let aug_ode_dual = self.make_aug_dual_ode();
        let (zdot, a_aug) = stm::eval_aug_dynamics_and_jacobian(&x, &z[30..], t, &aug_ode_dual);
        Ok((py_util::arr1(py, zdot), py_util::arr2(py, a_aug, n_aug, n_aug)))
    }

    /// Augmented state + STM ODE RHS for external integrators (scipy, etc.).
    ///
    /// Args:
    ///     z_phi_flat: (n_aug + n_aug²,) = [z; Φ_aug row-major]
    ///         (initialize Φ_aug to np.eye(n_aug)).
    ///     t: epoch (s).
    ///
    /// Returns:
    ///     (n_aug + n_aug²,) = [ż; vec(A_aug · Φ_aug)].
    fn eval_stm<'py>(&self, py: Python<'py>, z_phi_flat: &Bound<'py, PyAny>, t: f64)
        -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let y = py_util::vec_n(z_phi_flat, self.n_aug + self.n_aug * self.n_aug, "z_phi_flat")?;
        let aug_ode_dual = self.make_aug_dual_ode();
        Ok(py_util::arr1(py, stm::augmented_state_ode_rhs(&y, t, &aug_ode_dual)))
    }

    /// Propagate the state, Φ_xx and the parameter sensitivities Φ_xθ with the
    /// adaptive DOP853 integrator in Rust, read at every time of `t_eval` from
    /// its 7th-order dense output.
    ///
    /// Args:
    ///     t_eval: output times (s, monotonic); `t_eval[0]` is the epoch of `x0`.
    ///     x0: initial state (30,); default: that of `ic_input.txt`.
    ///     theta: parameter values (N_a + N_b,); default: `theta_nominal`.
    ///     rtol, atol: tolerances on each state component.
    ///
    /// Returns:
    ///     (x, phi_aug) of shapes (n, 30) and (n, n_aug, n_aug).
    #[pyo3(signature = (t_eval, x0=None, theta=None, rtol=1e-12, atol=1e-12))]
    fn propagate<'py>(&self, py: Python<'py>, t_eval: &Bound<'py, PyAny>, x0: Option<&Bound<'py, PyAny>>,
                      theta: Option<&Bound<'py, PyAny>>, rtol: f64, atol: f64)
        -> PyResult<(Bound<'py, numpy::PyArray2<f64>>, Bound<'py, numpy::PyArray3<f64>>)> {
        let t_eval = py_util::vec_f64(t_eval, "t_eval")?;
        let x0 = match x0 { Some(x) => py_util::state(x, "x0")?, None => self.ics.x0 };
        let theta = match theta {
            Some(v) => py_util::vec_n(v, self.n_aug - 30, "theta")?,
            None => self.nominal_theta(),
        };
        let opts = integrators::Rk87Options { rtol, atol, ..Default::default() };
        let aug = self.make_aug_dual_ode();
        let (xs, phis, _) = py.allow_threads(|| stm::solve_augmented(x0, &theta, &t_eval, &opts, &aug))
            .map_err(py_util::value_error)?;
        let n = t_eval.len();
        Ok((py_util::arr2(py, xs.concat(), n, 30), py_util::arr3(py, phis.concat(), n, self.n_aug, self.n_aug)))
    }
}

#[cfg(feature = "extension-module")]
impl AugmentedDynamicsModel {
    fn make_aug_dual_ode(&self)
        -> impl Fn(&[dual::Dual], f64) -> Vec<dual::Dual> + Sync + '_
    {
        move |z: &[dual::Dual], t: f64| dynamics::augmented_ode(
            z, t, &self.params_dual_base, &self.theta_indices_a, &self.theta_indices_b)
    }

    fn nominal_theta(&self) -> Vec<f64> {
        let p = &self.params_dual_base;
        self.theta_indices_a.iter().map(|&(i, j, k)| p.ta.get(i, j, k).re)
            .chain(self.theta_indices_b.iter().map(|&(i, j, k)| p.tb.get(i, j, k).re))
            .collect()
    }
}

#[cfg(feature = "extension-module")]
#[pymodule]
fn gubas_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(run_stm_py, m)?)?;
    m.add_function(wrap_pyfunction!(run_stm_augmented_py, m)?)?;
    m.add_function(wrap_pyfunction!(run_stm_augmented_both_py, m)?)?;
    m.add_class::<DynamicsModel>()?;
    m.add_class::<AugmentedDynamicsModel>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
