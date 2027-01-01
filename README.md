# GUBAS-RS — General Use Binary Asteroid Simulator (Rust)

GUBAS-RS models the coupled translational and rotational dynamics of binary asteroid systems using the Hou 2016 Full Two-Body Problem (F2BP) formulation. Each body is represented by its inertia integrals T_{ijk} up to a user-defined expansion order; the mutual gravitational potential, forces, and torques are evaluated as a truncated series expansion.

This repository is a **Rust port** of the original C++ GUBAS integrator, extended with:

- **Exact Jacobians** via forward-mode automatic differentiation (dual numbers) — no finite differences
- **State Transition Matrix (STM)** propagation alongside the trajectory
- **Augmented parameter sensitivity** — simultaneous estimation sensitivity with respect to the inertia integrals T_{ijk} of **both bodies**, with independent harmonic degree/order selection per body
- **Stokes coefficient conversion** — linear map from ∂x/∂T_{ijk} to ∂x/∂C_{lm}, ∂x/∂S_{lm} (Tricarico 2008)
- **Python interface** via PyO3/maturin — numpy arrays in and out, callable from any OD filter without subprocess overhead
- **Fast adaptive propagation from Python** — `model.propagate(t_eval, stm=True)` runs DOP853 with 7th-order dense output in Rust (2 h of Didymos with its 30×30 STM at 121 epochs in 0.19 s)
- **Scarabaeus (SCB) bridge** — `gubas.scb` serves the binary's ephemeris (and an SPK) and its full gravity field as an `scb.CustomDynamicModel`
- **Journal-style figures** — the examples write vector PDFs at printed size with the shared `figstyle.py`

---

## Quick start

```bash
git clone https://github.com/<org>/gubas_RUST.git
cd gubas_RUST

# Sets up .venv, installs Python deps, builds Rust binary, and (optionally) the
# Python extension — all in one step.
python initialize.py --maturin

source .venv/bin/activate
python example/run_example.py        # writes example/figures/example_results.pdf
```

Or, from Python, in two lines:

```python
import gubas
model = gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")  # config → Rust model
```

See [Installation](#installation) below for manual steps or Windows instructions.

---

## Repository layout

```
gubas_RUST/
├── gubas_rs/                   Rust crate (core library + Python extension)
│   ├── Cargo.toml
│   ├── pyproject.toml          maturin build config
│   └── src/
│       ├── lib.rs              library root, PyO3 module registration
│       ├── main.rs             standalone binary entry point
│       ├── dynamics.rs         F2BP equations of motion (generic over scalar type)
│       ├── series.rs           fused mutual-potential series: U, ∂U/∂r, ∂U/∂C in one pass
│       ├── dop853.rs           adaptive Dormand–Prince 8(5,3) with dense output
│       ├── stm.rs              STM and augmented STM propagators
│       ├── stokes.rs           Stokes coefficient computation (Tricarico 2008)
│       ├── dual.rs             forward-mode dual number type
│       ├── types.rs            Params<T>, Cube<T> — generic simulation structures
│       ├── integrators.rs      RK4, RK7(8), LGVI, ABM
│       ├── inertia.rs          inertia integral generation (ellipsoid + polyhedron)
│       ├── potential.rs        mutual gravitational potential
│       ├── coefficients.rs     Hou expansion coefficients (tk, a, b)
│       ├── orbit.rs            Keplerian orbit utilities
│       └── math3.rs            3-vector / 3×3-matrix primitives
│   └── examples/bench.rs       timing benchmark (cargo run --release --example bench)
├── gubas/                      Python package
│   ├── config.py, icfile.py    config (MKS) → ic_input.txt (km-kg-s)
│   ├── model.py                load_model / prepare: config → Rust model in one call
│   ├── stokes.py               Stokes matrix, pseudoinverse, ∂x/∂T → ∂x/∂(C, S)
│   ├── scb.py                  Scarabaeus bridge: ephemeris, SPK, CustomDynamicModel
│   └── …                       legacy Python series, inertia and post-processing
├── example/
│   ├── data/                   inputs: hou_config.cfg (Didymos–Dimorphos, MKS), Didymos-A
│   │                           shape model (facets + vertices in m), Fahnestock files, time list
│   ├── run/                    written by the scripts, not tracked: ic_input.txt,
│   │                           TDP_4.csv / TDS_4.csv / IDP.csv / IDS.csv, output_*/
│   ├── figures/                PDF figures written by the scripts
│   ├── run_example*.py         the five example scripts (see Example scripts)
│   ├── paths.py                folders of the examples (data/, run/, figures/)
│   ├── plot_helpers.py         figure helpers of the examples (figstyle, PDF only)
│   └── clean.sh                deletes run/ (and figures/ with --all)
├── tests/                      Python pytest suite
│   ├── conftest.py             puts the repo root on sys.path
│   ├── test_stokes.py          24 tests for gubas.stokes
│   └── test_python_api.py      10 tests: config/ic_input, load_model, gubas.scb (skip without gubas_rs)
├── scripts/
│   └── hou_shell_cfg.py        original driver: config → Rust run → CSV post-processing
├── docs/
│   ├── General_Use_Binary_Asteroid_Simulator_Tool_User_Guide.pdf
│   └── references/             papers behind the formulation
├── paper/                      JOSS paper (paper.md, paper.bib)
├── figstyle.py                 shared figure style (CMU Serif, Okabe–Ito, printed sizes, PDF)
├── initialize.py               one-command setup (venv, dependencies, cargo build, maturin)
├── pytest.ini                  pytest configuration (testpaths = tests)
└── requirements.txt            Python dependencies
```

---

## Installation

### Prerequisites

| Tool | Minimum version | Where to get it |
|------|----------------|-----------------|
| Rust toolchain | ≥ 1.75 | [rustup.rs](https://rustup.rs) |
| Python | ≥ 3.8 | [python.org](https://python.org) |

### Automated setup (recommended)

`initialize.py` handles everything in one command:

```bash
# Binary + Python extension (recommended for OD / Python use):
python initialize.py --maturin

# Binary only (no Python extension):
python initialize.py
```

What it does:
1. Checks that `cargo` is available.
2. Creates `.venv` and installs `numpy scipy matplotlib maturin pytest`.
3. Builds `gubas_rs/target/release/hou_cpp_final` (`cargo build --release`).
4. `[--maturin]` Runs `maturin develop --release` to install `import gubas_rs`.

### Manual setup

```bash
# Python dependencies
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib fonttools maturin pytest

# Rust binary
cd gubas_rs && cargo build --release

# Python extension (for OD use)
maturin develop --release
python -c "import gubas_rs; print('ok')"
```

---

## Testing

### Rust unit tests — 132 tests across all 13 modules

```bash
cd gubas_rs
cargo test
```

Expected output:

```
test result: ok. 132 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

Every module is covered with analytic reference checks:

| Module | Tests | What is verified |
|--------|------:|-----------------|
| `coefficients.rs` | 20 | `factorial`, `ifact`, `t_ind` indexing; `coeff_vec_len`; `tk_calc` analytic values; `a_calc`/`b_calc` seeds |
| `dual.rs` | 16 | Product/quotient/chain rules; sin, cos, exp, ln, sqrt, powi, tan, tanh, sinh derivatives |
| `math3.rs` | 17 | i×j=k, anticommutativity, tilde↔cross, mat_mul, transpose, det, inv3, norm, trace |
| `stokes.rs` | 12 | `inertia_indices` count; label ordering; C₀₀=1; sphere C₂ₘ=0; oblate C₂₀=−3/5; triaxial C₂₂ analytic; M·N = direct `nijk_to_clm_slm` |
| `inertia.rs` | 9 | Ellipsoid mass, T₂₀₀/T₀₂₀/T₀₀₂ analytic, MOI formulas; sphere moments equal; q_ijk symmetry; inertia CSV accepts 3 moments or a symmetric 9-entry tensor |
| `potential.rs` | 7 | `de_dx` diagonal/off-diagonal; monopole U=−GM₁M₂/r; monopole force = GM₁M₂/r²; transverse force = 0 |
| `orbit.rs` | 10 | Kepler's equation at periapsis/quarter/half period, and its residual below 1e-12 for elliptic (e ≤ 0.99) and hyperbolic orbits; `kepler2cart` circular |r|=a, r·v=0, vis-viva; periapsis radius |
| `types.rs` | 19 | `Cube<T>` new/set/get/add/zeros/extremes/order; `compute_lgvi_inertia`; `ic_input.txt` parsing and error messages; generate→load round trip; cube order check; ellipsoid T_{ijk} imply its inertia; `with_theta` updates inertia and masses; degree checks |
| `dynamics.rs` | 4 | Point-mass centripetal acceleration = −G(M₁+M₂)/r²; zero torques for n=0; free rotation with products of inertia conserves energy and \|L\|; AD ∂ẋ/∂T₂₀₀ matches FD through both potential and inertia |
| `lgvi.rs` | 3 | Outer product values and antisymmetry; monopole radial force via `map_partials` |
| `integrators.rs` | 4 | RK4, ABM, RK7(8), LGVI each produce non-NaN output of correct size |
| `series.rs` | 4 | Fused U, ∂U/∂r, ∂U/∂C equal the reference series for orders 0–5 (also on dual numbers); point mass is Newtonian; J2 of an oblate spheroid |
| `dop853.rs` | 2 | Dense output of a harmonic oscillator forward and backward; Kepler e = 0.5 |
| `stm.rs` | 5 | AD Jacobian exact to machine eps; max\|AD−FD\| < 1e-5; RK8(7) lands on output times both ways; Φ and Φ_xθ from `solve_stm`/`solve_augmented` match finite differences of the propagation |

Filter by module or test name:

```bash
cargo test coefficients::   # only coefficients module
cargo test monopole         # any test whose name contains "monopole"
```

### Python pytest suite — 32 tests

Run from the **repo root**; the 4 tests that build a Rust model skip when the extension is not installed:

```bash
pytest          # pytest.ini sets testpaths = tests automatically
pytest -v       # verbose — shows each test name
```

Expected output:

```
32 passed in 0.5s
```

| Class | Tests | What is verified |
|-------|------:|-----------------|
| `TestCsLabels` | 5 | Count at degree 2 and 4, exact label ordering, C/S interleaving |
| `TestInertiaLabels` | 1 | Label format `Tijk` |
| `TestStokesMatrix` | 7 | Shape (degree 2 and 2–4); sphere null space; oblate C₂₀=−3/5; triaxial C₂₂=3; S=0 for aligned body; normalized/unnormalized factor √5 |
| `TestStokesPseudoinverse` | 5 | M·M⁺=I for degrees 2 and 3; shape; full row rank; null space dim |
| `TestConvertPhiXtToCs` | 4 | Output shapes (3-D / 2-D input, multi-degree); chain-rule projection identity |
| `TestContribInternals` | 2 | S_{l,0}=0; wrong-degree contributions = 0 |
| `test_python_api.py` | 8 | config units (m → km), mass entries, `ic_input.txt` writing; inputs and generated files in separate folders; ∂x/∂C scaling by mass·r₀ˡ; `load_model` conserves E and H and propagates back to x₀; reference radius in km; SCB ephemeris interpolation, gravity gradient vs finite differences, far field and point-mass subtraction |

`tests/conftest.py` adds the repository root to `sys.path` automatically — no manual path setup needed.

---

## Input files

All runs read `ic_input.txt` from the **current working directory** (or the `work_dir` argument). It is written from a config file by `gubas.prepare("example/data/hou_config.cfg", work_dir="example/run")` (or `write_icfile`); the config takes MKS inputs and the file holds km-kg-s. The files the config names (shape model, Fahnestock files) are looked up next to the config and written into `ic_input.txt` relative to `work_dir`, so the inputs stay in one folder and the generated files in another. The file is read line-by-line; here is a commented overview of every field:

```
6.67e-20          # G (km³ kg⁻¹ s⁻²)
4                 # expansion order N (max degree i+j+k)
4                 # order_a (primary)
4                 # order_b (secondary)
576.7195          # primary semi-axis a_a (m) — used if a_shape=1
576.7195          # primary semi-axis b_a (m)
576.7195          # primary semi-axis c_a (m)
103.16            # secondary semi-axis a_b (m)
79.35             # secondary semi-axis b_b (m)
66.13             # secondary semi-axis c_b (m)
2                 # a_shape: 0=sphere, 1=ellipsoid, 2=polyhedron
1                 # b_shape: 0=sphere, 1=ellipsoid, 2=polyhedron
2203111036687.207 # primary density ρ_a (kg/km³)
2203111036687.207 # secondary density ρ_b (kg/km³)
0.0               # t0 (s)
7200.0            # tf (s)
TDP_4.csv         # primary inertia integrals CSV (read or written)
TDS_4.csv         # secondary inertia integrals CSV
IDP.csv           # primary inertia: 3 principal moments or 9 tensor entries
IDS.csv           # secondary inertia: 3 principal moments or 9 tensor entries
../data/Didymos_A_facet.csv    # primary polyhedron facets (only if a_shape=2)
../data/Didymos_A_vert_met.csv # primary polyhedron vertices in metres
../data/Didymos_B_facet.csv    # secondary polyhedron facets (only if b_shape=2)
../data/Didymos_B_vert_met.csv # secondary polyhedron vertices
                               # (shape files are relative to the folder of ic_input.txt)
# --- 30 initial state values (one per line) ---
# r (km): x, y, z
# v (km/s): vx, vy, vz
# ωc (rad/s): primary angular velocity
# ωs (rad/s): secondary angular velocity
# Cc (9 values, row-major): primary-to-inertial (A → N) rotation matrix
# C  (9 values, row-major): secondary-to-primary rotation matrix
1                 # tgen: 1=generate inertia integrals from scratch, 0=read CSV
2                 # integ: 1=RK4, 2=LGVI, 3=RK7(8), 4=ABM
30.0              # step size h (s) — fixed-step integrators only
1e-15             # tolerance — adaptive integrators only
0                 # flyby_toggle (0=off, 1=on)
0                 # helio_toggle (0=off, 1=on)
0                 # sg_toggle — legacy Hill solar gravity (0=off, 1=on)
0                 # tt_toggle — tidal torques (0=off, 1=on)
# --- flyby (hyperbolic 3rd body) parameters ---
5.9722e+24        # mplanet (kg)
-11072.0          # a_hyp (km, negative for hyperbola)
9.1284            # e_hyp (>1)
0.1745            # i_hyp (rad)
0.1745            # raan_hyp (rad)
0.1745            # om_hyp (rad)
345600.0          # tau_hyp — time of periapsis (s)
# --- heliocentric orbit parameters ---
1.989e+30         # msolar — Sun mass of the heliocentric orbit (kg; config "Sun Mass")
246013901.32      # a_helio (km)
0.38362664        # e_helio
...               # i, raan, om, tau (helio)
1.0               # sol_rad (AU)
149597870.7       # au_def (km/AU)
# --- tidal torque parameters ---
1e-05             # love1 — primary Love number
1e-05             # love2 — secondary Love number
0.66              # refrad1 — primary reference radius (km; the config gives m)
0.225             # refrad2 — secondary reference radius (km)
0.005             # eps1 — primary tidal lag
0.005             # eps2 — secondary tidal lag
1.988e+30         # msun — Sun mass of the legacy Hill model (kg; config "Solar Mass")
```

### Inertia integrals: generate vs load

Set `tgen = 1` on the first run to compute T_{ijk} from the body model (ellipsoid or polyhedron) and save them to the two inertia-integral files named in `ic_input.txt` (`TDP_4.csv` / `TDS_4.csv` above). On subsequent runs set `tgen = 0` to load the cached CSV directly — this is much faster. Loading checks that each cube was generated to at least the expansion order and asks you to regenerate it otherwise.

For the **polyhedron** case (`a_shape = 2` or `b_shape = 2`), provide the facet and vertex CSV files. The code tetrahedralizes the volume and numerically integrates ∫ x^i y^j z^k dm. For **ellipsoid** (`a_shape = 1`), the analytic closed form is used.

---

## State vector layout

The 30-element state vector in **A-frame** (primary body frame):

| Indices | Quantity | Units |
|---------|----------|-------|
| 0–2 | r — relative position (secondary w.r.t. primary CoM) | km |
| 3–5 | v — inertial relative velocity, in A-frame components | km/s |
| 6–8 | ωc — primary angular velocity | rad/s |
| 9–11 | ωs — secondary angular velocity (A-frame) | rad/s |
| 12–20 | Cc — A-to-inertial (A → N) rotation matrix, row-major | — |
| 21–29 | C — B-to-A rotation matrix, row-major | — |

---

## Integrators

| Flag | Name | Type | Notes |
|------|------|------|-------|
| 1 | RK4 | Fixed step | General purpose |
| 2 | LGVI | Fixed step | Symplectic, conserves SO(3) |
| 3 | RK 7(8) | Adaptive | Dormand-Prince; use for accuracy-critical runs |
| 4 | ABM | Fixed step | Adams–Bashforth–Moulton 4th order |

The Python `propagate` methods use a separate adaptive DOP853 (Dormand–Prince 8(5,3)) whose steps are set by the error control alone; the requested epochs come from its 7th-order dense output, so a dense `t_eval` costs no extra steps.

---

## Perturbations

| Toggle | Effect |
|--------|--------|
| `flyby_toggle = 1` | 3rd body on a hyperbolic trajectory (e.g. Earth flyby). Adds the tidal orbital acceleration. The third-body torques on the two bodies are not applied to ω̇, as in the original C++ GUBAS (`hou_cpp.cpp`, which computed and discarded them). Parameters: `mplanet`, `a_hyp` (< 0), `e_hyp`, `i_hyp`, `raan_hyp`, `om_hyp`, `tau_hyp`. |
| `helio_toggle = 1` | Sun on a heliocentric elliptic orbit. Same tidal structure as flyby (orbital acceleration only; solar torques are not applied). For long timescale runs. |
| `sg_toggle = 1` | Legacy Hill-equation solar gravity (circular orbit approximation). |
| `tt_toggle = 1` | Maxwell viscoelastic tidal torques (Mignard-style). Parameters: Love numbers, reference radii, lag angles. |

---

## Python API — OD interface

After `maturin develop --release`, the following are available in Python:

### Basic trajectory

```python
import gubas, numpy as np

model = gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")   # gubas_rs.DynamicsModel
t = np.linspace(model.t0, model.tf, 241)
x = model.propagate(t)                  # (241, 30), adaptive DOP853 in Rust
x, phi = model.propagate(t, stm=True)   # also Φ(t, t0): (241, 30, 30)
E, H = model.energy_momentum(x)         # (241,), (241, 3)
a, da_dr = model.field_acceleration([3.0, 0.0, 0.0], body=0)  # one body's gravity
C, S = model.stokes(0, max_degree=4)    # Stokes coefficients of the primary
```

`load_model` reads the config, writes `ic_input.txt` in `work_dir` (default: the config's folder), computes the inertia integrals when they are missing or the config asks for them, and returns the model. The file-based runs of the original code are still there:

```python
import gubas_rs
gubas_rs.run()              # reads ic_input.txt in cwd, integrator of the config
gubas_rs.run("/path/to/")   # or specify directory
```

The original command-line workflow (config → run → CSV post-processing, everything written to the current directory) is `scripts/hou_shell_cfg.py`:

```bash
mkdir my_run && cd my_run
python ../scripts/hou_shell_cfg.py ../example/data/hou_config.cfg
```

### STM (∂x/∂x₀) — state-only sensitivity

```python
gubas_rs.run_stm_py()
# writes output_phi/phi_out.bin   (nsteps, 30, 30)
#         output_phi/phi_t_out.bin  (nsteps,)
#         output_phi/x_out.bin      (nsteps, 30)
#         output_phi/A_out.bin      (nsteps, 30, 30) — Jacobian at each epoch
```

Or propagate from Python with exact Jacobians:

```python
model = gubas_rs.DynamicsModel()              # or gubas.load_model(...)

xdot, A = model.eval(x, t)          # ẋ (30,) and ∂f/∂x (30, 30) at one point, exact AD
f = model.rhs(x, t)                 # ẋ only
rhs = model.eval_augmented(xphi, t) # [ẋ; Φ̇] (930,) for solve_ivp
```

### Augmented STM — parameter sensitivity for both bodies

The augmented state is **z = [x(30); θ_a(N_a); θ_b(N_b)]** where θ_a and θ_b are the inertia integral vectors T_{ijk} of the primary and secondary at the requested harmonic degrees.  θ̇ = 0 (parameters are constant); the augmented STM Φ_aug propagates ∂x/∂θ_a and ∂x/∂θ_b alongside the trajectory.

The degree-2 integrals are the second moments of the mass distribution, so they also fix each body's inertia tensor, I = tr(J)·E − J with J_pq = T(e_p + e_q). Since version 0.2.0 the inertia tensors, the masses (T₀₀₀) and the derived mass ratios move with θ, so ∂ω̇/∂θ includes the change of the inertia tensor, not only the change of the mutual potential. Degree-1 integrals (first moments) are rejected: the body frame is centred on the centre of mass, so they are zero by construction.

All entry points accept an optional `work_dir` argument: the directory holding `ic_input.txt` and the files it names (default: the current directory).

```python
import gubas_rs, numpy as np

# Build model — select harmonic degrees independently per body
model = gubas_rs.AugmentedDynamicsModel(
    min_degree_a=2, max_degree_a=2,   # primary:   degree-2 T_{ijk} (6 params)
    min_degree_b=2, max_degree_b=2,   # secondary: degree-2 T_{ijk} (6 params)
)

N_AUG = model.n_aug        # 30 + N_a + N_b  (e.g. 42 for deg-2 both bodies)
N_A   = model.n_theta_a    # number of primary parameters
N_B   = model.n_theta_b    # number of secondary parameters

# Nominal parameter values (use as θ₀)
theta0  = model.theta_nominal     # [θ_a; θ_b], length N_a+N_b
theta0a = model.theta_nominal_a   # primary only
theta0b = model.theta_nominal_b   # secondary only

# Propagate z and Φ_aug in Rust (DOP853, dense output); theta= overrides θ₀
x, phi_aug = model.propagate(np.linspace(model.t0, model.tf, 121))

# Which T_{ijk} entries are included (list of (i,j,k) tuples)
idx_a = model.theta_indices_a
idx_b = model.theta_indices_b
```

#### Interface A — point evaluation for OD

Returns ż and A_aug at a single (z, t).  Use this to drive your own covariance propagation Ṗ = A·P + P·Aᵀ + Q.

```python
z0 = np.concatenate([x0, theta0])

zdot, A_aug = model.eval(z0, t)     # (N_AUG,), (N_AUG, N_AUG)
# A_aug block structure:
#   A_aug[:30, :30]      = ∂f/∂x  (dynamics Jacobian)
#   A_aug[:30, 30:30+N_a] = ∂f/∂θ_a (sensitivity to primary integrals)
#   A_aug[:30, 30+N_a:]  = ∂f/∂θ_b (sensitivity to secondary integrals)
```

#### Interface B — full ODE RHS for scipy

Bundles [ż; A_aug·Φ_aug] into one vector so scipy integrates z and Φ_aug together.

```python
from scipy.integrate import solve_ivp

phi0_flat = np.eye(N_AUG).ravel()
y0        = np.concatenate([z0, phi0_flat])  # length N_AUG + N_AUG²

def aug_ode(t, y):
    return model.eval_stm(y, t)

sol = solve_ivp(aug_ode, [t0, tf], y0, method="DOP853",
                rtol=1e-10, atol=1e-13, t_eval=t_eval)

y        = sol.y.T                              # (nsteps, N_AUG + N_AUG²)
xs       = y[:, :30]                            # trajectory
phi_aug  = y[:, N_AUG:].reshape(-1, N_AUG, N_AUG)  # Φ_aug history

# Extract sensitivity blocks
phi_xta  = phi_aug[:, :30, 30:30+N_A]          # (nsteps, 30, N_a) ∂x/∂θ_a
phi_xtb  = phi_aug[:, :30, 30+N_A:]            # (nsteps, 30, N_b) ∂x/∂θ_b
phi_xx   = phi_aug[:, :30, :30]                 # (nsteps, 30, 30)  ∂x/∂x₀
```

#### Interface C — Rust reference propagation (validation)

Runs the full augmented propagation inside Rust (fastest, used for validation):

```python
gubas_rs.run_stm_augmented_both_py(
    min_degree_a=2, max_degree_a=2,
    min_degree_b=2, max_degree_b=2,
)
# writes output_phi_aug/phi_aug_out.bin  (nsteps, N_AUG, N_AUG)
#         output_phi_aug/phi_t_out.bin   (nsteps,)
#         output_phi_aug/x_out.bin       (nsteps, 30)
#         output_phi_aug/theta_indices.txt  column key for θ_a / θ_b
#         output_phi_aug/stokes_out.txt     C/S at t₀ for both bodies

import numpy as np
phi_aug_r = np.fromfile("output_phi_aug/phi_aug_out.bin", dtype="<f8").reshape(-1, N_AUG, N_AUG)
```

### Stokes coefficient conversion

After propagation, convert the inertia-integral sensitivity blocks to spherical harmonic C/S sensitivity with `gubas.stokes`:

```python
import gubas
from gubas.stokes import convert_phi_xt_to_cs, cs_labels

cfg = gubas.read_config("example/data/hou_config.cfg")   # reference radii in km

# Primary body
phi_xcs_a, M_a, Mplus_a = convert_phi_xt_to_cs(
    phi_xta, idx_a, min_degree=2, max_degree=2,
    mass=model.mass_a, r0=cfg["refrad1"])
# phi_xcs_a: (nsteps, 30, N_cs_a)  — ∂x/∂(C/S) for primary

# Secondary body
phi_xcs_b, M_b, Mplus_b = convert_phi_xt_to_cs(
    phi_xtb, idx_b, min_degree=2, max_degree=2,
    mass=model.mass_b, r0=cfg["refrad2"])
# phi_xcs_b: (nsteps, 30, N_cs_b)  — ∂x/∂(C/S) for secondary

col_a = cs_labels(2, 2)  # ["C20","C21","S21","C22","S22"]
col_b = cs_labels(2, 2)
```

M acts on the dimensionless moments N_{ijk} = T_{ijk} / (M_body · r₀ˡ), so `mass` (kg) and `r0` (km) turn the sensitivity to T_{ijk} into the sensitivity to the physical C/S (without them Φ_xθ is taken as the sensitivity to N, and the result is smaller by M_body · r₀ˡ ≈ 2·10¹¹ for Didymos). The conversion uses the right pseudoinverse M⁺ = Mᵀ(MMᵀ)⁻¹ of the Stokes matrix M (N_cs × N_theta).  M is a fat matrix because T_{ijk} has more independent entries than C/S at the same degree — the null space corresponds to trace-like combinations that are gravitationally invisible.

#### Why M is fat

| degree l | N_theta (T_{ijk} entries) | N_cs (C/S coefficients) | null space |
|----------|--------------------------|-------------------------|------------|
| 2 | 6 | 5 | 1 |
| 3 | 10 | 7 | 3 |
| 4 | 15 | 9 | 6 |

---

## Complete OD pipeline example

This is the minimal script to get trajectory + full C/S partials for both bodies, ready to plug into an OD filter:

```python
import gubas, numpy as np
from gubas.stokes import convert_phi_xt_to_cs, cs_labels

# 1. Build the augmented model from the example config (generated files → example/run/)
model = gubas.load_model(
    "example/data/hou_config.cfg", work_dir="example/run", augmented=True,
    min_degree_a=2, max_degree_a=2, min_degree_b=2, max_degree_b=2,
)
N_AUG = model.n_aug       # 42
N_A   = model.n_theta_a   # 6
N_B   = model.n_theta_b   # 6
theta0 = np.array(model.theta_nominal)
idx_a  = model.theta_indices_a
idx_b  = model.theta_indices_b

# 2. Load initial conditions (from whatever source)
x0 = ...   # length-30 array (km, km/s, rad/s, rotation matrices)
t0, tf = 0.0, 7200.0
t_eval = np.linspace(t0, tf, 500)

# 3. Propagate z and Φ_aug with scipy
from scipy.integrate import solve_ivp

z0  = np.concatenate([x0, theta0])
y0  = np.concatenate([z0, np.eye(N_AUG).ravel()])

sol = solve_ivp(
    lambda t, y: model.eval_stm(y, t),
    [t0, tf], y0, method="DOP853",
    rtol=1e-10, atol=1e-13, t_eval=t_eval,
)

y       = sol.y.T
xs      = y[:, :30]
phi_aug = y[:, N_AUG:].reshape(-1, N_AUG, N_AUG)

# 4. Extract blocks
phi_xx   = phi_aug[:, :30, :30]                # ∂x/∂x₀  (30×30)
phi_xta  = phi_aug[:, :30, 30:30+N_A]          # ∂x/∂θ_a (30×6)
phi_xtb  = phi_aug[:, :30, 30+N_A:]            # ∂x/∂θ_b (30×6)

# 5. Convert to C/S partials (mass in kg, reference radius in km)
phi_xcs_a, _, _ = convert_phi_xt_to_cs(phi_xta, idx_a, 2, 2, mass=model.mass_a, r0=0.660)
phi_xcs_b, _, _ = convert_phi_xt_to_cs(phi_xtb, idx_b, 2, 2, mass=model.mass_b, r0=0.225)
# phi_xcs_a[k]: (30, 5) — partials ∂x(t_k)/∂[C20,C21,S21,C22,S22] primary
# phi_xcs_b[k]: (30, 5) — same for secondary

# For OD at step k — get A_aug for covariance propagation
z_k = np.concatenate([xs[k], theta0])
zdot, A_aug = model.eval(z_k, t_eval[k])
# Ṗ = A_aug @ P + P @ A_aug.T + Q
```

Steps 3 and 4 can also run entirely in Rust: `xs, phi_aug = model.propagate(t_eval, x0=x0)`.

---

## Using GUBAS inside Scarabaeus (SCB)

[Scarabaeus](https://github.com/CCAR-ORCCA/scarabaeus) takes extra forces as `scb.CustomDynamicModel` objects (keyword callables in km, km/s, TDB seconds past J2000). `gubas.scb` builds one from a GUBAS binary:

```python
import gubas
import scarabaeus as scb
import spiceypy as sp
from gubas.scb import BinaryEphemeris, BinaryGravity

model = gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")
epoch0 = sp.str2et("2022 SEP 26 23:14:00 TDB")            # epoch of the GUBAS x0
eph = BinaryEphemeris(model, epoch0, span=(epoch0, epoch0 + 2 * 86400.0),
                      rotation=R_N_to_J2000)               # GUBAS N frame → SCB frame
gravity = BinaryGravity(eph, origin="barycenter", central_gm=GM_ORIGIN)

force_model = scb.ForceModelTranslation(
    primary_body=spacecraft, third_bodies=[sun],
    custom_models=[gravity.to_scb()],
)
eph.write_spk("binary.bsp", primary_id=920065803, secondary_id=120065803,
              barycenter_id=2065803, frame="J2000")        # same bodies for SPICE users
```

- `BinaryEphemeris` propagates the binary once on a regular grid (default 30 s) and serves `state`, `relative`, `bodies` (positions and velocities about the barycentre or the primary) and `attitude` (body → SCB frame) at any epoch by cubic Hermite interpolation of the GUBAS equations (about 1e-9 km for Didymos). `write_spk` stores both bodies about the barycentre as a type-13 SPK.
- `BinaryGravity.acceleration` / `partial_by_position` give the gravity of both bodies on the spacecraft — each body's own T_{ijk} series to the model's order, monopole included, rotated with the propagated attitudes — and its exact gradient, which SCB uses for the variational equations instead of finite differences. With `origin="primary"` the primary's reflex acceleration is included.
- SCB always adds the point mass of the propagation origin unless a harmonics or polyhedral field replaces it; pass that GM as `central_gm` so it is subtracted and the total is the GUBAS field. The origin must therefore be an `scb.CelestialBody` with a `grav_param` (for example the barycentre, with the binary's total GM). The series holds outside each body's circumscribing sphere.
- The binary is a known background here: the filter estimates the spacecraft (and any SCB parameters), not the binary. To estimate the binary's orbit, spin, attitudes and Stokes coefficients together with the spacecraft, use SCB's `ForceModelGUBAS` instead.
- SCB's propagator and filters deep-copy their force models; `BinaryEphemeris` copies share the `gubas_rs` model, which cannot be pickled.


---

## Output files

The `run*` functions write their output under `work_dir` (the current directory by default).

### Trajectory only (`run()`)

| File | Shape | Contents |
|------|-------|----------|
| `output_t/t_out.bin` | (nsteps,) | Time vector (s) |
| `output_x/x_out.bin` | (nsteps, 30) | State history |

### STM (`run_stm_py()`)

| File | Shape | Contents |
|------|-------|----------|
| `output_phi/phi_out.bin` | (nsteps, 30, 30) | Φ_xx — state STM |
| `output_phi/x_out.bin` | (nsteps, 30) | State history |
| `output_phi/phi_t_out.bin` | (nsteps,) | Times |
| `output_phi/A_out.bin` | (nsteps, 30, 30) | Jacobian at each epoch |
| `output_phi/xdot_out.bin` | (nsteps, 30) | ẋ at each epoch |

### Augmented STM (`run_stm_augmented_both_py()`)

| File | Shape | Contents |
|------|-------|----------|
| `output_phi_aug/phi_aug_out.bin` | (nsteps, N_AUG, N_AUG) | Full Φ_aug |
| `output_phi_aug/phi_out.bin` | (nsteps, 30, 30) | Φ_xx block only |
| `output_phi_aug/x_out.bin` | (nsteps, 30) | State history |
| `output_phi_aug/phi_t_out.bin` | (nsteps,) | Times |
| `output_phi_aug/theta_indices.txt` | text | Column key: body, i, j, k per θ entry |
| `output_phi_aug/stokes_out.txt` | text | C/S at t₀ for both bodies |

All binary files are little-endian `float64`. Read in Python:

```python
phi_aug = np.fromfile("output_phi_aug/phi_aug_out.bin", dtype="<f8").reshape(-1, N_AUG, N_AUG)
```

---

## Example scripts

| Script | What it shows |
|--------|---------------|
| `run_example.py` | `example_results.pdf` — basic trajectory, energy/angular momentum conservation |
| `run_example_OD.py` | `OD_dynamical_model.pdf` — STM propagation, `DynamicsModel.eval` vs Rust reference |
| `run_example_OD_stokes.py` | `example_results_stokes.pdf` — single-body C/S partials demo (`--body 0/1`) |
| `run_example_OD_stokes_2.py` | `example_results_stokes_2.pdf` — **both-body C/S partials**, Interface A/B demo, validation |
| `run_example_sensitivities_OD.py` | `sensitivities_OD.pdf` — STM block norms, AD vs FD Jacobian, Φ̇ = AΦ check |

The scripts run from any directory. Each reads `example/data/hou_config.cfg`, works in `example/run/` (its `ic_input.txt`, inertia integrals and `output_*` folders; `example/clean.sh` deletes it) and saves its figure in `example/figures/` as a vector PDF drawn at the full AIAA text width (6.5 in), with `figstyle.py` at the repository root (CMU Serif, Okabe–Ito colours with fixed meanings: Rust = blue, scipy = vermillion, x/y/z = violet/green/olive):

```bash
python example/run_example_OD_stokes_2.py
python example/run_example_OD_stokes_2.py --min-a 2 --max-a 3 --min-b 2 --max-b 2
python example/run_example_OD_stokes_2.py --skip-rust   # reuse existing Rust output
```

---

## Dependencies

**Rust** (no external crates except for the Python extension):

| Crate | Purpose |
|-------|---------|
| `pyo3` | Python bindings (optional, enabled by maturin) |
| `numpy` | numpy arrays in the Python bindings (optional, with `pyo3`) |
| `num-traits` | Generic numeric trait for dual-number propagation |

**Python**:

```bash
pip install numpy scipy matplotlib fonttools maturin   # + spiceypy for gubas.scb.write_spk
```

---

## Performance

`cargo run --release --example bench -- ../example/run` (after running an example; Apple M-series, order 4, Didymos):

| Operation | v0.2.0 | v0.3.0 |
|-----------|-------:|-------:|
| `hou_ode` (one RHS) | 206 µs | 14 µs |
| exact Jacobian A (30 dual evaluations) | 10.8 ms | 0.44 ms |
| augmented Jacobian, degree 2 both bodies | 15.2 ms | 0.62 ms |
| 2 h STM, RK8(7), tol 1e-12 | 5.28 s | 0.17 s |
| 2 h STM at 121 epochs (`propagate(stm=True)`) | — | 0.19 s |

The mutual-potential series is evaluated in one fused pass over its nonzero terms (potential, force and torque partials together), the coefficient tables are shared between parameter copies, and the release profile uses thin LTO. Values agree with v0.2.0 to 1e-13 (relative) for ẋ and A.

---

## Changes in 0.3.1

- **Python API.** `DynamicsModel.toggles` and `AugmentedDynamicsModel.toggles` return the perturbation switches of `ic_input.txt` (`flyby`, `helio`, `solar_gravity`, `tidal_torque`), so a caller can check them without reading the file.
- **`gubas.scb`.** `BinaryEphemeris` can be deep-copied (copies share the `gubas_rs` model), so a `BinaryGravity.to_scb()` force model works inside SCB's filters, which deep-copy the propagator.

## Changes in 0.3.0

- **Units.** The reference radii of the config are in metres and are now converted to km (they entered the tidal torque 1000× too large and gave wrong Stokes reference radii); the AU of the Hill model was divided by 1000 twice; the heliocentric orbit now uses the config's "Sun Mass" and the Hill model its "Solar Mass" (they were swapped).
- **Integrators.** The adaptive RK8(7) no longer loops forever when the step underflows and reports `max_steps`; fixed-step runs take exactly ⌈(t_f − t₀)/h⌉ steps with t = t₀ + k·h (the last one clipped to t_f) instead of accumulating t += h; flyby/heliocentric positions are written at the epoch of the state they go with (they were one step late); output folders are no longer deleted and recreated, which synced folders (OneDrive, Dropbox) turned into "output_t 2" copies.
- **Kepler's equation** converges to 1e-14 rad (it stopped at a residual of 1e-3 rad) with safe starting guesses for e → 1 and hyperbolic orbits.
- **Ellipsoids of order 1** no longer index out of the inertia-integral cube; `Dual::powf` no longer returns NaN for a constant exponent on x ≤ 0.
- **Stokes sensitivities** in `gubas.stokes.convert_phi_xt_to_cs` take the body's mass and reference radius, so ∂x/∂C is physical (checked against finite differences to 1e-9).
- **Python API.** numpy arrays in and out (`eval` returns ẋ (30,) and A (30, 30)); `propagate`, `energy_momentum`, `field_acceleration`, `stokes`, `reference_radius`; `gubas.load_model`, `read_config`, `write_icfile(..., path=)`; `gubas.scb`. The documented state layout now says Cc maps A to N.
- **Examples** use the new API, run from any directory and write PDF figures only; `run_example_OD_stokes.py` used a constructor signature that no longer existed.
- **Repository layout.** `example/` is split into `data/` (inputs), `run/` (generated, not tracked) and `figures/`; `stokes_utils.py` is now the package module `gubas.stokes`; the original driver moved to `scripts/hou_shell_cfg.py` (the duplicate root `hou_config.cfg` is gone), the user guide and reference papers to `docs/`, and the JOSS paper to `paper/`. Generated outputs and `__pycache__` are no longer tracked.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report bugs, request features, and
submit pull requests.  In brief: open a GitHub Issue with a minimal reproducible example
for bugs; run `cargo test` and `pytest` before opening a PR.

---

## Citation

If you use GUBAS-RS in a publication, please cite the original GUBAS paper:

> Alex B. Davis and Daniel J. Scheeres,
> *Doubly Synchronous Binary Asteroid Mass Parameter Observability*,
> Icarus, Vol. 341 (2020). https://doi.org/10.1016/j.icarus.2019.113439

If using the Stokes coefficient conversion:

> P. Tricarico,
> *Figure–figure interaction between bodies having arbitrary shapes and mass distributions: a power series expansion approach*,
> Celestial Mechanics and Dynamical Astronomy, Vol. 100 (2008). https://doi.org/10.1007/s10569-007-9106-5

If using the flyby or heliocentric perturbation:

> Alex J. Meyer and Daniel J. Scheeres,
> *The effect of planetary flybys on singly synchronous binary asteroids*,
> Icarus, Vol. 367 (2021). https://doi.org/10.1016/j.icarus.2021.114554

---

## License

MIT License

Copyright (c) 2026 Giovanni Fereoli

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

---

## Errata

User Guide Eq. 9: the provided definition of the inertia integrals is mass-normalised; the code and subsequent equations use the non-normalised form.

---

*Original C++ code by Alex B. Davis & Alex J. Meyer. Rust port and OD extensions by Giovanni Fereoli.*
