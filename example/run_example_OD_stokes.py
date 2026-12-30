"""
run_example_OD_stokes.py
========================
Two OD interfaces exposed by AugmentedDynamicsModel, validated against Rust.

Interface A — model.eval(z, t) → (ż, A_aug)
    Single-point evaluation: ODE RHS and full Jacobian at (z, t).
    For an EKF/UKF: you call this at each step to get A, then propagate
    your own covariance  Ṗ = A·P + P·Aᵀ + Q  with your own integrator.

Interface B — model.eval_stm(z_phi_flat, t) → rhs_flat
    Bundles [ż; A_aug·Φ_aug] into a single vector for solve_ivp.
    For a batch propagator: scipy integrates z and Φ_aug together in one call.

After propagation, Φ_xθ (from the top-right block of Φ_aug) is converted
to ∂x/∂C_{lm} and ∂x/∂S_{lm} via the Stokes linear map.

Validation: scipy DOP853 vs Rust RK7(8) — trajectory and STM errors.

Usage
-----
  python example/run_example_OD_stokes.py
  python example/run_example_OD_stokes.py --min 2 --max 3
"""

import sys, argparse, time
import numpy as np
from scipy.integrate import solve_ivp

from paths import CONFIG, REPO_ROOT, enter_run_dir

import gubas  # noqa: E402
from gubas.stokes import convert_phi_xt_to_cs, cs_labels, inertia_labels  # noqa: E402

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--min",  type=int, default=2, help="min harmonic degree (default 2)")
p.add_argument("--max",  type=int, default=2, help="max harmonic degree (default 2)")
p.add_argument("--body", type=int, default=0, help="0=primary, 1=secondary")
p.add_argument("--rtol", type=float, default=1e-10, help="scipy relative tolerance")
p.add_argument("--skip-rust", action="store_true",
               help="skip Rust run, use existing run/output_phi_aug/")
args = p.parse_args()
MIN_DEG, MAX_DEG, WHICH_BODY = args.min, args.max, args.body

enter_run_dir()  # generated files go to example/run/

try:
    import gubas_rs
except ImportError:
    print("ERROR: gubas_rs not installed.")
    print(f"  cd {REPO_ROOT}/gubas_rs")
    print("  VIRTUAL_ENV=../.venv PATH=../.venv/bin:$PATH maturin develop --release")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════════
# Step 1 — Build AugmentedDynamicsModel
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Step 1: Build AugmentedDynamicsModel")
print("=" * 60)

cfg = gubas.prepare(CONFIG, work_dir=".")   # writes run/ic_input.txt

# θ = the inertia integrals of one body: an empty degree range for the other
if WHICH_BODY == 0:
    degrees = dict(min_degree_a=MIN_DEG, max_degree_a=MAX_DEG, min_degree_b=1, max_degree_b=0)
else:
    degrees = dict(min_degree_a=1, max_degree_a=0, min_degree_b=MIN_DEG, max_degree_b=MAX_DEG)
model = gubas_rs.AugmentedDynamicsModel(**degrees, generate=True)

N_AUG     = model.n_aug          # 30 + N_theta
N_THETA   = N_AUG - 30
theta_idx = model.theta_indices_a if WHICH_BODY == 0 else model.theta_indices_b
theta0    = np.array(model.theta_nominal)  # actual T_{ijk} values

print(f"  n_aug   = {N_AUG}  (30 state + {N_THETA} θ parameters)")
print(f"  theta   = {inertia_labels(theta_idx)}")
print(f"  |θ|_inf = {np.abs(theta0).max():.4e}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 2 — Run Rust augmented propagation (reference)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 2: Rust built-in augmented propagation (reference)")
print("=" * 60)

OUT = "output_phi_aug"

if not args.skip_rust:
    t0_rust = time.perf_counter()
    gubas_rs.run_stm_augmented_py(
        min_degree=MIN_DEG, max_degree=MAX_DEG, which_body=WHICH_BODY)
    print(f"  Rust wall time: {time.perf_counter() - t0_rust:.2f} s")

ts_rust   = np.fromfile(f"{OUT}/phi_t_out.bin", dtype="<f8")
xs_rust   = np.fromfile(f"{OUT}/x_out.bin",     dtype="<f8").reshape(-1, 30)
phi_aug_r = np.fromfile(f"{OUT}/phi_aug_out.bin",dtype="<f8").reshape(-1, N_AUG, N_AUG)
nsteps    = len(ts_rust)
t0, tf    = ts_rust[0], ts_rust[-1]
x0        = xs_rust[0]

print(f"  {nsteps} snapshots, t ∈ [{t0:.0f}, {tf:.0f}] s")


# ═════════════════════════════════════════════════════════════════════════════
# Step 3 — Point evaluation demo
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 3: Point evaluation  model.eval(z, t) → (ż, A_aug)")
print("=" * 60)

z0    = np.concatenate([x0, theta0])
zdot, A_aug = model.eval(z0, t0)          # (n_aug,), (n_aug, n_aug)

print(f"  z0[:3]  (pos, km) = {z0[:3]}")
print(f"  ż0[:3]  (vel, km/s) = {zdot[:3]}")
print(f"  A_aug shape = {A_aug.shape}")
print(f"  A_aug[:3,:3] (∂ṙ/∂r):\n{A_aug[:3,:3]}")
print(f"  ||B (∂ẋ/∂θ)|| = {np.linalg.norm(A_aug[:30, 30:]):.4e}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 4 — scipy DOP853 propagation via model.eval_stm
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 4: scipy DOP853  model.eval_stm(z_phi_flat, t)")
print("=" * 60)

# Initial condition: z0 = [x0; θ0],  Φ_aug(t0) = I
phi0_flat = np.eye(N_AUG).ravel()
y0        = np.concatenate([z0, phi0_flat])  # length N_AUG + N_AUG²

def aug_ode(t, y):
    return model.eval_stm(y, t)

print(f"  y0 length = {len(y0)} = {N_AUG} + {N_AUG}²")
print(f"  Propagating t=[{t0:.0f}, {tf:.0f}] s with rtol={args.rtol:.0e} …")

t_sci = time.perf_counter()
sol = solve_ivp(
    aug_ode, [t0, tf], y0,
    method="DOP853",
    rtol=args.rtol, atol=args.rtol * 1e-3,
    t_eval=ts_rust,           # evaluate at same times as Rust
    dense_output=False,
)
dt_sci = time.perf_counter() - t_sci
print(f"  scipy: success={sol.success},  {sol.t.shape[0]} points,  "
      f"wall time={dt_sci:.2f} s,  {sol.nfev} func evals")

if not sol.success:
    print(f"  WARNING: {sol.message}")

# Unpack scipy solution at Rust time points
y_sci   = sol.y.T                              # (nsteps, N_AUG + N_AUG²)
xs_sci  = y_sci[:, :30]                        # (nsteps, 30) — trajectory
phi_sci = y_sci[:, N_AUG:].reshape(-1, N_AUG, N_AUG)  # (nsteps, N_AUG, N_AUG)

# Actual number of matching points (scipy may have stopped early)
n_match = min(len(ts_rust), len(sol.t))
ts_cmp  = ts_rust[:n_match]
t_day   = ts_cmp / 86400.0


# ═════════════════════════════════════════════════════════════════════════════
# Step 5 — Validation: Rust vs scipy
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 5: Validation — Rust vs scipy")
print("=" * 60)

dr   = np.linalg.norm(xs_sci[:n_match, :3]  - xs_rust[:n_match, :3],  axis=1)
dv   = np.linalg.norm(xs_sci[:n_match, 3:6] - xs_rust[:n_match, 3:6], axis=1)
dphi = np.array([np.linalg.norm(phi_sci[s] - phi_aug_r[s], "fro")
                 for s in range(n_match)])

print(f"  max Δr      = {dr.max():.3e} km")
print(f"  max Δv      = {dv.max():.3e} km/s")
print(f"  max ΔΦ_aug  = {dphi.max():.3e}  (Frobenius)")


# ═════════════════════════════════════════════════════════════════════════════
# Step 6 — Stokes conversion on scipy result
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 6: Stokes conversion  Φ_xθ → Φ_xCS")
print("=" * 60)

# Extract Φ_xθ from the full Φ_aug (top-30 rows, right N_theta columns)
phi_xt_sci  = phi_sci[:n_match, :30, 30:]           # (n_match, 30, N_theta)
phi_xt_rust = phi_aug_r[:n_match, :30, 30:]         # (n_match, 30, N_theta)

# T = mass · r0^l · N: the body's mass (kg) and reference radius (km) make ∂x/∂C physical
mass_body = model.mass_a if WHICH_BODY == 0 else model.mass_b
r0_body = cfg["refrad1"] if WHICH_BODY == 0 else cfg["refrad2"]
scale = dict(mass=mass_body, r0=r0_body)
phi_xcs_sci,  M, Mplus = convert_phi_xt_to_cs(phi_xt_sci,  theta_idx, MIN_DEG, MAX_DEG, **scale)
phi_xcs_rust, _, _     = convert_phi_xt_to_cs(phi_xt_rust, theta_idx, MIN_DEG, MAX_DEG, **scale)

col_cs    = cs_labels(MIN_DEG, MAX_DEG)
col_theta = inertia_labels(theta_idx)
N_CS      = M.shape[0]

print(f"  M (Stokes matrix): shape {M.shape},  rank {np.linalg.matrix_rank(M)}")
print(f"  Final ‖Φ_xCS‖_F (scipy) = {np.linalg.norm(phi_xcs_sci[-1]):.4e}")
print(f"  Final ‖Φ_xCS‖_F (Rust)  = {np.linalg.norm(phi_xcs_rust[-1]):.4e}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 7 — Plot
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 7: Plotting")
print("=" * 60)

import plot_helpers as P  # noqa: E402

FIG = P.FIG
hours = ts_cmp / 3600.0
body = "Primary" if WHICH_BODY == 0 else "Secondary"
dphi_xx = np.array([np.linalg.norm(phi_sci[s, :30, :30] - phi_aug_r[s, :30, :30], "fro")
                    for s in range(n_match)])
dphi_xt = np.array([np.linalg.norm(phi_sci[s, :30, 30:] - phi_aug_r[s, :30, 30:], "fro")
                    for s in range(n_match)])
dcs = np.array([np.linalg.norm(phi_xcs_sci[s] - phi_xcs_rust[s], "fro") for s in range(n_match)])
xcs_r_norm = np.linalg.norm(phi_xcs_rust[:, :3, :], axis=1)  # position block (n, N_cs)
xcs_s_norm = np.linalg.norm(phi_xcs_sci[:, :3, :], axis=1)

fig, axs = P.grid_figure([["sep", "vel"], ["dx", "dphi"], ["sens", "dcs"], ["pxcs", "phiaug"]],
                         height=0.45 + 1.45 * 4 + 0.3)

for key, sl, lab in (("sep", slice(0, 3), r"$\|r\|$  [km]"), ("vel", slice(3, 6), r"$\|v\|$  [m/s]")):
    ax = axs[key]
    unit = 1.0 if key == "sep" else 1000.0
    for case, xs, lw in (("Rust", xs_rust, 1.4), ("scipy", xs_sci, 0.9)):
        ax.plot(hours, unit * np.linalg.norm(xs[:n_match, sl], axis=1), color=P.CASE_COLOR[case],
                ls=P.CASE_LS[case], lw=lw, label=case)
    ax.set_ylabel(lab)
    P.time_panel(ax, hours)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)

ax = axs["dx"]
ax.plot(hours, P.positive(dr), color=P.POS, lw=0.9, label=r"$\|\Delta r\|$  [km]")
ax.plot(hours, P.positive(dv), color=P.VEL, lw=0.9, ls="--", label=r"$\|\Delta v\|$  [km/s]")
ax.set_ylabel("scipy − Rust")
P.time_panel(ax, hours, log=True)
FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)

ax = axs["dphi"]
ax.plot(hours, P.positive(dphi), color=FIG.BLUE, lw=1.2, label=r"$\Phi_{\rm aug}$")
ax.plot(hours, P.positive(dphi_xx), color=FIG.SKY, lw=0.8, ls="--", label=r"$\Phi_{xx}$")
ax.plot(hours, P.positive(dphi_xt), color=FIG.PURPLE, lw=0.8, ls=":", label=r"$\Phi_{x\theta}$")
ax.set_ylabel(r"$\|\Delta\Phi\|_F$  [-]")
P.time_panel(ax, hours, log=True)
FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE, title="STM Block, scipy − Rust")

ax = axs["sens"]
P.sensitivity_panel(ax, hours, xcs_r_norm, xcs_s_norm, col_cs)
ax.set_ylabel(r"$\|\partial r / \partial (C, S)\|$  [km]")

ax = axs["dcs"]
ax.plot(hours, P.positive(dcs), color=FIG.BLUE, lw=0.9)
ax.set_ylabel(r"$\|\Delta\Phi_{x,CS}\|_F$  [km]")
P.time_panel(ax, hours, log=True)
P.panel_title(ax, "Stokes Sensitivity, scipy − Rust")

ax = axs["pxcs"]
P.matrix(ax, phi_xcs_rust[-1], r"$\Phi_{x,CS}(t_f)$")
P.state_axes(ax, cols=False)
ax.set_xticks(np.arange(N_CS), [P.tex_cs(l) for l in col_cs])
ax.tick_params(axis="x", length=0, labelsize=FIG.FS_SMALL)
P.panel_title(ax, rf"Rust $\partial x / \partial (C, S)$ of the {body} at $t_f$")

ax = axs["phiaug"]
P.matrix(ax, phi_aug_r[-1], r"$|\Phi_{\rm aug}(t_f)|$", log=True)
for e in (30,):
    ax.axhline(e - 0.5, color="w", lw=0.6, ls="--")
    ax.axvline(e - 0.5, color="w", lw=0.6, ls="--")
ax.set_xticks([14.5, 30 + N_THETA / 2 - 0.5], [r"$x$", r"$\theta$"])
ax.set_yticks([14.5, 30 + N_THETA / 2 - 0.5], [r"$x$", r"$\theta$"])
ax.tick_params(length=0)
P.panel_title(ax, rf"Rust $\Phi_{{\rm aug}}$ ({N_AUG}×{N_AUG}) at $t_f$")

P.savefig(fig, "example_results_stokes.pdf")
