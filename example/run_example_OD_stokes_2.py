"""
run_example_OD_stokes_2.py
==========================
AugmentedDynamicsModel OD interface — both bodies, separate degree/order.

Augmented state:  z = [x(30); θ_a(N_a); θ_b(N_b)]
  θ_a = primary   T_a inertia integrals at degrees [min_degree_a, max_degree_a]
  θ_b = secondary T_b inertia integrals at degrees [min_degree_b, max_degree_b]

Interface A — model.eval(z, t) → (ż, A_aug)
    Single-point evaluation: ODE RHS and full (30+N_a+N_b)² Jacobian.
    For an EKF/UKF: call this at each step, propagate Ṗ = A·P + P·Aᵀ + Q yourself.

Interface B — model.eval_stm(z_phi_flat, t) → rhs_flat
    Bundles [ż; A_aug·Φ_aug] into one vector for solve_ivp.
    For a batch propagator: scipy integrates z and Φ_aug together in one call.

Φ_aug block layout  (n_aug = 30 + N_a + N_b):
  ┌──────────┬────────────┬────────────┐
  │ Φ_xx     │ Φ_xθ_a    │ Φ_xθ_b    │  ← rows 0..30
  ├──────────┼────────────┼────────────┤
  │ 0        │ I_Na       │ 0          │  ← rows 30..30+N_a
  ├──────────┼────────────┼────────────┤
  │ 0        │ 0          │ I_Nb       │  ← rows 30+N_a..n_aug
  └──────────┴────────────┴────────────┘

After propagation Φ_xθ_a and Φ_xθ_b are converted independently to
∂x/∂C_{lm} and ∂x/∂S_{lm} via the Stokes linear map (gubas.stokes).

Usage
-----
  cd <repo_root>/example
  python run_example_OD_stokes_2.py
  python run_example_OD_stokes_2.py --min-a 2 --max-a 3 --min-b 2 --max-b 2
"""

import sys, argparse, time
import numpy as np
from scipy.integrate import solve_ivp

from paths import CONFIG, REPO_ROOT, enter_run_dir

import gubas  # noqa: E402
from gubas.stokes import convert_phi_xt_to_cs, cs_labels, inertia_labels  # noqa: E402

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--min-a",  type=int, default=2, help="primary min degree (default 2)")
p.add_argument("--max-a",  type=int, default=2, help="primary max degree (default 2)")
p.add_argument("--min-b",  type=int, default=2, help="secondary min degree (default 2)")
p.add_argument("--max-b",  type=int, default=2, help="secondary max degree (default 2)")
p.add_argument("--rtol",   type=float, default=1e-10, help="scipy relative tolerance")
p.add_argument("--skip-rust", action="store_true",
               help="skip Rust run, use existing run/output_phi_aug/")
args = p.parse_args()
MIN_A, MAX_A = args.min_a, args.max_a
MIN_B, MAX_B = args.min_b, args.max_b

enter_run_dir()  # generated files go to example/run/

try:
    import gubas_rs
except ImportError:
    print("ERROR: gubas_rs not installed.")
    print(f"  cd {REPO_ROOT}/gubas_rs")
    print("  VIRTUAL_ENV=../.venv PATH=../.venv/bin:$PATH maturin develop --release")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════════
# Step 1 — Build AugmentedDynamicsModel (both bodies)
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Step 1: Build AugmentedDynamicsModel (both bodies)")
print("=" * 60)

cfg = gubas.prepare(CONFIG, work_dir=".")   # writes run/ic_input.txt
model = gubas_rs.AugmentedDynamicsModel(
    min_degree_a=MIN_A, max_degree_a=MAX_A,
    min_degree_b=MIN_B, max_degree_b=MAX_B,
    generate=True,
)

N_AUG   = model.n_aug
N_A     = model.n_theta_a
N_B     = model.n_theta_b
idx_a   = model.theta_indices_a   # list of (i,j,k) for T_a
idx_b   = model.theta_indices_b   # list of (i,j,k) for T_b
theta0  = np.array(model.theta_nominal)      # [θ_a; θ_b]
theta0a = np.array(model.theta_nominal_a)
theta0b = np.array(model.theta_nominal_b)

print(f"  n_aug = {N_AUG}  (30 state + {N_A} θ_a + {N_B} θ_b)")
print(f"  θ_a ({N_A}): {inertia_labels(idx_a)}")
print(f"  θ_b ({N_B}): {inertia_labels(idx_b)}")
print(f"  |θ_a|_inf = {np.abs(theta0a).max():.4e}  |θ_b|_inf = {np.abs(theta0b).max():.4e}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 2 — Run Rust augmented propagation (both bodies, reference)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 2: Rust built-in augmented propagation (reference)")
print("=" * 60)

OUT = "output_phi_aug"

if not args.skip_rust:
    t0_rust = time.perf_counter()
    gubas_rs.run_stm_augmented_both_py(
        min_degree_a=MIN_A, max_degree_a=MAX_A,
        min_degree_b=MIN_B, max_degree_b=MAX_B,
    )
    print(f"  Rust wall time: {time.perf_counter() - t0_rust:.2f} s")

ts_rust   = np.fromfile(f"{OUT}/phi_t_out.bin",   dtype="<f8")
xs_rust   = np.fromfile(f"{OUT}/x_out.bin",       dtype="<f8").reshape(-1, 30)
phi_aug_r = np.fromfile(f"{OUT}/phi_aug_out.bin", dtype="<f8").reshape(-1, N_AUG, N_AUG)
nsteps    = len(ts_rust)
t0, tf    = ts_rust[0], ts_rust[-1]
x0        = xs_rust[0]

print(f"  {nsteps} snapshots, t ∈ [{t0:.0f}, {tf:.0f}] s,  Φ_aug {N_AUG}×{N_AUG}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 3 — scipy DOP853 via Interface B  model.eval_stm(z_phi_flat, t)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 3: scipy DOP853  model.eval_stm(z_phi_flat, t)")
print("=" * 60)

# z0 = [x0; θ_a0; θ_b0],  Φ_aug(t0) = I
z0        = np.concatenate([x0, theta0])
phi0_flat = np.eye(N_AUG).ravel()
y0        = np.concatenate([z0, phi0_flat])   # length N_AUG + N_AUG²

def aug_ode(t, y):
    return model.eval_stm(y, t)

print(f"  y0 length = {len(y0)} = {N_AUG} + {N_AUG}²")
print(f"  Propagating t=[{t0:.0f}, {tf:.0f}] s,  rtol={args.rtol:.0e} …")

t_sci = time.perf_counter()
sol = solve_ivp(
    aug_ode, [t0, tf], y0,
    method="DOP853",
    rtol=args.rtol, atol=args.rtol * 1e-3,
    t_eval=ts_rust,
    dense_output=False,
)
dt_sci = time.perf_counter() - t_sci
print(f"  scipy: success={sol.success},  {sol.t.shape[0]} pts,  "
      f"{dt_sci:.2f} s,  {sol.nfev} func evals")

if not sol.success:
    print(f"  WARNING: {sol.message}")

y_sci   = sol.y.T                                          # (nsteps, N_AUG + N_AUG²)
xs_sci  = y_sci[:, :30]                                    # (nsteps, 30)
phi_sci = y_sci[:, N_AUG:].reshape(-1, N_AUG, N_AUG)      # (nsteps, N_AUG, N_AUG)

n_match = min(len(ts_rust), len(sol.t))
ts_cmp  = ts_rust[:n_match]
t_day   = ts_cmp / 86400.0


# ═════════════════════════════════════════════════════════════════════════════
# Step 4 — Validation: Rust vs scipy
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 4: Validation — Rust vs scipy")
print("=" * 60)

dr      = np.linalg.norm(xs_sci[:n_match, :3]  - xs_rust[:n_match, :3],  axis=1)
dv      = np.linalg.norm(xs_sci[:n_match, 3:6] - xs_rust[:n_match, 3:6], axis=1)
dphi    = np.array([np.linalg.norm(phi_sci[s] - phi_aug_r[s], "fro")
                    for s in range(n_match)])
dphi_xx  = np.array([np.linalg.norm(
                phi_sci[s, :30, :30] - phi_aug_r[s, :30, :30], "fro")
                      for s in range(n_match)])
dphi_xta = np.array([np.linalg.norm(
                phi_sci[s, :30, 30:30+N_A] - phi_aug_r[s, :30, 30:30+N_A], "fro")
                      for s in range(n_match)])
dphi_xtb = np.array([np.linalg.norm(
                phi_sci[s, :30, 30+N_A:]   - phi_aug_r[s, :30, 30+N_A:],   "fro")
                      for s in range(n_match)])

print(f"  max Δr       = {dr.max():.3e} km")
print(f"  max Δv       = {dv.max():.3e} km/s")
print(f"  max ΔΦ_aug   = {dphi.max():.3e}  (Frobenius)")
print(f"  max ΔΦ_xx    = {dphi_xx.max():.3e}")
print(f"  max ΔΦ_xθ_a  = {dphi_xta.max():.3e}")
print(f"  max ΔΦ_xθ_b  = {dphi_xtb.max():.3e}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 5 — Stokes conversion: Φ_xθ_a → Φ_xCS_a,  Φ_xθ_b → Φ_xCS_b
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 5: Stokes conversion  Φ_xθ_a → Φ_xCS_a,  Φ_xθ_b → Φ_xCS_b")
print("=" * 60)

phi_xta_sci  = phi_sci[:n_match,  :30, 30:30+N_A]
phi_xtb_sci  = phi_sci[:n_match,  :30, 30+N_A:]
phi_xta_rust = phi_aug_r[:n_match, :30, 30:30+N_A]
phi_xtb_rust = phi_aug_r[:n_match, :30, 30+N_A:]

# T = mass · r0^l · N: each body's mass (kg) and reference radius (km) make ∂x/∂C physical
sc_a = dict(mass=model.mass_a, r0=cfg["refrad1"])
sc_b = dict(mass=model.mass_b, r0=cfg["refrad2"])
phi_xcs_a_sci,  M_a, _ = convert_phi_xt_to_cs(phi_xta_sci,  idx_a, MIN_A, MAX_A, **sc_a)
phi_xcs_a_rust, _,   _ = convert_phi_xt_to_cs(phi_xta_rust, idx_a, MIN_A, MAX_A, **sc_a)
phi_xcs_b_sci,  M_b, _ = convert_phi_xt_to_cs(phi_xtb_sci,  idx_b, MIN_B, MAX_B, **sc_b)
phi_xcs_b_rust, _,   _ = convert_phi_xt_to_cs(phi_xtb_rust, idx_b, MIN_B, MAX_B, **sc_b)

col_cs_a = cs_labels(MIN_A, MAX_A)
col_cs_b = cs_labels(MIN_B, MAX_B)

print(f"  M_a {M_a.shape}, rank {np.linalg.matrix_rank(M_a)}")
print(f"  M_b {M_b.shape}, rank {np.linalg.matrix_rank(M_b)}")
print(f"  Final ‖Φ_xCS_a‖_F  sci={np.linalg.norm(phi_xcs_a_sci[-1]):.4e}  "
      f"rust={np.linalg.norm(phi_xcs_a_rust[-1]):.4e}")
print(f"  Final ‖Φ_xCS_b‖_F  sci={np.linalg.norm(phi_xcs_b_sci[-1]):.4e}  "
      f"rust={np.linalg.norm(phi_xcs_b_rust[-1]):.4e}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 6 — Plot
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 6: Plotting")
print("=" * 60)

import plot_helpers as P  # noqa: E402

FIG = P.FIG
hours = ts_cmp / 3600.0

fig, axs = P.grid_figure([["sep", "vel"], ["dx", "dphi"], ["sens_a", "sens_b"], ["pxcs", "phiaug"]],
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
ax.plot(hours, P.positive(dphi_xta), color=FIG.PURPLE, lw=0.8, ls=":", label=r"$\Phi_{x\theta_A}$")
ax.plot(hours, P.positive(dphi_xtb), color=FIG.OLIVE, lw=0.8, ls="-.", label=r"$\Phi_{x\theta_B}$")
ax.set_ylabel(r"$\|\Delta\Phi\|_F$  [-]")
P.time_panel(ax, hours, log=True)
FIG.legend_above(ax, ncol=4, fontsize=FIG.FS_NOTE, title="STM Block, scipy − Rust")

for key, rust, sci, labels, body in (
        ("sens_a", phi_xcs_a_rust, phi_xcs_a_sci, col_cs_a, "Primary"),
        ("sens_b", phi_xcs_b_rust, phi_xcs_b_sci, col_cs_b, "Secondary")):
    ax = axs[key]
    P.sensitivity_panel(ax, hours, np.linalg.norm(rust[:, :3, :], axis=1),
                        np.linalg.norm(sci[:, :3, :], axis=1), labels)
    ax.set_ylabel(rf"$\|\partial r / \partial (C, S)_{body[0]}\|$  [km]")
    ax.text(0.97, 0.05, body, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FIG.FS_SMALL, bbox=FIG.BOX)

ax = axs["pxcs"]
n_cs_a = len(col_cs_a)
P.matrix(ax, np.hstack([phi_xcs_a_rust[-1], phi_xcs_b_rust[-1]]), r"$\Phi_{x,CS}(t_f)$")
P.state_axes(ax, cols=False)
ax.axvline(n_cs_a - 0.5, color="0.15", lw=0.6, ls="--")
ax.set_xticks(np.arange(n_cs_a + len(col_cs_b)),
              [P.tex_cs(l) for l in col_cs_a] + [P.tex_cs(l) for l in col_cs_b], rotation=90)
ax.tick_params(axis="x", length=0, labelsize=FIG.FS_SMALL)
P.panel_title(ax, r"Rust $\partial x / \partial (C, S)$ at $t_f$: Primary | Secondary")

ax = axs["phiaug"]
P.matrix(ax, phi_aug_r[-1], r"$|\Phi_{\rm aug}(t_f)|$", log=True)
for e, ls in ((30, "--"), (30 + N_A, ":")):
    ax.axhline(e - 0.5, color="w", lw=0.6, ls=ls)
    ax.axvline(e - 0.5, color="w", lw=0.6, ls=ls)
centres = [14.5, 30 + N_A / 2 - 0.5, 30 + N_A + N_B / 2 - 0.5]
names = [r"$x$", r"$\theta_A$", r"$\theta_B$"]
ax.set_xticks(centres, names)
ax.set_yticks(centres, names)
ax.tick_params(length=0)
P.panel_title(ax, rf"Rust $\Phi_{{\rm aug}}$ ({N_AUG}×{N_AUG}) at $t_f$")

P.savefig(fig, "example_results_stokes_2.pdf")
