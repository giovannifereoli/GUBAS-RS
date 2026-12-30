"""Didymos-Dimorphos: OD Dynamical Model Interface.

Demonstrates using gubas_rs as a **callable dynamical model** for OD filters:

  model = gubas_rs.DynamicsModel()          # load once — reads ic_input.txt
  xdot, A = model.eval(x, t)                # ẋ (30,) + A (30, 30) via exact AD
  dxphi = model.eval_augmented(xphi, t)     # augmented ODE RHS (930,)

Workflow:
  1. Write run/ic_input.txt from data/hou_config.cfg
  2. Run Rust RK7(8)+AD propagation (--stm) to produce the reference trajectory
  3. Load DynamicsModel and run scipy DOP853 on the 930-state augmented ODE
  4. Compare scipy vs Rust at shared time points and plot

Build the extension first (from gubas_RUST/gubas_rs/ with your .venv active):
    cd gubas_rs
    maturin develop --release

Run from anywhere:
    python example/run_example_OD.py
"""

import os, sys, subprocess, time
import numpy as np

from paths import CONFIG, REPO_ROOT, enter_run_dir

BINARY = os.path.join(REPO_ROOT, "gubas_rs", "target", "release", "hou_cpp_final")

# ── step 0: write ic_input.txt ────────────────────────────────────────────────

import gubas

enter_run_dir()  # generated files go to example/run/
print("Reading data/hou_config.cfg ...")
cfg = gubas.prepare(CONFIG, work_dir=".")  # writes run/ic_input.txt
t0, tf, tol, x0 = cfg["t0"], cfg["tf"], cfg["tol"], cfg["x0"]

# ── step 1: Rust RK7(8)+AD reference propagation ─────────────────────────────

os.makedirs("output_phi", exist_ok=True)
print(f"\nRunning Rust STM propagation (RK7(8)+AD, tol={tol:.0e}) ...")
t_rust = time.time()
try:
    import gubas_rs as _gr
    if hasattr(_gr, "run_stm_py"):
        _gr.run_stm_py()
    else:
        subprocess.run([BINARY, "--stm"], check=True)
except ImportError:
    subprocess.run([BINARY, "--stm"], check=True)
print(f"  done in {time.time() - t_rust:.1f} s")

def load_f64(path):
    return np.frombuffer(open(path, "rb").read(), dtype="<f8")

ts_rust   = load_f64("output_phi/phi_t_out.bin")                    # (N,)
xs_rust   = load_f64("output_phi/x_out.bin").reshape(-1, 30)        # (N, 30)
phis_rust = load_f64("output_phi/phi_out.bin").reshape(-1, 30, 30)  # (N, 30, 30)
print(f"  Rust: {len(ts_rust)} epochs, t = {ts_rust[0]:.0f}–{ts_rust[-1]:.0f} s")

# ── step 2: load DynamicsModel ────────────────────────────────────────────────

try:
    import gubas_rs
    if not hasattr(gubas_rs, "DynamicsModel"):
        raise AttributeError("DynamicsModel not found — rebuild extension")
except (ImportError, AttributeError) as exc:
    print(f"\nERROR: {exc}")
    print("Build the Python extension (with your .venv active):")
    print(f"    cd {os.path.join(REPO_ROOT, 'gubas_rs')}")
    print("    maturin develop --release")
    sys.exit(1)

print("\nLoading DynamicsModel ...")
t_load = time.time()
model = gubas_rs.DynamicsModel()
print(f"  loaded in {time.time() - t_load:.2f} s")

# ── step 3: single-point evaluation ──────────────────────────────────────────

print(f"\n── Point evaluation at t₀ = {t0:.0f} s ─────────────────────────────")
xd, A = model.eval(x0, t0)                # (30,), (30, 30)

print(f"  ẋ[0:3]  (rel vel)     = {xd[0:3]}")
print(f"  ẋ[3:6]  (rel accel)   = {xd[3:6]}")
print(f"  ẋ[6:9]  (primary α)   = {xd[6:9]}")
print(f"  ẋ[9:12] (secondary α) = {xd[9:12]}")
print(f"  ||A||_F               = {np.linalg.norm(A, 'fro'):.6e}")

block_labels = [("r", 0, 3), ("v", 3, 6), ("ωc", 6, 9), ("ωs", 9, 12),
                ("Cc", 12, 21), ("C", 21, 30)]
print("\n  A sparsity (||block||_F, row=output, col=input):")
print("  " + "".join(f"  {lbl[0]:>6}" for lbl in block_labels))
for rl, rs, re in block_labels:
    row = f"  {rl:>4}"
    for _, cs, ce in block_labels:
        nrm = np.linalg.norm(A[rs:re, cs:ce], "fro")
        row += f"  {nrm:>8.2e}" if nrm > 1e-20 else f"  {'·':>8}"
    print(row)

# ── step 4: scipy DOP853 augmented ODE ───────────────────────────────────────

try:
    from scipy.integrate import solve_ivp
except ImportError:
    print("\nscipy not found — pip install scipy")
    sys.exit(0)

print(f"\n── scipy DOP853  [{t0:.0f} s → {tf:.0f} s],  state dim = 930 ──────────")

phi0   = np.eye(30).ravel()
x0_aug = np.concatenate([x0, phi0])

def aug_rhs(t, xphi):
    return model.eval_augmented(xphi, t)

t_sci = time.time()
sol = solve_ivp(
    aug_rhs, [t0, tf], x0_aug,
    method="DOP853",
    rtol=tol, atol=tol * 1e-3,
    dense_output=True,          # needed for interpolation at Rust time points
)
elapsed_sci = time.time() - t_sci

if not sol.success:
    print(f"  FAILED: {sol.message}")
    sys.exit(1)

print(f"  done in {elapsed_sci:.1f} s  ({sol.t.shape[0]} steps, {sol.nfev} ODE evals)")

x_sci_f   = sol.y[:30, -1]
phi_sci_f = sol.y[30:, -1].reshape(30, 30)
sv        = np.linalg.svd(phi_sci_f, compute_uv=False)

print(f"  x(tf) r   = {x_sci_f[0:3]}")
print(f"  x(tf) v   = {x_sci_f[3:6]}")
print(f"  ||Φ(tf)||_F = {np.linalg.norm(phi_sci_f, 'fro'):.6e}")
print(f"  singular values: {sv[:6].round(4)} ...")

# ── step 5: scipy vs Rust comparison at Rust epochs ──────────────────────────

print("\n── Validation: scipy DOP853 vs Rust RK7(8)+AD ──────────────────────")

# Interpolate scipy dense solution at every Rust time point
aug_at_rust   = sol.sol(ts_rust)                              # (930, N)
xs_sci_interp = aug_at_rust[:30, :].T                         # (N, 30)
phis_sci_interp = aug_at_rust[30:, :].T.reshape(-1, 30, 30)  # (N, 30, 30)

# Position and velocity errors
dr = np.linalg.norm(xs_sci_interp[:, 0:3] - xs_rust[:, 0:3], axis=1)   # km
dv = np.linalg.norm(xs_sci_interp[:, 3:6] - xs_rust[:, 3:6], axis=1)   # km/s

# STM Frobenius error
dphi = np.linalg.norm(phis_sci_interp - phis_rust, ord="fro", axis=(1, 2))

# STM Frobenius norm for both (for overlay plot)
phi_frob_sci  = np.linalg.norm(phis_sci_interp, ord="fro", axis=(1, 2))
phi_frob_rust = np.linalg.norm(phis_rust,        ord="fro", axis=(1, 2))

print(f"  max ||Δr||            = {dr.max():.3e} km")
print(f"  max ||Δv||            = {dv.max():.3e} km/s")
print(f"  max ||ΔΦ||_F          = {dphi.max():.3e}")
print(f"  final ||Φ_sci||_F     = {phi_frob_sci[-1]:.6e}")
print(f"  final ||Φ_rust||_F    = {phi_frob_rust[-1]:.6e}")
print(f"  (differences at rtol={tol:.0e} — both integrators exact to tolerance)")

# ── step 6: plot ──────────────────────────────────────────────────────────────

try:
    import plot_helpers as P
except ImportError:
    print("matplotlib not found — pip install matplotlib")
    sys.exit(0)

FIG = P.FIG
hours_rust = ts_rust / 3600.0
hours_sci = sol.t / 3600.0

# Evaluate (ẋ, A) along the Rust trajectory for the physics panels
print("\nEvaluating (ẋ, A) along Rust trajectory ...")
evals = [model.eval(xs_rust[k], ts_rust[k]) for k in range(len(ts_rust))]
A_norms = np.array([np.linalg.norm(Ak, "fro") for _, Ak in evals])
acc_mags = np.array([np.linalg.norm(xd_k[3:6]) for xd_k, _ in evals])

fig, axs = P.grid_figure([["traj", "traj", "A0"],
                          ["Anorm", "acc", "phin"],
                          ["phif", "phif", "sv"],
                          ["dx", "dphi", "phid"]], height=0.45 + 1.45 * 4)

ax = axs["traj"]
for k, c in enumerate(P.XYZ):
    ax.plot(hours_sci, sol.y[k, :], color=c, lw=0.9, ls=P.CASE_LS["scipy"], zorder=3)
    ax.plot(hours_rust, xs_rust[:, k], ls="none", marker="o", ms=2.6, zorder=4, **FIG.marker(c))
h = [ax.plot([], [], color=c, lw=0.9)[0] for c in P.XYZ]
h += [ax.plot([], [], color="0.35", lw=0.9, ls="--")[0],
      ax.plot([], [], color="0.35", ls="none", marker="o", ms=2.6, mec="w", mew=0.4)[0]]
FIG.legend_above(ax, h, [r"$r_x$", r"$r_y$", r"$r_z$", "scipy DOP853", "Rust RK8(7) Steps"],
                 ncol=5, fontsize=FIG.FS_NOTE)
ax.set_ylabel("Relative Position  [km]")
P.time_panel(ax, hours_rust)

ax = axs["A0"]
P.matrix(ax, A, r"$|A(t_0)|$", log=True)
P.state_axes(ax, narrow=True)
P.panel_title(ax, r"Jacobian $A(t_0)$")

for key, y, lab, title in (("Anorm", A_norms, r"$\|A\|_F$  [-]", r"Jacobian Norm"),
                           ("acc", acc_mags, r"$|\ddot r|$  [km/s$^2$]", "Translational Acceleration")):
    ax = axs[key]
    ax.plot(hours_rust, y, color=FIG.BLUE, lw=0.9)
    P.time_panel(ax, hours_rust)
    ax.set_ylabel(lab)
    P.panel_title(ax, title)

ax = axs["phin"]
ax.plot(hours_rust, phi_frob_rust, color=P.CASE_COLOR["Rust"], lw=1.4, label="Rust")
ax.plot(hours_rust, phi_frob_sci, color=P.CASE_COLOR["scipy"], lw=0.9, ls="--", label="scipy")
P.time_panel(ax, hours_rust, log=True)
ax.set_ylabel(r"$\|\Phi\|_F$  [-]")
FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)

ax = axs["phif"]
P.matrix(ax, phi_sci_f, r"$\Phi(t_f)$")
P.state_axes(ax)
ax.set_xlabel(r"Initial State $x_0$")
ax.set_ylabel(r"Final State $x(t_f)$")
P.panel_title(ax, rf"scipy $\Phi(t_f)$, $\|\Phi\|_F = {phi_frob_sci[-1]:.2e}$")

ax = axs["sv"]
ax.axhline(1.0, color="0.35", lw=0.6, zorder=1)
ax.plot(np.arange(1, sv.size + 1), sv, "-o", lw=0.9, ms=3.0, zorder=4, **FIG.marker(FIG.BLUE))
ax.set_xlabel("Index  [-]")
ax.set_ylabel("Singular Value  [-]")
P.value_grid(ax, log=True)
P.panel_title(ax, r"Singular Values of $\Phi(t_f)$")

ax = axs["dx"]
ax.plot(hours_rust, P.positive(dr), color=P.POS, lw=0.9, label=r"$\|\Delta r\|$  [km]")
ax.plot(hours_rust, P.positive(dv), color=P.VEL, lw=0.9, ls="--", label=r"$\|\Delta v\|$  [km/s]")
P.time_panel(ax, hours_rust, log=True)
ax.set_ylabel("scipy − Rust")
FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)

ax = axs["dphi"]
ax.plot(hours_rust, P.positive(dphi), color=FIG.BLUE, lw=0.9)
P.time_panel(ax, hours_rust, log=True)
ax.set_ylabel(r"$\|\Phi_{\rm scipy} - \Phi_{\rm Rust}\|_F$  [-]")
P.panel_title(ax, "STM Difference")

ax = axs["phid"]
P.matrix(ax, phi_sci_f - phis_rust[-1], r"$\Delta\Phi(t_f)$")
P.state_axes(ax, narrow=True)
P.panel_title(ax, r"scipy − Rust at $t_f$")

P.savefig(fig, "OD_dynamical_model.pdf")
