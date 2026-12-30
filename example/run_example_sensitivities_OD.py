"""Didymos-Dimorphos: STM and OD Sensitivities.

Demonstrates orbit-determination (OD) partials for the Didymos binary system:

  1. Computes the 30×30 State Transition Matrix Φ(t, t₀) using the Rust
     propagator with an exact forward-mode AD Jacobian.
  2. Compares AD vs FD Jacobian at t₀ — AD gives machine-precision derivatives,
     FD has O(h) truncation error (~1e-7).
  3. Plots the evolution of key OD partial blocks and the full STM structure.

State vector layout (30 elements):
  [0:3]   r     relative position (km, A-frame)
  [3:6]   v     inertial relative velocity in A components (km/s, = Cc^T ṙ_N)
  [6:9]   ωc    primary spin (rad/s, principal frame)
  [9:12]  ωs    secondary spin (rad/s, principal frame)
  [12:21] Cc    primary attitude DCM (row-major, A → N)
  [21:30] C     secondary-relative attitude DCM

Run from anywhere:
    python example/run_example_sensitivities_OD.py
"""

import os, subprocess, sys, time
import numpy as np

# ── setup paths ───────────────────────────────────────────────────────────────

from paths import CONFIG, REPO_ROOT, enter_run_dir

BINARY = os.path.join(REPO_ROOT, "gubas_rs", "target", "release", "hou_cpp_final")

def run_rust(flag=None):
    """Try the Python extension first, fall back to the release binary."""
    try:
        import gubas_rs
        if flag == "--stm":
            gubas_rs.run_stm_py()
        else:
            gubas_rs.run()
        return
    except (ImportError, AttributeError):
        pass
    cmd = [BINARY] + ([flag] if flag else [])
    subprocess.run(cmd, check=True)

# ── step 1: write run/ic_input.txt from data/hou_config.cfg ───────────────────

import gubas  # noqa: E402

enter_run_dir()  # generated files go to example/run/
print("Reading data/hou_config.cfg ...")
cfg = gubas.prepare(CONFIG, work_dir=".")   # writes run/ic_input.txt
tf, h = cfg["tf"], cfg["h"]

# ── step 2: run STM propagation ───────────────────────────────────────────────

os.makedirs("output_phi", exist_ok=True)
print(f"\nRunning STM propagation ({tf:.0f} s, h={h:.0f} s, RK4 + AD) ...")
t_start = time.time()
run_rust("--stm")
print(f"  done in {time.time() - t_start:.1f} s")

# ── step 3: load results ───────────────────────────────────────────────────────

def load_f64(path):
    return np.frombuffer(open(path, "rb").read(), dtype="<f8")

ts     = load_f64("output_phi/phi_t_out.bin")                    # (nsteps,)
phis   = load_f64("output_phi/phi_out.bin").reshape(-1, 30, 30)  # (nsteps, 30, 30)
jac_ad = load_f64("output_phi/jac_ad.bin").reshape(30, 30)       # (30, 30)
jac_fd = load_f64("output_phi/jac_fd.bin").reshape(30, 30)       # (30, 30)
xdots  = load_f64("output_phi/xdot_out.bin").reshape(-1, 30)     # (nsteps, 30)
As     = load_f64("output_phi/A_out.bin").reshape(-1, 30, 30)    # (nsteps, 30, 30)

print(f"\nLoaded {len(ts)} STM snapshots  (t = {ts[0]:.0f} s → {ts[-1]:.0f} s)")

# ── step 4: compute diagnostics ───────────────────────────────────────────────

# Frobenius norms of key OD partial blocks over time
# ∂r(t)/∂r₀  : Φ[0:3, 0:3]
# ∂r(t)/∂v₀  : Φ[0:3, 3:6]
# ∂r(t)/∂ωc₀ : Φ[0:3, 6:9]
# ∂r(t)/∂ωs₀ : Φ[0:3, 9:12]
# ∂r(t)/∂Cc₀ : Φ[0:3, 12:21]
# ∂ωc(t)/∂ωc₀: Φ[6:9, 6:9]

block_norms = {
    r"$\partial r / \partial r_0$":   np.linalg.norm(phis[:, 0:3, 0:3],  ord="fro", axis=(1,2)),
    r"$\partial r / \partial v_0$":   np.linalg.norm(phis[:, 0:3, 3:6],  ord="fro", axis=(1,2)),
    r"$\partial r / \partial \omega_{c0}$": np.linalg.norm(phis[:, 0:3, 6:9],  ord="fro", axis=(1,2)),
    r"$\partial r / \partial \omega_{s0}$": np.linalg.norm(phis[:, 0:3, 9:12], ord="fro", axis=(1,2)),
    r"$\partial \omega_c / \partial \omega_{c0}$": np.linalg.norm(phis[:, 6:9, 6:9], ord="fro", axis=(1,2)),
}

phi_frob = np.linalg.norm(phis, ord="fro", axis=(1,2))

# AD vs FD comparison
jac_diff = np.abs(jac_ad - jac_fd)
max_err_col = jac_diff.max(axis=0)          # per state-variable column
max_err_total = jac_diff.max()
print("\n  Jacobian A(x₀, t₀):")
print(f"    AD vs FD  max |Δ|        = {max_err_total:.3e}")
print(f"    AD vs FD  mean |Δ| (nonzero cols) = "
      f"{max_err_col[max_err_col > 0].mean():.3e}")

# STM condition number at final time
cond = np.linalg.cond(phis[-1])
print(f"    Φ(tf) condition number   = {cond:.2e}")
print(f"    Φ(t0) should = I — max |Φ₀ - I| = {np.abs(phis[0] - np.eye(30)).max():.2e}")

# Verify Φ̇ ≈ A·Φ at each epoch via finite difference
#   Φ̇_fd[k] = (Φ[k+1] - Φ[k]) / (t[k+1] - t[k])
#   Φ̇_theory[k] = A[k] · Φ[k]
phidot_fd  = np.diff(phis, axis=0) / np.diff(ts)[:, None, None]   # (nsteps-1, 30, 30)
phidot_th  = np.einsum("nij,njk->nik", As[:-1], phis[:-1])         # (nsteps-1, 30, 30)
phidot_err = np.linalg.norm(phidot_fd - phidot_th, ord="fro", axis=(1, 2))
A_frob     = np.linalg.norm(As, ord="fro", axis=(1, 2))            # (nsteps,)
print("\n  Mode 2 — dynamics + Jacobian at epochs:")
print(f"    max translational accel |ẋ[3:6]| = {np.linalg.norm(xdots[:, 3:6], axis=1).max():.4e} km/s²")
print(f"    mean ||A(t)||_F                  = {A_frob.mean():.4e}")
print(f"    max ||Φ̇_fd - A·Φ||_F            = {phidot_err.max():.4e}  (FD noise expected)")

# ── step 5: plot ──────────────────────────────────────────────────────────────

try:
    import plot_helpers as P
except ImportError:
    print("matplotlib not found — pip install matplotlib")
    sys.exit(0)

FIG = P.FIG
hours = ts / 3600.0
hours_mid = (ts[:-1] + ts[1:]) / 2.0 / 3600.0   # midpoints of the FD Φ̇

fig, axs = P.grid_figure([["blocks", "blocks", "phin", "phin"],
                          ["jad", "jfd", "jdiff", "jcol"],
                          ["phif", "phif", "sv", "sv"],
                          ["xdot", "xdot", "anorm", "phidot"]], height=0.45 + 1.45 * 4 + 0.3)

ax = axs["blocks"]
for c, (label, vals) in zip(P.SERIES, block_norms.items()):
    ax.plot(hours, vals, color=c, lw=0.9, label=label)
ax.set_ylabel(r"$\|$Block$\|_F$  [-]")
P.time_panel(ax, hours, log=True)
FIG.legend_above(ax, ncol=5, fontsize=FIG.FS_NOTE, columnspacing=0.8, handlelength=1.4)

ax = axs["phin"]
ax.plot(hours, phi_frob, color=FIG.BLUE, lw=0.9)
ax.set_ylabel(r"$\|\Phi\|_F$  [-]")
P.time_panel(ax, hours, log=True)
P.panel_title(ax, "Full STM Norm")

for key, mat, lab, title in (("jad", jac_ad, r"$A$", "Jacobian (AD, Exact)"),
                             ("jfd", jac_fd, r"$A$", "Jacobian (FD)"),
                             ("jdiff", jac_ad - jac_fd, r"$\Delta A$", "AD − FD")):
    ax = axs[key]
    P.matrix(ax, mat, lab)
    P.state_axes(ax, narrow=True)
    P.panel_title(ax, title)

ax = axs["jcol"]
ax.bar(np.arange(30), P.positive(max_err_col), width=0.8, color=FIG.BLUE, edgecolor="w", lw=0.3,
       zorder=3)
ax.axhline(1e-7, color="0.55", lw=0.6, ls=":", zorder=2, label="FD Floor $10^{-7}$")
ax.set_xticks(P.STATE_TICKS, P.STATE_LABELS, rotation=90)
ax.tick_params(axis="x", length=0, labelsize=FIG.FS_SMALL)
ax.set_ylabel(r"max$_i$ $|$AD − FD$|$  [-]")
P.value_grid(ax, log=True)
FIG.legend_above(ax, ncol=1, fontsize=FIG.FS_NOTE)

ax = axs["phif"]
P.matrix(ax, phis[-1], r"$\Phi(t_f)$")
P.state_axes(ax)
ax.set_xlabel(r"Initial State $x_0$")
ax.set_ylabel(r"Final State $x(t_f)$")
P.panel_title(ax, rf"$\Phi(t_0 \to {hours[-1]:.1f}$ h$)$, cond $= {cond:.1e}$")

ax = axs["sv"]
sv = np.linalg.svd(phis[-1], compute_uv=False)
ax.axhline(1.0, color="0.35", lw=0.6, zorder=1)
ax.plot(np.arange(1, sv.size + 1), sv, "-o", lw=0.9, ms=3.0, zorder=4, **FIG.marker(FIG.BLUE))
ax.set_xlabel("Index  [-]")
ax.set_ylabel("Singular Value  [-]")
P.value_grid(ax, log=True)
P.panel_title(ax, r"Singular Values of $\Phi(t_f)$")

ax = axs["xdot"]
for k, c in enumerate(P.XYZ):
    ax.plot(hours, xdots[:, k], color=c, lw=0.9, label=rf"$\dot r_{'xyz'[k]}$")
for k, c in enumerate(P.XYZ):
    ax.plot(hours, xdots[:, 3 + k], color=c, lw=0.9, ls="--", label=rf"$\dot v_{'xyz'[k]}$")
ax.set_ylabel(r"$\dot x$  [km/s, km/s$^2$]")
P.time_panel(ax, hours)
FIG.legend_above(ax, ncol=6, fontsize=FIG.FS_NOTE, y=1.07)  # clear of the ×10ⁿ offset

ax = axs["anorm"]
ax.plot(hours, A_frob, color=FIG.BLUE, lw=0.9)
ax.set_ylabel(r"$\|A\|_F$  [-]")
P.time_panel(ax, hours)
P.panel_title(ax, "Jacobian Norm")

ax = axs["phidot"]
ax.plot(hours_mid, P.positive(phidot_err), color=FIG.BLUE, lw=0.9)
ax.set_ylabel(r"$\|\dot\Phi_{\rm FD} - A\Phi\|_F$  [1/s]")
P.time_panel(ax, hours, log=True)
P.panel_title(ax, r"Check of $\dot\Phi = A\Phi$")

P.savefig(fig, "sensitivities_OD.pdf")
