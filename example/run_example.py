"""GUBAS example: Didymos binary system (2-hour LGVI integration).

This script runs a short simulation of the Didymos binary asteroid system
using the Rust integrator and plots the relative-position trajectory and
energy/angular-momentum conservation (example_results.pdf).

The example uses:
  - Primary  : Didymos-A polyhedron shape (order-4 inertia integrals)
  - Secondary: Dimorphos ellipsoid (order-4)
  - Integrator: LGVI (symplectic, fixed 30-second step)
  - Duration : 2 hours (7200 seconds)

Run from anywhere:
    python example/run_example.py
"""

import os
import subprocess
import sys

import numpy as np

from paths import CONFIG, REPO_ROOT, enter_run_dir

import gubas  # noqa: E402

# ── config → ic_input.txt ─────────────────────────────────────────────────────

enter_run_dir()  # generated files go to example/run/
print("Reading data/hou_config.cfg ...")
cfg = gubas.prepare(CONFIG, work_dir=".")  # writes run/ic_input.txt

# ── run the integrator ────────────────────────────────────────────────────────

print(f"Integrating {cfg['tf']:.0f} s with LGVI (step = {cfg['h']:.0f} s) ...")
os.makedirs("output_t", exist_ok=True)
os.makedirs("output_x", exist_ok=True)

try:
    import gubas_rs          # maturin-built Python extension
    gubas_rs.run()
except (ImportError, AttributeError):
    gubas_rs = None
    binary = os.path.join(REPO_ROOT, "gubas_rs", "target", "release", "hou_cpp_final")
    if not os.path.isfile(binary):
        binary = "./hou_cpp_final"
    subprocess.run([binary], check=True)

print("Integration done.")

times = np.fromfile("output_t/t_out.bin", dtype="<f8")
states = np.fromfile("output_x/x_out.bin", dtype="<f8").reshape(len(times), 30)
print(f"Read {len(times)} steps.")

# ── energy and angular momentum ───────────────────────────────────────────────

if gubas_rs is not None:
    model = gubas_rs.DynamicsModel()          # reads ic_input.txt + inertia files
    energies, h_vec = model.energy_momentum(states)
else:  # pure-Python fallback (slow)
    from gubas.coefficients import a_calc, b_calc, tk_calc
    from gubas.inertia import inertia_rot
    from gubas.potential import potential

    n = gubas.icfile.expansion_orders(cfg)[0]

    def read_cube(path):
        raw = np.genfromtxt(path, delimiter=",")
        side = raw.shape[-1]
        return np.transpose(raw.reshape(side, side, side), (1, 2, 0))

    ta, tb = read_cube(f"TDP_{n}.csv"), read_cube(f"TDS_{n}.csv")
    ia, ib = np.diag(np.genfromtxt("IDP.csv", delimiter=",")), np.diag(np.genfromtxt("IDS.csv", delimiter=","))
    mc, ms = ta[0, 0, 0], tb[0, 0, 0]
    m = mc * ms / (mc + ms)
    tk, a_c, b_c = tk_calc(n), a_calc(n), b_calc(n)
    energies, h_vec = np.zeros(len(times)), np.zeros((len(times), 3))
    for i, u in enumerate(states):
        cc, c = u[12:21].reshape(3, 3), u[21:30].reshape(3, 3)
        r_n, v_n = cc @ u[0:3], cc @ u[3:6]
        wc, ws = u[6:9], c.T @ u[9:12]
        r_mag = np.linalg.norm(r_n)
        e_vec = (cc.T @ (r_n / r_mag)).reshape(1, 3)
        u_pot = potential(cfg["g"], n, tk, a_c, b_c, e_vec, r_mag, ta, inertia_rot(c, n, tb))
        energies[i] = u_pot + 0.5 * m * v_n @ v_n + 0.5 * wc @ ia @ wc + 0.5 * ws @ ib @ ws
        h_vec[i] = m * np.cross(r_n, v_n) + cc @ (ia @ wc) + cc @ c @ (ib @ ws)

h_norms = np.linalg.norm(h_vec, axis=1)
de = (energies[0] - energies) / abs(energies[0])
dh = (h_norms[0] - h_norms) / h_norms[0]
print(f"  Max |ΔE/E0| = {np.max(np.abs(de)):.2e}")
print(f"  Max |ΔH/H0| = {np.max(np.abs(dh)):.2e}")

# ── plot ──────────────────────────────────────────────────────────────────────

try:
    import plot_helpers as P
except ImportError:
    print("matplotlib not found — skipping plots (pip install matplotlib).")
    sys.exit(0)

FIG = P.FIG
hours = times / 3600.0
rel_pos_m = states[:, 0:3] * 1000.0  # km → m

fig, axs = P.grid_figure([["traj", "de", "dh"]], height=2.15)

ax = axs["traj"]
ax.plot(rel_pos_m[:, 0], rel_pos_m[:, 1], color=FIG.VERMILLION, lw=0.9)
ax.plot(rel_pos_m[0, 0], rel_pos_m[0, 1], "o", ms=4.0, zorder=5, **FIG.marker(FIG.VERMILLION))
ax.plot(0.0, 0.0, "+", ms=6, mew=0.8, color=FIG.WINE)
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlabel(r"$x_A$  [m]")
ax.set_ylabel(r"$y_A$  [m]")
P.panel_title(ax, "Relative Position (A Frame)")

for key, y, lab, title in (("de", de, r"$\Delta E / E_0$  [-]", "Energy"),
                           ("dh", dh, r"$\Delta H / H_0$  [-]", "Angular Momentum")):
    ax = axs[key]
    ax.axhline(0.0, color="0.35", lw=0.6, zorder=1)
    ax.plot(hours, y, color=FIG.BLUE, lw=0.9, zorder=3)
    ax.set_xlim(hours[0], hours[-1])
    ax.set_xlabel("Time  [h]")
    ax.set_ylabel(lab)
    P.value_grid(ax)
    P.panel_title(ax, f"{title} Conservation")

P.savefig(fig, "example_results.pdf")
