"""
test_python_api.py
==================
The `gubas` helpers (config reading, ic_input writing, load_model), the SCB
bridge (`gubas.scb`) and the physical scaling of the Stokes sensitivities.

Tests that build a Rust model read the example inputs from a copy of
`example/data/`, write their generated files to a separate temporary folder,
and skip when the `gubas_rs` extension is not installed.
"""

import os
import shutil

import numpy as np
import pytest

import gubas
from gubas.stokes import convert_phi_xt_to_cs, stokes_pseudoinverse, stokes_matrix

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "example", "data")


# ── config and ic_input ───────────────────────────────────────────────────────

def test_read_config_units_and_masses():
    cfg = gubas.read_config(os.path.join(DATA, "hou_config.cfg"))
    assert set(cfg) == set(gubas.CONFIG_FIELDS)
    assert cfg["refrad1"] == pytest.approx(0.660)        # m → km
    assert cfg["refrad2"] == pytest.approx(0.225)
    assert cfg["au_def"] == pytest.approx(149597870.7)   # m → km
    assert cfg["msolar"] == pytest.approx(1.989e30)      # heliocentric "Sun Mass"
    assert cfg["msun"] == pytest.approx(1.988e30)        # Hill-model "Solar Mass"
    assert cfg["x0"][0] == pytest.approx(1.2)            # m → km


def test_write_icfile_from_config(tmp_path):
    cfg = gubas.read_config(os.path.join(DATA, "hou_config.cfg"))
    path = gubas.write_icfile_from_config(cfg, str(tmp_path))
    lines = open(path).read().split()
    assert path == os.path.join(str(tmp_path), "ic_input.txt")
    assert lines[16] == "TDP_4.csv" and lines[18] == "IDP.csv"
    assert lines[20:22] == ["Didymos_A_facet.csv", "Didymos_A_vert_met.csv"]
    assert float(lines[-5]) == pytest.approx(0.660) and float(lines[-4]) == pytest.approx(0.225)


def test_prepare_keeps_inputs_and_generated_files_apart(tmp_path):
    data, run = tmp_path / "data", tmp_path / "out" / "run"
    shutil.copytree(DATA, data)
    gubas.prepare(str(data / "hou_config.cfg"), work_dir=str(run))     # creates run/
    lines = (run / "ic_input.txt").read_text().split()
    tet, vert = lines[20], lines[21]
    assert tet == os.path.join("..", "..", "data", "Didymos_A_facet.csv")
    assert os.path.isfile(run / tet) and os.path.isfile(run / vert)
    assert not (data / "ic_input.txt").exists()


# ── Stokes sensitivity scaling ────────────────────────────────────────────────

def test_convert_scales_by_mass_and_radius():
    idx = [(i, j, 2 - i - j) for i in range(3) for j in range(3 - i)]
    rng = np.random.default_rng(3)
    phi = rng.standard_normal((4, 30, len(idx)))
    mass, r0 = 5.4e11, 0.66
    out, M, Mp = convert_phi_xt_to_cs(phi, idx, 2, 2, mass=mass, r0=r0)
    np.testing.assert_allclose(out, mass * r0**2 * (phi @ stokes_pseudoinverse(stokes_matrix(idx, 2, 2))))
    np.testing.assert_allclose(convert_phi_xt_to_cs(phi, idx, 2, 2)[0], phi @ Mp)


# ── Rust model ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def model(tmp_path_factory):
    pytest.importorskip("gubas_rs")
    data = tmp_path_factory.mktemp("didymos") / "data"
    shutil.copytree(DATA, data)
    run = data.parent / "run"
    model = gubas.load_model(str(data / "hou_config.cfg"), work_dir=str(run))
    assert {"TDP_4.csv", "IDP.csv"} <= set(os.listdir(run))           # generated in run/
    return model


def test_load_model_conserves_energy_and_momentum(model):
    t = np.linspace(model.t0, model.tf, 61)
    x = model.propagate(t)
    E, H = model.energy_momentum(x)
    assert np.ptp(E) / abs(E[0]) < 1e-11
    Hn = np.linalg.norm(H, axis=1)
    assert np.ptp(Hn) / Hn[0] < 1e-10
    back = model.propagate(t[::-1], x0=x[-1])
    np.testing.assert_allclose(back[-1], model.x0, atol=1e-10)


def test_reference_radius_in_km(model):
    assert model.reference_radius(0) == pytest.approx(0.660)
    C, S = model.stokes(0, max_degree=2)
    assert C[0, 0] == pytest.approx(1.0)
    assert abs(C[2, 0]) < 0.1


# ── SCB bridge ────────────────────────────────────────────────────────────────

def test_ephemeris_interpolation_matches_propagation(model):
    from gubas.scb import BinaryEphemeris

    e0 = 7.0e8
    eph = BinaryEphemeris(model, e0, span=(e0 - 1800.0, e0 + 3600.0), step=30.0)
    for dt in (-1234.5, 17.3, 2999.9):
        t = model.t0 + dt
        exact = model.propagate([model.t0, t])[-1]
        got = eph.state(e0 + dt)
        np.testing.assert_allclose(got[:3], exact[:3], atol=5e-9)
        np.testing.assert_allclose(got[12:], exact[12:], atol=1e-9)
    b = eph.bodies(e0 + 100.0)
    nu = model.mass_b / (model.mass_a + model.mass_b)
    r, v = eph.relative(e0 + 100.0)
    np.testing.assert_allclose(b["secondary"][0] - b["primary"][0], r, atol=1e-14)
    np.testing.assert_allclose(model.mass_a * b["primary"][1] + model.mass_b * b["secondary"][1],
                               0.0, atol=1e-20 * model.mass_a)
    assert 0 < nu < 0.1
    with pytest.raises(ValueError):
        eph.state(e0 + 7200.0)


def test_binary_gravity_gradient_and_limits(model):
    from gubas.scb import BinaryEphemeris, BinaryGravity

    eph = BinaryEphemeris(model, 0.0, span=(0.0, 600.0))
    grav = BinaryGravity(eph, "barycenter")
    p, t = np.array([3.0, -1.0, 0.5]), 250.0
    G = grav.partial_by_position(p, t)
    h = 1e-5
    fd = np.column_stack([(grav.acceleration(p + h * e, t) - grav.acceleration(p - h * e, t)) / (2 * h)
                          for e in np.eye(3)])
    np.testing.assert_allclose(G, fd, rtol=0, atol=1e-8 * np.abs(G).max())
    assert abs(np.trace(G)) < 1e-12 * np.abs(G).max()          # Laplace outside the bodies
    gm = model.g * (model.mass_a + model.mass_b)
    far = np.array([400.0, 300.0, -120.0])
    a_far = grav.acceleration(far, t)
    np.testing.assert_allclose(a_far, -gm * far / np.linalg.norm(far) ** 3, rtol=1e-6)
    # with SCB's point mass of the origin subtracted, the remainder is small
    rest = BinaryGravity(eph, "barycenter", central_gm=gm).acceleration(far, t)
    assert np.linalg.norm(rest) < 1e-6 * np.linalg.norm(a_far)


def test_toggles_come_from_ic_input(model):
    assert model.toggles == {"flyby": 0, "helio": 0, "solar_gravity": 0, "tidal_torque": 0}


def test_deep_copy_shares_the_model(model):
    import copy

    from gubas.scb import BinaryEphemeris, BinaryGravity

    eph = BinaryEphemeris(model, 0.0, span=(0.0, 600.0))
    grav = BinaryGravity(eph, "barycenter")
    copied = copy.deepcopy(grav)          # what SCB does to its force models
    assert copied.ephemeris is not eph
    assert copied.model is model and copied.ephemeris.model is model
    assert copied.ephemeris.x is not eph.x
    p = np.array([3.0, -1.0, 0.5])
    np.testing.assert_array_equal(copied.acceleration(p, 250.0), grav.acceleration(p, 250.0))
