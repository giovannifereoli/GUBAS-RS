"""Write the ic_input.txt file consumed by the Rust integrator binary."""

import os


def write_icfile(
    g, n, na, nb, aa, ba, ca, ab, bb, cb,
    a_shape, b_shape, rho_a, rho_b, t0, tf,
    ta_file, tb_file, ia_file, ib_file,
    tet_file_a, vert_file_a, tet_file_b, vert_file_b,
    x0, tgen, integ, h, tol,
    flyby_toggle, helio_toggle, sg_toggle, tt_toggle,
    mplanet, a_hyp, e_hyp, i_hyp, raan_hyp, om_hyp, tau_hyp,
    msolar, a_helio, e_helio, i_helio, raan_helio, om_helio, tau_helio,
    sol_rad, au_def,
    love1, love2, refrad1, refrad2, eps1, eps2,
    msun,
    path="ic_input.txt",
):
    """Write all simulation parameters to ``path`` (one value per line).

    All numeric values should already be in the internal km-kg-s convention
    (the conversion happens in ``hou_config_read``).  ``path`` defaults to
    ``ic_input.txt`` in the current directory.
    """
    lines = [
        repr(g), repr(n), repr(na), repr(nb),
        repr(aa), repr(ba), repr(ca),
        repr(ab), repr(bb), repr(cb),
        repr(a_shape), repr(b_shape),
        repr(rho_a), repr(rho_b),
        repr(t0), repr(tf),
        ta_file, tb_file, ia_file, ib_file,
        tet_file_a, vert_file_a,
        tet_file_b, vert_file_b,
    ]
    lines += [repr(float(v)) for v in x0]
    lines += [
        repr(tgen), repr(integ), repr(h), repr(tol),
        repr(flyby_toggle), repr(helio_toggle), repr(sg_toggle), repr(tt_toggle),
        repr(mplanet),
        repr(a_hyp), repr(e_hyp), repr(i_hyp), repr(raan_hyp), repr(om_hyp), repr(tau_hyp),
        repr(msolar),
        repr(a_helio), repr(e_helio), repr(i_helio),
        repr(raan_helio), repr(om_helio), repr(tau_helio),
        repr(sol_rad), repr(au_def),
        repr(love1), repr(love2),
        repr(refrad1), repr(refrad2),
        repr(eps1), repr(eps2),
        repr(msun),
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def expansion_orders(cfg):
    """Mutual-potential order and the inertia-integral orders of both bodies.

    Same rule as the run scripts: the series order is the largest of the three
    config orders, and an ellipsoid (shape flag 2) gets its integrals to that
    order (they are cheap and exact).
    """
    n = max(cfg["n"], cfg["na"], cfg["nb"])
    na = max(cfg["na"], n) if cfg["a_shape"] == 2 else cfg["na"]
    nb = max(cfg["nb"], n) if cfg["b_shape"] == 2 else cfg["nb"]
    return n, na, nb


def _locate(name, data_dir, work_dir):
    """Path of an input file named in a config, as seen from ``work_dir``."""
    if not name or data_dir is None:
        return name
    path = os.path.join(data_dir, name)
    try:
        return os.path.relpath(path, work_dir)
    except ValueError:  # different drives (Windows)
        return os.path.abspath(path)


def write_icfile_from_config(cfg, work_dir=".", data_dir=None):
    """Write ``<work_dir>/ic_input.txt`` from a ``read_config`` dictionary.

    The inertia-integral files are named ``TDP_<n>.csv``/``TDS_<n>.csv`` and the
    inertia tensors ``IDP.csv``/``IDS.csv``; they live in ``work_dir``.  The
    shape files the config names are looked up in ``data_dir`` (default:
    ``work_dir``), so inputs and generated files can sit in different folders.
    Returns the path written.
    """
    n, na, nb = expansion_orders(cfg)
    c = cfg
    path = os.path.join(work_dir, "ic_input.txt")
    shape = {k: _locate(c[k], data_dir, work_dir)
             for k in ("tet_file_a", "vert_file_a", "tet_file_b", "vert_file_b")}
    write_icfile(
        c["g"], n, na, nb, c["aa"], c["ba"], c["ca"], c["ab"], c["bb"], c["cb"],
        c["a_shape"], c["b_shape"], c["rho_a"], c["rho_b"], c["t0"], c["tf"],
        f"TDP_{n}.csv", f"TDS_{n}.csv", "IDP.csv", "IDS.csv",
        shape["tet_file_a"], shape["vert_file_a"], shape["tet_file_b"], shape["vert_file_b"],
        c["x0"], c["tgen"], c["integ"], c["h"], c["tol"],
        c["flyby_toggle"], c["helio_toggle"], c["sg_toggle"], c["tt_toggle"],
        c["mplanet"], c["a_hyp"], c["e_hyp"], c["i_hyp"], c["raan_hyp"], c["om_hyp"], c["tau_hyp"],
        c["msolar"], c["a_helio"], c["e_helio"], c["i_helio"], c["raan_helio"], c["om_helio"],
        c["tau_helio"],
        c["sol_rad"], c["au_def"],
        c["love1"], c["love2"], c["refrad1"], c["refrad2"], c["eps1"], c["eps2"],
        c["msun"],
        path=path,
    )
    return path
