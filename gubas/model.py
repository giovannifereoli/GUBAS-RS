"""From a config file to a ready-to-use Rust dynamics model in one call.

    import gubas
    model = gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")
    t = np.linspace(model.t0, model.tf, 241)
    x, phi = model.propagate(t, stm=True)                 # (241, 30), (241, 30, 30)

``load_model`` reads the config, writes ``ic_input.txt`` in ``work_dir`` (by
default the config's folder), computes the inertia integrals from the shapes
when they are missing or the config asks for them, and returns the Rust model.
The shape files the config names are always looked up next to the config, so
the inputs can stay in a clean folder while ``work_dir`` collects the generated
files.  Everything is in km, kg, s and rad.
"""

import os

from .config import read_config
from .icfile import expansion_orders, write_icfile_from_config


def _work_dir(config_path, work_dir):
    return os.path.abspath(work_dir or os.path.dirname(os.path.abspath(config_path)))


def prepare(config_path, work_dir=None):
    """Read ``config_path`` and write ``<work_dir>/ic_input.txt``.

    ``work_dir`` (created if needed) defaults to the folder of the config file.
    The shape files the config names are looked up next to the config and
    written into ``ic_input.txt`` relative to ``work_dir``.  Returns the
    ``read_config`` dictionary.
    """
    cfg = read_config(config_path)
    work_dir = _work_dir(config_path, work_dir)
    os.makedirs(work_dir, exist_ok=True)
    write_icfile_from_config(cfg, work_dir,
                             data_dir=os.path.dirname(os.path.abspath(config_path)))
    return cfg


def inertia_files(cfg):
    """Names of the inertia-integral and inertia-tensor files of a config."""
    n, _, _ = expansion_orders(cfg)
    return [f"TDP_{n}.csv", f"TDS_{n}.csv", "IDP.csv", "IDS.csv"]


def needs_generation(cfg, work_dir):
    """True when the config asks for new inertia integrals or a file is missing."""
    return cfg["tgen"] == 1 or not all(
        os.path.isfile(os.path.join(work_dir, f)) for f in inertia_files(cfg))


def load_model(config_path, work_dir=None, generate=None, augmented=False, **degrees):
    """Build a ``gubas_rs.DynamicsModel`` (or ``AugmentedDynamicsModel``) from a config.

    Parameters
    ----------
    config_path : str
        GUBAS ``.cfg`` file (MKS inputs, as in ``example/data/hou_config.cfg``);
        the shape files it names are looked up in its folder.
    work_dir : str, optional
        Folder for ``ic_input.txt`` and the inertia files (created if needed).
        Defaults to the config's folder.
    generate : bool, optional
        Compute the inertia integrals from the shapes.  Default: only when the
        config's generation flag is set or a file is missing.
    augmented : bool
        Return an ``AugmentedDynamicsModel``; ``degrees`` then sets its
        ``min_degree_a``, ``max_degree_a``, ``min_degree_b``, ``max_degree_b``.
    """
    import gubas_rs

    work_dir = _work_dir(config_path, work_dir)
    cfg = prepare(config_path, work_dir)
    if generate is None:
        generate = needs_generation(cfg, work_dir)
    if augmented:
        return gubas_rs.AugmentedDynamicsModel(work_dir=work_dir, generate=generate, **degrees)
    if degrees:
        raise TypeError(f"degrees {sorted(degrees)} only apply with augmented=True")
    return gubas_rs.DynamicsModel(work_dir=work_dir, generate=generate)
