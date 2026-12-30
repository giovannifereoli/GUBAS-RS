"""
GUBAS — General Use Binary Asteroid Simulator
Python utilities for configuration, post-processing, and analysis.

The Rust integration core is in the ``gubas_rs`` extension module (build with
maturin) or available as the standalone ``hou_cpp_final`` binary.

    import gubas
    model = gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")

``gubas.stokes`` maps inertia-integral sensitivities to spherical-harmonic
(C/S) ones; ``gubas.scb`` connects a model to the Scarabaeus (SCB) OD framework.
"""

from .config import CONFIG_FIELDS, hou_config_read, read_config
from .icfile import write_icfile, write_icfile_from_config
from .model import load_model, prepare
from .inertia import poly_inertia, inertia_rot, poly_moi
from .coefficients import tk_calc, a_calc, b_calc
from .potential import potential, du_x, du_c
from .benchmark import read_bench
from .postprocess import postprocess
from . import stokes

__all__ = [
    "load_model", "prepare",
    "CONFIG_FIELDS", "hou_config_read", "read_config",
    "write_icfile", "write_icfile_from_config",
    "poly_inertia", "inertia_rot", "poly_moi",
    "tk_calc", "a_calc", "b_calc",
    "potential", "du_x", "du_c",
    "read_bench",
    "postprocess",
    "stokes",
]
