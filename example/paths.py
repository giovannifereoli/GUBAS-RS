"""Folders of the example scripts.

    example/data/     inputs: config, shape model, Fahnestock files (tracked)
    example/run/      generated: ic_input.txt, inertia integrals, output_*/ (ignored by git)
    example/figures/  the PDFs the scripts draw

Importing this module also puts the repository root on ``sys.path``, so the
``gubas`` package and ``figstyle`` import without installing anything.
"""

import os
import sys

EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXAMPLE_DIR)
DATA_DIR = os.path.join(EXAMPLE_DIR, "data")
RUN_DIR = os.path.join(EXAMPLE_DIR, "run")
FIG_DIR = os.path.join(EXAMPLE_DIR, "figures")
CONFIG = os.path.join(DATA_DIR, "hou_config.cfg")

if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)  # append so venv site-packages take priority


def enter_run_dir():
    """Create ``example/run/`` and make it the working directory.

    The Rust runs read ``ic_input.txt`` and write their ``output_*`` folders
    in the working directory, so every script works from there.
    """
    os.makedirs(RUN_DIR, exist_ok=True)
    os.chdir(RUN_DIR)
    return RUN_DIR
