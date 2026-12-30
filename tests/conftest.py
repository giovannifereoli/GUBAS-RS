"""
conftest.py — pytest configuration for GUBAS-RS Python tests.

Adds the repository root to sys.path so that the `gubas` package (including
`gubas.stokes`) imports without installing anything.  Tests that need the
compiled Rust extension (gubas_rs) skip themselves when it is not installed.
"""

import os
import sys

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if _repo_root not in sys.path:
    sys.path.append(_repo_root)
