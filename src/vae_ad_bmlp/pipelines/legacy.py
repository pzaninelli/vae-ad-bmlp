from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import List, Optional

import importlib.resources as pkg_resources


def legacy_script_path(filename: str) -> Path:
    """Filesystem path to a legacy script bundled in the package."""
    with pkg_resources.as_file(pkg_resources.files("vae_ad_bmlp.legacy") / filename) as p:
        return Path(p)


def run_legacy_script(filename: str, argv: Optional[List[str]] = None) -> None:
    """Run a legacy script as if it were executed with `python <script>.py`.

    This keeps the original `if __name__ == "__main__":` blocks working.

    Args:
        filename: e.g. "train_vae_era5_r2x2.py" (must exist under `vae_ad_bmlp/legacy/`).
        argv: Optional CLI arguments to inject (sys.argv) for the duration of the run.
    """
    path = legacy_script_path(filename)

    old_argv = sys.argv
    try:
        sys.argv = [str(path)] + (argv or [])
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old_argv
