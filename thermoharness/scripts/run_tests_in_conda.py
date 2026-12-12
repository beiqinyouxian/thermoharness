"""Execute thermoharness unit and Ubuntu integration tests inside the 'thermoharness' conda env."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ENVS = Path.home() / "miniconda3" / "envs"
THERMOHARNESS_PY = ENVS / "thermoharness" / "bin" / "python"
if not THERMOHARNESS_PY.is_file():
    THERMOHARNESS_PY = ENVS / "thermovista" / "bin" / "python"
if not THERMOHARNESS_PY.is_file():
    THERMOHARNESS_PY = Path(sys.executable)


def main() -> None:
    if not THERMOHARNESS_PY.is_file():
        raise FileNotFoundError(f"Conda interpreter not found at {THERMOHARNESS_PY}")
    target = Path(__file__).resolve().parent / "run_tests.py"
    proc = subprocess.run([str(THERMOHARNESS_PY), str(target)], check=False)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
