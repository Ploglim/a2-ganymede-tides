"""Run this once after installing: checks that Python, DelfTIDE and ganymede.py work."""

import sys
from importlib.metadata import version
import numpy as np

print(f"Python   {sys.version.split()[0]}")
assert sys.version_info >= (3, 11), "DelfTIDE needs Python 3.11 or later"

import delftide  # noqa: F401  (import test only)
print(f"DelfTIDE {version('delftide')}")

from ganymede import R, M
rho_mean = M / (4 / 3 * np.pi * R**3)
print(f"Ganymede mean density {rho_mean:.0f} kg/m^3 (should be 1942)")
print("Setup OK")
