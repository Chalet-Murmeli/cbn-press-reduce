"""Pytest bootstrap: make the zero-dependency ``src`` layout importable without PYTHONPATH.

The documented verification commands use ``PYTHONPATH=src``; this shim additionally lets a
plain ``pytest`` invocation from the repository root resolve the ``cbn_press_reduce``
package. It only adjusts ``sys.path`` and adds no third-party dependency.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
