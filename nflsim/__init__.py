"""Isolated ridge simulation research pipeline."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "artifacts/cache/matplotlib"))

# nfl_data_py and pandas download over urllib, which on Windows checks certificates against the Windows store; that
# store stopped verifying GitHub's chain (2026-12-04). Use certifi's bundle, as requests already does.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass