"""Companion adapter for the original LHPR-VLN scene and metric definitions."""
import os
from pathlib import Path

_adapter = os.environ.get("NAVINONE_LHPR_ADAPTER")
if _adapter:
    __path__.insert(0, str(Path(_adapter).resolve()))
