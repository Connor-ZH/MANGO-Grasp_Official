"""Resolve checkout assets independently of the process working directory."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MANGO_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
ROOT_DIR = str(ROOT)
