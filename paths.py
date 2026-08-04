"""Dataset locations.

Configured by environment variable so that no machine-specific paths are
committed to version control. Set these once in your shell (e.g. in ~/.zshrc):

    export TEM_DATA_ROOT="/path/to/EM data root"   # original images + manual data
    export TEM_MASK_ROOT="$HOME/tem_masks"         # segmentation mask output

`TEM_DATA_ROOT` is expected to contain the per-cell-type folders, e.g.
    <TEM_DATA_ROOT>/HMADs EM/HMAD EM/Repeat 1/...
    <TEM_DATA_ROOT>/EM iBA .../Repeat 1/...
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("TEM_DATA_ROOT", Path.home() / "tem_data"))
MASK_ROOT = Path(os.environ.get("TEM_MASK_ROOT", Path.home() / "tem_masks"))

HMAD_ROOT = DATA_ROOT / "HMADs EM" / "HMAD EM"
