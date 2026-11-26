"""Paths for the analyses in this folder: the same ones the pipeline uses."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grn.paths import *          # noqa: E402,F401,F403
from grn.paths import SCAFFOLD_OUT, DENOVO_OUT, READOUT

COLLECTRI_OUT = SCAFFOLD_OUT
DENOVO_DIR = DENOVO_OUT
VERIFY_OUT = READOUT
