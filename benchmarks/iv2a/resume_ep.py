"""Run the pinned candidate without changing its protocol hash."""
import runpy
import sys
import numpy as np
import torch
from numpy.core.multiarray import scalar

candidate = sys.argv.pop(1)
with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]):
    runpy.run_path(candidate, run_name="__main__")
