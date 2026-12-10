"""Write a copy of a run file without the final-state coefficients (c, modes), small enough for git.

Usage: python3 -I reduce_state.py IN.npz OUT.npz
"""
import sys
import numpy as np
d = np.load(sys.argv[1], allow_pickle=False)
np.savez_compressed(sys.argv[2], **{k: d[k] for k in d.files if k not in ("c", "modes")})
