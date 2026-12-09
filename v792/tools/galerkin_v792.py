"""v79.2 solver: GalerkinV790 with random_v2 extended past |k_i| = 64.

random_v2 (v78.6) seeds each mode with [seed, m0+64, m1+64, m2+64], which fails for a component below -64
(k2 <= 6400 reaches |k_i| = 80). Such modes have amplitude amp*|k|*exp(-(|k|/3)^2) < 1e-195, so they are
set to exactly 0. Every mode that earlier versions could build is drawn exactly as before (bitwise).
"""
import math
import numpy as np
from galerkin_v790 import GalerkinV790

class GalerkinV792(GalerkinV790):
    def random_v2(self, seed=837912456, amp=0.00235, peak=3.0):
        c = np.zeros((3, len(self.modes)), complex)
        for i, m in enumerate(self.modes):
            if min(m) < -64:
                continue
            r = np.random.default_rng([seed, m[0] + 64, m[1] + 64, m[2] + 64])
            v = r.standard_normal(3) + 1j * r.standard_normal(3)
            kk = math.sqrt(sum(x * x for x in m))
            c[:, i] = v * amp * kk * math.exp(-(kk / peak) ** 2)
        return self.project(c)
