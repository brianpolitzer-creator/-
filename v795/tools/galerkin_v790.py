"""v79.0 solver: galerkin_fast (v78.9) with the last step of the nonlinear term reordered.

v78.9 formed sum_i i k_i P_ij on the whole FFT grid (3 full-grid complex products per component) and then
read off the Galerkin modes. v79.0 reads the 6 products P_ij at the modes first and combines them there.
Same numbers per mode (the same products and sums, in the same order); at k2 <= 6400 the
full-grid work was 40% of a step.
"""
import numpy as np
import scipy.fft as sfft

from galerkin_fast import GalerkinFast, smooth_grid, WORKERS, VOL  # noqa: F401

class GalerkinV790(GalerkinFast):
    def __init__(self, k2max, nu, n=None):
        super().__init__(k2max, nu, n)
        self.kmode = np.array(self.modes, dtype=float).T          # (3, M) wavevector of each mode

    def nonlinear(self, c):
        h = self._to_rgrid(c)
        s = (self.n,) * 3
        u = sfft.irfftn(h, s=s, axes=(1, 2, 3), workers=WORKERS)
        del h
        G = {}
        for i in range(3):
            for j in range(i, 3):
                G[i, j] = self._from_rgrid(sfft.rfftn(u[i] * u[j], workers=WORKERS)) * self.n ** 3
        out = np.empty_like(c)
        for j in range(3):
            acc = sum(1j * self.kmode[i] * G[min(i, j), max(i, j)] for i in range(3))
            out[j] = acc / self.n ** 3
        return self.project(out)
