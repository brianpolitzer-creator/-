"""v79.5 solver: GalerkinV792 plus a third initial datum, the Kida-Pelz high-symmetry flow.

u = sin x (cos 3y cos z - cos y cos 3z), v and w by cyclic permutation (x->y->z). Divergence-free,
band-limited to |k|^2 = 11. Coefficients are taken from the field on the alias-free grid (exact for a
band-limited field). from_field() reproduces taylor_green() bitwise-close (checked in kida_check.py).
"""
import numpy as np
import scipy.fft as sfft
from galerkin_v792 import GalerkinV792
from galerkin_fast import WORKERS

class GalerkinV795(GalerkinV792):
    def from_field(self, u):
        return np.array([self._from_rgrid(sfft.rfftn(u[i], workers=WORKERS)) for i in range(3)])

    def grid_xyz(self):
        x = 2 * np.pi * np.arange(self.n) / self.n
        return np.meshgrid(x, x, x, indexing="ij")

    def kida(self):
        X, Y, Z = self.grid_xyz()
        f = lambda a, b, c: np.sin(a) * (np.cos(3 * b) * np.cos(c) - np.cos(b) * np.cos(3 * c))
        return self.project(self.from_field(np.array([f(X, Y, Z), f(Y, Z, X), f(Z, X, Y)])))
