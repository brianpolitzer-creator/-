"""v78.9 fast compact Galerkin solver, same system and conventions as galerkin.py (v78.6-v78.8).

Changes from galerkin.py, none of which change the mathematics:
  * grid = smallest 5-smooth even N with 3*sqrt(K2) < N (v78.8 used e.g. 122 = 2*61 for k2<=1600);
  * real FFTs (scipy.fft.rfftn / irfftn) with a worker pool;
  * divergence form d_i(u_i u_j): 3 inverse + 6 forward transforms per evaluation instead of 15 full ones.
For a divergence-free band-limited field on an alias-free grid, d_i(u_i u_j) and u_i d_i u_j are the same
band-limited function, so both forms give the same Galerkin right-hand side up to roundoff
(checked against galerkin.py in equivalence_check.py).
"""
import math, os
import numpy as np
import scipy.fft as sfft

from galerkin import Galerkin as _Reference, half_modes, VOL

WORKERS = int(os.environ.get("TEMPLE_FFT_WORKERS", os.cpu_count() or 1))

def smooth_grid(k2max):
    n = math.floor(3 * math.sqrt(k2max)) + 1
    while True:
        if n % 2 == 0:
            m = n
            for p in (2, 3, 5):
                while m % p == 0:
                    m //= p
            if m == 1:
                return n
        n += 1

class GalerkinFast(_Reference):
    def __init__(self, k2max, nu, n=None):
        super().__init__(k2max, nu, n or smooth_grid(k2max))
        m = np.array(self.modes)
        n = self.n
        self.h = n // 2 + 1
        up = m[:, 2] >= 0              # mode itself lives in the rfft half-space
        dn = m[:, 2] <= 0              # its mirror -m lives there (l = 0: both)
        self.up_i = np.nonzero(up)[0]; self.dn_i = np.nonzero(dn)[0]
        self.up_pos = tuple((m[up] % n).T[:2]) + (m[up][:, 2],)
        self.dn_pos = tuple(((-m[dn]) % n).T[:2]) + (-m[dn][:, 2],)
        f = np.fft.fftfreq(n, 1 / n); fr = np.arange(self.h, dtype=float)
        self.kr = [f.reshape(-1, 1, 1), f.reshape(1, -1, 1), fr.reshape(1, 1, -1)]

    def _to_rgrid(self, c):
        n3 = self.n ** 3
        h = np.zeros((3, self.n, self.n, self.h), complex)
        for i in range(3):
            h[i][self.up_pos] = c[i, self.up_i] * n3
            h[i][self.dn_pos] = np.conj(c[i, self.dn_i]) * n3
        return h

    def _from_rgrid(self, H):
        out = np.empty(len(self.modes), complex)
        out[self.up_i] = H[self.up_pos]
        out[self.dn_i] = np.conj(H[self.dn_pos])
        return out / self.n ** 3

    def nonlinear(self, c):
        h = self._to_rgrid(c)
        s = (self.n,) * 3
        u = sfft.irfftn(h, s=s, axes=(1, 2, 3), workers=WORKERS)
        P = {}
        for i in range(3):
            for j in range(i, 3):
                P[i, j] = sfft.rfftn(u[i] * u[j], workers=WORKERS)
        out = np.empty_like(c)
        for j in range(3):
            acc = sum(1j * self.kr[i] * P[min(i, j), max(i, j)] for i in range(3))
            out[j] = self._from_rgrid(acc)
        return self.project(out)
