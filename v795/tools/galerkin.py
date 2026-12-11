"""Compact spherically truncated Galerkin Navier-Stokes on T^3 (v78.6).

State: the independent half of the Fourier modes with 0 < |k|^2 <= K2, as complex
coefficients normalised by N^3 (the same convention as the v78.5 codec).
Products are computed on an N^3 grid with 3*sqrt(K2) < N, so they are alias-free
and the result does not depend on N beyond roundoff. Standard library + NumPy.
"""
import math
import numpy as np

VOL = (2 * np.pi) ** 3


def half_modes(k2max):
    kmax = math.isqrt(k2max)
    out = []
    for i in range(-kmax, kmax + 1):
        for j in range(-kmax, kmax + 1):
            for l in range(-kmax, kmax + 1):
                if 0 < i*i + j*j + l*l <= k2max and (i, j, l) > (-i, -j, -l):
                    out.append((i, j, l))
    return out


def min_grid(k2max):
    """Smallest even N with 3*sqrt(k2max) < N."""
    n = math.floor(3 * math.sqrt(k2max)) + 1
    return n + (n % 2)


class Galerkin:
    def __init__(self, k2max, nu, n=None):
        self.k2max, self.nu = k2max, nu
        self.n = n or min_grid(k2max)
        if not 3 * math.sqrt(k2max) < self.n:
            raise ValueError("grid too small for alias-free products")
        self.modes = half_modes(k2max)
        m = np.array(self.modes)
        self.k = m.T.astype(float)
        self.k2 = np.sum(self.k ** 2, axis=0)
        self.pos = tuple(m.T % self.n)
        self.neg = tuple((-m).T % self.n)
        f = np.fft.fftfreq(self.n, 1 / self.n)
        self.kf = [f.reshape(s) for s in ((-1, 1, 1), (1, -1, 1), (1, 1, -1))]

    def project(self, c):
        return c - self.k * (np.sum(self.k * c, axis=0) / self.k2)

    def _grid(self, c):
        n3 = self.n ** 3
        h = np.zeros((3, self.n, self.n, self.n), complex)
        for i in range(3):
            h[i][self.pos] = c[i] * n3
            h[i][self.neg] = np.conj(c[i]) * n3
        return h

    def nonlinear(self, c):
        h = self._grid(c)
        u = np.fft.ifftn(h, axes=(1, 2, 3)).real
        out = np.empty_like(c)
        for j in range(3):
            adv = sum(u[i] * np.fft.ifftn(1j * self.kf[i] * h[j]).real for i in range(3))
            out[j] = np.fft.fftn(adv)[self.pos] / self.n ** 3
        return self.project(out)

    def rhs(self, c):
        return -self.nonlinear(c) - self.nu * self.k2 * c

    def rk4(self, c, dt):
        a = self.rhs(c); b = self.rhs(c + dt/2*a); d = self.rhs(c + dt/2*b); e = self.rhs(c + dt*d)
        return c + dt/6 * (a + 2*b + 2*d + e)

    def run(self, c, T, dt):
        steps = round(T / dt)
        if abs(steps * dt - T) > 1e-12 * T:
            raise ValueError("T must be a whole number of steps")
        for _ in range(steps):
            c = self.rk4(c, dt)
        return c

    def energy(self, c):
        return float(VOL * np.sum(np.abs(c) ** 2))

    def enstrophy(self, c):
        return float(VOL * np.sum(np.abs(c) ** 2 * self.k2))

    def transfer(self, c):
        """Energy transfer by the nonlinearity; zero for an exact Galerkin system."""
        return float(2 * VOL * np.sum((np.conj(c) * self.nonlinear(c)).real))

    # ---------- initial data (all grid-independent) ----------
    def taylor_green(self):
        """u = (sin x cos y cos z, -cos x sin y cos z, 0): modes (+-1,+-1,+-1)."""
        c = np.zeros((3, len(self.modes)), complex)
        idx = {m: i for i, m in enumerate(self.modes)}
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    m = (sx, sy, sz)
                    if m not in idx:
                        continue
                    # sin x = (e^{ix}-e^{-ix})/2i, cos = (e^{i.}+e^{-i.})/2
                    ax = sx / 2j
                    ay = sy / 2j
                    c[0, idx[m]] = ax * 0.5 * 0.5
                    c[1, idx[m]] = -0.5 * ay * 0.5
        return c

    def random_v2(self, seed=837912456, amp=0.00235, peak=3.0):
        """Grid-independent random field. Each wavevector k draws its own seeded complex
        vector, scaled by amp*|k|*exp(-(|k|/peak)^2) (so E(k) ~ k^4 exp(-2(k/peak)^2)) and
        Leray-projected. No normalisation by the band, so the same (seed, amp, peak) gives
        the same coefficients at any N, and a larger cutoff only adds the extra modes."""
        c = np.zeros((3, len(self.modes)), complex)
        for i, m in enumerate(self.modes):
            r = np.random.default_rng([seed, m[0] + 64, m[1] + 64, m[2] + 64])
            v = r.standard_normal(3) + 1j * r.standard_normal(3)
            kk = math.sqrt(sum(x * x for x in m))
            c[:, i] = v * amp * kk * math.exp(-(kk / peak) ** 2)
        return self.project(c)

    def transplant(self, c, other):
        """Copy coefficients from another Galerkin instance onto this one's modes (zero-fill)."""
        idx = {m: i for i, m in enumerate(other.modes)}
        out = np.zeros((3, len(self.modes)), complex)
        for i, m in enumerate(self.modes):
            if m in idx:
                out[:, i] = c[:, idx[m]]
        return out
