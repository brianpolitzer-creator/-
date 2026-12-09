"""v78.8 standard resolution check for Temple Galerkin runs.

Monitor f = fraction of energy in the outer shell |k| > 2^(-1/3) * sqrt(K2), maximised over the
run's samples. Label, with thresholds calibrated on the v78.7 runs (nu = 0.01) and frozen here
before any v78.8 run:
    f <= 1e-4          RESOLVED     (expected final-state mode error <= ~5e-3)
    1e-4 < f <= 1e-3   MARGINAL
    f > 1e-3           UNRESOLVED   (expected final-state mode error >  ~5e-3)
Pre-registered test (scored in analyze_v788.py): on the new viscosities, every RESOLVED run has
mode error < 5e-3 against the finest cutoff of its ladder, and every UNRESOLVED run has > 5e-3.
"""
import numpy as np

RESOLVED_MAX = 1e-4
MARGINAL_MAX = 1e-3
ERROR_SPLIT = 5e-3

def outer_mask(k2, K2):
    return k2 > K2 / 2 ** (2 / 3)

def outer_fraction(c, k2, K2):
    m = np.sum(np.abs(c) ** 2, axis=0)
    return float(m[outer_mask(k2, K2)].sum() / m.sum())

def label(f_max):
    if f_max <= RESOLVED_MAX:
        return "RESOLVED"
    if f_max <= MARGINAL_MAX:
        return "MARGINAL"
    return "UNRESOLVED"

def pick_cutoff(f_by_K2):
    """Smallest cutoff in a ladder whose run is RESOLVED, else None."""
    ok = [k for k, f in sorted(f_by_K2.items()) if label(f) == "RESOLVED"]
    return ok[0] if ok else None
