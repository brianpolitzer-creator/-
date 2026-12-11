"""v78.9 long-time run (v78.8 runner on the fast solver) of the compact Galerkin solver.

Advances one datum at one cutoff to time T with fixed-step RK4 and writes a
time series of energy, enstrophy, dissipation, the energy-budget residual and
the fraction of energy in the outer shell (a resolution monitor), plus the final
coefficients so runs at different cutoffs can be compared mode by mode.

Usage: python3 -I longtime.py DATUM K2 T DT OUT.npz [--every 0.1]
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from galerkin_v795 import GalerkinV795 as Galerkin
from resolution import label

NU = 0.01  # default; override with --nu

def main():
    p = argparse.ArgumentParser()
    p.add_argument("datum", choices=("taylor_green", "random_v2", "kida"))
    p.add_argument("K2", type=int); p.add_argument("T", type=float); p.add_argument("dt", type=float)
    p.add_argument("out", type=Path); p.add_argument("--every", type=float, default=0.1)
    p.add_argument("--nu", type=float, default=NU)
    p.add_argument("--checkpoint", type=Path, default=None, help="state file to resume from and save to")
    p.add_argument("--deadline", type=float, default=None, help="unix time: checkpoint and exit 3 after it")
    a = p.parse_args()
    g = Galerkin(a.K2, a.nu)
    c = getattr(g, a.datum)()
    steps = round(a.T / a.dt); every = round(a.every / a.dt)
    if abs(steps * a.dt - a.T) > 1e-9 or abs(every * a.dt - a.every) > 1e-9:
        raise SystemExit("T and --every must be whole numbers of steps")
    outer = g.k2 > a.K2 / 2 ** (2 / 3)          # outer shell: |k| above 2^(-1/3) of the cutoff
    t0 = time.time()
    E0 = g.energy(c)
    ts, Es, Zs, outs = [0.0], [E0], [g.enstrophy(c)], [0.0]
    zint, zprev = 0.0, Zs[0]
    start, spent = 1, 0.0
    key = json.dumps([a.datum, a.K2, a.T, a.dt, a.every, a.nu])
    if a.checkpoint is not None and a.checkpoint.exists():      # resume: exact state, so the result is bitwise the same
        ck = np.load(a.checkpoint, allow_pickle=False)
        if str(ck["key"]) != key:
            raise SystemExit("checkpoint belongs to a different run")
        c = ck["c"]; ts, Es, Zs, outs = (list(map(float, ck[k])) for k in ("t", "E", "Z", "outer"))
        zint, zprev, start, spent = float(ck["zint"]), float(ck["zprev"]), int(ck["next_step"]), float(ck["spent"])
    for s in range(start, steps + 1):
        if a.deadline is not None and time.time() > a.deadline and s > start:
            tmp = a.checkpoint.with_suffix(".tmp.npz")
            np.savez(tmp, c=c, t=np.array(ts), E=np.array(Es), Z=np.array(Zs), outer=np.array(outs), zint=zint,
                     zprev=zprev, next_step=s, spent=spent + time.time() - t0, key=key)
            tmp.replace(a.checkpoint)
            print(f"checkpoint at step {s - 1} of {steps}", file=sys.stderr)
            raise SystemExit(3)
        c = g.rk4(c, a.dt)
        z = g.enstrophy(c)
        zint += a.dt * (zprev + z) / 2; zprev = z        # trapezoid between steps
        if s % every == 0:
            m = np.sum(np.abs(c) ** 2, axis=0)
            ts.append(s * a.dt); Es.append(g.energy(c)); Zs.append(z)
            outs.append(float(m[outer].sum() / m.sum()))
        if not np.isfinite(c).all():
            raise SystemExit("non-finite state")
    Zs_a = np.array(Zs); i = int(np.argmax(Zs_a))
    summary = {
        "datum": a.datum, "K2": a.K2, "grid": g.n, "mode_pairs": len(g.modes), "nu": a.nu,
        "T": a.T, "dt": a.dt, "steps": steps, "seconds": round(spent + time.time() - t0, 1),
        "E0": E0, "ET": Es[-1], "Z0": Zs[0], "ZT": Zs[-1],
        "Z_peak": float(Zs_a[i]), "t_Z_peak": ts[i],
        "epsilon_peak_per_volume": float(2 * a.nu * Zs_a[i] / (2 * np.pi) ** 3),
        "budget_relative_residual_trapezoid": abs(Es[-1] - E0 + 2 * a.nu * zint) / E0,
        "outer_shell_energy_fraction_max": float(max(outs)),
        "resolution_label": label(float(max(outs))),
    }
    np.savez_compressed(a.out, t=np.array(ts), E=np.array(Es), Z=Zs_a, outer=np.array(outs),
                        modes=np.array(g.modes), c=c, summary=json.dumps(summary))
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
