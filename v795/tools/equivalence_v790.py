"""v79.0 checks: (1) GalerkinV790 gives bitwise the same right-hand side and RK4 steps as v78.9's GalerkinFast;
(2) a run broken into checkpointed pieces gives bitwise the same result as an unbroken run.

Usage: python3 -I equivalence_v790.py [OUT.json]
"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from galerkin_fast import GalerkinFast
from galerkin_v790 import GalerkinV790

rows = []
for K2 in (100, 400, 1600):
    for datum in ("taylor_green", "random_v2"):
        a, b = GalerkinFast(K2, 0.0025), GalerkinV790(K2, 0.0025)
        c = getattr(a, datum)()
        same_rhs = bool(np.array_equal(a.rhs(c), b.rhs(c)))
        ca, cb = c, c
        for _ in range(5):
            ca, cb = a.rk4(ca, 0.01), b.rk4(cb, 0.01)
        rows.append({"K2": K2, "datum": datum, "rhs_bitwise_equal": same_rhs, "five_steps_bitwise_equal": bool(np.array_equal(ca, cb))})

with tempfile.TemporaryDirectory() as td:
    td = Path(td); lt = str(HERE / "longtime_v795.py")
    base = ["python3", "-I", lt, "taylor_green", "400", "1.0", "0.01"]
    subprocess.run(base + [str(td / "full.npz"), "--nu", "0.0025"], check=True, capture_output=True)
    pieces = 0
    while True:
        r = subprocess.run(base + [str(td / "part.npz"), "--nu", "0.0025", "--checkpoint", str(td / "ck.npz"),
                                   "--deadline", str(time.time() + 2)], capture_output=True)
        pieces += 1
        if r.returncode == 0:
            break
        assert r.returncode == 3, r.stderr
    f, p = np.load(td / "full.npz"), np.load(td / "part.npz")
    resume = {"pieces": pieces, "bitwise_equal": all(np.array_equal(f[k], p[k]) for k in ("t", "E", "Z", "outer", "modes", "c"))}

ok = all(r["rhs_bitwise_equal"] and r["five_steps_bitwise_equal"] for r in rows) and resume["bitwise_equal"] and resume["pieces"] > 1
out = {"solver_rows": rows, "resume": resume, "status": "PASS" if ok else "FAIL"}
print(json.dumps(out))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
