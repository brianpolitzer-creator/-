"""Score the v78.8 resolution label on the calibration (v78.7) and validation (v78.8) ladders.

Usage: python3 -I analyze_v788.py V787_RUNS V788_RUNS OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from resolution import label, pick_cutoff, ERROR_SPLIT, RESOLVED_MAX, MARGINAL_MAX

def load(p):
    d = np.load(p, allow_pickle=False)
    return json.loads(str(d["summary"])), d

def mode_err(d_lo, d_hi):
    hi = {tuple(m): i for i, m in enumerate(d_hi["modes"])}
    up = np.zeros_like(d_hi["c"])
    for i, m in enumerate(d_lo["modes"]):
        up[:, hi[tuple(m)]] = d_lo["c"][:, i]
    return float(np.linalg.norm(up - d_hi["c"]) / np.linalg.norm(d_hi["c"]))

def ladder(files):
    runs = sorted((load(f) for f in files), key=lambda x: x[0]["K2"])
    top_s, top_d = runs[-1]
    rows = []
    for s, d in runs:
        f = s["outer_shell_energy_fraction_max"]
        row = {"K2": s["K2"], "nu": s["nu"], "T": s["T"], "datum": s["datum"], "f_max": f, "label": label(f),
               "Z_peak": s["Z_peak"], "t_Z_peak": s["t_Z_peak"], "seconds": s["seconds"],
               "budget_relative_residual": s["budget_relative_residual_trapezoid"]}
        if s["K2"] != top_s["K2"]:
            row["mode_error_vs_finest"] = mode_err(d, top_d)
        rows.append(row)
    pick = pick_cutoff({r["K2"]: r["f_max"] for r in rows})
    return {"rows": rows, "finest_K2": top_s["K2"], "picked_K2": pick}

def score(lad):
    hits, misses = [], []
    for r in lad["rows"]:
        if "mode_error_vs_finest" not in r or r["label"] == "MARGINAL":
            continue
        ok = (r["mode_error_vs_finest"] < ERROR_SPLIT) == (r["label"] == "RESOLVED")
        (hits if ok else misses).append((r["nu"], r["K2"], r["label"], r["mode_error_vs_finest"]))
    return hits, misses

def main():
    v7, v8, out = map(Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
    sets = {
        "calibration_tg_nu010_T10": sorted(v7.glob("tg_*_dt010.npz")),
        "calibration_rv_nu010_T10": sorted(v7.glob("rv_*_dt010.npz")),
        "validation_tg_nu020_T10": sorted(v8.glob("tg_nu020_*.npz")),
        "validation_tg_nu005_T3": sorted(v8.glob("tg_nu005_*.npz")),
    }
    L = {k: ladder(v) for k, v in sets.items() if len(v) >= 2}
    R = {"thresholds": {"RESOLVED_MAX": RESOLVED_MAX, "MARGINAL_MAX": MARGINAL_MAX, "ERROR_SPLIT": ERROR_SPLIT},
         "ladders": L, "score": {}}
    for name, lad in L.items():
        h, m = score(lad)
        R["score"][name] = {"scored": len(h) + len(m), "correct": len(h), "misses": m}
    val = [R["score"][k] for k in R["score"] if k.startswith("validation")]
    R["validation_correct"] = sum(s["correct"] for s in val)
    R["validation_scored"] = sum(s["scored"] for s in val)
    R["status"] = "PASS" if R["validation_correct"] == R["validation_scored"] and R["validation_scored"] > 0 else "FAIL"
    R["scope"] = "Truncated Galerkin, Taylor-Green and random_v2, nu 0.005 to 0.02. A heuristic label, tested; not a proof of resolution."
    (out / "RESOLUTION_REPORT.json").write_text(json.dumps(R, indent=2, sort_keys=True) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 5))
        marks = {"calibration_tg_nu010_T10": ("o", "TG ν=0.01 (calibration)"), "calibration_rv_nu010_T10": ("s", "random ν=0.01 (calibration)"),
                 "validation_tg_nu020_T10": ("^", "TG ν=0.02 (validation)"), "validation_tg_nu005_T3": ("D", "TG ν=0.005 (validation)")}
        for name, lad in L.items():
            pts = [(r["f_max"], r["mode_error_vs_finest"]) for r in lad["rows"] if "mode_error_vs_finest" in r]
            if pts:
                x, y = zip(*pts); ax.loglog(x, y, marks[name][0], ms=8, label=marks[name][1])
        ax.axvspan(1e-30, RESOLVED_MAX, color="tab:green", alpha=.08); ax.axvspan(RESOLVED_MAX, MARGINAL_MAX, color="tab:orange", alpha=.10)
        ax.axvspan(MARGINAL_MAX, 1, color="tab:red", alpha=.07); ax.axhline(ERROR_SPLIT, color="k", lw=.8, ls="--")
        ax.set_xlim(1e-10, 1e-1); ax.set_xlabel("outer-shell energy fraction, max over run"); ax.set_ylabel("final mode error vs finest cutoff")
        ax.set_title("v78.8 resolution label: green RESOLVED, orange MARGINAL, red UNRESOLVED"); ax.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(out / "resolution_v788.png", dpi=130)
    except ImportError:
        pass
    print(json.dumps({"status": R["status"], "validation": f'{R["validation_correct"]}/{R["validation_scored"]}'}))

if __name__ == "__main__":
    main()
