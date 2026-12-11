"""Score the unchanged v78.8 resolution label on one Taylor-Green ladder, plus a dt check.

Usage: python3 -I analyze_v795.py RUNS OUT_DIR PREFIX DT_K2 [DT_SUFFIX]
  RUNS holds PREFIX_<K2>.npz for each cutoff and PREFIX_<DT_K2>_<DT_SUFFIX>.npz (default dt005) for the dt check.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_v788
from analyze_v788 import ladder, score
from resolution import RESOLVED_MAX, MARGINAL_MAX, ERROR_SPLIT

_lazy_load = analyze_v788.load
def load(p):                      # read each file once (v78.8's lazy loader is very slow at large cutoffs)
    s, d = _lazy_load(p)
    return s, {k: d[k] for k in d.files}
analyze_v788.load = load

def main():
    runs, out, prefix, dtk = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    suf = sys.argv[5] if len(sys.argv) > 5 else "dt005"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in runs.glob(f"{prefix}_*.npz") if suf not in p.name and "ckpt" not in p.name),
                   key=lambda p: int(p.stem.split("_")[-1]))
    lad = ladder(files)
    hits, misses = score(lad)
    sa, da = load(runs / f"{prefix}_{dtk}.npz"); sb, db = load(runs / f"{prefix}_{dtk}_{suf}.npz")
    dt = {"K2": dtk, "files": [f"{prefix}_{dtk}.npz", f"{prefix}_{dtk}_{suf}.npz"], "Z_peak_rel_diff": abs(sa["Z_peak"] - sb["Z_peak"]) / sb["Z_peak"],
          "final_mode_rel_diff": float(np.linalg.norm(da["c"] - db["c"]) / np.linalg.norm(db["c"]))}
    budgets = [r["budget_relative_residual"] for r in lad["rows"]]
    nu = lad["rows"][0]["nu"]
    extrema = []
    s, d = load(files[-1]); t, Z = d["t"], d["Z"]
    for i in range(1, len(Z) - 1):
        if (Z[i] - Z[i - 1]) * (Z[i + 1] - Z[i]) < 0:
            a, b, c = np.polyfit(t[i - 1:i + 2], Z[i - 1:i + 2], 2)
            extrema.append({"kind": "max" if Z[i] > Z[i - 1] else "min", "t_sample": float(t[i]), "Z_sample": float(Z[i]),
                            "t_vertex": float(-b / (2 * a)), "Z_vertex": float(c - b * b / (4 * a))})
    R = {"ladder": lad, "label_score": {"scored": len(hits) + len(misses), "correct": len(hits), "misses": misses},
         "dt_check": dt, "max_budget_residual": max(budgets), "finest_Z_extrema": extrema,
         "thresholds": {"RESOLVED_MAX": RESOLVED_MAX, "MARGINAL_MAX": MARGINAL_MAX, "ERROR_SPLIT": ERROR_SPLIT},
         "versions": {"numpy": np.__version__}}
    R["status"] = "PASS" if (not misses and dt["Z_peak_rel_diff"] < 1e-6 and max(budgets) < 1e-5) else "FAIL"
    R["scope"] = f"Truncated Galerkin, Taylor-Green, nu = {nu}. Not a continuum or regularity result."
    (out / f"{prefix.upper()}_REPORT.json").write_text(json.dumps(R, indent=2, sort_keys=True) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for p in files:
            s, d = load(p)
            ax[0].plot(d["t"], d["Z"], label=f"k² ≤ {s['K2']} ({s['resolution_label']})")
            ax[1].semilogy(d["t"], np.maximum(d["outer"], 1e-30), label=f"k² ≤ {s['K2']}")
        ax[0].set_title(f"Taylor–Green, ν = {nu}: enstrophy Z(t)"); ax[0].set_xlabel("t"); ax[0].legend(fontsize=8)
        ax[1].axhline(RESOLVED_MAX, color="tab:green", ls="--", lw=.8); ax[1].axhline(MARGINAL_MAX, color="tab:red", ls="--", lw=.8)
        ax[1].set_ylim(1e-12, 1e-1); ax[1].set_title("outer-shell energy fraction (dashed: label thresholds)"); ax[1].set_xlabel("t"); ax[1].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(out / f"{prefix}.png", dpi=130)
    except ImportError:
        pass
    print(json.dumps({"status": R["status"], "label": f"{len(hits)}/{len(hits)+len(misses)}", "misses": misses, "dt": dt}))

if __name__ == "__main__":
    main()
