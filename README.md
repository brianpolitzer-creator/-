# Temple Research

## v79.1: ν = 0.00125 Taylor–Green resolution ladder (GitHub Actions)

`v791/tools/` holds the truncated-Galerkin Navier–Stokes solver from Temple Research v79.0 and the scoring scripts. `.github/workflows/temple-v791.yml` runs the ν = 0.00125 cutoff ladder (k² ≤ 1600, 3200, 6400, and a k² ≤ 12800 reference in checkpointed pieces) on GitHub-hosted runners. The workflow then scores the runs with the pre-registered v78.8 resolution label (`v791/PREREG_resolution_sha256.txt`) and commits the results to `results/v791/`.

Scope: a truncated Galerkin system with one smooth initial datum over a finite time. This is numerical resolution evidence, not a continuum or regularity result.
