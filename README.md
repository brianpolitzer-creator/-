# Temple Research

## v79.1: ν = 0.00125 Taylor–Green resolution ladder (GitHub Actions)

`v791/tools/` holds the truncated-Galerkin Navier–Stokes solver from Temple Research v79.0 and the scoring scripts. `.github/workflows/temple-v791.yml` runs the ν = 0.00125 cutoff ladder (k² ≤ 1600, 3200, 6400, and a k² ≤ 12800 reference in checkpointed pieces) on GitHub-hosted runners. The workflow then scores the runs with the pre-registered v78.8 resolution label (`v791/PREREG_resolution_sha256.txt`) and commits the results to `results/v791/`.

Scope: a truncated Galerkin system with one smooth initial datum over a finite time. This is numerical resolution evidence, not a continuum or regularity result.

## v79.2: the same label on a second initial datum (random_v2, ν = 0.0005)

Every out-of-sample test of the v78.8 label so far used Taylor–Green. `.github/workflows/temple-v792.yml` runs the grid-independent random_v2 datum (a seeded random field peaked at |k| = 3, unchanged since v78.6) at ν = 0.0005 to T = 30, past its enstrophy peak near t ≈ 16. The ladder is k² ≤ 800, 1600 and 3200, with a dt check at 1600 and a k² ≤ 6400 reference. The workflow scores it with the same frozen label and commits the results to `results/v792/`.
