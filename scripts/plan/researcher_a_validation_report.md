# Researcher A validation and screening report

**Run date:** 2026-11-28  
**Status:** Screening complete; final statistical conclusion pending

## Reproducibility record

The full machine-readable manifest, source/checkpoint/dataset hashes, run logs, per-episode outcomes, and solver JSONL traces are in [`researcher_a_runs/phase1_screen_20261127/`](researcher_a_runs/phase1_screen_20261127/).

- Source `HEAD`: `5c337f8007cd9db5caddbf675483fd5ea04f5de7`. The worktree was dirty; the manifest records its status and hashes of the relevant evaluator, solver, and configuration files.
- Checkpoint: `mas34/lewm_repro_quantized`; SHA-256 `a927c6361352970af34132686c095ccad3a5eca992324f22f3d73a750aaf7a93`.
- Push-T dataset: Lance manifest SHA-256 `a29c93e275d49fa3c4e654cec0912b042c83b7a54d16ad0e84b81a6ce67fb0d0`.
- Environment selection seed `42`; planner seed `7701`; five fixed paired starts; float32 model inference on CUDA.
- Virtual sweep: 9,000 evaluations per solve, `II=1`, `admission_group_size=1`, `Bmax=L`, `max_gpu_eval_batch=64`, `L ∈ {1, 8, 16, 32, 64, 128, 300}`.
- Fixed Push-T starts (episode, start step, goal step): `(1694, 63, 88)`, `(8235, 30, 55)`, `(8314, 8, 33)`, `(12221, 76, 101)`, `(14327, 63, 88)`.

The run batch contains conventional CEM (`300 × 30`), online CEM with `eval_batch_size=100` and strict sequential online CEM with `eval_batch_size=1`, both virtual threshold variants across all seven `L` values, and repeated `L=64` runs for determinism checks. The `eval_batch_size=100` baseline is a microbatched control, not the strict sequential baseline.

## Paired Push-T screening

Wilson 95% confidence intervals are shown to make the uncertainty at `n=5` explicit.

| Method / settings | Successes | SR | Wilson 95% CI |
|---|---:|---:|---:|
| Conventional CEM, 300 × 30 | 4/5 | 80% | 37.6–96.4% |
| Online CEM, batch 100 | 5/5 | 100% | 56.6–100% |
| Online CEM, strict batch 1 | 5/5 | 100% | 56.6–100% |
| Virtual sliding, each `L=1,8,16,32,64,128,300` | 5/5 each | 100% each | 56.6–100% each |
| Virtual memoryless, `L=1,8,16,32,64,128` | 5/5 each | 100% each | 56.6–100% each |
| Virtual memoryless, `L=300` | 4/5 | 80% | 37.6–96.4% |

Compared with conventional CEM, strict online CEM and each sliding condition had one candidate-only success and no baseline-only success, a paired difference of 20 percentage points on these five starts. Memoryless `L=300` had the same outcomes as conventional CEM. These tiny screening results do **not** support superiority or noninferiority claims.

See [`run_statistics.csv`](researcher_a_runs/phase1_screen_20261127/run_statistics.csv), [`paired_cem_comparisons.csv`](researcher_a_runs/phase1_screen_20261127/paired_cem_comparisons.csv), and [`episode_outcomes.csv`](researcher_a_runs/phase1_screen_20261127/episode_outcomes.csv) for the full results.

## Staleness and optimizer diagnostics

The table reports mean version staleness across MPC solves, the median of per-solve p95 staleness values, and the maximum observed staleness.

| Threshold mode | L=Bmax | Mean stale | Median solve p95 | Max |
|---|---:|---:|---:|---:|
| Sliding | 1 | 0.00 | 0 | 0 |
| Sliding | 8 | 0.80 | 2 | 5 |
| Sliding | 16 | 1.70 | 4 | 9 |
| Sliding | 32 | 3.47 | 7 | 14 |
| Sliding | 64 | 7.05 | 12 | 21 |
| Sliding | 128 | 14.13 | 21 | 33 |
| Sliding | 300 | 32.27 | 41 | 59 |
| Memoryless | 1 | 0.00 | 0 | 0 |
| Memoryless | 8 | 0.84 | 2 | 6 |
| Memoryless | 16 | 1.80 | 4 | 10 |
| Memoryless | 32 | 3.72 | 7 | 15 |
| Memoryless | 64 | 7.57 | 13 | 28 |
| Memoryless | 128 | 15.27 | 24 | 44 |
| Memoryless | 300 | 34.97 | 50.5 | 76 |

Every virtual solve recorded 9,000 evaluations; no non-finite score or in-flight-cap violation interrupted a run. At `L=1`, the solver made 9,000 scoring calls per solve; at `L=300`, the median was 8,705 calls per solve. Repeated `L=64` runs for both variants used identical starts and had identical episode outcomes and solver traces within `1e-6` relative / `1e-7` absolute tolerance.

Figures: [SR vs. measured staleness](researcher_a_runs/phase1_screen_20261127/plots/success_vs_staleness.png), [staleness and KL vs. latency](researcher_a_runs/phase1_screen_20261127/plots/staleness_vs_latency.png), [sliding optimizer traces](researcher_a_runs/phase1_screen_20261127/plots/optimizer_traces_sliding.png), and [memoryless optimizer traces](researcher_a_runs/phase1_screen_20261127/plots/optimizer_traces_memoryless.png). The traces cover best sampled cost, threshold, standard deviation, and post-warm-up elite rate. The current logger does not record final-mean candidate cost, so that requested diagnostic is unavailable here.

## Researcher A handoff status

| Deliverable | Status |
|---|---|
| A1: Baseline manifest | Screening manifest captured source state, checkpoint and dataset identity, solver parameters, paired starts, seeds, and raw run artifacts. Worktree was dirty, so the recorded hashes are essential alongside `HEAD`. |
| A2: Paired SR table with uncertainty | Five-start screening table and Wilson intervals produced; substantially larger paired samples and multiple planner seeds remain necessary. |
| A3: Cost/threshold/variance/staleness plots | Screening plots and per-solve metrics produced; final-mean candidate cost is not logged. |
| A4: Maximum tested staleness compatible with target SR | **Not determined.** No target SR or noninferiority margin was prespecified, and five episodes are insufficient for this conclusion. |

## Reproduction commands

The matrix was run with [`run_researcher_a_screening.py`](./run_researcher_a_screening.py); tables and figures were generated with [`analyze_researcher_a_screening.py`](./analyze_researcher_a_screening.py). The manifest contains the runner digest and exact runtime overrides.

## Validation and next work

The deterministic suite still passes: [`run_researcher_a_tests.sh`](./run_researcher_a_tests.sh) → **7 passed**. Experiment and analysis tooling passed Ruff checks.

Before any conclusion, prespecify the target SR/noninferiority margin and run a larger held-out paired evaluation with multiple independent planner seeds. Add final-mean cost to the trace logger if that diagnostic is required.
