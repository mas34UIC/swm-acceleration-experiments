# Researcher A 50-episode validation and screening report

**Run date:** 2026-11-29
**Status:** 50-paired-start screening complete; final conclusion pending

## Reproducibility

Machine-readable artifacts, run logs, paired outcomes, solver traces, tables, and plots are in [`researcher_a_runs/phase2_screen50_retry_20261128/`](./researcher_a_runs/phase2_screen50_retry_20261128/).

- Environment selection seed: `42`
- Planner seed: `7701`
- Paired dataset starts: `50`
- Total evaluations per virtual solve: `9,000`
- Virtual sweep: `II=1`, `admission_group_size=1`, `Bmax=L`, `max_gpu_eval_batch=64`, and `L ∈ {1, 8, 16, 32, 64, 128, 300}`
- Conventional CEM: `300 × 30`
- Online CEM microbatched control: `eval_batch_size=100`
- Strict online CEM: `eval_batch_size=1`
- Memoryless non-virtual online CEM: `eval_batch_size=32`

The original run matrix contains 17 conditions: conventional CEM, two online-CEM controls, seven sliding virtual conditions, and seven memoryless virtual conditions. A separate memoryless non-virtual online-CEM condition was then evaluated on the same 50 paired dataset rows, bringing the reported screening set to 18 conditions.

## Paired Push-T screening

Wilson 95% confidence intervals quantify uncertainty in the univariate success rates.

| Method / settings | Successes | SR | Wilson 95% CI |
|---|---:|---:|---:|
| Conventional CEM, 300 × 30 | 49/50 | 98% | 89.5–99.6% |
| Online CEM sliding, batch 100 | 48/50 | 96% | 86.5–98.9% |
| Online CEM sliding, batch 1 | 49/50 | 98% | 89.5–99.6% |
| Online CEM Memoryless | 48/50 | 96% | 86.5–98.9% |
| Virtual sliding, all `L` values | 49/50 | 98% | 89.5–99.6% |
| Virtual memoryless, `L<300` | 49/50 | 98% | 89.5–99.6% |
| Virtual memoryless, `L=300` | 48/50 | 96% | 86.5–98.9% |

Compared with conventional CEM, the strict online-CEM baseline and every sliding condition had one candidate-only success and one baseline-only success, for a paired difference of 0 percentage points. The memoryless non-virtual online-CEM run had one candidate-only and two baseline-only successes, a paired difference of -2 percentage points. Memoryless `L=300` had no candidate-only success and one baseline-only success, also a paired difference of -2 percentage points. The microbatched online control had two baseline-only and one candidate-only success, a paired difference of -2 percentage points.

These results are screening evidence, not proof of superiority or noninferiority. A2 requires a prespecified inferiority margin and multiple planner seeds; the current result remains insufficient for a final statistical claim.

See [`run_statistics.csv`](./researcher_a_runs/phase2_screen50_retry_20261128/run_statistics.csv), [`paired_cem_comparisons.csv`](./researcher_a_runs/phase2_screen50_retry_20261128/paired_cem_comparisons.csv), and [`episode_outcomes.csv`](./researcher_a_runs/phase2_screen50_retry_20261128/episode_outcomes.csv).

The additional memoryless non-virtual online-CEM run used the same paired starts; see its [evaluation summary](./researcher_a_runs/phase2_screen50_retry_20261128/baseline_online_cem_memoryless/eval_summary.txt) and [run record](./researcher_a_runs/phase2_screen50_retry_20261128/baseline_online_cem_memoryless/run_record.json).

## Staleness and optimizer diagnostics

| Threshold mode | L=Bmax | Mean stale | Median solve p95 | Max | KL p95 median |
|---|---:|---:|---:|---:|---:|
| Sliding | 1 | 0.00 | 0.0 | 0 | 0.0000 |
| Sliding | 8 | 0.78 | 2.0 | 6 | 0.000592 |
| Sliding | 16 | 1.67 | 4.0 | 10 | 0.000981 |
| Sliding | 32 | 3.46 | 7.0 | 15 | 0.001630 |
| Sliding | 64 | 6.97 | 11.0 | 21 | 0.002789 |
| Sliding | 128 | 13.91 | 21.0 | 35 | 0.004888 |
| Sliding | 300 | 32.14 | 43.0 | 61 | 0.009388 |
| Memoryless | 1 | 0.00 | 0.0 | 0 | 0.0000 |
| Memoryless | 8 | 0.82 | 2.0 | 6 | 0.000607 |
| Memoryless | 16 | 1.76 | 4.0 | 10 | 0.001013 |
| Memoryless | 32 | 3.63 | 7.0 | 16 | 0.001699 |
| Memoryless | 64 | 7.38 | 13.0 | 26 | 0.003013 |
| Memoryless | 128 | 14.90 | 24.0 | 44 | 0.005444 |
| Memoryless | 300 | 34.64 | 50.0 | 79 | 0.010021 |

As `L` increases, both modes show more staleness and a larger KL shift, consistent with more candidate evaluations completing after the optimizer has updated. At `L=1`, both modes have zero staleness and KL. At `L=300`, memoryless is higher than sliding in mean staleness (34.64 vs. 32.14), median solve p95 (50 vs. 43), maximum staleness (79 vs. 61), and median KL p95 (0.010021 vs. 0.009388); the differences are smaller at lower `L`.

The optimizer traces show best sampled cost and elite threshold generally declining and action standard deviation contracting as evaluations complete. Higher-`L` traces tend to lag on these measures, while continuing to improve over the run. These diagnostics describe optimizer behavior and do not by themselves establish a success-rate advantage.

Every virtual condition stayed within its in-flight cap and recorded 9,000 evaluations. The median cost-call count was 8,937 at `L=64` and 8,705 at `L=300`, with all conditions below the nominal 9,000 due to active latency.

Figures: [SR vs. measured staleness](./researcher_a_runs/phase2_screen50_retry_20261128/plots/success_vs_staleness.png), [staleness and KL vs. latency](./researcher_a_runs/phase2_screen50_retry_20261128/plots/staleness_vs_latency.png), [sliding optimizer traces](./researcher_a_runs/phase2_screen50_retry_20261128/plots/optimizer_traces_sliding.png), and [memoryless optimizer traces](./researcher_a_runs/phase2_screen50_retry_20261128/plots/optimizer_traces_memoryless.png).

## Figures

### Success rate vs. measured staleness

<div align="center">
<img src="./researcher_a_runs/phase2_screen50_retry_20261128/plots/success_vs_staleness.png" alt="Success rate vs. measured staleness" width="680" height="425">
</div>

### Staleness and KL vs. latency

<div align="center">
<img src="./researcher_a_runs/phase2_screen50_retry_20261128/plots/staleness_vs_latency.png" alt="Staleness and KL vs. latency" width="680" height="204">
</div>

### Sliding optimizer traces

<div align="center">
<img src="./researcher_a_runs/phase2_screen50_retry_20261128/plots/optimizer_traces_sliding.png" alt="Sliding optimizer traces" width="680" height="161">
</div>

### Memoryless optimizer traces

<div align="center">
<img src="./researcher_a_runs/phase2_screen50_retry_20261128/plots/optimizer_traces_memoryless.png" alt="Memoryless optimizer traces" width="680" height="161">
</div>

## Researcher A handoff status

| Deliverable | Status |
|---|---|
| A1: Baseline manifest | Complete. Reproducibility manifest records source state, checkpoint/dataset hashes, paired rows, seeds, solver parameters, outcomes, and traces. |
| A2: Paired SR table with uncertainty | Complete for 50 paired starts. This is stronger screening evidence but not a final noninferiority conclusion. |
| A3: Cost/threshold/variance/staleness plots | Complete. Final-mean candidate cost remains unavailable in the current trace logger. |
| A4: Maximum staleness compatible with target SR | Not determined without a prespecified target SR or noninferiority margin. The tested range remained at 98% through the maximum sliding and memoryless `L` values, except memoryless `L=300` at 96%. |

