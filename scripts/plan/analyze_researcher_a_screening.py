"""Summarize paired Researcher A screening runs and render diagnostic plots."""

import argparse
import csv
import json
import statistics
from pathlib import Path

Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    proportion = successes / total
    z2 = Z_95**2
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    half_width = (
        Z_95
        * (proportion * (1.0 - proportion) / total + z2 / (4.0 * total**2))
        ** 0.5
        / denominator
    )
    return center - half_width, center + half_width


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_root', type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    manifest_path = root / 'manifest.json'
    manifest = read_json(manifest_path)
    if manifest.get('status') != 'complete':
        raise RuntimeError('The experiment manifest is not marked complete.')

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    run_records = manifest['runs']
    outcomes = {
        record['run_id']: record['episode_success'] for record in run_records
    }
    starts = manifest['paired_dataset_rows']
    outcome_rows = []
    for episode_index, dataset_row in enumerate(starts):
        row = {'episode_index': episode_index, 'dataset_row': dataset_row}
        for run_id, values in outcomes.items():
            row[run_id] = int(values[episode_index])
        outcome_rows.append(row)
    write_csv(
        root / 'episode_outcomes.csv',
        ['episode_index', 'dataset_row', *outcomes],
        outcome_rows,
    )

    stats_rows = []
    stats_by_run = {}
    for record in run_records:
        n = record['num_episodes']
        low, high = wilson_interval(record['successes'], n)
        stats = {
            **record,
            'wilson_95_low_percent': 100.0 * low,
            'wilson_95_high_percent': 100.0 * high,
        }
        stats_rows.append(stats)
        stats_by_run[record['run_id']] = stats
    stats_fields = [
        'run_id',
        'solver',
        'solver_seed',
        'successes',
        'num_episodes',
        'success_rate_percent',
        'wilson_95_low_percent',
        'wilson_95_high_percent',
        'elapsed_seconds',
        'solver_metrics_file',
    ]
    write_csv(
        root / 'run_statistics.csv',
        stats_fields,
        [{key: row[key] for key in stats_fields} for row in stats_rows],
    )
    screening_fields = [
        'run_id',
        'solver',
        'solver_seed',
        'successes',
        'num_episodes',
        'success_rate_percent',
        'elapsed_seconds',
        'solver_metrics_file',
    ]
    write_csv(
        root / 'screening_summary.csv',
        screening_fields,
        [
            {key: record[key] for key in screening_fields}
            for record in run_records
        ],
    )

    baseline_outcomes = outcomes['baseline_cem']
    paired_rows = []
    for run_id, values in outcomes.items():
        if run_id == 'baseline_cem' or run_id.startswith('repeat_'):
            continue
        wins = sum(
            value and not baseline
            for value, baseline in zip(values, baseline_outcomes)
        )
        losses = sum(
            not value and baseline
            for value, baseline in zip(values, baseline_outcomes)
        )
        paired_rows.append(
            {
                'run_id': run_id,
                'baseline': 'baseline_cem',
                'paired_starts': len(values),
                'candidate_only_successes': wins,
                'baseline_only_successes': losses,
                'paired_success_rate_difference_pp': 100.0
                * (sum(values) - sum(baseline_outcomes))
                / len(values),
                'interpretation': (
                    f'screening only; {len(values)} paired episodes'
                ),
            }
        )
    write_csv(
        root / 'paired_cem_comparisons.csv',
        [
            'run_id',
            'baseline',
            'paired_starts',
            'candidate_only_successes',
            'baseline_only_successes',
            'paired_success_rate_difference_pp',
            'interpretation',
        ],
        paired_rows,
    )

    virtual_rows = []
    metrics_by_run = {}
    for record in run_records:
        if (
            not record['solver'].startswith('online_cem_sim_')
            or record.get('run_role') == 'determinism_repeat'
        ):
            continue
        path = root / record['solver_metrics_file']
        with path.open(encoding='utf-8') as stream:
            metrics = [json.loads(line) for line in stream if line.strip()]
        if not metrics:
            raise RuntimeError(f'No solver summaries found in {path}')
        metrics_by_run[record['run_id']] = metrics
        mode = 'memoryless' if 'memoryless' in record['solver'] else 'sliding'
        latency = int(record['run_id'].rsplit('L', 1)[1])
        virtual_rows.append(
            {
                'run_id': record['run_id'],
                'threshold_mode': mode,
                'latency_and_in_flight_cap': latency,
                'admission_group_size': 1,
                'solve_count': len(metrics),
                'staleness_mean_across_solves': statistics.mean(
                    item['staleness_mean'] for item in metrics
                ),
                'staleness_p95_median_per_solve': statistics.median(
                    item['staleness_p95'] for item in metrics
                ),
                'staleness_max_across_solves': max(
                    item['staleness_max'] for item in metrics
                ),
                'kl_mean_across_solves': statistics.mean(
                    item['kl_per_dimension_mean'] for item in metrics
                ),
                'kl_p95_median_per_solve': statistics.median(
                    item['kl_per_dimension_p95'] for item in metrics
                ),
                'virtual_cycles_median': statistics.median(
                    item['virtual_cycles']
                    if 'virtual_cycles' in item
                    else item['cycles']
                    for item in metrics
                ),
                'gpu_cost_calls_median_per_solve': statistics.median(
                    item['gpu_cost_calls'] for item in metrics
                ),
                'max_in_flight_observed': max(
                    item['max_in_flight_observed'] for item in metrics
                ),
            }
        )
    write_csv(
        root / 'staleness_summary.csv',
        list(virtual_rows[0]),
        virtual_rows,
    )

    plot_dir = root / 'plots'
    plot_dir.mkdir(exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 5))
    for mode in ('sliding', 'memoryless'):
        selected = [
            row for row in virtual_rows if row['threshold_mode'] == mode
        ]
        selected.sort(key=lambda row: row['staleness_mean_across_solves'])
        rates = [
            stats_by_run[row['run_id']]['success_rate_percent']
            for row in selected
        ]
        lows = [
            rates[i] - stats_by_run[row['run_id']]['wilson_95_low_percent']
            for i, row in enumerate(selected)
        ]
        highs = [
            stats_by_run[row['run_id']]['wilson_95_high_percent'] - rates[i]
            for i, row in enumerate(selected)
        ]
        axis.errorbar(
            [row['staleness_mean_across_solves'] for row in selected],
            rates,
            yerr=[lows, highs],
            marker='o',
            capsize=3,
            label=mode,
        )
    axis.set(
        xlabel='Mean version staleness per solve',
        ylabel='Push-T success rate (%)',
        title='Screening SR vs. measured virtual staleness (Wilson 95% CI)',
    )
    axis.set_ylim(0, 105)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / 'success_vs_staleness.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for mode in ('sliding', 'memoryless'):
        selected = [
            row for row in virtual_rows if row['threshold_mode'] == mode
        ]
        selected.sort(key=lambda row: row['latency_and_in_flight_cap'])
        axes[0].plot(
            [row['latency_and_in_flight_cap'] for row in selected],
            [row['staleness_mean_across_solves'] for row in selected],
            marker='o',
            label=mode,
        )
        axes[1].plot(
            [row['latency_and_in_flight_cap'] for row in selected],
            [row['staleness_p95_median_per_solve'] for row in selected],
            marker='o',
            label=mode,
        )
        axes[2].plot(
            [row['latency_and_in_flight_cap'] for row in selected],
            [row['kl_p95_median_per_solve'] for row in selected],
            marker='o',
            label=mode,
        )
    axes[0].set(xlabel='L = Bmax', ylabel='Mean version staleness')
    axes[1].set(xlabel='L = Bmax', ylabel='Median per-solve p95 staleness')
    axes[2].set(
        xlabel='L = Bmax',
        ylabel='Median per-solve p95 KL / action dimension',
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle('Measured staleness across strict single-candidate schedules')
    fig.tight_layout()
    fig.savefig(plot_dir / 'staleness_vs_latency.png', dpi=160)
    plt.close(fig)

    for mode in ('sliding', 'memoryless'):
        fig, axes = plt.subplots(1, 4, figsize=(19, 4.5))
        selected_ids = [
            record['run_id']
            for record in run_records
            if record['solver'] == f'online_cem_sim_{mode}'
            and record.get('run_role') != 'determinism_repeat'
        ]
        for run_id in selected_ids:
            records = metrics_by_run[run_id]
            grouped = {}
            for item in records:
                for point in item.get('trace', []):
                    grouped.setdefault(point['completed'], []).append(point)
            x = sorted(grouped)
            latency = int(run_id.rsplit('L', 1)[1])
            axes[0].plot(
                x,
                [
                    statistics.mean(p['best_cost'] for p in grouped[t])
                    for t in x
                ],
                label=f'L={latency}',
            )
            axes[1].plot(
                [
                    t
                    for t in x
                    if any(
                        point.get('threshold') is not None
                        for point in grouped[t]
                    )
                ],
                [
                    statistics.mean(
                        point['threshold']
                        for point in grouped[t]
                        if point.get('threshold') is not None
                    )
                    for t in x
                    if any(
                        point.get('threshold') is not None
                        for point in grouped[t]
                    )
                ],
                label=f'L={latency}',
            )
            axes[2].plot(
                x,
                [
                    statistics.mean(p['mean_std'] for p in grouped[t])
                    for t in x
                ],
                label=f'L={latency}',
            )
            rate_x = [t for t in x if t > 300]
            axes[3].plot(
                rate_x,
                [
                    statistics.mean(
                        p['elite_updates'] / (t - 300) for p in grouped[t]
                    )
                    for t in rate_x
                ],
                label=f'L={latency}',
            )
        axes[0].set(
            xlabel='Completed candidate evaluations',
            ylabel='Best sampled cost',
        )
        axes[1].set(
            xlabel='Completed candidate evaluations', ylabel='Elite threshold'
        )
        axes[2].set(
            xlabel='Completed candidate evaluations', ylabel='Mean action std'
        )
        axes[3].set(
            xlabel='Completed candidate evaluations',
            ylabel='Post-warm-up elite rate',
        )
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend(fontsize='small')
        fig.suptitle(
            f'{mode.title()} optimizer traces (mean across MPC solves)'
        )
        fig.tight_layout()
        fig.savefig(plot_dir / f'optimizer_traces_{mode}.png', dpi=160)
        plt.close(fig)

    summary = {
        'status': 'screening complete',
        'num_paired_starts': len(starts),
        'environment_seed': manifest['protocol']['environment_seed'],
        'planner_seed': manifest['protocol']['planner_seed'],
        'baseline_successes': {
            run_id: sum(values)
            for run_id, values in outcomes.items()
            if run_id.startswith('baseline_')
        },
        'limits': [
            'Five starts and one planner seed are screening only.',
            'The target success rate or noninferiority margin was not prespecified; do not infer an A4 maximum-staleness threshold.',
            'The solver does not record final-mean candidate cost, so that diagnostic cannot be plotted from these logs.',
        ],
    }
    (root / 'analysis_summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8'
    )
    print(f'Analysis written under {root}')


if __name__ == '__main__':
    main()
