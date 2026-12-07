"""Run Researcher A's paired baseline and strict staleness screen."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / 'scripts' / 'plan' / 'eval_wm.py'
CACHE = Path.home() / '.stable_worldmodel'
SOURCE_CHECKPOINT = (
    CACHE
    / 'checkpoints'
    / 'models--mas34--lewm_repro_quantized'
    / 'weights-per_tensor-8b.pt'
)
SOURCE_CONFIG = SOURCE_CHECKPOINT.parent / 'config.json'
DATASET = CACHE / 'datasets' / 'pusht_expert_train.lance'
DATASET_MANIFEST = DATASET / '_versions' / '18446744073709551614.manifest'
LATENCIES = (1, 8, 16, 32, 64, 128, 300)
ENVIRONMENT_SEED = 42
PLANNER_SEED = 7701
NUM_EPISODES = 5
TOTAL_EVALS = 9000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def source_state() -> dict:
    revision = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
    ).strip()
    status = subprocess.check_output(
        ['git', 'status', '--short', '--untracked-files=all'],
        cwd=ROOT,
        text=True,
    )
    source_files = [
        EVALUATOR,
        ROOT / 'stable_worldmodel' / 'planning' / 'solver' / 'cem.py',
        ROOT / 'stable_worldmodel' / 'planning' / 'solver' / 'online_cem.py',
        ROOT
        / 'stable_worldmodel'
        / 'planning'
        / 'solver'
        / 'online_cem_state.py',
        ROOT
        / 'stable_worldmodel'
        / 'planning'
        / 'solver'
        / 'virtual_online_cem.py',
        ROOT / 'scripts' / 'plan' / 'config' / 'pusht.yaml',
        ROOT / 'scripts' / 'plan' / 'config' / 'solver' / 'cem.yaml',
        ROOT
        / 'scripts'
        / 'plan'
        / 'config'
        / 'solver'
        / 'online_cem_sliding.yaml',
        ROOT
        / 'scripts'
        / 'plan'
        / 'config'
        / 'solver'
        / 'online_cem_sim_sliding.yaml',
        ROOT
        / 'scripts'
        / 'plan'
        / 'config'
        / 'solver'
        / 'online_cem_sim_memoryless.yaml',
        ROOT / 'scripts' / 'plan' / 'run_researcher_a_screening.py',
    ]
    return {
        'git_head': revision,
        'worktree_status': status.splitlines(),
        'source_sha256': {
            str(path.relative_to(ROOT)): sha256(path) for path in source_files
        },
    }


def initial_a2_log() -> dict:
    return {
        'episode_success': [],
        'env': [],
        'staleness_mean': [],
        'staleness_p50': [],
        'staleness_max': [],
        'kl_per_dimension_mean': [],
        'kl_per_dimension_p95': [],
    }


def add_strict_online_baseline(output_root: Path) -> None:
    output_root = output_root.resolve()
    manifest_path = output_root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete':
        raise RuntimeError(
            'Cannot append to an incomplete screening manifest.'
        )
    if any(
        run['run_id'] == 'baseline_online_cem_strict'
        for run in manifest['runs']
    ):
        raise FileExistsError('Strict online-CEM baseline already exists.')

    with tempfile.TemporaryDirectory(
        prefix='researcher_a_checkpoint_'
    ) as temp:
        staged_dir = Path(temp) / 'checkpoint'
        staged_dir.mkdir()
        staged_checkpoint = staged_dir / SOURCE_CHECKPOINT.name
        shutil.copy2(SOURCE_CHECKPOINT, staged_checkpoint)
        shutil.copy2(SOURCE_CONFIG, staged_dir / SOURCE_CONFIG.name)
        record = run_case(
            output_root,
            staged_checkpoint,
            run_id='baseline_online_cem_strict',
            solver_name='online_cem_sliding',
            solver_seed=PLANNER_SEED,
            overrides=['solver.eval_batch_size=1'],
        )

    if record['dataset_rows'] != manifest['paired_dataset_rows']:
        raise RuntimeError(
            'Strict online baseline did not use the paired starts.'
        )
    manifest['runs'].append(record)
    manifest['protocol']['strict_online_baseline_eval_batch_size'] = 1
    write_json(manifest_path, manifest)


def equal_metrics(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-7)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            equal_metrics(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            equal_metrics(a, b) for a, b in zip(left, right)
        )
    return left == right


def add_l64_determinism_repeats(output_root: Path) -> None:
    output_root = output_root.resolve()
    manifest_path = output_root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete':
        raise RuntimeError(
            'Cannot append to an incomplete screening manifest.'
        )

    checks = []
    with tempfile.TemporaryDirectory(
        prefix='researcher_a_checkpoint_'
    ) as temp:
        staged_dir = Path(temp) / 'checkpoint'
        staged_dir.mkdir()
        staged_checkpoint = staged_dir / SOURCE_CHECKPOINT.name
        shutil.copy2(SOURCE_CHECKPOINT, staged_checkpoint)
        shutil.copy2(SOURCE_CONFIG, staged_dir / SOURCE_CONFIG.name)

        for mode in ('sliding', 'memoryless'):
            baseline_id = f'online_cem_sim_{mode}_L064'
            repeat_id = f'repeat_{mode}_L064'
            if any(run['run_id'] == repeat_id for run in manifest['runs']):
                raise FileExistsError(f'{repeat_id} already exists.')
            baseline = next(
                run for run in manifest['runs'] if run['run_id'] == baseline_id
            )
            repeat = run_case(
                output_root,
                staged_checkpoint,
                run_id=repeat_id,
                solver_name=f'online_cem_sim_{mode}',
                solver_seed=PLANNER_SEED,
                overrides=[
                    'solver.virtual_latency=64',
                    'solver.virtual_ii=1',
                    'solver.max_in_flight=64',
                    'solver.admission_group_size=1',
                    'solver.max_gpu_eval_batch=64',
                    'solver.record_trace=true',
                    'solver.trace_every=300',
                    'solver.metrics_jsonl=solver_metrics.jsonl',
                ],
                virtual=True,
            )
            baseline_metrics = [
                json.loads(line)
                for line in (output_root / baseline['solver_metrics_file'])
                .read_text(encoding='utf-8')
                .splitlines()
            ]
            repeat_metrics = [
                json.loads(line)
                for line in (output_root / repeat['solver_metrics_file'])
                .read_text(encoding='utf-8')
                .splitlines()
            ]
            check = {
                'baseline_run': baseline_id,
                'repeat_run': repeat_id,
                'same_dataset_rows': (
                    baseline['dataset_rows'] == repeat['dataset_rows']
                ),
                'same_episode_outcomes': (
                    baseline['episode_success'] == repeat['episode_success']
                ),
                'same_solver_metrics_with_tolerance': equal_metrics(
                    baseline_metrics, repeat_metrics
                ),
            }
            if not all(
                check[key]
                for key in (
                    'same_dataset_rows',
                    'same_episode_outcomes',
                    'same_solver_metrics_with_tolerance',
                )
            ):
                raise RuntimeError(f'Determinism check failed: {check}')
            repeat['run_role'] = 'determinism_repeat'
            repeat['repeat_of'] = baseline_id
            manifest['runs'].append(repeat)
            checks.append(check)
            write_json(manifest_path, manifest)

    manifest['determinism_checks'] = checks
    manifest['protocol']['determinism_repeat'] = (
        'Repeat L=64 for both virtual variants with identical environment and planner seeds; '
        'compare episode outcomes exactly and solver JSONL within 1e-6 relative / 1e-7 absolute tolerance.'
    )
    write_json(manifest_path, manifest)


def paired_start_records(rows: list[int]) -> list[dict]:
    import stable_worldmodel as swm

    dataset = swm.data.load_dataset(
        'pusht_expert_train.lance',
        keys_to_cache=['action', 'proprio', 'state'],
    )
    column_names = set(dataset.column_names) | set(
        getattr(dataset, '_schema_names', ())
    )
    episode_column = (
        'episode_idx' if 'episode_idx' in column_names else 'ep_idx'
    )
    episode_ids = dataset.get_col_data(episode_column)
    step_ids = dataset.get_col_data('step_idx')
    return [
        {
            'dataset_row': row,
            'episode_idx': int(episode_ids[row]),
            'start_step': int(step_ids[row]),
            'goal_step': int(step_ids[row]) + 25,
        }
        for row in rows
    ]


def parse_row_indices(log_path: Path) -> list[int]:
    array_lines = []
    reading_array = False
    for line in log_path.read_text(
        encoding='utf-8', errors='replace'
    ).splitlines():
        stripped = line.strip()
        if not reading_array:
            if not re.match(r'^\[\s*\d+(?:\s|$)', stripped):
                continue
            reading_array = True
        array_lines.append(stripped)
        if ']' in stripped:
            candidate = ' '.join(array_lines)
            if re.fullmatch(r'\[\s*\d+(?:\s+\d+)*\s*\]', candidate):
                return [int(value) for value in re.findall(r'\d+', candidate)]
            array_lines.clear()
            reading_array = False
    raise RuntimeError(
        f'Could not recover selected dataset rows from {log_path}'
    )


def run_case(
    output_root: Path,
    checkpoint_path: Path,
    *,
    run_id: str,
    solver_name: str,
    solver_seed: int,
    overrides: list[str],
    virtual: bool = False,
) -> dict:
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / 'a2_list.json', initial_a2_log())

    metrics_path = run_dir / 'solver_metrics.jsonl'
    args = [
        'uv',
        'run',
        '--project',
        str(ROOT),
        '--no-sync',
        'python',
        str(EVALUATOR),
        '--config-name=pusht',
        f'policy={checkpoint_path}',
        f'seed={ENVIRONMENT_SEED}',
        f'solver={solver_name}',
        f'solver.seed={solver_seed}',
        f'eval.num_eval={NUM_EPISODES}',
        f'output.filename={run_dir / "eval_summary.txt"}',
        *overrides,
    ]
    if solver_name != 'cem':
        args.append(f'solver.total_evals={TOTAL_EVALS}')
    env = os.environ.copy()
    env['MUJOCO_GL'] = 'egl'
    env['HYDRA_FULL_ERROR'] = '1'
    env['PYTHONPATH'] = str(ROOT) + (
        os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else ''
    )

    print(f'START {run_id}', flush=True)
    started = time.monotonic()
    with (run_dir / 'evaluation.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(
            args,
            cwd=run_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - started
    if result.returncode:
        tail = (run_dir / 'evaluation.log').read_text(
            encoding='utf-8', errors='replace'
        )[-6000:]
        raise RuntimeError(
            f'{run_id} failed with exit code {result.returncode}:\n{tail}'
        )

    outcomes = json.loads((run_dir / 'a2_list.json').read_text())[
        'episode_success'
    ]
    if len(outcomes) != NUM_EPISODES:
        raise RuntimeError(
            f'{run_id}: expected {NUM_EPISODES} episode outcomes, got {len(outcomes)}'
        )
    row_indices = parse_row_indices(run_dir / 'evaluation.log')
    if len(row_indices) != NUM_EPISODES:
        raise RuntimeError(
            f'{run_id}: expected {NUM_EPISODES} selected rows, got {row_indices}'
        )

    solver_metrics = []
    actual_metrics_path = None
    if virtual:
        generated_metrics = run_dir / 'test'
        if not generated_metrics.exists():
            raise RuntimeError(
                f'{run_id}: virtual solver metrics were not written'
            )
        generated_metrics.replace(metrics_path)
        actual_metrics_path = str(metrics_path.relative_to(output_root))
        with metrics_path.open(encoding='utf-8') as stream:
            solver_metrics = [
                json.loads(line) for line in stream if line.strip()
            ]
        if not solver_metrics:
            raise RuntimeError(
                f'{run_id}: virtual solver metrics file is empty'
            )
        if any(
            record.get('total_evals') != TOTAL_EVALS
            for record in solver_metrics
        ):
            raise RuntimeError(
                f'{run_id}: an MPC solve did not score 9,000 candidates'
            )
        if any(
            record.get('max_in_flight_observed', 0)
            > int(
                next(
                    (
                        value.split('=', 1)[1]
                        for value in overrides
                        if value.startswith('solver.max_in_flight=')
                    ),
                    '1',
                )
            )
            for record in solver_metrics
        ):
            raise RuntimeError(
                f'{run_id}: observed in-flight count exceeded its cap'
            )

    record = {
        'run_id': run_id,
        'solver': solver_name,
        'solver_seed': solver_seed,
        'environment_seed': ENVIRONMENT_SEED,
        'dataset_rows': row_indices,
        'episode_success': [bool(outcome) for outcome in outcomes],
        'successes': sum(bool(outcome) for outcome in outcomes),
        'success_rate_percent': 100.0
        * sum(bool(outcome) for outcome in outcomes)
        / NUM_EPISODES,
        'num_episodes': NUM_EPISODES,
        'total_evals_per_solve': TOTAL_EVALS,
        'elapsed_seconds': elapsed,
        'solver_metrics_file': actual_metrics_path,
    }
    write_json(run_dir / 'run_record.json', record)
    print(
        f'FINISH {run_id}: {record["successes"]}/{NUM_EPISODES} '
        f'({record["success_rate_percent"]:.1f}%) in {elapsed:.1f}s',
        flush=True,
    )
    return record


def main() -> None:
    global NUM_EPISODES

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--num-episodes',
        type=int,
        default=NUM_EPISODES,
        help='Number of paired dataset starts to evaluate (default: 5).',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=ROOT
        / 'scripts'
        / 'plan'
        / 'researcher_a_runs'
        / f'phase1_screen_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
    )
    parser.add_argument(
        '--add-strict-online-baseline',
        type=Path,
        help='Append an eval_batch_size=1 online-CEM baseline to a completed run.',
    )
    parser.add_argument(
        '--repeat-l64',
        type=Path,
        help='Repeat both L=64 virtual variants for a determinism check.',
    )
    args = parser.parse_args()
    if args.num_episodes < 1:
        parser.error('--num-episodes must be a positive integer')
    if args.num_episodes != NUM_EPISODES and (
        args.add_strict_online_baseline or args.repeat_l64
    ):
        parser.error(
            '--num-episodes can only be changed for a new screening run'
        )
    NUM_EPISODES = args.num_episodes
    if args.add_strict_online_baseline:
        add_strict_online_baseline(args.add_strict_online_baseline)
        return
    if args.repeat_l64:
        add_l64_determinism_repeats(args.repeat_l64)
        return
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(
            f'Refusing to overwrite existing run directory: {output_root}'
        )
    for path in (
        SOURCE_CHECKPOINT,
        SOURCE_CONFIG,
        DATASET_MANIFEST,
        EVALUATOR,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f'Required experiment input is missing: {path}'
            )
    output_root.mkdir(parents=True)

    manifest = {
        'experiment_id': output_root.name,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': source_state(),
        'checkpoint': {
            'source': str(SOURCE_CHECKPOINT),
            'sha256': sha256(SOURCE_CHECKPOINT),
            'config_sha256': sha256(SOURCE_CONFIG),
        },
        'dataset': {
            'name': 'pusht_expert_train.lance',
            'path': str(DATASET),
            'version_hint': (
                DATASET / '_versions' / 'latest_version_hint.json'
            )
            .read_text(encoding='utf-8')
            .strip(),
            'manifest': str(DATASET_MANIFEST),
            'manifest_sha256': sha256(DATASET_MANIFEST),
        },
        'protocol': {
            'environment_seed': ENVIRONMENT_SEED,
            'planner_seed': PLANNER_SEED,
            'num_episodes': NUM_EPISODES,
            'total_evals_per_solve': TOTAL_EVALS,
            'precision': 'float32 model inference; solver device cuda',
            'optimizers': {
                'cem': {
                    'num_samples': 300,
                    'n_steps': 30,
                    'topk': 30,
                    'var_scale': 1.0,
                },
                'online_cem': {
                    'window_size': 300,
                    'elite_fraction': 0.1,
                    'alpha': 0.5,
                    'var_scale': 1.0,
                    'min_std': 0.01,
                    'force_mean_every': 300,
                },
                'memoryless_threshold': {
                    'delta_init_scale': 0.05,
                    'delta_beta': 0.01,
                    'delta_min': 1e-6,
                    'delta_kappa': 'default Gaussian score-spacing approximation',
                },
            },
            'paired_start_selection': 'same dataset selection seed for every run',
            'virtual_ii': 1,
            'admission_group_size': 1,
            'max_gpu_eval_batch': 64,
            'staleness_values_L_equals_Bmax': list(LATENCIES),
            'online_baseline_eval_batch_size': 100,
            'strict_online_baseline_eval_batch_size': 1,
            'traces_enabled': True,
            'limitations': [
                'The episode count and one planner seed are screening data, not a final statistical comparison.',
                'The evaluator couples dataset start selection to the top-level seed; the solver seed is overridden independently.',
                'The current virtual solver writes JSONL to a file named test in its working directory; this runner archives it as solver_metrics.jsonl.',
            ],
        },
        'runs': [],
        'status': 'running',
    }
    manifest_path = output_root / 'manifest.json'
    write_json(manifest_path, manifest)

    with tempfile.TemporaryDirectory(
        prefix='researcher_a_checkpoint_'
    ) as temp:
        staged_dir = Path(temp) / 'checkpoint'
        staged_dir.mkdir()
        staged_checkpoint = staged_dir / SOURCE_CHECKPOINT.name
        shutil.copy2(SOURCE_CHECKPOINT, staged_checkpoint)
        shutil.copy2(SOURCE_CONFIG, staged_dir / SOURCE_CONFIG.name)

        cases = [
            (
                'baseline_cem',
                'cem',
                ['solver.num_samples=300', 'solver.n_steps=30'],
                False,
            ),
            (
                'baseline_online_cem',
                'online_cem_sliding',
                ['solver.eval_batch_size=100'],
                False,
            ),
            (
                'baseline_online_cem_strict',
                'online_cem_sliding',
                ['solver.eval_batch_size=1'],
                False,
            ),
        ]
        for mode in ('sliding', 'memoryless'):
            solver_name = f'online_cem_sim_{mode}'
            for latency in LATENCIES:
                cases.append(
                    (
                        f'{solver_name}_L{latency:03d}',
                        solver_name,
                        [
                            f'solver.virtual_latency={latency}',
                            'solver.virtual_ii=1',
                            f'solver.max_in_flight={latency}',
                            'solver.admission_group_size=1',
                            'solver.max_gpu_eval_batch=64',
                            'solver.record_trace=true',
                            'solver.trace_every=300',
                            'solver.metrics_jsonl=solver_metrics.jsonl',
                        ],
                        True,
                    )
                )

        for run_id, solver_name, overrides, virtual in cases:
            record = run_case(
                output_root,
                staged_checkpoint,
                run_id=run_id,
                solver_name=solver_name,
                solver_seed=PLANNER_SEED,
                overrides=overrides,
                virtual=virtual,
            )
            manifest['runs'].append(record)
            write_json(manifest_path, manifest)

    row_selections = {
        tuple(record['dataset_rows']) for record in manifest['runs']
    }
    if len(row_selections) != 1:
        raise RuntimeError(
            f'Runs were not paired on identical dataset rows: {row_selections}'
        )

    with (output_root / 'screening_summary.csv').open(
        'w', newline='', encoding='utf-8'
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                'run_id',
                'solver',
                'solver_seed',
                'successes',
                'num_episodes',
                'success_rate_percent',
                'elapsed_seconds',
                'solver_metrics_file',
            ],
        )
        writer.writeheader()
        columns = (
            'run_id',
            'solver',
            'solver_seed',
            'successes',
            'num_episodes',
            'success_rate_percent',
            'elapsed_seconds',
            'solver_metrics_file',
        )
        writer.writerows(
            {key: record[key] for key in columns}
            for record in manifest['runs']
        )
    manifest['paired_dataset_rows'] = list(next(iter(row_selections)))
    manifest['paired_starts'] = paired_start_records(
        manifest['paired_dataset_rows']
    )
    with (output_root / 'paired_starts.csv').open(
        'w', newline='', encoding='utf-8'
    ) as stream:
        fields = ['dataset_row', 'episode_idx', 'start_step', 'goal_step']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest['paired_starts'])
    manifest['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['status'] = 'complete'
    write_json(manifest_path, manifest)
    print(f'COMPLETE {output_root}', flush=True)


if __name__ == '__main__':
    main()
