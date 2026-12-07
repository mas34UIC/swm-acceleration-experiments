"""Phase-1 causal virtual-completion simulator for LeWM online CEM.

No AIE/FPGA kernels or predictor stages are simulated. Candidate admissions are
spaced by ``virtual_ii``, with a fixed ``virtual_latency`` until final score;
``max_in_flight`` bounds outstanding candidates. Admission and score delivery
are discrete events. Completed scores always update the optimizer BEFORE any
new candidate is sampled at the same virtual time.

The actual world-model cost is evaluated on already-admitted candidates and
cached. Scores remain HIDDEN from the online optimizer until their scheduled
virtual completion. GPU evaluation is not virtual-time accounting: in the fully
streamed, one-candidate-per-cycle regime, exact causality may force many small
GPU calls. ``admission_group_size`` enables explicit microbatch approximations.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .online_cem import OnlineCEMSolver
from .online_cem_state import GaussianOnlineCEMState
from .utils import prepare_init_action


@dataclass
class _Job:
    idx: int
    admitted: int
    due: int
    version: int
    action: torch.Tensor
    mu_snapshot: torch.Tensor
    var_snapshot: torch.Tensor
    gamma_at_admission: float
    cost: float | None = None


class VirtualOnlineCEMSolver(OnlineCEMSolver):
    """Drop-in solver using fixed-latency event-driven *virtual* feedback.

    `virtual_ii` spaces admission GROUPS; `admission_group_size=1` means one
    candidate is admitted per interval. A group is sampled from one Gaussian
    snapshot. Concurrency is capped in number of CANDIDATES, not groups.

    `max_gpu_eval_batch` controls the size of offline score calculations, but
    not admission or score visibility. It cannot change the virtual result.
    """

    def __init__(
        self,
        cost: Any,
        virtual_latency: int = 64,
        virtual_ii: int = 1,
        max_in_flight: int = 64,
        admission_group_size: int = 1,
        max_gpu_eval_batch: int = 64,
        record_trace: bool = False,
        trace_every: int = 300,
        metrics_jsonl: str | None = None,
        **online_cem_kwargs: Any,
    ) -> None:
        super().__init__(cost=cost, **online_cem_kwargs)
        for name, val in {
            'virtual_latency': virtual_latency, 'virtual_ii': virtual_ii,
            'max_in_flight': max_in_flight, 'admission_group_size': admission_group_size,
            'max_gpu_eval_batch': max_gpu_eval_batch, 'trace_every': trace_every,
        }.items():
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f'{name} must be a positive integer')
        self.virtual_latency = virtual_latency
        self.virtual_ii = virtual_ii
        self.max_in_flight = max_in_flight
        self.admission_group_size = admission_group_size
        self.max_gpu_eval_batch = max_gpu_eval_batch
        self.record_trace = record_trace
        self.trace_every = trace_every
        self.metrics_jsonl = "test"
        self._solve_count = 0

    @torch.inference_mode()
    def _simulate_one(self, info_dict: dict, env_id: int, mean: torch.Tensor,
                      std: torch.Tensor) -> dict:
        print(f"env: {env_id}")
        state = GaussianOnlineCEMState(self, mean, std)
        # A min-heap determines *virtual* cost availability.
        heap: list[tuple[int, int]] = []
        jobs: dict[int, _Job] = {}
        next_admit = 0
        now = 0
        launched = 0
        admission_batches = 0
        completed = 0
        num_gpu_calls = 0
        capacity_stall_cycles = 0
        maximum_occupancy = 0
        staleness_versions: list[int] = []
        staleness_kl: list[torch.Tensor] = []
        cost_trace: list[dict] = []
        shared_context: torch.Tensor | None = None
        shared_goal: torch.Tensor | None = None

        # a3_list = {
        #     "admitted": [],
        #     "due": [],
        #     "complete": [],
        #     "bcost": [],
        #     "cost": [],
        #     "var": [],
        #     "mean": [],
        #     "gamma": [],
        #     "var_aa": [],
        #     "mean_aa": [],
        #     "gamma_aa": [],
        #     "action": [],
        #     "stale": [],
        #     "kl": []
        # }

        def score_pending() -> None:
            """Compute scores ONLY for admitted candidates, never release early.

            Batches may contain candidates whose completion event is later.
            Their scores remain private until the virtual clock reaches `due`.
            """
            nonlocal num_gpu_calls, shared_context, shared_goal
            todo = [j for j in jobs.values() if j.cost is None]
            todo.sort(key=lambda j: j.idx)
            for start in range(0, len(todo), self.max_gpu_eval_batch):
                chunk = todo[start:start + self.max_gpu_eval_batch]
                c = len(chunk)
                actions = torch.stack([j.action for j in chunk], dim=0).unsqueeze(0)
                expanded = self._expanded_info(info_dict, env_id, env_id + 1, c)
                if shared_goal is not None:
                    expanded['goal_emb'] = shared_goal
                if shared_context is not None:
                    expanded['emb'] = shared_context.unsqueeze(1).expand(
                        1, c, *shared_context.shape[1:]
                    )
                scores = self.cost.get_cost(expanded, actions)
                num_gpu_calls += 1
                if not isinstance(scores, torch.Tensor) or scores.shape != (1, c):
                    raise ValueError(f'Expected cost tensor (1,{c}), got {type(scores)} '
                                     f'{getattr(scores, "shape", None)}')
                # One host transfer per evaluated physical batch, not per sample.
                scores_cpu = scores.detach().to(device='cpu', dtype=torch.float32).flatten().tolist()
                if any(not math.isfinite(v) for v in scores_cpu):
                    raise FloatingPointError('Non-finite LeWM candidate cost')
                if shared_goal is None and torch.is_tensor(expanded.get('goal_emb')):
                    shared_goal = expanded['goal_emb'].detach()
                if shared_context is None and torch.is_tensor(expanded.get('emb')):
                    x = expanded['emb']
                    if x.ndim >= 4 and x.shape[:2] == (1, c):
                        shared_context = x[:, 0].detach()
                for j, value in zip(chunk, scores_cpu):
                    j.cost = value

        # Event order: complete all scores at `t` (by id), then admit at `t`.
        # All timing is integer-cycle and independent of GPU elapsed time.
        while completed < self.total_evals:
            if completed % 100 == 0:
                print("completed", self.total_evals - completed, "launched", launched, "now", now, "next_admit", next_admit)
            earliest_due = heap[0][0] if heap else math.inf
            slots = self.max_in_flight - len(heap)
            may_admit = launched < self.total_evals and slots > 0
            admit_time = max(now, next_admit) if may_admit else math.inf

            if admit_time < earliest_due:
                now = int(admit_time)
                n = min(self.admission_group_size, slots, self.total_evals - launched)
                sampled = state.ask(n)
                for k in range(n):
                    idx = launched + k
                    job = _Job(
                        idx=idx, admitted=now, due=now + self.virtual_latency,
                        version=sampled.version, action=sampled.actions[k].clone(),
                        mu_snapshot=sampled.mean_at_admission,
                        gamma_at_admission=sampled.gamma_at_admission,
                        var_snapshot=sampled.var_at_admission,
                    )
                    jobs[idx] = job
                    heapq.heappush(heap, (job.due, idx))
                launched += n
                admission_batches += 1
                maximum_occupancy = max(maximum_occupancy, len(heap))
                next_admit = now + self.virtual_ii
                continue

            if not heap:
                raise RuntimeError('Scheduler deadlocked with no outstanding candidates')

            # Count only stalls caused by full candidate capacity. Waiting for
            # `virtual_ii` is throughput service time, not a capacity stall.
            if launched < self.total_evals and slots == 0:
                capacity_stall_cycles += max(0, int(earliest_due) - max(now, next_admit))
            now = int(earliest_due)
            score_pending()
            completed_here: list[_Job] = []
            while heap and heap[0][0] == now:
                _, idx = heapq.heappop(heap)
                completed_here.append(jobs.pop(idx))
            # Same-cycle completions are processed by increasing admission ID.
            completed_here.sort(key=lambda j: j.idx)
            for job in completed_here:
                assert job.cost is not None
                staleness_version = state.version - job.version
                staleness_versions.append(staleness_version)
                # KL(p_at_admission || p_before_update), diagonal Gaussian.
                var_now = state.variance
                mu_now = state.mean
                kl = 0.5 * (
                    (var_now / job.var_snapshot).log()
                    + (job.var_snapshot + (job.mu_snapshot - mu_now).square()) / var_now
                    - 1.0
                ).sum() / float(job.mu_snapshot.numel())
                staleness_kl.append(kl.detach())
                state.tell(job.action, job.cost)
                # a3_list["var"].append(float(var_now.mean().item()))
                # a3_list["mean"].append(float(mu_now.mean().item()))
                # a3_list["gamma"].append(state.gamma)
                # a3_list["admitted"].append(job.admitted)
                # a3_list["due"].append(job.due)
                # a3_list["complete"].append(completed)
                # a3_list["cost"].append(float(job.cost))
                # a3_list["bcost"].append(state.best_cost)
                # a3_list["var_aa"].append(job.var_snapshot.mean().item())
                # a3_list["mean_aa"].append(float(job.mu_snapshot.mean().item()))
                # a3_list["gamma_aa"].append(job.gamma_at_admission)
                # a3_list["action"].append(job.action.tolist())
                # a3_list["stale"].append(staleness_version)
                # a3_list["kl"].append(float(kl.detach().item()))
                completed += 1
                if self.record_trace and (completed % self.trace_every == 0 or completed == self.total_evals):
                    cost_trace.append({
                        'completed': completed, 'cycle': now,
                        'best_cost': state.best_cost,
                        'threshold': state.gamma,
                        'mean_std': float(state.variance.sqrt().mean().item()),
                        'elite_updates': state.elite_updates,
                        'gaussian_version': state.version,
                    })

        versions = np.asarray(staleness_versions, dtype=np.float64)
        if staleness_kl:
            klvalues = torch.stack(staleness_kl).cpu().numpy().astype(float)
        else:
            klvalues = np.asarray([], dtype=float)

        # with open("a3_list.json", "w") as f:
            # json.dump(a3_list, f, indent=2)
        # Count exact candidate-time occupied; deterministic latency means sum(L).
        return_dict = {
            'mean': state.mean.detach(),
            'std': state.variance.sqrt().detach(),
            'best_action': state.best_action.detach(),
            'best_cost': state.best_cost,
            'elite_updates': state.elite_updates,
            'threshold': state.gamma,
            'threshold_step': state.delta,
            'cycles': now,
            'max_in_flight_observed': maximum_occupancy,
            'admission_batches': admission_batches,
            'mean_in_flight': self.total_evals * self.virtual_latency / now,
            'capacity_stall_cycles': capacity_stall_cycles,
            'relative_admission_utilization': (
                admission_batches * self.virtual_ii / now
            ),
            'throughput_candidates_per_cycle': self.total_evals / now,
            'gaussian_update_versions': state.version,
            'staleness_mean': float(versions.mean()),
            'staleness_p50': float(np.percentile(versions, 50)),
            'staleness_p95': float(np.percentile(versions, 95)),
            'staleness_max': int(versions.max()),
            'kl_per_dimension_mean': float(klvalues.mean()),
            'kl_per_dimension_p95': float(np.percentile(klvalues, 95)),
            'gpu_cost_calls': num_gpu_calls,
            'trace': cost_trace,
        }
        with open("a2_list.json", "r", encoding="utf-8") as file:
            a2_list = json.load(file)
        a2_list["env"].append(env_id)
        for key in return_dict.keys() & a2_list.keys():
            a2_list[key].append(return_dict[key])
        
        with open("a2_list.json", "w", encoding="utf-8") as file:
            json.dump(a2_list, file, indent=2)

        return return_dict

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        started = time.perf_counter()
        total_envs = len(next(iter(info_dict.values())))
        init_action = prepare_init_action(
            self.cost, info_dict, init_action, self.horizon,
            n_envs=total_envs, action_dim=self.action_dim,
        )
        means, stds = self.init_action_distrib(total_envs, init_action)
        means = means.to(device=self.device, dtype=torch.float32)
        stds = stds.to(device=self.device, dtype=torch.float32).clamp_min(self.min_std)
        stats = [self._simulate_one(info_dict, e, means[e], stds[e])
                 for e in range(total_envs)]
        final_mean = torch.stack([s['mean'] for s in stats]).cpu()
        final_std = torch.stack([s['std'] for s in stats]).cpu()
        output = {
            'actions': final_mean,
            'costs': [s['best_cost'] for s in stats],
            'mean': [final_mean],
            'var': [final_std],
            'best_actions': torch.stack([s['best_action'] for s in stats]).cpu(),
            'best_costs': [s['best_cost'] for s in stats],
            'elite_updates': [s['elite_updates'] for s in stats],
            'elite_rate': [s['elite_updates'] / self.total_evals for s in stats],
            'threshold': [s['threshold'] if s['threshold'] is not None else float('nan') for s in stats],
            'threshold_step': [s['threshold_step'] if s['threshold_step'] is not None else float('nan') for s in stats],
            'num_evaluations': self.total_evals,
            'virtual_cycles': [s['cycles'] for s in stats],
            'virtual_simulation': [{k: v for k, v in s.items()
                                    if k not in ('mean', 'std', 'best_action', 'best_cost',
                                                 'elite_updates', 'threshold', 'threshold_step')}
                                   for s in stats],
            'solve_time_seconds': time.perf_counter() - started,
        }
        if self.metrics_jsonl:
            path = Path(self.metrics_jsonl).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as f:
                for env_id, summary in enumerate(output['virtual_simulation']):
                    record = {
                        'solve_index': self._solve_count, 'env_index_in_solve': env_id,
                        'threshold_mode': self.threshold_mode,
                        'total_evals': self.total_evals,
                        'virtual_latency': self.virtual_latency, 'virtual_ii': self.virtual_ii,
                        'max_in_flight': self.max_in_flight,
                        'admission_group_size': self.admission_group_size,
                        'best_cost': output['best_costs'][env_id],
                        'elite_updates': output['elite_updates'][env_id],
                        **summary,
                    }
                    f.write(json.dumps(record, allow_nan=False) + '\n')
        self._solve_count += 1
        print(self._solve_count)
        return output


__all__ = ['VirtualOnlineCEMSolver']                                                                             