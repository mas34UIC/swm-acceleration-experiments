"""Online CEM variants for LeWM success-rate ablations.

Implements Szita--Lorincz sliding-window or memoryless *elite thresholds*,
with a diagonal-Gaussian moment adaptation.  The original work analyzes
Bernoulli combinatorial optimizers: this continuous-action update is an
experimental extension, not a claimed consequence of their convergence proof.

All candidates in an evaluation microbatch are drawn before its results arrive.
``eval_batch_size=1`` is the strict sequential online algorithm; larger values
introduce delayed feedback for practical GPU evaluation.  This module neither
implements asynchronous scheduling nor simulates an FPGA pipeline.
"""

import math
import time
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
import torch

from .cem import CEMSolver
from .utils import prepare_init_action


class OnlineCEMSolver(CEMSolver):
    """Online diagonal-Gaussian CEM with two alternative elite thresholds.

    The base CEMSolver supplies ``configure``, ``horizon``, ``action_dim``, and
    its normal solver interface.  ``var_scale`` deliberately follows CEM's
    implementation convention: it is the *initial standard deviation*, despite
    the legacy name.  ``outputs['var']`` also contains standard deviations.

    In ``sliding`` mode, the first ``window_size`` costs only fill the score
    FIFO; the next cost may produce the first update (Fig. 3, 2008 paper).
    In ``memoryless`` mode, the first cost initializes the threshold; the
    subsequent evaluations perform online threshold / Gaussian updates.
    """

    def __init__(
        self,
        cost: Any,
        batch_size: int = 1,
        total_evals: int = 9000,
        eval_batch_size: int = 1,
        window_size: int = 300,
        elite_fraction: float = 0.1,
        alpha: float = 0.5,
        threshold_mode: Literal['sliding', 'memoryless'] = 'sliding',
        var_scale: float = 1.0,
        min_std: float = 0.01,
        force_mean_every: int = 300,
        delta_init_scale: float = 0.05,
        delta_beta: float = 0.01,
        delta_kappa: float | None = None,
        delta_min: float = 1e-6,
        device: str | torch.device = 'cpu',
        seed: int = 1234,
    ) -> None:
        if total_evals <= 0 or eval_batch_size <= 0 or window_size < 2:
            raise ValueError('total_evals, eval_batch_size must be positive and window_size >= 2')
        if not 0 < elite_fraction < 1:
            raise ValueError('elite_fraction must be strictly between 0 and 1')
        if not (0 < alpha <= 1):
            raise ValueError('alpha must lie in (0, 1]')
        if threshold_mode not in ('sliding', 'memoryless'):
            raise ValueError(f'Unknown threshold_mode: {threshold_mode}')
        if var_scale <= 0 or min_std <= 0 or force_mean_every < 0:
            raise ValueError('var_scale and min_std must be positive; force_mean_every >= 0')
        if delta_init_scale <= 0 or delta_min <= 0 or not 0 <= delta_beta <= 1:
            raise ValueError('Invalid memoryless threshold adaptation parameters')
        elite_count = math.ceil(window_size * elite_fraction)
        if elite_count >= window_size:
            raise ValueError('elite_count must be smaller than window_size')
        if delta_kappa is None:
            # Gaussian-SCORE approximation for threshold spacing (not an
            # assumption about the Gaussian ACTION sampling distribution).
            normal = NormalDist()
            q0 = 1.0 - elite_fraction
            q1 = q0 + 1.0 / window_size
            if q1 >= 1:
                raise ValueError('elite_fraction * window_size must exceed 1')
            delta_kappa = math.sqrt(math.pi) / 2.0 * (
                normal.inv_cdf(q1) - normal.inv_cdf(q0)
            )
        if delta_kappa <= 0 or not math.isfinite(delta_kappa):
            raise ValueError('delta_kappa must be finite and positive')

        super().__init__(
            cost=cost,
            batch_size=batch_size,
            num_samples=window_size,
            n_steps=1,
            topk=elite_count,
            var_scale=var_scale,
            device=device,
            seed=seed,
            callbacks=None,
        )
        self.total_evals = total_evals
        self.eval_batch_size = eval_batch_size
        self.window_size = window_size
        self.elite_fraction = elite_fraction
        self.elite_count = elite_count
        self.alpha = alpha
        self.eta = alpha / elite_count
        self.threshold_mode = threshold_mode
        self.min_std = min_std
        self.force_mean_every = force_mean_every
        self.delta_init_scale = delta_init_scale
        self.delta_beta = delta_beta
        self.delta_kappa = float(delta_kappa)
        self.delta_min = delta_min

        print(f"----- Eval batch size: {self.eval_batch_size} -----")

    def _expanded_info(self, info_dict: dict, start: int, end: int, count: int) -> dict:
        """Use the exact (B,S,...) tensor layout required by ShootingCostEvaluator."""
        batch_size = end - start
        expanded = {}
        for key, value in info_dict.items():
            v = value[start:end]
            if torch.is_tensor(v):
                dtype = self.dtype if v.is_floating_point() else None
                v = v.to(device=self.device, dtype=dtype)
                v = v.unsqueeze(1).expand(batch_size, count, *v.shape[1:])
            elif isinstance(v, np.ndarray):
                v = np.repeat(v[:, None, ...], count, axis=1)
            expanded[key] = v
        return expanded

    @staticmethod
    def _update_gaussian(
        mean: torch.Tensor,
        variance: torch.Tensor,
        candidate: torch.Tensor,
        elite_mask: torch.Tensor,
        eta: float,
        min_variance: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exponentially updated Gaussian first/second moments, per env.

        Use the *old* mean when updating the variance. Both parameters are
        represented as float32, even when model inference uses bf16.
        """
        err = candidate.to(mean.dtype) - mean
        next_mean = mean + eta * err
        next_variance = (1 - eta) * variance + eta * (1 - eta) * err.square()
        m = elite_mask[:, None, None]
        return (
            torch.where(m, next_mean, mean),
            torch.where(m, next_variance.clamp_min(min_variance), variance),
        )

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        started = time.perf_counter()
        total_envs = len(next(iter(info_dict.values())))
        init_action = prepare_init_action(
            self.cost,
            info_dict,
            init_action,
            self.horizon,
            n_envs=total_envs,
            action_dim=self.action_dim,
        )
        means, stds = self.init_action_distrib(total_envs, init_action)
        means = means.to(device=self.device, dtype=torch.float32)
        stds = stds.to(device=self.device, dtype=torch.float32)
        stds = stds.clamp_min(self.min_std)
        variances = stds.square()

        best_cost_all = torch.empty(total_envs, dtype=torch.float32, device=self.device)
        final_elite = torch.empty(total_envs, dtype=torch.long, device=self.device)
        final_threshold = torch.empty(total_envs, dtype=torch.float32, device=self.device)
        final_delta = torch.empty(total_envs, dtype=torch.float32, device=self.device)
        best_action_all = torch.empty_like(means)

        for start in range(0, total_envs, self.batch_size):
            end = min(start + self.batch_size, total_envs)
            bsz = end - start
            mean = means[start:end].clone()
            variance = variances[start:end].clone()
            best_cost = torch.full((bsz,), float('inf'), device=self.device)
            best_action = mean.clone()
            elite_updates = torch.zeros(bsz, dtype=torch.long, device=self.device)

            # Never carry elite score distributions between different MPC solves.
            cost_window = torch.empty(bsz, self.window_size, dtype=torch.float32, device=self.device)
            gamma: torch.Tensor | None = None
            delta: torch.Tensor | None = None
            last_cost: torch.Tensor | None = None

            # LeWM writes these into info_dict after its first rollout. Cache
            # only these candidate-independent embeddings; other fields written
            # by rollout are specific to the evaluated candidate batch.
            shared_goal: torch.Tensor | None = None
            shared_context: torch.Tensor | None = None

            for batch_start in range(0, self.total_evals, self.eval_batch_size):
                count = min(self.eval_batch_size, self.total_evals - batch_start)
                eps = torch.randn(
                    bsz, count, self.horizon, self.action_dim,
                    generator=self.torch_gen, device=self.device, dtype=self.dtype,
                )
                candidates = (
                    mean[:, None].to(self.dtype)
                    + variance.sqrt()[:, None].to(self.dtype) * eps
                )
                if self.force_mean_every:
                    for j in range(count):
                        if (batch_start + j) % self.force_mean_every == 0:
                            candidates[:, j] = mean.to(self.dtype)

                expanded = self._expanded_info(info_dict, start, end, count)
                if shared_goal is not None:
                    expanded['goal_emb'] = shared_goal
                if shared_context is not None:
                    expanded['emb'] = shared_context.unsqueeze(1).expand(
                        bsz, count, *shared_context.shape[1:]
                    )

                scores = self.cost.get_cost(expanded, candidates)
                if not isinstance(scores, torch.Tensor) or scores.shape != (bsz, count):
                    raise ValueError(
                        f'Costable.get_cost must return tensor ({bsz}, {count}), '
                        f'got {type(scores)} {getattr(scores, "shape", "")}'
                    )
                scores = scores.to(device=self.device, dtype=torch.float32)
                if not torch.isfinite(scores).all().item():
                    raise FloatingPointError('Non-finite candidate cost returned by LeWM objective')

                # This first call encodes context and goal once; subsequent
                # microbatches reuse the identical tensors for this MPC solve.
                if shared_goal is None and torch.is_tensor(expanded.get('goal_emb')):
                    shared_goal = expanded['goal_emb'].detach()
                if shared_context is None and torch.is_tensor(expanded.get('emb')):
                    context = expanded['emb']
                    if context.ndim >= 4 and context.shape[:2] == (bsz, count):
                        shared_context = context[:, 0].detach()

                for j in range(count):
                    t = batch_start + j
                    cost = scores[:, j]
                    cand = candidates[:, j].to(torch.float32)
                    better = cost < best_cost
                    best_cost = torch.where(better, cost, best_cost)
                    best_action = torch.where(better[:, None, None], cand, best_action)

                    if self.threshold_mode == 'sliding':
                        cost_window[:, t % self.window_size] = cost
                        if t < self.window_size:
                            continue  # strict >N condition, as in 2008 Fig. 3
                        gamma = cost_window.kthvalue(self.elite_count, dim=1).values
                        elite = cost <= gamma
                    else:
                        if gamma is None:
                            gamma = cost.clone()
                            delta = (cost.abs() * self.delta_init_scale).clamp_min(self.delta_min)
                            last_cost = cost.clone()
                            continue
                        elite = cost <= gamma

                    mean, variance = self._update_gaussian(
                        mean, variance, cand, elite, self.eta, self.min_std**2,
                    )
                    elite_updates += elite.long()

                    if self.threshold_mode == 'memoryless':
                        gamma = torch.where(
                            elite,
                            gamma - (1 - self.elite_fraction) * delta,
                            gamma + self.elite_fraction * delta,
                        )
                        delta = ((1 - self.delta_beta) * delta +
                                 self.delta_beta * self.delta_kappa *
                                 (cost - last_cost).abs()).clamp_min(self.delta_min)
                        last_cost = cost.clone()

            means[start:end] = mean
            variances[start:end] = variance
            best_cost_all[start:end] = best_cost
            best_action_all[start:end] = best_action
            final_elite[start:end] = elite_updates
            final_threshold[start:end] = gamma if gamma is not None else float('nan')
            final_delta[start:end] = (
                delta if delta is not None
                else torch.full((bsz,), float('nan'), device=self.device)
            )

        # Keep exact CEM output keys and shapes for WorldModelPolicy.
        return {
            'actions': means.detach().cpu(),
            'costs': best_cost_all.detach().cpu().tolist(),
            'mean': [means.detach().cpu()],
            # Legacy CEM's 'var' key contains standard deviations.
            'var': [variances.sqrt().detach().cpu()],
            'best_actions': best_action_all.detach().cpu(),
            'best_costs': best_cost_all.detach().cpu().tolist(),
            'elite_updates': final_elite.detach().cpu().tolist(),
            'elite_rate': (final_elite.float() / self.total_evals).detach().cpu().tolist(),
            'threshold': final_threshold.detach().cpu().tolist(),
            'threshold_step': final_delta.detach().cpu().tolist(),
            'num_evaluations': self.total_evals,
            'solve_time_seconds': time.perf_counter() - started,
        }


__all__ = ['OnlineCEMSolver']