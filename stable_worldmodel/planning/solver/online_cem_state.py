"""Incremental Gaussian online CEM state for the virtual-feedback experiment.

Score threshold logic matches OnlineCEMSolver. State is per environment and
per MPC solve. Completion-order updates are intentionally serialized. Nothing
in this module assumes hardware cycles or interacts with the world model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import torch


@dataclass
class SampledActions:
    """All `actions` were generated from one parameter version."""
    actions: torch.Tensor           # [n, H, A] in model inference dtype
    version: int
    mean_at_admission: torch.Tensor # [H, A] float32, on solver device
    var_at_admission: torch.Tensor  # [H, A] float32, on solver device
    gamma_at_admission: torch.Tensor
class GaussianOnlineCEMState:
    def __init__(self, solver, initial_mean: torch.Tensor, initial_std: torch.Tensor):
        """`solver` is an OnlineCEMSolver with a configured PyTorch generator."""
        self.solver = solver
        self.mean = initial_mean.to(device=solver.device, dtype=torch.float32).clone()
        self.variance = initial_std.to(device=solver.device, dtype=torch.float32).square().clone()
        if self.mean.ndim != 2 or self.mean.shape != self.variance.shape:
            raise ValueError('Mean/std must have matching [horizon, action_dim] shapes')
        self.variance.clamp_(min=solver.min_std ** 2)
        self.version = 0
        self.generated = 0
        self.seen = 0
        self.elite_updates = 0
        self.best_cost = float('inf')
        self.best_action = self.mean.clone()
        self.cost_window: deque[float] = deque(maxlen=solver.window_size)
        self.gamma: float | None = None
        self.delta: float | None = None
        self.last_cost: float | None = None

    @torch.no_grad()
    def ask(self, n: int) -> SampledActions:
        if n < 1:
            raise ValueError('ask(n) requires n >= 1')
        s = self.solver
        eps = torch.randn(
            1, n, *self.mean.shape,
            generator=s.torch_gen, device=s.device, dtype=s.dtype,
        )
        # Follow the parent implementation's casting/operation order to avoid
        # accidentally changing the previously validated sampling semantics.
        candidates = (self.mean[None, None].to(s.dtype)
                      + self.variance.sqrt()[None, None].to(s.dtype) * eps)[0]
        if s.force_mean_every:
            for offset in range(n):
                if (self.generated + offset) % s.force_mean_every == 0:
                    candidates[offset] = self.mean.to(s.dtype)
        snapshot = SampledActions(
            actions=candidates.detach(), version=self.version,
            mean_at_admission=self.mean.detach().clone(),
            var_at_admission=self.variance.detach().clone(),
            gamma_at_admission=self.gamma,
        )
        self.generated += n
        return snapshot

    @torch.no_grad()
    def tell(self, action: torch.Tensor, cost: float) -> bool:
        """Process one completed trajectory. Return whether Gaussian was updated."""
        cost = float(cost)
        if not math.isfinite(cost):
            raise FloatingPointError(f'Non-finite candidate cost: {cost}')
        self.seen += 1
        if cost < self.best_cost:
            self.best_cost = cost
            self.best_action = action.detach().to(torch.float32).clone()

        s = self.solver
        if s.threshold_mode == 'sliding':
            self.cost_window.append(cost)
            # Original Fig. 3 waits until the (N+1)-th sample.
            if self.seen <= s.window_size:
                return False
            self.gamma = sorted(self.cost_window)[s.elite_count - 1]
            elite = cost <= self.gamma
        else:
            if self.gamma is None:
                self.gamma = cost
                self.delta = max(s.delta_min, abs(cost) * s.delta_init_scale)
                self.last_cost = cost
                return False
            elite = cost <= self.gamma

        if elite:
            # The solver uses exactly this moment recurrence.
            old_mean = self.mean
            error = action.to(torch.float32) - old_mean
            self.mean = old_mean + s.eta * error
            self.variance = ((1.0 - s.eta) * self.variance
                             + s.eta * (1.0 - s.eta) * error.square()).clamp_min(s.min_std ** 2)
            self.version += 1
            self.elite_updates += 1

        if s.threshold_mode == 'memoryless':
            assert self.gamma is not None and self.delta is not None and self.last_cost is not None
            self.gamma += (-(1.0 - s.elite_fraction) if elite else s.elite_fraction) * self.delta
            self.delta = max(
                s.delta_min,
                (1.0 - s.delta_beta) * self.delta
                + s.delta_beta * s.delta_kappa * abs(cost - self.last_cost),
            )
            self.last_cost = cost
        return bool(elite)


__all__ = ['GaussianOnlineCEMState', 'SampledActions']