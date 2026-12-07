"""Deterministic algorithm checks for the Researcher A validation plan."""

import json

import numpy as np
import pytest
import torch
from gymnasium import spaces

from scripts.plan.run_researcher_a_screening import parse_row_indices
from stable_worldmodel.planning.solver.online_cem import OnlineCEMSolver
from stable_worldmodel.planning.solver.online_cem_state import (
    GaussianOnlineCEMState,
)
from stable_worldmodel.planning.solver.virtual_online_cem import (
    VirtualOnlineCEMSolver,
)
from stable_worldmodel.policy import PlanConfig


class QuadraticCost:
    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        return (action_candidates - 1.0).square().sum(dim=(-1, -2))


def test_parse_row_indices_accepts_numpy_wrapped_output(tmp_path):
    log_path = tmp_path / 'evaluation.log'
    log_path.write_text(
        '1: INFO: setup complete\n'
        '[ 150187 159883 201656\n'
        ' 209210 216281 221571 ]\n'
    )

    assert parse_row_indices(log_path) == [
        150187,
        159883,
        201656,
        209210,
        216281,
        221571,
    ]


def make_solver(solver_type, *, mode='sliding', **kwargs):
    solver = solver_type(
        cost=QuadraticCost(),
        total_evals=kwargs.pop('total_evals', 13),
        window_size=kwargs.pop('window_size', 4),
        elite_fraction=kwargs.pop('elite_fraction', 0.25),
        alpha=kwargs.pop('alpha', 0.5),
        threshold_mode=mode,
        var_scale=kwargs.pop('var_scale', 1.0),
        min_std=kwargs.pop('min_std', 0.01),
        force_mean_every=kwargs.pop('force_mean_every', 3),
        delta_kappa=kwargs.pop('delta_kappa', 1.0),
        seed=kwargs.pop('seed', 17),
        device='cpu',
        **kwargs,
    )
    solver.configure(
        action_space=spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        ),
        n_envs=1,
        config=PlanConfig(horizon=1, receding_horizon=1, action_block=1),
    )
    return solver


def test_sliding_threshold_warms_up_then_uses_low_costs_as_elites():
    solver = make_solver(
        OnlineCEMSolver,
        total_evals=301,
        window_size=300,
        elite_fraction=0.1,
    )
    state = GaussianOnlineCEMState(solver, torch.zeros(1, 1), torch.ones(1, 1))

    for score in range(300):
        assert not state.tell(torch.zeros(1, 1), score)

    assert state.elite_updates == 0
    assert state.tell(torch.zeros(1, 1), -1)
    assert state.elite_updates == 1
    assert state.version == 1


def test_memoryless_update_uses_minimization_and_elite_moments():
    solver = make_solver(
        OnlineCEMSolver,
        mode='memoryless',
        total_evals=3,
        window_size=4,
        elite_fraction=0.25,
        delta_beta=0,
    )
    state = GaussianOnlineCEMState(solver, torch.zeros(1, 1), torch.ones(1, 1))

    assert not state.tell(torch.zeros(1, 1), 100.0)
    state.mean.fill_(1.0)
    state.variance.fill_(4.0)

    assert state.tell(torch.full((1, 1), 3.0), 90.0)
    torch.testing.assert_close(state.mean, torch.tensor([[2.0]]))
    torch.testing.assert_close(state.variance, torch.tensor([[3.0]]))
    assert state.gamma == pytest.approx(96.25)

    assert not state.tell(torch.full((1, 1), -4.0), 101.0)
    torch.testing.assert_close(state.mean, torch.tensor([[2.0]]))
    torch.testing.assert_close(state.variance, torch.tensor([[3.0]]))
    assert state.gamma == pytest.approx(97.5)


def test_mean_is_injected_at_configured_global_sample_indices():
    solver = make_solver(
        OnlineCEMSolver,
        total_evals=5,
        window_size=4,
        force_mean_every=3,
    )
    state = GaussianOnlineCEMState(
        solver, torch.full((1, 1), 2.0), torch.ones(1, 1)
    )

    sampled = state.ask(5)

    torch.testing.assert_close(
        sampled.actions[[0, 3]], torch.tensor([[[2.0]], [[2.0]]])
    )
    assert sampled.version == 0
    assert state.generated == 5


@pytest.mark.parametrize('mode', ['sliding', 'memoryless'])
def test_solver_resets_each_solve_and_returns_final_mean(mode):
    solver = make_solver(
        OnlineCEMSolver,
        mode=mode,
        total_evals=13,
        delta_beta=0,
    )
    info = {'context': torch.zeros(1, 1)}

    first = solver.solve(info)
    solver.torch_gen.manual_seed(17)
    second = solver.solve(info)

    torch.testing.assert_close(first['actions'], second['actions'])
    torch.testing.assert_close(first['actions'], first['mean'][0])
    assert first['num_evaluations'] == 13
    assert torch.isfinite(first['actions']).all()


@pytest.mark.parametrize('mode', ['sliding', 'memoryless'])
def test_virtual_single_candidate_matches_sequential_online_cem(
    mode, tmp_path, monkeypatch
):
    # The current virtual solver records auxiliary output relative to CWD.
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'a2_list.json').write_text(
        json.dumps(
            {
                'env': [],
                'staleness_mean': [],
                'staleness_p50': [],
                'staleness_max': [],
                'kl_per_dimension_mean': [],
                'kl_per_dimension_p95': [],
            }
        ),
        encoding='utf-8',
    )
    common = {
        'mode': mode,
        'total_evals': 13,
        'window_size': 4,
        'elite_fraction': 0.25,
        'seed': 23,
        'delta_beta': 0,
    }
    sequential = make_solver(OnlineCEMSolver, eval_batch_size=1, **common)
    virtual = make_solver(
        VirtualOnlineCEMSolver,
        virtual_latency=1,
        virtual_ii=1,
        max_in_flight=1,
        admission_group_size=1,
        max_gpu_eval_batch=1,
        **common,
    )

    expected = sequential.solve({'context': torch.zeros(1, 1)})
    actual = virtual.solve({'context': torch.zeros(1, 1)})

    torch.testing.assert_close(actual['actions'], expected['actions'])
    torch.testing.assert_close(
        actual['best_actions'], expected['best_actions']
    )
    assert actual['best_costs'] == pytest.approx(expected['best_costs'])
    assert actual['num_evaluations'] == expected['num_evaluations'] == 13
    assert actual['virtual_simulation'][0]['max_in_flight_observed'] == 1
