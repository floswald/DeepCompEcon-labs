"""Stochastic OLG model of Krueger and Kübler (2004): benchmarks for the networks."""

import numpy as np
import torch


def optimal_savings_shares(cohorts: int, beta: float) -> torch.Tensor:
    """Share of income saved by cohorts 1, ..., A-1.

    Holds with log utility when only the youngest cohort works. The shares do not depend on
    the state of the economy, only on the remaining lifetime.
    """
    age = torch.arange(1, cohorts)
    return beta * (1 - beta ** (cohorts - age)) / (1 - beta ** (cohorts - age + 1))


def load_grid_solution(path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grid solution saved by ``julia/scripts/benchmarks.jl``.

    Returns the shocks z, the capital k of cohorts 2 to A, and the savings shares of cohorts 1 to
    A-1, in 500 states that the economy visits.
    """
    table = torch.from_numpy(np.loadtxt(path, delimiter=",", skiprows=1)).float()
    saving_cohorts = (table.shape[1] - 1) // 2
    z, k, shares = table.split([1, saving_cohorts, saving_cohorts], dim=1)
    return z.flatten().long(), k, shares
