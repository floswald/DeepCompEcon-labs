"""Brock-Mirman growth model with log utility: closed form and standard grid solutions.

With full depreciation, the optimal policy saves the constant fraction ``alpha * beta`` of
output. For any depreciation rate we can solve on a grid. Both are benchmarks for the networks.
"""

import numpy as np
import torch


def resources(k, alpha: float, delta: float):
    """Output plus undepreciated capital: what can be consumed or carried over."""
    return k**alpha + (1 - delta) * k


def optimal_capital(k, alpha: float, beta: float):
    """Capital tomorrow with full depreciation, k' = alpha * beta * k^alpha."""
    return alpha * beta * k**alpha


def steady_state(alpha: float, beta: float, delta: float = 1.0) -> float:
    """Capital stock at which beta * R = 1."""
    return (alpha / (1 / beta - 1 + delta)) ** (1 / (1 - alpha))


def value_function_iteration(alpha: float, beta: float, delta: float, k_grid: np.ndarray,
                             tolerance: float = 1e-6) -> np.ndarray:
    """Capital tomorrow at each grid point, chosen among the grid points."""
    _require_steady_state_inside(k_grid, alpha, beta, delta)
    consumption = resources(k_grid, alpha, delta)[:, None] - k_grid[None, :]
    utility = np.full_like(consumption, -np.inf)
    np.log(consumption, out=utility, where=consumption > 0)

    value = np.zeros_like(k_grid)
    while True:
        candidates = utility + beta * value
        new_value = candidates.max(axis=1)
        if np.abs(new_value - value).max() < tolerance:
            return k_grid[candidates.argmax(axis=1)]
        value = new_value


def endogenous_grid_method(alpha: float, beta: float, delta: float, k_grid: np.ndarray,
                           tolerance: float = 1e-10) -> np.ndarray:
    """Capital tomorrow at each grid point, by iterating on the Euler equation (Carroll 2006).

    Fix capital *tomorrow* on the grid. The Euler equation then gives consumption today without
    a root finder, and the budget gives the resources at which that choice is optimal.
    """
    _require_steady_state_inside(k_grid, alpha, beta, delta)
    available = resources(k_grid, alpha, delta)
    R = alpha * k_grid ** (alpha - 1) + 1 - delta

    consumption = available / 2  # at the grid points
    while True:
        consumption_today = consumption / (beta * R)
        new_consumption = np.interp(available, consumption_today + k_grid, consumption_today)
        if np.abs(new_consumption - consumption).max() < tolerance:
            return available - new_consumption
        consumption = new_consumption


def grid_policy_as_network(k_grid: np.ndarray, k_next: np.ndarray, alpha: float, delta: float):
    """Wrap a grid solution so that it can be used wherever the labs expect a network.

    Like the network, it maps capital into the share of resources carried into tomorrow, using
    linear interpolation between grid points.
    """
    share = k_next / resources(k_grid, alpha, delta)
    return lambda k: torch.from_numpy(np.interp(k.numpy(), k_grid, share)).to(k.dtype)


def stochastic_grid_solution(alpha: float, beta: float, delta: float, rho: float, sigma: float,
                             tolerance: float = 1e-9):
    """Solve the model with random productivity by EGM, for use as a benchmark.

    Productivity follows log z' = rho log z + sigma eps'. Returns a function that can be used
    wherever Lab 4 expects a network: it maps rows of (z, k) into the share of resources carried
    into tomorrow.
    """
    x, w = np.polynomial.hermite.hermgauss(5)
    nodes, weights = x * np.sqrt(2), w / np.sqrt(np.pi)
    log_z = np.linspace(-6, 6, 61) * sigma / np.sqrt(1 - rho**2)  # six standard deviations
    k_grid = steady_state(alpha, beta, delta) * np.linspace(0.2, 2.5, 600) ** 2
    z = np.exp(log_z)[:, None]
    available = z * k_grid**alpha + (1 - delta) * k_grid

    def interpolate_z(values, log_z_new):
        """Linear interpolation between the rows of ``values``, one row for each point in log_z."""
        left = np.clip(np.searchsorted(log_z, log_z_new) - 1, 0, len(log_z) - 2)
        share = np.clip((log_z_new - log_z[left]) / (log_z[left + 1] - log_z[left]), 0, 1)
        return (1 - share)[:, None] * values[left] + share[:, None] * values[left + 1]

    consumption = available / 2
    while True:
        expected = 0  # E[R'/c'] when capital tomorrow is on the grid
        for node, weight in zip(nodes, weights):
            log_z_next = rho * log_z + sigma * node
            R_next = alpha * np.exp(log_z_next)[:, None] * k_grid ** (alpha - 1) + 1 - delta
            expected = expected + weight * R_next / interpolate_z(consumption, log_z_next)
        consumption_today = 1 / (beta * expected)
        new_consumption = np.stack([
            np.interp(m, c + k_grid, c) for m, c in zip(available, consumption_today)])
        if np.abs(new_consumption - consumption).max() < tolerance:
            break
        consumption = new_consumption

    saved = 1 - consumption / available

    def share(state):
        z_new, k_new = state.double().numpy().T
        position = np.clip(np.searchsorted(log_z, np.log(z_new)) - 1, 0, len(log_z) - 2)
        right = np.clip((np.log(z_new) - log_z[position]) / (log_z[1] - log_z[0]), 0, 1)
        by_row = np.stack([np.interp(k_new, k_grid, row) for row in saved])
        states = np.arange(len(k_new))
        result = (1 - right) * by_row[position, states] + right * by_row[position + 1, states]
        return torch.from_numpy(result).reshape(-1, 1).to(state.dtype)

    return share


def _require_steady_state_inside(k_grid, alpha, beta, delta):
    """Outside its range, ``np.interp`` returns the end points and the solution would be wrong."""
    k = steady_state(alpha, beta, delta)
    if not k_grid[0] < k < k_grid[-1]:
        raise ValueError(f"The grid must contain the steady state, k = {k:.3f}. "
                         "Change k_min and k_max.")
