"""Polynomial regression in many dimensions, the classical benchmark of Lab 2."""

from collections.abc import Callable
from itertools import combinations_with_replacement
from math import comb

import torch


def monomials(x: torch.Tensor, degree: int) -> torch.Tensor:
    """All products of at most ``degree`` coordinates, one column each, for x in the unit cube."""
    centred = 2 * x.double() - 1
    products = [centred[:, list(columns)].prod(dim=1)  # the empty product is the constant
                for power in range(degree + 1)
                for columns in combinations_with_replacement(range(x.shape[1]), power)]
    return torch.stack(products, dim=1)


def fit_polynomial(x: torch.Tensor, y: torch.Tensor, max_degree: int = 10
                   ) -> tuple[Callable[[torch.Tensor], torch.Tensor], int, int]:
    """Least-squares polynomial, its degree and its number of coefficients.

    We pick the degree that predicts best on a fifth of the data that we hold out, then use all data.
    Degrees with more coefficients than half the number of observations are not tried.
    """
    def fit(x, y, degree):
        coefficients = torch.linalg.lstsq(monomials(x, degree), y.double()).solution
        return lambda new: (monomials(new, degree) @ coefficients).float()

    dimensions, kept = x.shape[1], len(x) * 4 // 5
    degrees = [degree for degree in range(max_degree + 1)
               if comb(dimensions + degree, degree) <= len(x) // 2]

    def held_out_error(degree):
        return (fit(x[:kept], y[:kept], degree)(x[kept:]) - y[kept:]).abs().mean().item()

    best = min(degrees, key=held_out_error)
    return fit(x, y, best), best, comb(dimensions + best, best)
