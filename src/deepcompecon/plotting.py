"""Plots shared by the labs. Each function returns the figure."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def plot_loss(losses: list[float]) -> Figure:
    """Training loss by episode, on a log scale."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.semilogy(losses, linewidth=0.8)
    ax.set(xlabel="Episode", ylabel="Mean squared Euler residual")
    return fig


def plot_policy(k: np.ndarray, k_network: np.ndarray, k_exact: np.ndarray) -> Figure:
    """Learned and exact capital policy (left), and their relative difference (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    left.plot(k, k_exact, linewidth=3, alpha=0.4, label="Closed form")
    left.plot(k, k_network, "--", label="Network")
    left.plot(k, k, color="grey", linewidth=0.8, label="45 degree line")
    left.set(xlabel="Capital today, $k$", ylabel="Capital tomorrow, $k'$")
    left.legend()
    right.semilogy(k, np.abs(k_network / k_exact - 1))
    right.set(xlabel="Capital today, $k$", ylabel="Relative error")
    fig.tight_layout()
    return fig


def plot_comparison(k: np.ndarray, residuals: dict[str, np.ndarray],
                    savings_rates: dict[str, np.ndarray]) -> Figure:
    """Euler residuals (left) and savings out of output (right), one line per solution method."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    for method, residual in residuals.items():
        left.semilogy(k, np.abs(residual), linewidth=0.9, label=method)
        right.plot(k, savings_rates[method], linewidth=0.9, label=method)
    left.set(xlabel="Capital today, $k$", ylabel="Absolute Euler residual")
    right.set(xlabel="Capital today, $k$", ylabel="Savings rate, $s$")
    left.legend()
    fig.tight_layout()
    return fig


def plot_visited_states(z: np.ndarray, k: np.ndarray, z_box: tuple, k_box: tuple) -> Figure:
    """States the economy visits, and the box from which we draw training states."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(z, k, ".", markersize=3, alpha=0.4, label="Visited states")
    ax.add_patch(plt.Rectangle((z_box[0], k_box[0]), z_box[1] - z_box[0], k_box[1] - k_box[0],
                               fill=False, color="C1", linewidth=2, label="Box"))
    ax.set(xlabel="Productivity, $z$", ylabel="Capital, $k$")
    ax.legend(loc="lower right", fontsize=8)
    return fig


def plot_error_maps(z: np.ndarray, k: np.ndarray, errors: dict[str, np.ndarray],
                    z_visited: np.ndarray, k_visited: np.ndarray) -> Figure:
    """Size of the Euler residual at every point of the box, one map for each network."""
    fig, axes = plt.subplots(1, len(errors), figsize=(9, 3.8), sharey=True, layout="constrained")
    for ax, (name, error) in zip(axes, errors.items()):
        colors = ax.pcolormesh(z, k, np.log10(np.maximum(error, 1e-12)), vmin=-5, vmax=-1,
                               cmap="viridis", shading="gouraud")
        ax.plot(z_visited, k_visited, ".", color="white", markersize=2, alpha=0.7)
        ax.set(xlabel="Productivity, $z$", title=f"Trained on: {name.lower()}",
               xlim=(z.min(), z.max()), ylim=(k.min(), k.max()))
    axes[0].set_ylabel("Capital, $k$")
    fig.colorbar(colors, ax=axes, label="log10 of the Euler residual")
    return fig


def plot_savings_shares(exact: np.ndarray, learned: np.ndarray) -> Figure:
    """Share of income saved by each cohort: closed form, and network in many states."""
    cohorts = np.arange(1, len(exact) + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    left.bar(cohorts, exact, alpha=0.4, label="Closed form")
    left.plot(cohorts, learned.mean(axis=0), "o", color="C1", label="Network, average")
    left.set(xlabel="Cohort", ylabel="Share of income saved", xticks=cohorts)
    left.legend(loc="lower left")
    right.boxplot(100 * (learned / exact - 1), positions=cohorts, whis=(0, 100))
    right.axhline(0, color="grey", linewidth=0.8)
    right.set(xlabel="Cohort", ylabel="Error across simulated states, %")
    fig.tight_layout()
    return fig


def plot_constrained_savings(z: np.ndarray, k: np.ndarray, grid: np.ndarray,
                             network: np.ndarray) -> Figure:
    """Savings by cohort in recessions and booms (left), and of cohort 2 by wealth (right).

    Recessions are the shocks 0 and 2. ``grid`` and ``network`` hold the savings shares.
    """
    recession = z % 2 == 0
    cohorts = np.arange(1, grid.shape[1] + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    for state, visited, color in [("recession", recession, "C3"), ("boom", ~recession, "C0")]:
        left.plot(cohorts, grid[visited].mean(axis=0), "-", color=color, alpha=0.5,
                  label=f"Grid, {state}")
        left.plot(cohorts, network[visited].mean(axis=0), "o", color=color,
                  label=f"Network, {state}")
        right.plot(k[visited, 0], grid[visited, 1], ".", color=color, alpha=0.3)
        right.plot(k[visited, 0], network[visited, 1], "x", color=color, markersize=4)
    left.set(xlabel="Cohort", ylabel="Average share of income saved", xticks=cohorts)
    left.legend(fontsize=8)
    right.set(xlabel="Capital of cohort 2", ylabel="Share saved by cohort 2")
    right.set_title("Dots: grid. Crosses: network", fontsize=9)
    fig.tight_layout()
    return fig


def plot_fit(x1: np.ndarray, x2: np.ndarray, truth: np.ndarray, network: np.ndarray) -> Figure:
    """A function on the unit square, its approximation, and the absolute error."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True, layout="constrained")
    levels = dict(vmin=truth.min(), vmax=truth.max(), cmap="viridis")
    for ax, values, title in [(axes[0], truth, "Truth"), (axes[1], network, "Network")]:
        colors = ax.pcolormesh(x1, x2, values, **levels)
        ax.set_title(title)
    fig.colorbar(colors, ax=axes[:2])
    colors = axes[2].pcolormesh(x1, x2, np.abs(network - truth), cmap="magma")
    axes[2].set_title("Absolute error")
    fig.colorbar(colors, ax=axes[2])
    for ax in axes:
        ax.set(xlabel="$x_1$", aspect="equal")
    axes[0].set_ylabel("$x_2$")
    return fig


def plot_width_errors(widths: list[int], errors: dict[str, list[tuple[float, float]]],
                      half_jump: float) -> Figure:
    """Average (left) and largest error (right) by number of neurons, one line per function.

    ``errors`` holds the pair (average, largest) for each width.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for name, pairs in errors.items():
        for ax, values in zip(axes, zip(*pairs)):
            ax.loglog(widths, values, "o-", label=name)
    axes[1].axhline(half_jump, color="grey", linestyle="--", linewidth=0.8, label="Half the jump")
    for ax, title in zip(axes, ["Average error", "Largest error"]):
        ax.set(xlabel="Neurons in the hidden layer", title=title, xticks=widths, xticklabels=widths)
        ax.minorticks_off()
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_surfaces(side: np.ndarray, surfaces: dict[str, np.ndarray]) -> Figure:
    """Functions on the unit square in 3D. Rows of each surface belong to x1, columns to x2."""
    x1, x2 = np.meshgrid(side, side, indexing="ij")
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), subplot_kw={"projection": "3d"},
                             layout="constrained")
    for ax, (name, values) in zip(axes.flat, surfaces.items()):
        ax.plot_surface(x1, x2, values, cmap="viridis", rcount=50, ccount=50, linewidth=0)
        ax.set(xlabel="$x_1$", ylabel="$x_2$", title=name)
        ax.tick_params(labelsize=7)
    return fig


def plot_predictions(side: np.ndarray, surface: np.ndarray, x: np.ndarray, truth: np.ndarray,
                     predictions: dict[int, np.ndarray]) -> Figure:
    """True surface, predictions at the points ``x`` and their errors, one panel per sample size."""
    x1, x2 = np.meshgrid(side, side, indexing="ij")
    everything = np.concatenate([surface.ravel(), *predictions.values()])
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), subplot_kw={"projection": "3d"},
                             layout="constrained")
    for ax, (points, predicted) in zip(axes.flat, predictions.items()):
        ax.plot_surface(x1, x2, surface, cmap="viridis", alpha=0.35, linewidth=0)
        for (a, b), true, guess in zip(x, truth, predicted):
            ax.plot([a, a], [b, b], [true, guess], color="C3", linewidth=0.8)
        ax.scatter(x[:, 0], x[:, 1], predicted, color="C1", s=10, depthshade=False)
        ax.set(xlabel="$x_1$", ylabel="$x_2$", title=f"Trained on {points} points",
               zlim=(everything.min(), everything.max()))
        ax.tick_params(labelsize=7)
    return fig


def plot_sample_errors(sample_sizes: list[int],
                       errors: dict[str, list[tuple[float, float]]]) -> Figure:
    """Average and largest error by sample size, one panel per function.

    ``errors`` holds the pair (average, largest) for each sample size.
    """
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, layout="constrained")
    positions = range(len(sample_sizes))
    for ax, (name, pairs) in zip(axes.flat, errors.items()):
        for values, label in zip(zip(*pairs), ["Average", "Largest"]):
            ax.plot(positions, values, "o-", label=label)
        ax.set(title=name, xticks=positions, xticklabels=sample_sizes)
        ax.set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("Points to train on")
    axes[0, 0].legend(fontsize=8)
    return fig


def plot_digits(images: np.ndarray, labels: np.ndarray, columns: int = 10) -> Figure:
    """5x5 pixel images with their labels."""
    rows = -(-len(images) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(9, rows), layout="constrained")
    for ax, image, label in zip(axes.flat, images, labels):
        ax.pcolormesh(image.reshape(5, 5)[::-1], cmap="gray", vmin=0, vmax=1,
                      edgecolors="0.6", linewidth=0.5)
        ax.set(title=str(label), aspect="equal", xticks=[], yticks=[])
    return fig


def plot_losses(losses: dict[str, list[float]]) -> Figure:
    """Training loss by step on a log scale, one line per network."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, values in losses.items():
        ax.semilogy(values, linewidth=0.9, label=name)
    ax.set(xlabel="Step", ylabel="Loss")
    ax.legend()
    return fig
