import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="Lab 4: The Equilibrium Loop")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 4: Uncertainty and the Equilibrium Loop

    Two things are new compared with Lab 3. Productivity is random, so the Euler equation contains
    an expectation. And we ask *where* to train: on states we choose, or on states that the economy
    visits?

    ## The model

    Productivity $z$ is an aggregate shock that follows an AR(1) process in logs:

    $$
    c + k' = z k^\alpha + (1-\delta) k, \qquad
    \log z' = \rho \log z + \sigma \varepsilon', \quad \varepsilon' \sim N(0, 1).
    $$

    The state is $(z, k)$, and the Euler equation is

    $$
    \frac{1}{c} = \beta \, \mathbb{E}\left[\frac{R'}{c'} \,\Big|\, z \right],
    \qquad R' = \alpha z' (k')^{\alpha-1} + 1 - \delta .
    $$

    With $\delta < 1$ there is no closed form. With two state variables a grid is still easy, so we
    use one (EGM) as the benchmark.
    """)


@app.cell
def _():
    import time

    import numpy as np
    import torch
    from torch import nn

    from deepcompecon.brock_mirman import steady_state, stochastic_grid_solution
    from deepcompecon.exercises import hover_solution, stochastic_residual_problem
    from deepcompecon.layers import LogInput
    from deepcompecon.plotting import plot_error_maps, plot_visited_states

    return (
        LogInput,
        hover_solution,
        nn,
        np,
        plot_error_maps,
        plot_visited_states,
        steady_state,
        stochastic_grid_solution,
        stochastic_residual_problem,
        time,
        torch,
    )


@app.cell
def _():
    alpha = 0.36  # capital share
    beta = 0.99  # discount factor
    delta = 0.1  # depreciation
    rho = 0.9  # persistence of productivity
    sigma = 0.04  # standard deviation of the innovations
    z_min, z_max = 0.7, 1.3  # the box
    k_min, k_max = 0.9, 12.0
    return alpha, beta, delta, k_max, k_min, rho, sigma, z_max, z_min


@app.cell(hide_code=True)
def _(alpha, beta, delta, mo, steady_state):
    mo.md(f"""
    Without shocks, the steady state would be $k = {steady_state(alpha, beta, delta):.2f}$.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: the policy

    As in Lab 3, the network gives the share of resources carried into tomorrow. It now has two
    inputs. The first layer takes logs. Exercise 1 shows what can happen without it.
    """)


@app.cell
def _(LogInput, alpha, delta, nn, torch):
    def make_network(width=50):
        return nn.Sequential(
            LogInput(),
            nn.Linear(2, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1), nn.Sigmoid(),
        )

    def policy(network, z, k):
        """Consumption today and capital tomorrow."""
        available = z * k**alpha + (1 - delta) * k
        k_next = network(torch.cat([z, k], dim=1)) * available
        return available - k_next, k_next

    return make_network, policy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: the expectation

    We replace the expectation over $\varepsilon'$ by a weighted sum over a few well-chosen points
    (Gauss-Hermite quadrature):

    $$
    \mathbb{E}[f(\varepsilon)] \approx \sum_{i} \omega_i \, f(\varepsilon_i) .
    $$

    Compare with random draws. The function here is $e^{\varepsilon}$, whose expected value we know.
    """)


@app.cell
def _(np, torch):
    _x, _w = np.polynomial.hermite.hermgauss(5)
    # hermgauss is for integrals with weight exp(-x^2). Rescale to the standard normal.
    nodes = torch.tensor(_x * np.sqrt(2), dtype=torch.float32)
    weights = torch.tensor(_w / np.sqrt(np.pi), dtype=torch.float32)
    return nodes, weights


@app.cell(hide_code=True)
def _(mo, nodes, np, torch, weights):
    _exact = np.exp(0.5)
    _generator = torch.Generator().manual_seed(0)
    _rows = [("Quadrature", 5, (weights * nodes.exp()).sum().item())]
    for _n in (5, 1000, 100_000):
        _rows.append(("Random draws", _n, torch.randn(_n, generator=_generator).exp().mean().item()))
    mo.md(
        "| Method | Points | Relative error |\n|---|---|---|\n"
        + "\n".join(f"| {m} | {n:,} | {abs(v / _exact - 1):.1e} |" for m, n, v in _rows)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: the Euler residual

    $$
    \text{residual}(z, k) = \frac{1}{\beta \, \mathbb{E}[R'/c'] \; c} - 1
    $$

    **Your turn: write this function.** Use `policy`, the parameters, `nodes` and `weights`. Hint:
    capital tomorrow is decided today, so it is the same for every shock. Productivity,
    consumption and the return tomorrow are not.
    """)


@app.cell
def _():
    def euler_residual(network, z, k):
        # Your code here
        return None

    return (euler_residual,)


@app.cell(hide_code=True)
def _(hover_solution, mo):
    mo.Html(hover_solution((mo.notebook_dir() / "solutions/lab4_euler_residual.py").read_text()))


@app.cell(hide_code=True)
def _(alpha, beta, delta, euler_residual, mo, rho, sigma, stochastic_residual_problem):
    residual_problem = stochastic_residual_problem(
        euler_residual, alpha, beta, delta, rho, sigma
    )
    mo.callout(
        mo.md(residual_problem or "Your Euler residual passes the check."),
        kind="warn" if residual_problem else "success",
    )
    return (residual_problem,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: two ways to choose the training states

    - **Fixed box.** Draw $z$ and $k$ independently from a rectangle, as in Lab 3.
    - **Simulation.** Keep 128 economies. After each training step, move all of them forward by one
      period, using the current network. This is the **equilibrium loop**: the network decides where
      the economies go, and that decides what the network learns next.

    Only two lines of the training loop differ.
    """)


@app.cell
def _(k_max, k_min, policy, rho, sigma, torch, z_max, z_min):
    def draw_from_box(economies):
        z = z_min + (z_max - z_min) * torch.rand(economies, 1)
        k = k_min + (k_max - k_min) * torch.rand(economies, 1)
        return z, k

    def next_period(network, z, k):
        """Move all economies forward by one period."""
        with torch.no_grad():  # the simulation only produces data, so no gradients
            _, k_next = policy(network, z, k)
        z_next = torch.exp(rho * torch.log(z) + sigma * torch.randn_like(z))
        return z_next, k_next

    def simulate(network, economies=2000, periods=300):
        """States the economies visit, long after they started somewhere in the box."""
        z, k = draw_from_box(economies)
        for _ in range(periods):
            z, k = next_period(network, z, k)
        return z, k

    return draw_from_box, next_period, simulate


@app.cell
def _(draw_from_box, euler_residual, next_period, torch):
    def train(network, simulated, episodes=3000, economies=128, learning_rate=1e-3):
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, episodes)
        z, k = draw_from_box(economies)
        for _ in range(episodes):
            loss = (euler_residual(network, z, k) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            if simulated:
                z, k = next_period(network, z, k)
            else:
                z, k = draw_from_box(economies)

    return (train,)


@app.cell
def _(make_network, mo, residual_problem, time, torch, train):
    mo.stop(residual_problem is not None, mo.md("*Waiting for Step 3.*"))

    solutions, seconds = {}, {}
    for _name, _simulated in [("Box", False), ("Simulated", True)]:
        torch.manual_seed(0)  # both start from the same weights
        solutions[_name] = make_network()
        _start = time.perf_counter()
        train(solutions[_name], _simulated)
        seconds[_name] = time.perf_counter() - _start
    return seconds, solutions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 5: where does the economy live?

    We simulate 2,000 economies with the network that was trained on the box.
    """)


@app.cell
def _(k_max, k_min, plot_visited_states, simulate, solutions, torch, z_max, z_min):
    torch.manual_seed(1)
    z_visited, k_visited = simulate(solutions["Box"])
    plot_visited_states(z_visited.numpy(), k_visited.numpy(), (z_min, z_max), (k_min, k_max))
    return k_visited, z_visited


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Capital is high when productivity has been high, so the economy lives on a narrow diagonal
    cloud. Most of the box is never visited, and training there is wasted effort. A few states even
    lie outside. With two state variables this is a nuisance. With ten, almost the whole box is
    empty.

    ## Step 6: which network is better, and where?

    The maps show the size of the Euler residual at every point of the box. The dots are the states
    the economy visits.
    """)


@app.cell
def _(
    euler_residual,
    k_max,
    k_min,
    k_visited,
    plot_error_maps,
    solutions,
    torch,
    z_max,
    z_min,
    z_visited,
):
    _z, _k = torch.meshgrid(
        torch.linspace(z_min, z_max, 60), torch.linspace(k_min, k_max, 60), indexing="ij"
    )
    with torch.no_grad():
        _maps = {
            name: euler_residual(network, _z.reshape(-1, 1), _k.reshape(-1, 1))
            .abs().reshape(60, 60).numpy()
            for name, network in solutions.items()
        }
    plot_error_maps(_z.numpy(), _k.numpy(), _maps, z_visited[:300].numpy(), k_visited[:300].numpy())


@app.cell
def _(
    alpha,
    beta,
    delta,
    draw_from_box,
    euler_residual,
    k_visited,
    policy,
    rho,
    sigma,
    solutions,
    stochastic_grid_solution,
    torch,
    z_visited,
):
    grid_solution = stochastic_grid_solution(alpha, beta, delta, rho, sigma)

    def accuracy(network, z, k):
        """Euler residual, and distance of consumption to the grid solution."""
        with torch.no_grad():
            c, _ = policy(network, z, k)
            c_grid, _ = policy(grid_solution, z, k)
            return euler_residual(network, z, k).abs(), (c / c_grid - 1).abs()

    torch.manual_seed(2)
    states = {"visited": (z_visited, k_visited), "whole box": draw_from_box(2000)}
    errors = {
        (name, where): accuracy(network, *states[where])
        for where in states
        for name, network in solutions.items()
    }
    return accuracy, errors, grid_solution, states


@app.cell(hide_code=True)
def _(errors, mo, seconds):
    mo.md(
        "| Trained on | Judged on | Average Euler residual | Largest "
        "| Average error of consumption | Seconds |\n|---|---|---|---|---|---|\n"
        + "\n".join(
            f"| {name} | {where} | {residual.mean():.3%} | {residual.max():.2%} "
            f"| {distance.mean():.2%} | {seconds[name]:.1f} |"
            for (name, where), (residual, distance) in errors.items()
        )
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The network trained on simulated states is better where the economy lives, and worse where it
    never goes. That is the trade we want. But look at the *largest* residual on the visited states:
    rare states at the edge of the cloud were rare in training too.

    ## Your turn

    1. **A wrong solution with a small loss.** Remove `LogInput()` from `make_network`. For the
       network trained on the box, compare the residuals on the whole box with the error of
       consumption. Then look at the picture in Step 5: where does capital go? What is this planner
       doing, and which condition of the model did we never impose? Now suppose you had no grid
       solution. Compare the residuals of this network on the whole box with those on the states
       *it* visits: `accuracy(solutions["Box"], z_visited, k_visited)[0].mean()`. Which of the two
       would you report?
    2. **Learning rate.** Put `LogInput()` back and train both networks with a learning rate of
       `1e-2`, then with `1e-4`. What goes wrong with the box, and what with the simulation? Why does
       a large step do more damage when the network also chooses its own training states?
    3. **Seeds.** Go back to `1e-3` and try a few seeds. Which results in the table are stable, and
       which are luck? What would you report in a paper?
    4. **Does uncertainty matter?** On a grid one can compute that a planner who ignores all future
       shocks consumes only 0.03% too much. Could you find this out with your networks? With
       `sigma = 0.2` the effect is 0.6%. What does this say about the accuracy you need?
    5. **Policy after a rare event.** You want to study a war that destroys half of the capital
       stock. Which of the two networks would you use? How would you change the training states?
    """)


if __name__ == "__main__":
    app.run()
