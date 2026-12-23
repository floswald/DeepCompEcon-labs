import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="Lab 3: Brock-Mirman")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 3: Solving Brock-Mirman with a Neural Network

    We solve a growth model by training a network to satisfy its Euler equation. At no point do
    we show the network a solution. We know the exact answer, so we can check. Then we compare
    with the methods you already know.

    This notebook is reactive, like Pluto: change a cell, and every cell that depends on it runs
    again.

    ## The model

    A planner chooses consumption $c$ and capital tomorrow $k'$:

    $$
    \max \sum_{t=0}^\infty \beta^t \log c_t
    \quad \text{s.t.} \quad c + k' = k^\alpha + (1-\delta) k .
    $$

    The Euler equation must hold at every $k$:

    $$
    \frac{1}{c} = \beta \, \frac{R'}{c'}, \qquad R' = \alpha (k')^{\alpha-1} + 1 - \delta .
    $$

    With $\delta = 1$ there is a closed form: $k' = \alpha \beta k^\alpha$. The planner always
    saves the fraction $\alpha\beta$ of output.
    """)


@app.cell
def _():
    import time

    import numpy as np
    import torch
    from torch import nn

    from deepcompecon.brock_mirman import (
        endogenous_grid_method,
        grid_policy_as_network,
        optimal_capital,
        steady_state,
        value_function_iteration,
    )
    from deepcompecon.exercises import euler_residual_problem, hover_solution
    from deepcompecon.layers import LogInput
    from deepcompecon.plotting import plot_comparison, plot_loss, plot_policy

    return (
        LogInput,
        endogenous_grid_method,
        euler_residual_problem,
        grid_policy_as_network,
        hover_solution,
        nn,
        np,
        optimal_capital,
        plot_comparison,
        plot_loss,
        plot_policy,
        steady_state,
        time,
        torch,
        value_function_iteration,
    )


@app.cell
def _():
    alpha = 0.36  # capital share
    beta = 0.99  # discount factor
    delta = 1.0  # depreciation
    k_min, k_max = 0.1, 1.0  # where we train
    return alpha, beta, delta, k_max, k_min


@app.cell(hide_code=True)
def _(alpha, beta, delta, mo, steady_state):
    mo.md(f"""
    The steady state is $k = {steady_state(alpha, beta, delta):.4f}$. Keep it between `k_min` and
    `k_max`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: the network is the policy

    The planner divides the available resources, $k^\alpha + (1-\delta)k$, between consumption
    and capital tomorrow. The network maps $k$ into the **share** carried into tomorrow. The
    sigmoid at the end keeps the share in $(0,1)$, so consumption and capital are positive
    whatever the weights are.

    With $\delta = 1$, this share is the savings rate. With $\delta < 1$, savings out of output,

    $$
    s = \frac{k' - (1-\delta)k}{k^\alpha},
    $$

    can be negative: the planner may eat some of the existing capital.
    """)


@app.cell
def _(alpha, delta, nn):
    def make_network(width=50):
        return nn.Sequential(
            nn.Linear(1, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1), nn.Sigmoid(),
        )

    def policy(network, k):
        """Consumption today and capital tomorrow."""
        available = k**alpha + (1 - delta) * k
        k_next = network(k) * available
        return available - k_next, k_next

    return make_network, policy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: the Euler equation is the loss

    Divide one side of the Euler equation by the other and subtract one:

    $$
    \text{residual}(k) = \frac{c'}{\beta R' c} - 1 .
    $$

    It is zero when the Euler equation holds. A value of 0.01 means that consumption is off by
    1%.

    **Your turn: write this function.** Use `policy`, `alpha`, `beta` and `delta`. Hint: you need
    the network **twice**, once for today and once for tomorrow.
    """)


@app.cell
def _():
    def euler_residual(network, k):
        # Your code here
        return None

    return (euler_residual,)


@app.cell(hide_code=True)
def _(hover_solution, mo):
    mo.Html(hover_solution((mo.notebook_dir() / "solutions/lab3_euler_residual.py").read_text()))


@app.cell(hide_code=True)
def _(alpha, beta, delta, euler_residual, euler_residual_problem, mo):
    residual_problem = euler_residual_problem(euler_residual, alpha, beta, delta)
    mo.callout(
        mo.md(residual_problem or "Your Euler residual passes the check."),
        kind="warn" if residual_problem else "success",
    )
    return (residual_problem,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: train

    In each episode, draw new values of $k$, compute the residuals, and move the weights in the
    direction that makes them smaller.
    """)


@app.cell
def _(euler_residual, k_max, k_min, torch):
    def train(network, episodes=2000, batch=64, learning_rate=1e-3):
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        losses = []
        for _ in range(episodes):
            k = k_min + (k_max - k_min) * torch.rand(batch, 1)
            loss = (euler_residual(network, k) ** 2).mean()
            optimizer.zero_grad()  # PyTorch adds up gradients unless we reset them
            loss.backward()  # backpropagation
            optimizer.step()  # update the weights
            losses.append(loss.item())
        return losses

    return (train,)


@app.cell
def _(make_network, mo, plot_loss, residual_problem, time, torch, train):
    mo.stop(residual_problem is not None, mo.md("*Waiting for Step 2.*"))

    torch.manual_seed(0)
    trained = make_network()
    _start = time.perf_counter()
    train_losses = train(trained)
    training_seconds = time.perf_counter() - _start
    plot_loss(train_losses)
    return trained, training_seconds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: compare with the truth
    """)


@app.cell
def _(alpha, beta, delta, k_max, k_min, mo, optimal_capital, policy, torch, trained):
    mo.stop(delta != 1, mo.md(r"*There is no closed form for $\delta < 1$. See Step 5.*"))

    k_grid = torch.linspace(k_min, k_max, 200).reshape(-1, 1)
    with torch.no_grad():
        _, k_network = policy(trained, k_grid)
    k_exact = optimal_capital(k_grid, alpha, beta)
    largest_error = (k_network / k_exact - 1).abs().max().item()
    return k_exact, k_grid, k_network, largest_error


@app.cell
def _(k_exact, k_grid, k_network, plot_policy):
    plot_policy(k_grid.numpy(), k_network.numpy(), k_exact.numpy())


@app.cell(hide_code=True)
def _(largest_error, mo):
    mo.md(f"""
    Largest relative error: **{largest_error:.2%}**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 5: compare with the standard solutions

    How would you have solved this model last year? Probably in one of these two ways:

    - **Value function iteration (VFI)** on a grid: iterate on the Bellman equation, choosing $k'$
      among the grid points.
    - **Endogenous grid method (EGM)**: iterate on the Euler equation, interpolating between grid
      points.

    We judge all three with *your* Euler residual, at points that are not on the grid. This also
    works when there is no closed form.
    """)


@app.cell
def _(
    alpha,
    beta,
    delta,
    endogenous_grid_method,
    grid_policy_as_network,
    k_max,
    k_min,
    np,
    time,
    trained,
    training_seconds,
    value_function_iteration,
):
    grid_points = 500

    solutions = {"Network": trained}
    seconds = {"Network": training_seconds}
    for _name, _solve in [("VFI", value_function_iteration), ("EGM", endogenous_grid_method)]:
        _grid = np.linspace(k_min, k_max, grid_points)
        _start = time.perf_counter()
        _k_next = _solve(alpha, beta, delta, _grid)
        seconds[_name] = time.perf_counter() - _start
        solutions[_name] = grid_policy_as_network(_grid, _k_next, alpha, delta)
    return seconds, solutions


@app.cell
def _(alpha, delta, euler_residual, k_max, k_min, plot_comparison, policy, solutions, torch):
    k_test = torch.linspace(k_min, k_max, 777).reshape(-1, 1)
    residuals, savings_rates = {}, {}
    with torch.no_grad():
        for _name, _solution in solutions.items():
            _, _k_next = policy(_solution, k_test)
            residuals[_name] = euler_residual(_solution, k_test).numpy()
            savings_rates[_name] = ((_k_next - (1 - delta) * k_test) / k_test**alpha).numpy()
    plot_comparison(k_test.numpy(), residuals, savings_rates)
    return residuals, savings_rates


@app.cell(hide_code=True)
def _(mo, residuals, seconds):
    mo.md(
        "| Method | Seconds | Average residual | Largest residual |\n|---|---|---|---|\n"
        + "\n".join(
            f"| {name} | {seconds[name]:.4f} | {abs(r).mean():.1e} | {abs(r).max():.1e} |"
            for name, r in residuals.items()
        )
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With one state variable, a good grid method is hard to beat, and you should use it. So why
    bother with networks? Count the grid points when the state has more dimensions, with 500
    points in each:

    | State variables | Grid points | Network inputs |
    |---|---|---|
    | 1 | 500 | 1 |
    | 2 | 250,000 | 2 |
    | 3 | 125 million | 3 |
    | 5 | 31 trillion | 5 |

    The network needs no grid: the training loop above would look the same. We put this to the
    test in Session 5.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Your turn

    1. **Seeds.** Train with five different seeds. How much does the largest error vary?
    2. **Architecture.** Try widths of 5, 50 and 200. What happens to accuracy and to time?
    3. **Learning rate.** Try `1e-1`, `1e-3` and `1e-5`. Which works best? Is that a general lesson,
       or is this model special? Hint: what does the exact savings rate look like as a function
       of $k$?
    4. **Outside the training region.** Evaluate the policy at $k = 3$. Compare with the closed
       form.
    5. **No closed form.** Set `delta = 0.1`, `k_min = 1` and `k_max = 60`. Where is the savings
       rate negative, and what is the planner doing there? The methods disagree: which one do you
       trust, and why? Then add `LogInput()` as the first layer in `make_network` and try a few
       seeds. Why does it help the network to see $\log k$ instead of $k$?
    6. **Borrowing.** Negative savings are not debt: the planner has nobody to borrow from. Now
       take a household with assets $a$, wage $w$ and a borrowing limit $b$:

        $$c + a' = R a + w, \qquad a' \ge -b .$$

        How would you change the last lines of `policy` so that both $c > 0$ and $a' > -b$ hold for
        any weights? And what can a sigmoid *not* do if the household wants to be exactly at the
        limit? We return to this in Session 5.
    7. **A classic bug.** In `train`, replace `torch.rand(batch, 1)` by `torch.rand(batch)`. Read
       the error message. Then look at the shape of `torch.rand(4, 1) - torch.rand(4)`. Why is
       the second case more dangerous?
    """)


if __name__ == "__main__":
    app.run()
