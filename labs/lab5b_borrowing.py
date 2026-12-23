import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="Lab 5b: Borrowing constraints")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 5b: Who Cannot Borrow?

    In Lab 5 only the youngest worked, and everybody wanted to save. Now all cohorts earn labour
    income, and income rises with age. The young would like to borrow against their future income,
    but nobody lends to them: savings cannot be negative, $k' \ge 0$.

    Recessions hit the young harder. So whether the constraint binds depends on the state of the
    economy. The shock is still aggregate: a recession hits *all* the young in the same way, and
    there is no individual risk.

    There is no closed form any more. Our benchmark is a solution on a grid, computed in Julia.
    """)


@app.cell
def _():
    import time

    import torch
    from torch import nn

    from deepcompecon.exercises import fischer_burmeister_problem, hover_solution
    from deepcompecon.olg import load_grid_solution
    from deepcompecon.plotting import plot_constrained_savings, plot_loss

    return (
        fischer_burmeister_problem,
        hover_solution,
        load_grid_solution,
        nn,
        plot_constrained_savings,
        plot_loss,
        time,
        torch,
    )


@app.cell
def _():
    cohorts = 3  # 3 or 6
    return (cohorts,)


@app.cell
def _(cohorts, torch):
    alpha = 0.3
    beta = 0.7
    productivity = torch.tensor([0.95, 1.05, 0.95, 1.05])  # recession, boom, recession, boom
    depreciation = torch.tensor([0.5, 0.5, 0.9, 0.9])
    shocks = len(productivity)

    # Relative labour income by age
    recession, boom = {
        3: ([0.25, 1.0, 0.4], [0.5, 1.0, 0.4]),
        6: ([0.4, 0.7, 1.2, 1.3, 1.2, 0.4], [0.8, 1.0, 1.2, 1.3, 1.2, 0.4]),
    }[cohorts]
    labour = torch.tensor([recession, boom, recession, boom])
    labour = labour / labour.sum(dim=1, keepdim=True)  # aggregate labour is 1
    return alpha, beta, depreciation, labour, productivity, shocks


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: the policy, almost as before

    Two changes to Lab 5: income now includes a wage for everybody, and the network sees capital
    multiplied by 20 instead of its logarithm. (Why not the logarithm? What is the capital of
    somebody who could not save?)
    """)


@app.cell
def _(alpha, depreciation, labour, nn, productivity, shocks, torch):
    def make_network(cohorts, width=64):
        return nn.Sequential(
            nn.Linear(shocks + cohorts - 1, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, cohorts - 1), nn.Sigmoid(),
        )

    def network_input(z, k):
        return torch.cat([nn.functional.one_hot(z, shocks), 20 * k], dim=1)

    def policy(network, z, k):
        """Consumption of all cohorts, capital tomorrow of cohorts 2 to A, and the return R."""
        K = k.sum(dim=1, keepdim=True)
        eta, delta = productivity[z].reshape(-1, 1), depreciation[z].reshape(-1, 1)
        R = alpha * eta * K ** (alpha - 1) + 1 - delta
        w = (1 - alpha) * eta * K**alpha

        capital_income = torch.cat([torch.zeros_like(K), R * k], dim=1)
        income = w * labour[z] + capital_income
        k_next = network(network_input(z, k)) * income[:, :-1]
        c = torch.cat([income[:, :-1] - k_next, income[:, -1:]], dim=1)
        return c, k_next, R

    return make_network, network_input, policy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: two conditions in one equation

    For each saving cohort, define

    $$
    a = \frac{1}{\beta\, c\, E[R'/c']} - 1, \qquad b = \frac{k'}{c} .
    $$

    $a$ is the Euler residual of Lab 5. It is positive if the household would like to consume more
    today. The Karush-Kuhn-Tucker conditions say

    $$
    a \ge 0, \qquad b \ge 0, \qquad a\,b = 0 .
    $$

    Either the Euler equation holds, or the household saves nothing and wishes it could borrow. A
    network needs *one* number to push to zero. The **Fischer-Burmeister function** provides it:

    $$
    \Phi(a, b) = a + b - \sqrt{a^2 + b^2} = 0
    \quad \iff \quad a \ge 0, \quad b \ge 0, \quad a\,b = 0 .
    $$

    **Your turn: write this function.** One line is enough, but think about its derivative at
    $a = b = 0$.
    """)


@app.cell
def _():
    def fischer_burmeister(a, b):
        # Your code here
        return None

    return (fischer_burmeister,)


@app.cell(hide_code=True)
def _(hover_solution, mo):
    mo.Html(hover_solution((mo.notebook_dir() / "solutions/lab5b_fischer_burmeister.py").read_text()))


@app.cell(hide_code=True)
def _(fischer_burmeister, fischer_burmeister_problem, mo):
    function_problem = fischer_burmeister_problem(fischer_burmeister)
    mo.callout(
        mo.md(function_problem or "Your Fischer-Burmeister function passes the check."),
        kind="warn" if function_problem else "success",
    )
    return (function_problem,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: train

    The loop is the one of Lab 5. Only the loss is new. We also shrink the learning rate towards
    the end, so that the network settles down.
    """)


@app.cell
def _(beta, policy, shocks, torch):
    def optimality(network, z, k):
        """The two KKT terms a and b, one column per saving cohort."""
        c, k_next, _ = policy(network, z, k)
        expected = 0
        for shock in range(shocks):
            c_next, _, R_next = policy(network, torch.full_like(z, shock), k_next)
            expected = expected + R_next / c_next[:, 1:] / shocks
        a = 1 / (beta * c[:, :-1] * expected) - 1
        b = k_next / c[:, :-1]
        return a, b

    return (optimality,)


@app.cell
def _(fischer_burmeister, optimality, policy, shocks, torch):
    def train(network, cohorts, episodes=5000, economies=256, learning_rate=3e-3):
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, episodes)
        z = torch.randint(shocks, (economies,))
        k = 0.1 * torch.rand(economies, cohorts - 1)
        losses = []
        for _ in range(episodes):
            loss = (fischer_burmeister(*optimality(network, z, k)) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            with torch.no_grad():  # move all economies forward by one period
                _, k, _ = policy(network, z, k)
            z = torch.randint(shocks, z.shape)
        return losses

    return (train,)


@app.cell
def _(cohorts, function_problem, make_network, mo, plot_loss, time, torch, train):
    mo.stop(function_problem is not None, mo.md("*Waiting for Step 2.*"))

    torch.manual_seed(0)
    trained = make_network(cohorts)
    _start = time.perf_counter()
    train_losses = train(trained, cohorts)
    training_seconds = time.perf_counter() - _start
    plot_loss(train_losses)
    return trained, training_seconds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: compare with the grid

    We evaluate the network in 500 states visited by the economy that was solved on the grid.
    """)


@app.cell
def _(
    cohorts,
    load_grid_solution,
    mo,
    network_input,
    plot_constrained_savings,
    torch,
    trained,
):
    z_grid, k_grid, shares_grid = load_grid_solution(
        mo.notebook_dir() / f"benchmarks/olg_{cohorts}_cohorts.csv"
    )
    with torch.no_grad():
        shares_network = trained(network_input(z_grid, k_grid))
    plot_constrained_savings(
        z_grid.numpy(), k_grid.numpy(), shares_grid.numpy(), shares_network.numpy()
    )
    return k_grid, shares_grid, shares_network, z_grid


@app.cell(hide_code=True)
def _(mo, shares_grid, shares_network, training_seconds):
    share_difference = (shares_network - shares_grid).abs()
    mo.md(f"""
    Difference between the savings shares of network and grid: **{100 * share_difference.mean():.2f}
    percentage points** on average, {100 * share_difference.max():.2f} at most. Training took
    {training_seconds:.0f} seconds.
    """)
    return (share_difference,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 5: who is constrained?

    A cohort is constrained if $a > b$: the Euler equation has slack, and savings are (almost)
    zero. The last columns check the KKT conditions without using the grid: this is what you
    would report for a model that nobody has solved before.
    """)


@app.cell
def _(fischer_burmeister, k_grid, mo, optimality, torch, trained, z_grid):
    with torch.no_grad():
        slack, savings = optimality(trained, z_grid, k_grid)
        kkt_errors = fischer_burmeister(slack, savings).abs()
    constrained = (slack > savings).float()
    _in_recession = z_grid % 2 == 0
    mo.md(
        "| Cohort | Constrained in recessions | in booms | Average KKT error | Largest |\n"
        "|---|---|---|---|---|\n"
        + "\n".join(
            f"| {h + 1} | {constrained[_in_recession, h].mean():.0%} "
            f"| {constrained[~_in_recession, h].mean():.0%} "
            f"| {kkt_errors[:, h].mean():.1e} | {kkt_errors[:, h].max():.1e} |"
            for h in range(slack.shape[1])
        )
    )
    return constrained, kkt_errors


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Your turn

    1. **More cohorts.** Set `cohorts = 6`. Which cohort is constrained in some recessions but not
       in others? What decides?
    2. **Where is it hard?** With six cohorts, where is the difference between network and grid
       largest? Look at the right panel. Which of the two would you believe?
    3. **Ignore the constraint.** Train on the Euler residual alone: replace
       `fischer_burmeister(*optimality(network, z, k))` by `optimality(network, z, k)[0]`. What goes
       wrong, and for whom?
    4. **Who suffers?** Give all cohorts the same labour income in all shocks. Who is constrained
       now? (The comparison with the grid is then no longer valid.)
    5. **Food for thought: borrowing.** Suppose households could borrow up to a limit, $k' \ge -d$.
       How would you change the network output and the function arguments $a$ and $b$? What could
       go wrong with aggregate capital early in training?
    """)


if __name__ == "__main__":
    app.run()
