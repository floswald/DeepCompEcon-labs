import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="Lab 5: Overlapping generations")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 5: Overlapping Generations with a Neural Network

    In Lab 3 the grid won easily, because there was one state variable. Now the state is the
    distribution of capital across cohorts, and every cohort adds a dimension.

    ## The model

    This is the economy of Krueger and Kübler (2004). $A$ cohorts are alive in each period.

    - The youngest cohort works and earns the wage $w$. All others live from their capital.
    - Cohort $h$ consumes $c^h$ and saves $k'^{h+1}$, which it owns next period as cohort $h+1$.
      The oldest cohort consumes everything.
    - An **aggregate** shock $z$, the same for everybody, moves productivity $\eta$ and depreciation
      $\delta$. It has four equally likely values.

    With aggregate capital $K = \sum_h k^h$, prices are

    $$
    R = \alpha \eta K^{\alpha - 1} + 1 - \delta, \qquad w = (1-\alpha)\, \eta K^\alpha .
    $$

    There is one Euler equation for each cohort that saves:

    $$
    \frac{1}{c^h} = \beta \, E\left[ \frac{R'}{c'^{h+1}} \right], \qquad h = 1, \dots, A-1 .
    $$

    With log utility there is a closed form: cohort $h$ saves a constant share of its income,

    $$
    \beta \, \frac{1 - \beta^{A-h}}{1 - \beta^{A-h+1}} .
    $$
    """)


@app.cell
def _():
    import time

    import torch
    from torch import nn

    from deepcompecon.exercises import hover_solution, olg_residual_problem
    from deepcompecon.olg import optimal_savings_shares
    from deepcompecon.plotting import plot_loss, plot_savings_shares

    return (
        hover_solution,
        nn,
        olg_residual_problem,
        optimal_savings_shares,
        plot_loss,
        plot_savings_shares,
        time,
        torch,
    )


@app.cell
def _(torch):
    cohorts = 6
    alpha = 0.3  # capital share
    beta = 0.7  # discount factor: a period is about ten years
    productivity = torch.tensor([0.95, 1.05, 0.95, 1.05])
    depreciation = torch.tensor([0.5, 0.5, 0.9, 0.9])
    shocks = len(productivity)
    return alpha, beta, cohorts, depreciation, productivity, shocks


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: one network for all cohorts

    The state is the shock $z$ and the capital of cohorts $2, \dots, A$ (newborns own nothing).
    One network maps it into the **share of income saved** by each of the cohorts $1, \dots, A-1$.
    As in Lab 3, the sigmoid keeps consumption and capital positive.

    We work with many economies at once: `z` has one entry per economy, and `k` has one row per
    economy and one column per cohort.
    """)


@app.cell
def _(alpha, depreciation, nn, productivity, shocks, torch):
    def make_network(cohorts, width=64):
        return nn.Sequential(
            nn.Linear(shocks + cohorts - 1, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, cohorts - 1), nn.Sigmoid(),
        )

    def network_input(z, k):
        """The shock as four 0/1 columns, and log capital."""
        return torch.cat([nn.functional.one_hot(z, shocks), torch.log(k)], dim=1)

    def policy(network, z, k):
        """Consumption of all cohorts, capital tomorrow of cohorts 2 to A, and the return R."""
        K = k.sum(dim=1, keepdim=True)
        eta, delta = productivity[z].reshape(-1, 1), depreciation[z].reshape(-1, 1)
        R = alpha * eta * K ** (alpha - 1) + 1 - delta
        w = (1 - alpha) * eta * K**alpha

        income = torch.cat([w, R * k], dim=1)
        k_next = network(network_input(z, k)) * income[:, :-1]
        c = torch.cat([income[:, :-1] - k_next, income[:, -1:]], dim=1)
        return c, k_next, R

    return make_network, network_input, policy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: one residual per cohort

    Written as a relative error, the Euler equation of cohort $h$ is

    $$
    \text{residual}^h(z, k) = \frac{1}{\beta\, c^h\, E\left[ R' / c'^{h+1} \right]} - 1 .
    $$

    **Your turn: write this function.** It returns one row per economy and one column per saving
    cohort. Two things are new compared with Lab 3:

    - The expectation: add up the four values of the shock tomorrow, each with probability 1/4.
      `torch.full_like(z, 2)` gives shock 2 to all economies.
    - Everybody ages: cohort $h$ today is cohort $h+1$ tomorrow. `c[:, :-1]` drops the last column,
      `c[:, 1:]` the first.
    """)


@app.cell
def _():
    def euler_residuals(network, z, k):
        # Your code here
        return None

    return (euler_residuals,)


@app.cell(hide_code=True)
def _(hover_solution, mo):
    mo.Html(hover_solution((mo.notebook_dir() / "solutions/lab5_euler_residuals.py").read_text()))


@app.cell(hide_code=True)
def _(beta, cohorts, euler_residuals, mo, olg_residual_problem, optimal_savings_shares):
    residual_problem = olg_residual_problem(euler_residuals, optimal_savings_shares(cohorts, beta))
    mo.callout(
        mo.md(residual_problem or "Your Euler residuals pass the check."),
        kind="warn" if residual_problem else "success",
    )
    return (residual_problem,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: train where the economy lives

    We do not know in advance which distributions of capital matter. So we let the model tell us:
    simulate 256 economies with the current network, and train on the states they visit. After
    each training step, all economies move forward by one period.
    """)


@app.cell
def _(euler_residuals, policy, shocks, torch):
    def random_states(economies, cohorts):
        z = torch.randint(shocks, (economies,))
        k = torch.exp(-5 * torch.rand(economies, cohorts - 1))  # between 0.007 and 1
        return z, k

    def next_period(network, z, k):
        with torch.no_grad():  # we train on these states, not through them
            _, k_next, _ = policy(network, z, k)
        return torch.randint(shocks, z.shape), k_next

    def train(network, cohorts, episodes=2000, economies=256, learning_rate=1e-3):
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        z, k = random_states(economies, cohorts)
        losses = []
        for _ in range(episodes):
            loss = (euler_residuals(network, z, k) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            z, k = next_period(network, z, k)
        return losses

    return next_period, random_states, train


@app.cell
def _(cohorts, make_network, mo, plot_loss, residual_problem, time, torch, train):
    mo.stop(residual_problem is not None, mo.md("*Waiting for Step 2.*"))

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
    ## Step 4: compare with the truth

    Simulate new economies for 100 periods, and compare the shares chosen by the network with the
    closed form. Then do the same for random distributions of capital, which the economy does not
    visit.
    """)


@app.cell
def _(beta, network_input, next_period, optimal_savings_shares, random_states, torch):
    def simulated_states(network, cohorts, economies=1000, periods=100):
        z, k = random_states(economies, cohorts)
        for _ in range(periods):
            z, k = next_period(network, z, k)
        return z, k

    def share_errors(network, z, k):
        """Relative error of the savings shares, by economy and cohort."""
        with torch.no_grad():
            learned = network(network_input(z, k))
        return learned / optimal_savings_shares(k.shape[1] + 1, beta) - 1

    return share_errors, simulated_states


@app.cell
def _(
    beta,
    cohorts,
    network_input,
    optimal_savings_shares,
    plot_savings_shares,
    simulated_states,
    torch,
    trained,
):
    z_visited, k_visited = simulated_states(trained, cohorts)
    with torch.no_grad():
        _learned = trained(network_input(z_visited, k_visited)).numpy()
    plot_savings_shares(optimal_savings_shares(cohorts, beta).numpy(), _learned)
    return k_visited, z_visited


@app.cell(hide_code=True)
def _(cohorts, k_visited, mo, random_states, share_errors, trained, training_seconds, z_visited):
    error_visited = share_errors(trained, z_visited, k_visited).abs()
    error_random = share_errors(trained, *random_states(1000, cohorts)).abs()
    mo.md(f"""
    | States | Average error | Largest error |
    |---|---|---|
    | Visited by the economy | {error_visited.mean():.2%} | {error_visited.max():.2%} |
    | Random | {error_random.mean():.2%} | {error_random.max():.2%} |

    Training took {training_seconds:.1f} seconds. The network is most accurate where the economy
    lives, because that is where we trained it.
    """)
    return error_random, error_visited


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 5: add cohorts

    Now turn the dial. The code stays the same; only `cohorts` changes. This takes about 20 seconds.
    """)


@app.cell(hide_code=True)
def _(mo):
    add_cohorts = mo.ui.run_button(label="Solve with 3, 6, 10 and 20 cohorts")
    add_cohorts
    return (add_cohorts,)


@app.cell(hide_code=True)
def _(add_cohorts, make_network, mo, residual_problem, share_errors, simulated_states, time, torch, train):
    mo.stop(residual_problem is not None or not add_cohorts.value)

    _rows = []
    for _cohorts in (3, 6, 10, 20):
        torch.manual_seed(0)
        _network = make_network(_cohorts)
        _start = time.perf_counter()
        train(_network, _cohorts)
        _seconds = time.perf_counter() - _start
        _error = share_errors(_network, *simulated_states(_network, _cohorts)).abs().mean()
        _rows.append(f"| {_cohorts} | {4 * 10 ** (_cohorts - 1):.0e} | {_seconds:.1f} | {_error:.2%} |")
    mo.md(
        "| Cohorts | Points on a grid with 10 per cohort | Seconds, network | Average error |\n"
        "|---|---|---|---|\n" + "\n".join(_rows)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Your turn

    1. **Too easy?** The exact shares do not depend on the state at all. Why does this make life
       easy for the network? Which assumption would you drop first to make it harder?
    2. **Where to train.** In `train`, replace the last line of the loop by
       `z, k = random_states(economies, cohorts)`. What happens to the two errors in Step 4?
    3. **More cohorts.** The error grows with the number of cohorts in Step 5. Can you bring it
       down again for 20 cohorts? Try more episodes and a wider network.
    4. **Without the answer.** For most models there is no closed form. Which of the numbers in
       this lab could you still compute? Would they have told you that the solution is good?
    """)


if __name__ == "__main__":
    app.run()
