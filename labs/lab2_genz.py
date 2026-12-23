import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="Lab 2: Approximating functions")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2: Approximating Functions with Neural Networks

    To solve a model, we need to represent unknown functions: policies, values, prices. Before we
    look for unknown functions, we approximate **known** ones. Then we can measure the error, and
    see what the universal approximation theorem promises, and what it does not.

    This notebook is reactive, like Pluto: change a cell, and every cell that depends on it runs
    again.

    ## Six functions

    They come from Genz (1987) and are defined on $[0,1]^d$, for any dimension $d$. We will look most
    closely at the last three.

    | Name | Function | Think of |
    |---|---|---|
    | Oscillatory | $\cos\left(\pi + \sum_i c\, x_i\right)$, with $c = 10/d$ | cycles |
    | Product peak | $\prod_i \left(1 + c^2 (x_i - 0.6)^2\right)^{-1}$, with $c = 5/\sqrt{d}$ | a likelihood |
    | Corner peak | $\left(1 + \sum_i c\, x_i\right)^{-(d+1)}$, with $c = 4/d$ | marginal utility near zero |
    | Smooth | $\exp\left(-\sum_i c^2 (x_i - 0.4)^2\right)$, with $c = 3/\sqrt{d}$ | an interior solution |
    | Kink | $\exp\left(-\sum_i c\, \lvert x_i - 0.4 \rvert\right)$, with $c = 3/\sqrt{d}$ | a borrowing constraint |
    | Jump | $\exp\left(\sum_i c\, x_i\right)$ if $x_1 \le 0.5$ and $x_2 \le 0.5$, otherwise 0, with $c = 2/d$ | default, or a discrete choice |

    Genz calls the last three Gaussian, continuous and discontinuous.
    """)


@app.cell
def _():
    import torch
    from torch import nn

    from deepcompecon.exercises import hover_solution, train_step_problem
    from deepcompecon.plotting import (
        plot_fit,
        plot_predictions,
        plot_sample_errors,
        plot_surfaces,
        plot_width_errors,
    )
    from deepcompecon.polynomials import fit_polynomial

    return (
        fit_polynomial,
        hover_solution,
        nn,
        plot_fit,
        plot_predictions,
        plot_sample_errors,
        plot_surfaces,
        plot_width_errors,
        torch,
        train_step_problem,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A **tensor** is an array, as in NumPy or Julia. Here `x` has one row per point and one column
    per dimension. The functions return one row per point and a single column.
    """)


@app.cell
def _(torch):
    def oscillatory(x):
        c = 10 / x.shape[1]
        return torch.cos(torch.pi + (c * x).sum(dim=1, keepdim=True))

    def product_peak(x):
        c = 5 / x.shape[1] ** 0.5
        return (1 / (1 + c**2 * (x - 0.6) ** 2)).prod(dim=1, keepdim=True)

    def corner_peak(x):
        d = x.shape[1]
        return (1 + (4 / d * x).sum(dim=1, keepdim=True)) ** -(d + 1)

    def smooth(x):
        c = 3 / x.shape[1] ** 0.5
        return torch.exp(-(c**2 * (x - 0.4) ** 2).sum(dim=1, keepdim=True))

    def kink(x):
        c = 3 / x.shape[1] ** 0.5
        return torch.exp(-(c * (x - 0.4).abs()).sum(dim=1, keepdim=True))

    def jump(x):
        c = 2 / x.shape[1]
        inside = (x[:, :1] <= 0.5) & (x[:, 1:2] <= 0.5)
        return torch.exp((c * x).sum(dim=1, keepdim=True)) * inside

    functions = {
        "Oscillatory": oscillatory, "Product peak": product_peak, "Corner peak": corner_peak,
        "Smooth": smooth, "Kink": kink, "Jump": jump,
    }
    functions["Kink"](torch.rand(3, 2))  # three random points in two dimensions
    return (functions,)


@app.cell
def _(functions, plot_surfaces, torch):
    side = torch.linspace(0, 1, 50)
    square = torch.cartesian_prod(side, side)  # 2,500 points, one per row
    surfaces = {name: f(square).reshape(50, 50).numpy() for name, f in functions.items()}
    plot_surfaces(side.numpy(), surfaces)
    return side, surfaces


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: a network

    One hidden layer, as in the theorem. `nn.Linear(d, width)` computes $Wx + b$, and `nn.ReLU()`
    replaces negative numbers by zero. So the network is a sum of `width` bent planes, and training
    decides where they bend.
    """)


@app.cell
def _(nn):
    def make_network(d, width):
        return nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, 1))

    return (make_network,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: one training step

    This is the heart of every lab in this course. Given points `x` and true values `y`:

    1. compute the loss, the mean squared error of `network(x)`;
    2. clear the old gradients: `optimizer.zero_grad()`;
    3. compute the new ones: `loss.backward()`. This is backpropagation;
    4. move all weights a little: `optimizer.step()`;
    5. return the loss as a plain number: `loss.item()`.

    **Your turn: write this function.**
    """)


@app.cell
def _():
    def train_step(network, optimizer, x, y):
        # Your code here
        return None

    return (train_step,)


@app.cell(hide_code=True)
def _(hover_solution, mo):
    mo.Html(hover_solution((mo.notebook_dir() / "solutions/lab2_train_step.py").read_text()))


@app.cell(hide_code=True)
def _(mo, train_step, train_step_problem):
    step_problem = train_step_problem(train_step)
    mo.callout(
        mo.md(step_problem or "Your training step passes the check."),
        kind="warn" if step_problem else "success",
    )
    return (step_problem,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: train

    Repeat the step 3,000 times. `draw` returns the points to train on. For now we have as much data
    as we want, so every step uses 256 **new** points.
    """)


@app.cell
def _(torch, train_step):
    def new_points(function, d):
        x = torch.rand(256, d)
        return x, function(x)

    def train(network, draw, steps=3000, learning_rate=3e-3):
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        return [train_step(network, optimizer, *draw()) for _ in range(steps)]

    def absolute_errors(approximation, function, d, points=20_000):
        """Errors on points that were not used for training."""
        x = torch.rand(points, d)
        with torch.no_grad():
            return (approximation(x) - function(x)).abs()

    return absolute_errors, new_points, train


@app.cell(hide_code=True)
def _(functions, mo):
    choice = mo.ui.dropdown(functions, value="Kink", label="Function")
    choice
    return (choice,)


@app.cell
def _(choice, make_network, mo, new_points, plot_fit, step_problem, torch, train):
    mo.stop(step_problem is not None, mo.md("*Waiting for Step 2.*"))

    torch.manual_seed(0)
    fitted = make_network(2, width=128)
    train(fitted, lambda: new_points(choice.value, 2))

    _side = torch.linspace(0, 1, 100)
    _x = torch.cartesian_prod(_side, _side)
    with torch.no_grad():
        _truth, _network = (f(_x).reshape(100, 100).T.numpy() for f in (choice.value, fitted))
    plot_fit(_side.numpy(), _side.numpy(), _truth, _network)
    return (fitted,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: the theorem at work

    The universal approximation theorem: with enough neurons, one hidden layer can come as close as
    we want to any **continuous** function on $[0,1]^d$. Close means that the *largest* error is
    small. So let us add neurons, for the smooth function, the kink and the jump.
    """)


@app.cell
def _(absolute_errors, functions, make_network, mo, new_points, step_problem, torch, train):
    mo.stop(step_problem is not None, mo.md("*Waiting for Step 2.*"))

    widths = [2, 8, 32, 128]
    width_errors = {"Smooth": [], "Kink": [], "Jump": []}
    for _name in width_errors:
        _function = functions[_name]
        for _width in widths:
            torch.manual_seed(0)
            _network = make_network(2, _width)
            train(_network, lambda: new_points(_function, 2))
            _errors = absolute_errors(_network, _function, 2)
            width_errors[_name].append((_errors.mean().item(), _errors.max().item()))
    return width_errors, widths


@app.cell
def _(plot_width_errors, torch, width_errors, widths):
    half_jump = torch.e / 2  # the jump is largest at the corner (0.5, 0.5), where it is e
    plot_width_errors(widths, width_errors, half_jump)
    return (half_jump,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Smooth and kink:** both errors fall, as promised.
    - **Jump:** the average error falls, but the largest one gets stuck. A network is continuous. Close
      to the jump it must pass through all values in between, so somewhere it is wrong by at least
      half the jump. The theorem does not cover this function.

    ## Step 5: how much data?

    So far, data was free. The theorem says that a good network *exists*. It does not say how much
    data we need to find it. Now we train on a fixed sample of 10, 50, 100 or 500 points, and test on
    new points. Choose a network; all six functions are fitted again, which takes about 10 seconds.
    """)


@app.cell(hide_code=True)
def _(mo):
    architecture = mo.ui.dropdown(
        {"Shallow: 2 layers of 50 neurons": (50, 2), "Deep: 4 layers of 25 neurons": (25, 4)},
        value="Shallow: 2 layers of 50 neurons",
        label="Network",
    )
    architecture
    return (architecture,)


@app.cell
def _(nn, torch, train):
    def make_deep_network(d, width, layers):
        hidden = []
        for _ in range(layers):
            hidden += [nn.Linear(d, width), nn.ReLU()]
            d = width
        return nn.Sequential(*hidden, nn.Linear(width, 1))

    def fit_sample(function, d, points, width, layers):
        x = torch.rand(points, d)
        y = function(x)
        network = make_deep_network(d, width, layers)
        train(network, lambda: (x, y), steps=1000)
        train(network, lambda: (x, y), steps=250, learning_rate=3e-4)  # small steps, to settle down
        return network

    return fit_sample, make_deep_network


@app.cell
def _(absolute_errors, architecture, fit_sample, functions, mo, step_problem, torch):
    mo.stop(step_problem is not None, mo.md("*Waiting for Step 2.*"))

    sample_sizes = [10, 50, 100, 500]
    sample_networks, sample_errors = {}, {}
    for _name, _function in functions.items():
        torch.manual_seed(0)
        sample_networks[_name] = [fit_sample(_function, 2, n, *architecture.value) for n in sample_sizes]
        _errors = [absolute_errors(network, _function, 2) for network in sample_networks[_name]]
        sample_errors[_name] = [(e.mean().item(), e.max().item()) for e in _errors]
    return sample_errors, sample_networks, sample_sizes


@app.cell(hide_code=True)
def _(functions, mo):
    shown = mo.ui.dropdown(list(functions), value="Oscillatory", label="Function")
    shown
    return (shown,)


@app.cell(hide_code=True)
def _(functions, plot_predictions, sample_networks, sample_sizes, shown, side, surfaces, torch):
    torch.manual_seed(1)
    _x = torch.rand(100, 2)
    with torch.no_grad():
        _predictions = {n: network(_x).flatten().numpy()
                        for n, network in zip(sample_sizes, sample_networks[shown.value])}
    plot_predictions(side.numpy(), surfaces[shown.value], _x.numpy(),
                     functions[shown.value](_x).flatten().numpy(), _predictions)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The surface is the truth. The dots are predictions at 100 new points, and the red lines are the
    errors. Below, the average and the largest error for all six functions:
    """)


@app.cell(hide_code=True)
def _(plot_sample_errors, sample_errors, sample_sizes):
    plot_sample_errors(sample_sizes, sample_errors)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 6: more dimensions

    Now we fix the data at 1,000 points, and add dimensions. The network has two hidden layers of 64
    neurons. This step takes about 10 seconds.

    The competitor is a polynomial, fitted by least squares. Its degree is chosen on held-out data.
    """)


@app.cell
def _(absolute_errors, fit_polynomial, functions, make_deep_network, mo, step_problem, torch, train):
    mo.stop(step_problem is not None, mo.md("*Waiting for Step 2.*"))

    def compare(function, d, points=1000, seed=0):
        """Average errors of network and polynomial, relative to predicting a constant."""
        torch.manual_seed(seed)
        x = torch.rand(points, d)
        y = function(x)
        network = make_deep_network(d, width=64, layers=2)
        train(network, lambda: (x, y), steps=2000)
        polynomial, degree, _ = fit_polynomial(x, y)
        constant = absolute_errors(lambda new: y.mean(), function, d).mean()
        network_error, polynomial_error = (
            (absolute_errors(f, function, d).mean() / constant).item() for f in (network, polynomial)
        )
        return network_error, polynomial_error, degree

    comparison = {
        (name, d): compare(functions[name], d) for name in ("Smooth", "Kink", "Jump") for d in (2, 5, 10)
    }
    return compare, comparison


@app.cell(hide_code=True)
def _(comparison, mo):
    mo.md(
        "| Function | Dimensions | Network | Polynomial | Degree chosen |\n|---|---|---|---|---|\n"
        + "\n".join(
            f"| {name} | {d} | {network:.1%} | {polynomial:.1%} | {degree} |"
            for (name, d), (network, polynomial, degree) in comparison.items()
        )
        + "\n\nAverage errors on new points. 100% means no better than predicting the mean."
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Both get worse with the dimension.** Networks do not abolish the curse of dimensionality.
    - **Smooth: the polynomial wins.** If you know that your function is smooth, use that.
    - **Kink and jump: the network does better** where there is enough data, because it can put its
      bends where the function needs them. The polynomial has the same terms for every function.

    Here the points are spread over the whole cube. In a model we can do better: put the points where
    the economy actually lives. That is Session 4.

    ## Your turn

    1. **More data.** For the kink in 10 dimensions, run
       `compare(functions["Kink"], 10, points=10_000)`. This takes up to a minute. How much does ten
       times the data help each of the two? Compare with going from 5 to 10 dimensions.
    2. **Training, not theory.** In Step 3, set the learning rate to `3e-2`, then to `1e-4`. The
       theorem is the same, and so are the networks. What happens to the errors in Step 4?
    3. **Depth.** Replace `make_network` by a network with two hidden layers of the same width. Which
       function gains most? Does the largest error for the jump go away?
    4. **Outside the box.** Evaluate `fitted` at a few points with $x_1$ between 1 and 2, and compare
       with the truth. What does the theorem say about these points? When would this matter in a
       model?
    """)


if __name__ == "__main__":
    app.run()
