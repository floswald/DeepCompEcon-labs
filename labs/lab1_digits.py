import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="Lab 1: PyTorch with digits")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 1: From Julia to PyTorch, with Digits

    Homework before Session 2, about 45 minutes. If this notebook runs, your installation works.

    In class we trained a network in Julia to read digits. Here we do the same in PyTorch, and see
    how PyTorch finds derivatives, and how it can lose them without telling you.

    This notebook is reactive, like Pluto: change a cell, press Ctrl+Enter (Cmd+Enter on a Mac), and
    every cell that depends on it runs again.
    """)


@app.cell
def _():
    import math

    import numpy as np
    import torch
    from torch import nn

    from deepcompecon.digits import load_digits
    from deepcompecon.exercises import hover_solution, loss_problem
    from deepcompecon.plotting import plot_digits, plot_losses

    return hover_solution, load_digits, loss_problem, math, nn, np, plot_digits, plot_losses, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: tensors

    A **tensor** is PyTorch's array. `images` has one row per image and one column per pixel. As in
    class, we add the photo negatives: the same digits with black and white swapped.
    """)


@app.cell
def _(load_digits, nn, plot_digits, torch):
    originals, digits = load_digits()
    images = torch.cat([originals, 1 - originals])
    labels = torch.cat([digits, digits])
    targets = nn.functional.one_hot(labels, 10).float()
    print("images", images.shape, " labels", labels.shape, " targets", targets.shape)
    plot_digits(images[20:40].numpy(), labels[20:40].numpy())
    return images, labels, targets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Always check shapes.** A column minus a row is not an error. It silently gives a table with all
    differences:
    """)


@app.cell
def _(torch):
    column = torch.tensor([[1.0], [2.0], [3.0]])  # shape (3, 1)
    flat = torch.tensor([1.0, 2.0, 3.0])  # shape (3,)
    column - flat  # we wanted three zeros
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: how PyTorch finds derivatives

    Take $f(w) = w^2 + 3w$. By hand, $f'(2) = 2 \cdot 2 + 3 = 7$. In PyTorch, `requires_grad=True`
    asks the tensor to **record** everything that is done with it. `backward()` walks back through
    the recording and applies the chain rule. The result is in `w.grad`.
    """)


@app.cell
def _(torch):
    w = torch.tensor(2.0, requires_grad=True)
    f = w**2 + 3 * w
    f.backward()
    w.grad
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In Julia, the *numbers* carried the derivative, so it followed any ordinary code. In PyTorch, the
    *tensors* record. **A calculation that leaves PyTorch is not recorded, and its derivative is
    lost.** Operators such as `+`, `*` and `**`, loops and `if` are fine. Look at the others:
    """)


@app.cell
def _(math, torch):
    def derivative(function, at=2.0):
        w = torch.tensor(at, requires_grad=True)
        function(w).backward()
        return w.grad.item()

    derivatives = {
        "w * torch.exp(w)": (derivative(lambda w: w * torch.exp(w)), 3 * math.exp(2)),
        "w * math.exp(w)": (derivative(lambda w: w * math.exp(w)), 3 * math.exp(2)),
        "w * w": (derivative(lambda w: w * w), 4.0),
        "w * w.item()": (derivative(lambda w: w * w.item()), 4.0),
        "w * w.detach()": (derivative(lambda w: w * w.detach()), 4.0),
    }
    return derivative, derivatives


@app.cell(hide_code=True)
def _(derivatives, mo):
    mo.md(
        "| Code | PyTorch says | Correct | |\n|---|---|---|---|\n"
        + "\n".join(
            f"| `{code}` | {found:.2f} | {correct:.2f} | {'' if abs(found - correct) < 1e-3 else '**wrong**'} |"
            for code, (found, correct) in derivatives.items()
        )
        + "\n\nThe wrong ones run without an error. NumPy is safer: `derivative(np.exp)` stops, but "
        "the message suggests `.detach().numpy()`, which leads into the same trap."
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: repair this loss

    The loss is the one from class: add up the squared errors of the ten scores of an image, then
    take the average over images. The function below returns the **right value**. It runs without an
    error. But the network learns nothing, as you can see in Step 4.

    **Your turn: repair it.** Two lines are enough.
    """)


@app.cell
def _(np, torch):
    def loss(network, x, y):
        errors = network(x).detach().numpy() - y.numpy()
        return torch.tensor(np.square(errors).sum(axis=1).mean(), requires_grad=True)

    return (loss,)


@app.cell(hide_code=True)
def _(hover_solution, mo):
    mo.Html(hover_solution((mo.notebook_dir() / "solutions/lab1_loss.py").read_text()))


@app.cell(hide_code=True)
def _(loss, loss_problem, mo):
    broken = loss_problem(loss)
    mo.callout(mo.md(broken or "Your loss passes the check."), kind="warn" if broken else "success")
    return (broken,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: train

    `nn.Linear(25, 10)` is $Wx + b$, with weights that record. A list of layers makes a network. The
    five lines in the loop are the same in every lab of this course.
    """)


@app.cell
def _(images, labels, loss, nn, targets, torch):
    def train(network, steps=1000, learning_rate=1e-2):
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        losses = []
        for _ in range(steps):
            value = loss(network, images, targets)
            optimizer.zero_grad()  # clear the old gradients: PyTorch adds new ones to them
            value.backward()  # all derivatives, by backpropagation
            optimizer.step()  # move the weights a little
            losses.append(value.item())  # store a plain number, not the recording
        return losses

    def correct_answers(network):
        with torch.no_grad():  # we only look at the scores, so there is nothing to record
            return (network(images).argmax(dim=1) == labels).sum().item()

    torch.manual_seed(0)
    networks = {
        "Linear": nn.Linear(25, 10),
        "One hidden layer": nn.Sequential(nn.Linear(25, 32), nn.ReLU(), nn.Linear(32, 10)),
    }
    losses = {name: train(network) for name, network in networks.items()}
    return correct_answers, losses, networks, train


@app.cell
def _(losses, plot_losses):
    plot_losses(losses)


@app.cell(hide_code=True)
def _(broken, correct_answers, mo, networks):
    mo.md(
        "| Network | Correct, out of 60 |\n|---|---|\n"
        + "\n".join(f"| {name} | {correct_answers(network)} |" for name, network in networks.items())
        + ("\n\nNothing was learned: repair the loss in Step 3." if broken else
           "\n\nThe linear model must fail: the scores of an image and its negative add up to "
           "the same numbers for every digit. The hidden layer solves the problem.")
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## When you *want* to cut the recording

    | Code | Use it to |
    |---|---|
    | `with torch.no_grad():` | evaluate, plot or simulate without recording |
    | `value.item()` | store a number, such as the loss |
    | `tensor.detach()` | treat a result as data, not as something that depends on the weights |

    So these are not bad. They are bad *between the weights and the loss*.

    ## Your turn

    1. **No bend.** Remove `nn.ReLU()` from the network with a hidden layer. How many digits does it
       get right now? Why does the extra layer not help?
    2. **Fewer neurons.** Put it back and try 4, 8 and 16 neurons instead of 32, with a few seeds.
    3. **Old gradients.** Remove `optimizer.zero_grad()`. What happens to the loss?
    4. **New images.** Make a grey digit, for example `0.3 + 0.4 * images[3]`, and look at its ten
       scores. Which digit has the highest score? Try a few others. Would you trust this network?
    """)


if __name__ == "__main__":
    app.run()
