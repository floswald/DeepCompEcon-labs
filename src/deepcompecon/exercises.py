"""Fill-in exercises: hidden solutions and automatic feedback."""

from html import escape
from math import isclose

import numpy as np
import torch

HOVER_STYLE = """
<style>
.hover-solution { position: relative; }
.hover-solution pre {
    margin: 0; padding: 1em; border-radius: 8px; overflow-x: auto;
    background: #6b7280; color: transparent; transition: 0.2s;
}
.hover-solution pre::selection, .hover-solution pre *::selection { color: transparent; }
.hover-solution::after {
    content: "Solution: hover or click to reveal"; position: absolute; inset: 0;
    display: flex; align-items: center; justify-content: center;
    color: white; pointer-events: none;
}
.hover-solution:hover pre, .hover-solution:focus pre { background: #f3f4f6; color: #111827; }
.hover-solution:hover pre::selection, .hover-solution:focus pre::selection { color: #111827; }
.hover-solution:hover::after, .hover-solution:focus::after { content: none; }
</style>
"""


def hover_solution(code: str) -> str:
    """HTML of an opaque box that shows ``code`` while the mouse is over it or it has focus."""
    return f'{HOVER_STYLE}<div class="hover-solution" tabindex="0"><pre>{escape(code)}</pre></div>'


def gradient_problem(function, at: float) -> str | None:
    """What is wrong with the gradient of ``function``, or None if PyTorch gets it right.

    Compares the gradient at the number ``at`` with a finite difference. They differ if part of the
    calculation happens outside PyTorch, although all values are right.
    """
    lost = ("Almost: the values are right, but PyTorch loses the gradient on the way. Use only "
            "operators and `torch` functions: no NumPy, no `math`, no `.item()`, no `.detach()`.")
    point = torch.tensor(at, dtype=torch.float64, requires_grad=True)
    try:
        value = function(point).sum()
    except RuntimeError as error:  # for example NumPy, which refuses tensors with a gradient
        return f"{lost} PyTorch says: *{error}*"
    if value.requires_grad:
        value.backward()
    if point.grad is None:
        return lost
    step = 1e-5
    with torch.no_grad():
        slope = (function(point + step) - function(point - step)).sum().item() / (2 * step)
    return None if isclose(point.grad.item(), slope, rel_tol=1e-3, abs_tol=1e-6) else lost


def loss_problem(loss) -> str | None:
    """What is wrong with a student's loss for the digits, or None if we find nothing."""
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)

    def loss_with_weight(weight):
        return loss(lambda x: weight * x + 0.1, x, y)

    correct = (((0.5 * x + 0.1 - y) ** 2).sum(dim=1)).mean().item()
    value = loss_with_weight(torch.tensor(0.5, dtype=torch.float64))
    if value is None:
        return "The function should return the loss."
    if value.shape != () or abs(value.item() - correct) > 1e-6:
        return ("Not yet: add up the squared errors of the ten scores of each image, then take the "
                "average over images. The result is a single number.")
    return gradient_problem(loss_with_weight, at=0.5)


def euler_residual_problem(euler_residual, alpha: float, beta: float, delta: float) -> str | None:
    """What is wrong with a student's Euler residual, or None if we find nothing.

    Uses the closed form, so any correct way of writing the residual passes. The closed form
    needs full depreciation; otherwise only the shape is checked.
    """
    k = torch.linspace(0.2, 0.8, 5, dtype=torch.float64).reshape(-1, 1)

    def residual_when_saving(share):
        return euler_residual(lambda k: torch.full_like(k, share), k)

    at_optimum = residual_when_saving(alpha * beta)
    if at_optimum is None:
        return "Fill in `euler_residual` above. The rest of the lab is waiting for it."
    if at_optimum.shape != k.shape:
        return (f"The residual must have one row per value of $k$: expected shape "
                f"{tuple(k.shape)}, got {tuple(at_optimum.shape)}.")
    if delta == 1 and at_optimum.abs().max() > 1e-6:
        return (r"Not yet: at the closed-form solution $k' = \alpha\beta k^\alpha$ the residual "
                f"should be zero, but it is {at_optimum.abs().max().item():.3g}.")
    if delta == 1 and residual_when_saving(0.5).abs().max() < 1e-6:
        return "Not yet: the residual is zero even for a policy that is not optimal."
    return gradient_problem(lambda share: euler_residual(lambda k: share * torch.ones_like(k), k),
                            at=0.5)


def stochastic_residual_problem(euler_residual, alpha: float, beta: float, delta: float,
                                rho: float, sigma: float) -> str | None:
    """What is wrong with a student's Euler residual with random productivity, or None.

    Near the solution, forgetting the shocks hardly changes the residual. So we compare with our own
    calculation for an artificial policy that reacts strongly to productivity.
    """
    z = torch.tensor([[0.8], [0.9], [1.0], [1.1], [1.2]], dtype=torch.float64)
    k = torch.tensor([[4.0], [9.0], [6.0], [3.0], [10.0]], dtype=torch.float64)

    def jumpy(state, constant=1.0):
        return torch.sigmoid(constant + 10 * torch.log(state[:, :1]) - 0.5 * torch.log(state[:, 1:]))

    def choose(z, k):
        available = z * k**alpha + (1 - delta) * k
        k_next = jumpy(torch.cat([z, k], dim=1)) * available
        return available - k_next, k_next

    def correct(nodes, weights):
        c, k_next = choose(z, k)
        z_next = [torch.exp(rho * torch.log(z) + sigma * node) for node in nodes]
        expected = sum(weight * (alpha * z1 * k_next ** (alpha - 1) + 1 - delta)
                       / choose(z1, k_next)[0] for z1, weight in zip(z_next, weights))
        return 1 / (beta * expected * c) - 1

    def same(residual, target):
        """Equal up to the sign, and to which side of the Euler equation we divide by."""
        inverse = 1 / (1 + target) - 1
        return any(torch.allclose(residual, t, rtol=1e-3, atol=1e-4)
                   for t in (target, -target, inverse, -inverse))

    residual = euler_residual(jumpy, z, k)
    if residual is None:
        return "Fill in `euler_residual` above. The rest of the lab is waiting for it."
    if residual.shape != k.shape:
        return (f"The residual must have one row per state: expected shape {tuple(k.shape)}, got "
                f"{tuple(residual.shape)}.")
    x, w = np.polynomial.hermite.hermgauss(5)
    if same(residual, correct(x * np.sqrt(2), w / np.sqrt(np.pi))):
        return gradient_problem(
            lambda constant: euler_residual(lambda state: jumpy(state, constant), z, k), at=1.0)
    if same(residual, correct([0.0], [1.0])):
        return ("Not yet: you use the expected shock. We need the expected value of $R'/c'$, "
                "averaged over all shocks in `nodes`.")
    return (r"Not yet: the values differ from ours. Does productivity tomorrow use $\rho$ and "
            r"$\sigma$? Do you multiply by `weights`, and is the average inside the fraction?")


def olg_residual_problem(euler_residuals, optimal_shares: torch.Tensor) -> str | None:
    """What is wrong with a student's OLG Euler residuals, or None if we find nothing.

    ``optimal_shares`` is the closed form: the share of income saved by each cohort but the last.
    """
    saving_cohorts = len(optimal_shares)
    states = 8
    z = torch.arange(states) % 4
    k = torch.linspace(0.05, 0.3, states * saving_cohorts, dtype=torch.float64
                       ).reshape(states, saving_cohorts)
    optimal_shares = optimal_shares.double()

    def residuals_when_saving(shares):
        return euler_residuals(lambda x: shares.expand(len(x), -1), z, k)

    at_optimum = residuals_when_saving(optimal_shares)
    if at_optimum is None:
        return "Fill in `euler_residuals` above. The rest of the lab is waiting for it."
    if at_optimum.shape != k.shape:
        return (f"We need one row per state and one column per saving cohort: expected shape "
                f"{tuple(k.shape)}, got {tuple(at_optimum.shape)}.")
    if not at_optimum.abs().max() < 1e-4:
        return ("Not yet: at the closed-form solution all residuals should be zero, but the "
                f"largest is {at_optimum.abs().max().item():.3g}.")
    if residuals_when_saving(optimal_shares / 2).abs().max() < 1e-4:
        return "Not yet: the residuals are zero even for a policy that is not optimal."
    return gradient_problem(lambda scale: residuals_when_saving(scale * optimal_shares), at=0.5)


def fischer_burmeister_problem(fischer_burmeister) -> str | None:
    """What is wrong with a student's Fischer-Burmeister function, or None if we find nothing."""
    def value(a, b):
        return fischer_burmeister(torch.tensor([a]), torch.tensor([b]))

    if value(1.0, 1.0) is None:
        return "Fill in `fischer_burmeister` above. The rest of the lab is waiting for it."
    for a, b in [(0.7, 0.0), (0.0, 0.7)]:
        if not value(a, b).abs() < 1e-4:
            return f"Not yet: the function should be zero at $a = {a}$, $b = {b}$."
    for a, b, case in [(0.5, 0.5, "both are positive"), (-0.5, 0.0, "$a$ is negative"),
                       (0.0, -0.5, "$b$ is negative")]:
        if value(a, b).abs() < 1e-4:
            return f"Not yet: the function should not be zero at $a = {a}$, $b = {b}$, where {case}."

    lost_gradient = gradient_problem(lambda a: fischer_burmeister(a, 2 * a), at=0.5)
    if lost_gradient:
        return lost_gradient
    origin = torch.zeros(2, requires_grad=True)
    fischer_burmeister(origin[0], origin[1]).backward()
    if not origin.grad.isfinite().all():
        return ("Almost: the values are right, but the derivative at $a = b = 0$ is not finite, "
                "and training would break. Add a tiny number, like `1e-12`, under the square root.")
    return None


def train_step_problem(train_step) -> str | None:
    """What is wrong with a student's training step, or None if we find nothing.

    Two steps on a tiny regression, compared with gradient descent by hand. The second step shows
    whether old gradients were cleared.
    """
    x = torch.tensor([[0.0], [1.0], [2.0]])
    y = torch.tensor([[1.0], [0.0], [2.0]])
    learning_rate = 0.1
    network = torch.nn.Linear(1, 1)
    with torch.no_grad():
        network.weight.fill_(0.5)
        network.bias.fill_(0.0)
    optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate)

    weight, bias = 0.5, 0.0
    for step in (1, 2):
        error = weight * x + bias - y
        loss = (error**2).mean().item()
        before = weight
        weight -= learning_rate * 2 * (error * x).mean().item()
        bias -= learning_rate * 2 * error.mean().item()

        returned = train_step(network, optimizer, x, y)
        learned = network.weight.item()
        if returned is None:
            if learned == before:
                return "Fill in `train_step` above. The rest of the lab is waiting for it."
            return "Almost: the weights move, but the function should also return the loss."
        returned = torch.as_tensor(returned).item()
        if abs(returned - loss) > 1e-4:
            return (f"Not yet: the mean squared error is {loss:.3f} in our example, but you return "
                    f"{returned:.3f}.")
        if abs(learned - weight) > 1e-4 or abs(network.bias.item() - bias) > 1e-4:
            if learned == before:
                return ("Not yet: the weights do not move. Clear the old gradients first, then "
                        "compute the new ones, then take the step.")
            if step == 2:
                return ("Not yet: the first step is right, the second is not. PyTorch *adds* new "
                        "gradients to the old ones, unless you clear them.")
            return "Not yet: the weights move, but not by one step of gradient descent."
    return None
