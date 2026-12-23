"""Small network layers used in the labs."""

import torch
from torch import nn


class LogInput(nn.Module):
    """First layer that feeds the network the logarithm of the state, for example log(k).

    Useful when the state spans a wide range: equal *percentage* differences become equally
    large inputs.
    """

    def forward(self, state):
        return torch.log(state)
