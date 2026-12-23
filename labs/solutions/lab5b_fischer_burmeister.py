def fischer_burmeister(a, b):
    return a + b - torch.sqrt(a**2 + b**2 + 1e-12)
