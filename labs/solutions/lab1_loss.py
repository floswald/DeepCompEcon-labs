def loss(network, x, y):
    errors = network(x) - y
    return (errors**2).sum(dim=1).mean()
