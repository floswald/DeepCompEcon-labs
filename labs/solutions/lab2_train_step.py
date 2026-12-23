def train_step(network, optimizer, x, y):
    loss = ((network(x) - y) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
