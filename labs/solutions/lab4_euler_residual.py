def euler_residual(network, z, k):
    c, k_next = policy(network, z, k)
    expected = 0
    for node, weight in zip(nodes, weights):
        z_next = torch.exp(rho * torch.log(z) + sigma * node)
        c_next, _ = policy(network, z_next, k_next)
        R_next = alpha * z_next * k_next ** (alpha - 1) + 1 - delta
        expected = expected + weight * R_next / c_next
    return 1 / (beta * expected * c) - 1
