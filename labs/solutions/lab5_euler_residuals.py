def euler_residuals(network, z, k):
    c, k_next, _ = policy(network, z, k)
    expected = 0
    for shock in range(shocks):
        z_next = torch.full_like(z, shock)
        c_next, _, R_next = policy(network, z_next, k_next)
        expected = expected + R_next / c_next[:, 1:] / shocks
    return 1 / (beta * c[:, :-1] * expected) - 1
