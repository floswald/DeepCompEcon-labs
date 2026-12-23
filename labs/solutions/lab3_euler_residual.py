def euler_residual(network, k):
    c, k_next = policy(network, k)
    c_next, _ = policy(network, k_next)
    R_next = alpha * k_next ** (alpha - 1) + 1 - delta
    return c_next / (beta * R_next * c) - 1
