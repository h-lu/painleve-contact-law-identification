"""Exact algebraic checks for the oscillator jets, the contact scales and the clocks.

Run with Python 3 and SymPy. The analytic first-event and limiting-path
arguments are in the paper. This file uses no numerical trajectories.
"""

import sympy as sp


def same(left, right):
    difference = sp.factor(sp.simplify(sp.expand_power_base(left - right)))
    if difference != 0:
        raise AssertionError(difference)


def mechanics():
    angle, gap, omega, speed = sp.symbols("angle gap omega speed", real=True)
    beta, kappa = sp.symbols("beta kappa", real=True)
    angle_star = sp.atan(sp.Rational(4, 3))
    mu = sp.Rational(25, 12)
    s, c = sp.sin(angle), sp.cos(angle)
    mass = sp.Matrix([[1, s], [s, 2]])
    normal, tangent = sp.Matrix([s, 1]), sp.Matrix([c, 0])
    inverse = mass.inv()
    A = (tangent.T * inverse * tangent)[0]
    B = (normal.T * inverse * tangent)[0]
    C = (normal.T * inverse * normal)[0]
    same(C - B**2 / A, sp.Rational(1, 2))
    p, h = C - mu * B, mu * A - B
    angle0 = angle_star + sp.Rational(49, 20) - 7 * beta / 12 - 9 * kappa / 50
    psi = gap - 1 + c
    psi_speed = speed - s * omega
    drag = sp.Rational(25, 108) * (18 - 7 * beta)
    force = sp.Matrix([-(angle - angle0) - s,
                       -kappa * psi - drag * psi_speed - 2 - c * omega**2])
    acceleration = inverse * force
    b = normal.dot(acceleration) + c * omega**2
    a_t = tangent.dot(acceleration) - s * omega**2
    point = {angle: angle_star, gap: 0, omega: -1, speed: 0}
    coords = (angle, gap, omega, speed)

    def at(expression):
        return sp.factor(expression.subs(point))

    def derivative_at(expression, field):
        return sum(at(sp.diff(expression, var)) * at(rate)
                   for var, rate in zip(coords, field))

    a = sp.Rational(175, 408)
    c_free = (126765 + 61425 * beta - 30625 * beta**2
              - (9450 * beta + 8262) * kappa) / 55080
    d_t = (495 - 175 * beta - 54 * kappa) / 180
    free = (omega, speed, acceleration[0], b)
    saturated = (sp.S.Zero, sp.S.Zero, (inverse * (normal - mu * tangent))[0], p)
    for observable in (p, b, omega * c + sp.Rational(3, 5)):
        same(at(observable), 0)
    same(at(sp.diff(p, angle)), a)
    same(at(h), sp.Rational(3, 4))
    same(at(a_t), d_t)
    same(derivative_at(p, free), -a)
    same(derivative_at(b, free), -c_free)
    same(derivative_at(b, saturated), a * beta)
    same(a * at(sp.diff(b, omega)), -sp.Rational(6125, 41616) * beta)


def incoming_metric():
    p, stiffness, dashpot = sp.symbols("p stiffness dashpot", positive=True)
    matrix = sp.Matrix([[0, 1], [-p * stiffness, -p * dashpot]])
    metric = sp.Matrix([[p * stiffness, p * dashpot / 2], [p * dashpot / 2, 1]])
    assert (matrix.T * metric + metric * matrix + p * dashpot * metric).applyfunc(
        sp.expand) == sp.zeros(2)
    graph = sp.Matrix([-dashpot / stiffness**2, 1 / stiffness])
    assert matrix * graph == sp.Matrix([1 / stiffness, 0])
    assert sp.Matrix([[-stiffness, -dashpot]]) * graph == sp.zeros(1, 1)


def signed_flight():
    h, a, ell, c, H, d_t, time = sp.symbols("h a ell c H d_t time", positive=True)
    pi = H - a * time
    slip = d_t * time
    normal = time * (ell * H / 2 + c * time / 3)
    gamma = h * ell - d_t
    energy = normal * slip / h - pi * slip**2 / (2 * h**2)
    constant = d_t * H * gamma / (2 * h**2)
    cubic = c * d_t / (3 * h) + a * d_t**2 / (2 * h**2)
    same(energy, time**2 * (constant + time * cubic))
    same(2 * h * normal - pi * slip, time * (gamma * H + (2 * h * c / 3 + a * d_t) * time))


def clocks():
    n, eps, d, b0, eta, x, scale = sp.symbols("n epsilon d b0 eta x scale", positive=True)
    power = 2 * n - 1
    A, B = n * b0**2 / 2, n * b0 * eta
    depth = b0 * x**n
    same(sp.diff(depth, x) * depth / 2, A * x**power)
    same(eta * sp.diff(depth, x), B * x**(n - 1))
    same(B / sp.sqrt(A * (power + 1)), eta)
    e = eps * d**(-sp.Rational(3, 2))
    H = e**(-1 / n)
    tc = eps**2 * H / d**2
    tb = tc * sp.sqrt(d)
    exponent = -2 + 3 / (2 * n)
    same(tc, eps**(2 - 1 / n) * d**exponent)
    same(tc * H**(2 * n - 1), d)
    same(tb * H**(2 * n - 1), d**sp.Rational(3, 2))
    same(3 / (exponent + 2) - 1, power)
    same(2 - 1 / n, 2 * power / (power + 1))
    same(B * scale**power / sp.sqrt(A * scale**(2 * power) * (power + 1)), eta)
    same((scale**2 * x)**power / x**power, scale**(2 * power))
    same(scale * (scale**2 * x)**(n - 1) / x**(n - 1), scale**power)
    q = sp.Rational
    same(1 - q(3, 2) * q(3, 8), q(7, 16))
    same(q(3, 4) * q(3, 8), q(9, 32))
    same(q(1, 2) - q(3, 8), q(1, 8))
    same(1 - q(3, 2) * q(9, 32), q(37, 64))


def general_lagrangian_and_cascade():
    """Check damping at jam and the two clock cancellations."""
    # 1. General Schur-complement and Case-III jam algebraic identities
    A, B, C, mu, sigma_G = sp.symbols("A B C mu sigma_G", positive=True)
    # From m(G) = C - mu*B = 0 and sigma_G = C - B^2/A:
    sub_jam = {C: B**2 / A + sigma_G, mu: (B**2 / A + sigma_G) / B}
    h_G = mu * A - B
    same(h_G.subs(sub_jam), (A / B) * sigma_G)
    same((B / (mu * A)).subs(sub_jam), (1 - sigma_G / C).subs(sub_jam))

    # 2. General (kappa_e, kappa_v) calibrated-depth cancellation & exponent derivatives
    p, kappa_e, kappa_v, L, logb0, logd, logD, log_iota = sp.symbols(
        "p kappa_e kappa_v L logb0 logd logD log_iota", real=True
    )
    t = 2 / (p + 1)
    gamma_t = 2 * p / (p + 1)
    gamma_d = -kappa_v + kappa_e / (p + 1)
    log_delta = t * (log_iota - logb0 - p * L + (kappa_e / 2) * logd)
    log_outer_pref = -gamma_t * L - t * logb0 + gamma_d * logD
    Psi_pref = sp.simplify(log_outer_pref - log_delta + kappa_v * logD)
    expected_Psi = (kappa_e * (logD - logd) - 2 * log_iota) / (p + 1)
    same(Psi_pref, expected_Psi)
    same(sp.diff(Psi_pref, p), (-kappa_e * (logD - logd) + 2 * log_iota) / (p + 1)**2)
    same(sp.diff(gamma_d * (logd - logD), p), kappa_e * (logD - logd) / (p + 1)**2)
    # General phase-amplitude compatibility identity at common index
    A_in, chi1, chi2, logb1, logb2, p1, p2, L1 = sp.symbols(
        "A_in chi1 chi2 logb1 logb2 p1 p2 L1", real=True
    )
    g1, g2 = 2 * p1 / (p1 + 1), 2 * p2 / (p2 + 1)
    L2 = L1 + (chi1 - chi2) / A_in
    B1, B2 = chi1 / A_in - logb1 / p1, chi2 / A_in - logb2 / p2
    same((-g2 * L2 - (2 / (p2 + 1)) * logb2) - (-g1 * L1 - (2 / (p1 + 1)) * logb1),
         -(g2 - g1) * (L1 + logb1 / p1) + g2 * (B2 - B1))


if __name__ == "__main__":
    mechanics()
    incoming_metric()
    signed_flight()
    clocks()
    general_lagrangian_and_cascade()
    print("Jam coefficients, incoming metric, signed impulse, time scales and clock identities verified.")
