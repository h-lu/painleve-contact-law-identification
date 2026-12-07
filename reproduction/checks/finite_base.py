"""Numerical evaluation of the two-contact reference return and finite-base clock.

The graph is approximated by shooting a finite chain of tuned returns from
smaller bases. The geometric fit uses two positions and their durations.
The calibrated fit uses the two trimmed durations and their common depth
at the observed bases. All dynamics use the stated, fixed oscillator.
"""

from functools import lru_cache
from math import cos, exp, log, sin, sqrt

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

from finite_launch import A, BETA, C, C_PSI, MU, measured_pair
from scalar_clock import FrozenRows
from frozen import FrozenContact


COS_STAR, SIN_STAR = .6, .8
F1_STAR = 49/20 - 7*BETA/12 - SIN_STAR
SLIP_JET = 13/27
POWER_BOX = (1.25, 4.)
DAMPING_BOX = (.1, 1.5)


def geometry(offset):
    """Return local angle and mobility without subtracting nearby trigonometric values."""
    rotation = -2*sin(offset/2)**2
    ds = SIN_STAR*rotation + COS_STAR*sin(offset)
    dc = COS_STAR*rotation - SIN_STAR*sin(offset)
    c, s = COS_STAR + dc, SIN_STAR + ds
    mobility = -MU*(SIN_STAR*dc + COS_STAR*ds + ds*dc)/(1+c*c)
    return c, s, dc, ds, -mobility/A


def angle_at(base):
    multiplier = brentq(lambda t: geometry(base*t)[4]/base-1, -2., -.5)
    return base*multiplier


def reference_flight(base, speed):
    """Exact free equations in flight units base**(3/4), with the jam jet subtracted."""
    unit = base**.75
    offset = angle_at(base)
    c0, _, dc0, _, _ = geometry(offset)
    start = [offset/unit, dc0/(c0*unit), 0., speed]

    def rhs(t, state):
        scaled_angle, scaled_omega, _, scaled_v = state
        angle, dw, v = unit*scaled_angle, unit*scaled_omega, unit**2*scaled_v
        c, s, dc, ds, _ = geometry(angle)
        omega = dw-1
        det = 1+c*c
        f1 = F1_STAR - angle - ds
        f2 = -C_PSI*(v-s*omega) - 2 - c*omega**2
        angular = (2*f1-s*f2)/det
        # b(0,-1,0)=0 is cancelled analytically before division by unit.
        numerator = (dc + c*(dw*dw-2*dw)
                     + ds*F1_STAR - s*(angle+ds)
                     - (c+COS_STAR)*dc*(C_PSI*SIN_STAR+2)
                     - c*c*C_PSI*(v+ds-s*dw))
        return omega, angular, scaled_v, numerator/(det*unit)

    def closing(t, state):
        return state[2]

    closing.terminal = True
    closing.direction = -1
    sol = solve_ivp(rhs, [0., 4.], start, method="DOP853", events=closing,
                    rtol=3e-11, atol=2e-13, max_step=.45)
    if not sol.success or not len(sol.t_events[0]):
        raise ArithmeticError("Tuned flight did not return to the surface")
    angle, omega_shift, _, scaled_v = sol.y_events[0][0]
    c, _, dc, _, next_base = geometry(unit*angle)
    next_slip = (c*unit*omega_shift-dc)/next_base
    next_approach = -unit**2*scaled_v/next_base**2
    if min(next_base-base, next_slip, next_approach) <= 0:
        raise ArithmeticError("Invalid reference return")
    return next_base, next_slip, next_approach


def rows(base, damping, slip, approach):
    c, s, _, _, _ = geometry(angle_at(base))
    h = (2*MU*c*c - s*c)/(1+c*c)
    return FrozenContact(base, damping, inlet=(h, slip, approach))


@lru_cache(maxsize=1024)
def graph(base, damping, steps):
    """Shoot to this base; return its two inlet coefficients and next base."""
    zero = FrozenContact(0., damping)
    K = sqrt(6*zero.opening_speed/C)
    reference_log = log(K**4/base)

    def chain(phase_offset):
        w = K**4 * exp(-(reference_log + phase_offset)/(.75**steps))
        slip, approach = SLIP_JET, C/3  # bounded zero-fibre start, increasingly remote
        for _ in range(steps):
            contact = rows(w, damping, slip, approach)
            w, slip, approach = reference_flight(w, contact.opening_speed)
        return w, slip, approach

    delta = brentq(lambda x: log(chain(x)[0]/base), -1., 1., xtol=2e-12)
    w, slip, approach = chain(delta)
    if abs(w/base-1) > 2e-10:
        raise ArithmeticError("Reference graph endpoint missed target")
    contact = rows(base, damping, slip, approach)
    successor = reference_flight(base, contact.opening_speed)[0]
    return slip, approach, successor


def projected_root(fun, interval):
    lo, hi = interval
    a, b = fun(lo), fun(hi)
    if a*b > 0:
        return (lo if abs(a) < abs(b) else hi), True
    return brentq(fun, lo, hi, xtol=2e-10), False


def clock_fit(inner, outer, damping, steps):
    d, D = inner.base, outer.base
    clock_d = rows(d, damping, *graph(d, damping, steps)[:2])
    clock_D = rows(D, damping, *graph(D, damping, steps)[:2])
    def residual(p):
        reference = (-2+3/(p+1))*log(D/d) + log(clock_D.duration(p,0.)/clock_d.duration(p,0.))
        return reference-log(outer.time/inner.time)
    return projected_root(residual, POWER_BOX)


def position_fit(d, D, steps):
    return projected_root(lambda eta: graph(d, eta, steps)[2]/d**.75 - D/d**.75,
                          DAMPING_BOX)


def fit_record(inner, outer, steps):
    """Fit the two positions first, then the ratio of geometric durations."""
    damping, clipped_eta = position_fit(inner.base, outer.base, steps)
    power, clipped_power = clock_fit(inner, outer, damping, steps)
    return damping, power, clipped_eta or clipped_power


def calibrated_fit(d, D, time_d, time_D, depth, steps):
    """Fit the two reference clocks at a supplied positive depth."""
    damping, _ = position_fit(d, D, steps)
    inner = rows(d, damping, *graph(d, damping, steps)[:2])
    outer = rows(D, damping, *graph(D, damping, steps)[:2])
    log_base_ratio = log(D/d)
    transfer = (d/D)**1.5
    observed_ratio = time_d/time_D
    observed_clock = log(time_D/depth) + 2*log(D)

    def residuals(trial):
        p, log_fraction = trial
        log_level = log(inner.peak) + log_fraction
        level = exp(log_level)
        outer_factor = outer.duration(p, transfer*level)
        ratio = (d/D)**(-2+3/(p+1))*inner.duration(p, level)/outer_factor
        clock = (3*log_base_ratio-2*log_level)/(p+1) + log(outer_factor)
        return ratio - observed_ratio, clock - observed_clock

    fit = least_squares(residuals, [sum(POWER_BOX)/2, log(.5)],
                        bounds=([POWER_BOX[0], -np.inf], [POWER_BOX[1], 0.]),
                        gtol=1e-12, ftol=1e-12, xtol=1e-12)
    error = max(abs(fit.fun))
    if not fit.success or any(fit.active_mask) or error > 1e-9:
        raise ArithmeticError("Calibrated reference clocks missed an interior fit")
    p, log_fraction = fit.x
    return p, exp(log_fraction), error


def scalar_contact(base, damping):
    """Use the closed-form energy profiles at the fitted eight-return graph inlet."""
    slip, approach, _ = graph(base, damping, 8)
    c, s, _, _, _ = geometry(angle_at(base))
    h = (2*MU*c*c - s*c)/(1+c*c)
    return FrozenRows(mp.mpf(base), damping=damping, inlet=(h, slip, approach))


def check_calibrated_clocks(inner, outer, depth, damping, power, peak_fraction):
    """Evaluate both positive-depth equations independently at the fitted point."""
    with mp.workdps(45):
        ci = scalar_contact(inner.base, damping)
        co = scalar_contact(outer.base, damping)
        d, D = mp.mpf(inner.base), mp.mpf(outer.base)
        p = mp.mpf(power)
        level = mp.mpf(peak_fraction)*ci.peak
        outer_level = (d/D)**mp.mpf("1.5")*level
        if not (0 < level < ci.peak and 0 < outer_level < co.peak):
            raise ArithmeticError("Calibrated levels missed a scalar contact")
        inner_factor = ci.duration(p, level)
        outer_factor = co.duration(p, outer_level)
        observed_ratio = mp.mpf(inner.trimmed)/outer.trimmed
        observed_clock = mp.log(mp.mpf(outer.trimmed)/depth) + 2*mp.log(D)
        ratio_error = abs((d/D)**(-2+3/(p+1))*inner_factor/outer_factor - observed_ratio)
        clock_error = abs((3*mp.log(D/d)-2*mp.log(level))/(p+1)
                          + mp.log(outer_factor) - observed_clock)
        tolerance = mp.mpf("1e-9")
        if not (ratio_error < tolerance and clock_error < tolerance):
            raise ArithmeticError("Independent quadrature disagreed with the calibrated clocks")
        print(f"  scalar_ratio_abs_residual={mp.nstr(ratio_error, 8)} "
              f"scalar_outer_log_abs_residual={mp.nstr(clock_error, 8)} (45 decimal digits)")



def diagnostic():
    depth = 3e-13
    inner, outer, count, disagreement = measured_pair(1e-7, depth)
    if (inner.index, outer.index, count) != (3, 4, 3):
        raise ArithmeticError("Unexpected terminal contacts")
    geometric = [fit_record(inner, outer, steps) for steps in (6, 8)]
    calibrated = [calibrated_fit(inner.base, outer.base, inner.trimmed, outer.trimmed, depth, steps)
                  for steps in (6, 8)]
    for coarse, fine in (geometric, calibrated):
        if max(abs(a-b) for a, b in zip(coarse[:2], fine[:2])) > 2e-6:
            raise ArithmeticError("The reference graph fits changed under refinement")
    damping, power, projected = geometric[-1]
    fitted_power, fraction, _ = calibrated[-1]
    if projected or abs(power-2.924301) > 2e-5 or abs(fitted_power-2.955102) > 2e-5:
        raise ArithmeticError("The finite-base exponent fits disagree with the reported example")
    if not np.allclose([inner.base, outer.base, inner.time, outer.time, inner.trimmed, outer.trimmed],
                       [.01311818, .03722683, 1.464294e-8, 4.049215e-9, 1.126981e-8, 3.653247e-9],
                       rtol=2e-6, atol=0):
        raise ArithmeticError("The finite-base readings disagree with the reported example")
    print(f"contacts {inner.index},{outer.index} at {inner.base:.9g}, {outer.base:.9g}")
    print(f"geometric durations {inner.time:.9g}, {outer.time:.9g}; fitted p={power:.8f}")
    print(f"trimmed durations {inner.trimmed:.9g}, {outer.trimmed:.9g}; fitted p={fitted_power:.8f}")
    print(f"fitted damping={damping:.8f}; Radau/BDF relative difference={disagreement:.3g}")
    check_calibrated_clocks(inner, outer, depth, damping, fitted_power, fraction)


if __name__ == "__main__":
    diagnostic()
