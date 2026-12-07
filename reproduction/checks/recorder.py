"""Reproduce the finite equal-count detector pair in the supplement."""
import argparse
from math import exp

import numpy as np
from scipy.optimize import root

from finite_launch import SECTION, stopped_launch


# Log compliance ratio, damping shift, exponent shift, log detector-depth ratio.
FIRST = np.zeros(4)
SECOND = np.array([.026745337701410694, .0004045209100284912,
                   .02510143109762578, .011569047336045161])


def observe(k, shift, method, tolerance, check_history):
    log_compliance, damping, power, log_depth = shift
    depth = 1.15e-12 * exp(log_depth)
    run = stopped_launch(1e-7 * exp(log_compliance), method, tolerance, depth,
                         k=k, power=3+power, damping=.55+damping, trace_detector=check_history)
    if not run.in_flight or run.section_gap <= 0 or abs(run.section_base-SECTION) >= 1e-12:
        raise ArithmeticError("The stop missed the terminal flight")
    if [contact.index for contact in run.contacts] != [0, 1, 2, 3, 4]:
        raise ArithmeticError("Unexpected geometric contact sequence")
    inner, outer = run.contacts[-2:]
    if inner.trimmed is None or outer.trimmed is None:
        raise ArithmeticError("The terminal pair missed the detector")
    if check_history:
        peaks = [contact.peak_depth/depth for contact in run.contacts]
        crossings = [len(contact.detector_times) for contact in run.contacts]
        if crossings != [0, 0, 0, 2, 2] or max(peaks[:-2]) >= .5 or min(peaks[-2:]) <= 1.1:
            raise ArithmeticError("The detector list or its strict margins changed")
        print(f"{method}, k={k:g}, peak/depth={np.round(peaks, 6)}, crossings={crossings}")
    return np.array([inner.base, outer.base, inner.trimmed, outer.trimmed])


def refit():
    target = observe(1, FIRST, "Radau", 3e-9, False)

    def residual(shift):
        return np.log(observe(1.02, shift, "Radau", 3e-9, False)/target)

    origin = residual(FIRST)
    step = 1e-4
    jacobian = np.column_stack([(residual(step*direction)-origin)/step for direction in np.eye(4)])
    fit = root(residual, FIRST, jac=lambda _: jacobian, options={"xtol": 2e-7, "maxfev": 30})
    if np.max(abs(fit.fun)) >= 2e-7 or np.max(abs(fit.x-SECOND)) >= 5e-5:
        raise ArithmeticError(f"Four-reading refit did not reproduce the pair: {fit.message}")
    print(f"Refit from zero shifts: {fit.x}, maximum log residual={max(abs(fit.fun)):.4g}")
    return fit.x


def check(shift):
    records = []
    for method, tolerance in (("Radau", 2e-9), ("BDF", 3e-10)):
        left = observe(1, FIRST, method, tolerance, True)
        right = observe(1.02, shift, method, tolerance, True)
        error = max(abs(right/left-1))
        if error >= 2e-6:
            raise ArithmeticError("Four-reading tolerance exceeded")
        print(f"  first record={left}, maximum relative difference between launches={error:.4g}")
        records.append(np.stack([left, right]))
    disagreement = np.max(abs(records[0]/records[1]-1))
    if disagreement >= 2e-6:
        raise ArithmeticError("Independent ODE formulations disagree")
    print(f"Cross-solver relative difference={disagreement:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="solve for the second launch from zero shifts")
    args = parser.parse_args()
    check(refit() if args.refit else SECOND)
