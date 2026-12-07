"""Finite-compliance diagnostic for the four-dimensional belt oscillator.

Integrate force-bearing contact and exact free flight in alternating charts.
All events use the signed gap, including the force-free part of a penetrated
excursion. The fixed preparation is shared by all launches.
"""

from dataclasses import dataclass
from math import acos, cos, sin, sqrt, tanh

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


MU = 25 / 12
BETA = 7 / 3
PHI_STAR = acos(3 / 5)
PHI_0 = PHI_STAR + 49 / 20 - 7 * BETA / 12
C_PSI = 25 / 108 * (18 - 7 * BETA)
A = 175 / 408
C = (126765 + 61425 * BETA - 30625 * BETA**2) / 55080
ELL = C / (A * (BETA - 1))
MOBILITY_AT_LAUNCH = .012
SECTION = .05


def mobility(phi):
    c, s = cos(phi), sin(phi)
    return (1 - MU * s * c) / (1 + c*c)


def free_rows(phi, omega, speed):
    c, s = cos(phi), sin(phi)
    # kappa=0.  psi_dot = v - sin(phi)*omega.
    f1 = -(phi - PHI_0) - s
    f2 = -C_PSI * (speed - s*omega) - 2 - c*omega**2
    det = 1 + c*c
    angular = (2*f1 - s*f2) / det
    normal = c*omega**2 + (s*f1 + c*c*f2) / det
    return angular, normal


def initial_state():
    phi = brentq(lambda u: mobility(u) - MOBILITY_AT_LAUNCH,
                 PHI_STAR, PHI_STAR + .08, xtol=1e-15)
    omega = brentq(lambda u: free_rows(phi, u, 0)[1] + ELL*MOBILITY_AT_LAUNCH,
                   -1.2, -.8, xtol=1e-15)
    assert omega*cos(phi) + .6 > sqrt(1e-5)
    return np.array([phi, omega, 0., 0.])


@dataclass
class Excursion:
    index: int
    base: float
    time: float
    slip: float
    approach: float
    trimmed: float | None
    peak_depth: float | None = None
    detector_times: tuple = ()


@dataclass
class StoppedLaunch:
    contacts: list[Excursion]
    section_gap: float
    section_base: float
    in_flight: bool


def stopped_launch(epsilon, method, rtol, depth=0., *, k=1., power=3., damping=.55, trace_detector=False):
    """Integrate the prescribed preparation with one detuning and one common detector."""
    n = (power + 1) / 2
    elastic = n / 2                   # the homogeneous amplitude b0 is one
    dashpot = n * damping
    detuning = k * sqrt(epsilon)
    state = initial_state()  # (phi, omega, physical gap, normal speed)
    physical_time, in_contact, index = 0., True, 0
    completed = []
    for _ in range(40):
        phi, omega, gap, speed = state
        base = -mobility(phi) / A
        # Contact clock is t/epsilon; free flight uses physical time.
        time_unit = epsilon if in_contact else 1.
        gap_unit = epsilon**2 if in_contact else 1.
        speed_unit = epsilon if in_contact else 1.
        initial = [phi-PHI_STAR, omega+1, gap/gap_unit, speed/speed_unit]

        def field(t, u):
            angle, velocity = PHI_STAR + u[0], u[1] - 1
            v = speed_unit*u[3]
            c, s = cos(angle), sin(angle)
            force = 0.
            profile = tanh((velocity*c + .6 - detuning) / epsilon)
            if in_contact and u[2] < 0:
                x = -u[2]
                force = max(0., elastic*x**power - dashpot*x**(n-1)*u[3])
            if method == "BDF":
                # Check the projected rows independently against the original mass matrix.
                f1 = -(angle-PHI_0) - s + (s-MU*c*profile)*force
                f2 = -C_PSI*(v-s*velocity) - 2 - c*velocity**2 + force
                angular, vertical = np.linalg.solve([[1.,s],[s,2.]], [f1,f2])
                normal = vertical + s*angular + c*velocity**2
            else:
                angular, normal = free_rows(angle, velocity, v)
                det = 1 + c*c
                angular += (s - 2*MU*c*profile) / det * force
                normal += (1 - MU*s*c*profile) / det * force
            return (time_unit*velocity, time_unit*angular,
                    time_unit*v/gap_unit, time_unit*normal/speed_unit)

        def surface(t, u):
            return u[2]

        def section(t, u):
            return -mobility(PHI_STAR + u[0])/A - SECTION

        surface.terminal = section.terminal = True
        surface.direction = 1 if in_contact else -1
        section.direction = 1
        atol = np.array([1e-3, 1e-3, .01, .01])*rtol if in_contact else (
            np.array([1e-3, 1e-3, 1e-8, 1e-6])*rtol)
        events = [surface, section]
        if in_contact and depth > 0:
            def detector(t, u):
                return u[2] + depth/gap_unit
            events.append(detector)
        if in_contact and trace_detector:
            def turn(t, u):
                return u[3]
            turn.direction = 1
            events.append(turn)
        trajectory = solve_ivp(field, [0., (.3-physical_time)/time_unit],
                               initial, events=events, method=method,
                               rtol=rtol, atol=atol, max_step=60. if in_contact else .001)
        if not trajectory.success or trajectory.status != 1:
            raise ArithmeticError(trajectory.message)
        elapsed = time_unit*trajectory.t[-1]
        if elapsed <= 0:
            raise ArithmeticError("Unresolved surface event")
        physical_time += elapsed
        if trajectory.t_events[1].size:
            at_section = trajectory.y_events[1][0]
            section_base = -mobility(PHI_STAR + at_section[0])/A
            return StoppedLaunch(completed, gap_unit*at_section[2], section_base, not in_contact)
        u = trajectory.y_events[0][0]
        speed = speed_unit*u[3]
        if (speed > 0) != in_contact:
            raise ArithmeticError("Wrong direction at the surface")
        state = np.array([PHI_STAR+u[0], u[1]-1, 0., speed])
        if in_contact:
            peak_depth = None
            detector_times = ()
            if trace_detector:
                peak_depth = max([0., -gap, -gap_unit*u[2]] +
                                 [-gap_unit*turn[2] for turn in trajectory.y_events[-1]])
            trimmed = elapsed if depth == 0 else None
            if depth > 0:
                hits = trajectory.t_events[2]
                detector_times = tuple(physical_time - elapsed + time_unit*h for h in hits)
                if len(hits) % 2:
                    raise ArithmeticError("A completed excursion has an unpaired detector crossing")
                if len(hits):
                    # All simulated excursions start at the surface, outside the positive depth.
                    speeds_at_level = trajectory.y_events[2][:,3]
                    if np.any(speeds_at_level[0::2] >= 0) or np.any(speeds_at_level[1::2] <= 0):
                        raise ArithmeticError("Nontransverse or out-of-order detector event")
                    trimmed = time_unit*sum(hits[1::2]-hits[0::2])
            inlet_slip = (omega*cos(phi) + .6 - detuning)/base
            inlet_approach = -speed_unit*initial[3]/base**2
            completed.append(Excursion(index, base, elapsed, inlet_slip, inlet_approach,
                                       trimmed, peak_depth, detector_times))
        else:
            index += 1
        in_contact = not in_contact
    raise ArithmeticError("Section not reached within the contact budget")


def integrate(epsilon, method, rtol, depth=0.):
    """Completed contacts for the single-path diagnostic."""
    return stopped_launch(epsilon, method, rtol, depth).contacts


def measured_pair(epsilon, depth=0.):
    """Last two completed recurrent contacts from two independent full ODE fields."""
    runs = [integrate(epsilon, method, tol, depth)
            for method, tol in (("Radau", 2e-9), ("BDF", 3e-10))]
    radau, bdf = [[contact for contact in run if contact.index >= 2] for run in runs]
    if [c.index for c in radau] != [c.index for c in bdf] or len(radau) < 2:
        raise ArithmeticError("Solvers disagree on the recurrent events")
    differences = []
    for left, right in zip(radau[-2:], bdf[-2:]):
        if left.trimmed is None or right.trimmed is None:
            raise ArithmeticError("Detector did not resolve both terminal contacts")
        differences.extend((abs(left.base/right.base-1), abs(left.time/right.time-1),
                            abs(left.trimmed/right.trimmed-1)))
    disagreement = max(differences)
    if disagreement > 1e-6:
        raise ArithmeticError("Terminal readings disagree beyond the diagnostic tolerance")
    return radau[-2], radau[-1], len(radau), disagreement
