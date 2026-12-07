"""Matrix-exponential quadrature on a recurrent graph inlet."""

from math import pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import brentq


class FrozenContact:
    """The two linear energy rows and the opening bridge at a recurrent inlet."""

    def __init__(self, w, eta, *, inlet=None, sigma_st=0.5):
        self.w = w
        self.sigma_st = sigma_st
        beta = 7/3
        mobility = -175/408
        h, slip = 3/4, 13/27
        c = (126765+61425*beta-30625*beta**2)/55080
        approach = c/3
        if inlet is not None:
            if len(inlet) == 4:
                mobility, h, slip, approach = inlet
            else:
                h, slip, approach = inlet
        initial = np.array([0., -approach])
        C = np.array([[0., -1.], [mobility/2, -mobility*eta*sqrt(w)]])
        self.compress = lambda t: expm(t*C) @ initial
        arrest_velocity = initial[1]+mobility*slip/h
        self.arrest = brentq(lambda t: self.compress(t)[1]-arrest_velocity, 0, 8)
        energy, vc = self.compress(self.arrest)
        self.arrest_energy = energy
        inherited = np.array([energy, sqrt(w)*vc])
        R = np.array([[0., -1.], [sigma_st/2, -sigma_st*eta]])
        self.rebound = lambda t: expm(t*R) @ inherited

        def release_test(t):
            energy, velocity = self.rebound(t)
            return energy/2-eta*velocity

        period_bound = 2*pi/sqrt(0.5*sigma_st*(4-2*sigma_st*eta**2))
        self.release = brentq(release_test, 0, period_bound)
        self.release_energy, self.opening_speed = self.rebound(self.release)
        self.turn = brentq(lambda t: self.rebound(t)[1], 0, self.release)
        self.peak = self.rebound(self.turn)[0]

    def duration(self, power, threshold):
        """Integrate M_w including any portion of the force-free bridge."""
        n = (1+power)/2
        if threshold >= self.peak:
            return 0.

        def crossing(row, start, end):
            return brentq(lambda t: row(t)[0]-threshold, start, end)

        def segment(row, start, end):
            return quad(lambda t: row(t)[0]**(1/n-1)/n, start, end,
                        epsabs=1e-12, epsrel=2e-11)[0]

        compression_time = 0.
        rebound_start = 0.
        if threshold < self.arrest_energy:
            start = crossing(self.compress, 0, self.arrest)
            compression_time = segment(self.compress, start, self.arrest)
        else:
            rebound_start = crossing(self.rebound, 0, self.turn)
        rebound_end = self.release
        bridge_time = 0.
        if threshold > self.release_energy:
            rebound_end = crossing(self.rebound, self.turn, self.release)
        else:
            bridge_time = (self.release_energy**(1/n)-threshold**(1/n))/self.opening_speed
        active_time = segment(self.rebound, rebound_start, rebound_end)
        return compression_time+sqrt(self.w)*(active_time+bridge_time)
