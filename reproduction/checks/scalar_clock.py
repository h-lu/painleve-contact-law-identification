"""Scalar energy solutions and physical-time quadratures at high precision."""

import mpmath as mp


def crossing(function, left, right):
    f_left = function(left)
    if f_left == 0:
        return left
    if function(right) == 0:
        return right
    assert f_left * function(right) < 0
    for _ in range(mp.mp.prec + 4):
        middle = (left + right) / 2
        f_middle = function(middle)
        if f_middle == 0 or middle == left or middle == right:
            return middle
        if f_left * f_middle < 0:
            right = middle
        else:
            left, f_left = middle, f_middle
    return (left + right) / 2


class FrozenRows:
    def __init__(self, w, *, damping=None, inlet=None):
        self.w = w
        eta = mp.mpf("0.55") if damping is None else mp.mpf(damping)
        beta = mp.mpf(7) / 3
        self.Q = (126765 + 61425 * beta - 30625 * beta**2) / (3 * 55080)
        a = mp.mpf(175) / 408
        h = mp.mpf(3) / 4
        slip = mp.mpf(13) / 27
        if inlet is not None:
            h, slip, self.Q = (mp.mpf(value) for value in inlet)
        trace = a * eta * mp.sqrt(w)
        gap = mp.sqrt(trace**2 + 2*a)
        lo, hi = (trace-gap)/2, (trace+gap)/2

        def compress(t):
            return self.Q * mp.exp(lo*t) * mp.expm1(gap*t) / gap

        def compress_slope(t):
            return self.Q * (hi*mp.exp(hi*t) - lo*mp.exp(lo*t)) / gap

        self.compress = compress
        arrest_slope = self.Q + a * slip / h
        self.arrest = crossing(lambda t: compress_slope(t)-arrest_slope,
                               mp.mpf(0), mp.mpf(8))
        self.wa = compress(self.arrest)
        decay, frequency = eta/4, mp.sqrt(4-eta**2)/4
        sine = (mp.sqrt(w)*arrest_slope + decay*self.wa) / frequency

        def rebound(t):
            return mp.exp(-decay*t) * (self.wa*mp.cos(frequency*t)
                                       + sine*mp.sin(frequency*t))

        def rebound_slope(t):
            oscillation = -self.wa*mp.sin(frequency*t) + sine*mp.cos(frequency*t)
            return frequency*mp.exp(-decay*t)*oscillation - decay*rebound(t)

        self.rebound = rebound
        self.release = crossing(lambda t: rebound(t)/2 + eta*rebound_slope(t),
                                mp.mpf(0), mp.pi/frequency)
        self.turn = crossing(rebound_slope, mp.mpf(0), self.release)
        self.peak = rebound(self.turn)
        self.wl = rebound(self.release)
        self.exit_speed = -rebound_slope(self.release)

    def duration(self, p, t):
        n = (1+p)/2
        exponent = 1/n - 1
        zero = mp.mpf(0)
        c_time = zero
        b_start = zero
        if t == 0:
            def regularized(u):
                if u == 0:
                    return self.arrest**(1/n) * self.Q**exponent
                tau = self.arrest * u**n
                return self.compress(tau)**exponent * self.arrest * u**(n-1)
            c_time = mp.quad(regularized, [0, 1])
        elif t < self.wa:
            start = crossing(lambda s: self.compress(s)-t, zero, self.arrest)
            c_time = mp.quad(lambda s: self.compress(s)**exponent/n,
                             [start, self.arrest])
        elif t < self.peak:
            b_start = crossing(lambda s: self.rebound(s)-t, zero, self.turn)
        else:
            return zero

        b_end = self.release
        bridge = zero
        if t > self.wl:
            b_end = crossing(lambda s: self.rebound(s)-t, self.turn, self.release)
        else:
            bridge = (self.wl**(1/n)-t**(1/n))/self.exit_speed
        b_time = mp.quad(lambda s: self.rebound(s)**exponent/n, [b_start, b_end])
        return c_time + mp.sqrt(self.w)*(b_time+bridge)
