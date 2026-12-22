"""Forearm-roll smoothing shared by the batch solve and the online engine (RT-05).

Modes
-----
``fixed``    First-order causal low-pass at ``cutoff_hz`` (default 3 Hz); this is
             the unchanged Phase 9 baseline.
``one_euro`` One-Euro adaptive low-pass (Casiez et al. 2012): the cutoff rises
             with the smoothed angular rate so slow motion is heavily smoothed
             while fast flips are followed with little lag.

Both filters work on wrapped, neutral-relative deltas in degrees and receive the
frame time step (clamped here to ``MAX_DT`` = 1/30 s, matching the legacy
filter).  Missing observations (``None`` / NaN) hold the last value and leave
the state untouched, so the existing hand-loss and elbow-flexion holds work for
either mode.
"""

from __future__ import annotations

import numpy as np

ROLL_FILTER_MODES = ("fixed", "one_euro")
MAX_DT = 1. / 30.
ONE_EURO_DEFAULTS = {
    "min_cutoff_hz": 1.5,
    "beta": 0.15,
    "d_cutoff_hz": 1.0,
    "max_cutoff_hz": 12.0,
}


def wrap_deg(angle):
    """Wrap an angle (or array) in degrees to [-180, 180)."""
    return (np.asarray(angle, dtype=float) + 180.) % 360. - 180.


class RollFilter:
    """Stateful single-channel forearm-roll filter (degrees)."""

    def __init__(self, mode="fixed", *, cutoff_hz=3.0, min_cutoff_hz=1.5, beta=0.15,
                 d_cutoff_hz=1.0, max_cutoff_hz=12.0):
        if mode not in ROLL_FILTER_MODES:
            raise ValueError(f"Unknown roll filter mode: {mode!r} ({', '.join(ROLL_FILTER_MODES)})")
        self.mode = mode
        self.cutoff_hz = float(cutoff_hz)
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self.max_cutoff_hz = None if max_cutoff_hz is None else float(max_cutoff_hz)
        if self.cutoff_hz <= 0.:
            raise ValueError("cutoff_hz must be positive")
        if self.min_cutoff_hz <= 0.:
            raise ValueError("min_cutoff_hz must be positive")
        if self.beta < 0.:
            raise ValueError("beta must be nonnegative")
        if self.d_cutoff_hz <= 0.:
            raise ValueError("d_cutoff_hz must be positive")
        if self.max_cutoff_hz is not None and self.max_cutoff_hz < self.min_cutoff_hz:
            raise ValueError("max_cutoff_hz must be >= min_cutoff_hz")
        self.value = 0.0
        self._rate = 0.0

    def reset(self):
        self.value = 0.0
        self._rate = 0.0

    def describe(self):
        if self.mode == "fixed":
            return {"mode": "fixed", "cutoff_hz": self.cutoff_hz}
        return {"mode": "one_euro", "min_cutoff_hz": self.min_cutoff_hz, "beta": self.beta,
                "d_cutoff_hz": self.d_cutoff_hz, "max_cutoff_hz": self.max_cutoff_hz}

    def step(self, target, dt):
        """Filter one target delta (deg); returns the smoothed value (deg)."""
        if target is None or not np.isfinite(target):
            return self.value
        target = float(wrap_deg(target))
        dt_filter = 0. if dt is None else min(float(dt), MAX_DT)
        if dt_filter <= 0.:
            self.value = target
            self._rate = 0.0
            return self.value
        if self.mode == "fixed":
            alpha = 1. - np.exp(-2. * np.pi * self.cutoff_hz * dt_filter)
            self.value += alpha * float(wrap_deg(target - self.value))
            return self.value
        rate = float(wrap_deg(target - self.value)) / dt_filter
        alpha_d = 1. / (1. + 1. / (2. * np.pi * self.d_cutoff_hz) / dt_filter)
        self._rate = alpha_d * rate + (1. - alpha_d) * self._rate
        cutoff = self.min_cutoff_hz + self.beta * abs(self._rate)
        if self.max_cutoff_hz is not None:
            cutoff = min(cutoff, self.max_cutoff_hz)
        tau = 1. / (2. * np.pi * cutoff)
        alpha = 1. / (1. + tau / dt_filter)
        self.value += alpha * float(wrap_deg(target - self.value))
        return self.value


def filter_series(target, t, *, mode="fixed", **kwargs):
    """Batch wrapper around ``RollFilter`` over a timestamp series."""
    target = np.asarray(target, dtype=float)
    t = np.asarray(t, dtype=float)
    filt = RollFilter(mode, **kwargs)
    out = np.zeros(len(t))
    for i in range(len(t)):
        dt = 0. if i == 0 else float(t[i] - t[i - 1])
        out[i] = filt.step(target[i], dt)
    return out


def add_roll_filter_arguments(parser, default_mode="fixed"):
    """Register the shared CLI switches for the roll filter mode and parameters."""
    parser.add_argument("--roll-filter", choices=ROLL_FILTER_MODES, default=default_mode,
                        help="J5 forearm-roll filter: fixed 3 Hz low-pass (default) or one_euro")
    defaults = ONE_EURO_DEFAULTS
    parser.add_argument("--roll-min-cutoff-hz", type=float, default=defaults["min_cutoff_hz"])
    parser.add_argument("--roll-beta", type=float, default=defaults["beta"])
    parser.add_argument("--roll-d-cutoff-hz", type=float, default=defaults["d_cutoff_hz"])
    parser.add_argument("--roll-max-cutoff-hz", type=float, default=defaults["max_cutoff_hz"],
                        help="upper cutoff cap for one_euro (<= 0 disables the cap)")
    return parser


def roll_filter_kwargs_from_args(args):
    """Build ``PostureEngine``/``solve`` keyword arguments from parsed CLI args."""
    cap = None if args.roll_max_cutoff_hz is None or args.roll_max_cutoff_hz <= 0. \
        else float(args.roll_max_cutoff_hz)
    params = {"min_cutoff_hz": float(args.roll_min_cutoff_hz), "beta": float(args.roll_beta),
              "d_cutoff_hz": float(args.roll_d_cutoff_hz), "max_cutoff_hz": cap}
    return {"roll_filter": args.roll_filter, "roll_filter_params": params}
