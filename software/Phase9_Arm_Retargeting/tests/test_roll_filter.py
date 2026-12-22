"""Unit tests for the One-Euro forearm-roll filter (RT-05).

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))

from posture_follow_preview import (OneEuroRollFilter, filter_roll, wrap_deg,  # noqa: E402
                                    ROLL_CUTOFF_HZ)


def _times(duration, fps=30.):
    return np.arange(0., duration, 1. / fps)


def test_one_euro_step_response_is_faster_than_fixed_3hz_lowpass():
    t = _times(1.0)
    target = np.where(t >= 0.2, 30., 0.)
    lowpass = filter_roll(target, t, cutoff_hz=ROLL_CUTOFF_HZ, mode="lowpass")
    one_euro = filter_roll(target, t, mode="one_euro")
    start = int(np.searchsorted(t, 0.2))
    steps = int(round(0.2 * 30.))

    def rise_frames(signal):
        return int(np.argmax(signal[start:] >= 27.))  # 90 % of 30 deg

    assert rise_frames(one_euro) < rise_frames(lowpass)
    assert rise_frames(one_euro) <= steps // 2


def test_one_euro_suppresses_static_jitter():
    t = _times(2.0)
    rng = np.random.default_rng(0)
    target = 10. + rng.normal(0., 3., len(t))
    one_euro = filter_roll(target, t, mode="one_euro")
    lowpass = filter_roll(target, t, cutoff_hz=ROLL_CUTOFF_HZ, mode="lowpass")
    tail = slice(len(t) // 2, None)
    raw_std = float(target[tail].std())
    assert float(one_euro[tail].std()) < 0.65 * raw_std
    assert float(lowpass[tail].std()) < 0.7 * raw_std


def test_one_euro_wraps_across_180_and_holds_gaps():
    t = _times(1.0)
    target = np.full(len(t), 175.)
    target[t >= 0.4] = -175.
    target[10:13] = np.nan
    out = filter_roll(target, t, mode="one_euro")
    assert np.all(np.abs(out) <= 180.)
    assert np.all(np.abs(wrap_deg(np.diff(out))) < 45.)  # no 350 deg jump
    assert out[10] == out[11] == out[12] == out[9]  # gap holds the last value
    assert out[-1] < 0.  # followed the sign change through +-180


def test_stateful_filter_matches_batch():
    t = _times(1.5)
    rng = np.random.default_rng(3)
    target = np.cumsum(rng.normal(0., 2., len(t)))
    target[20:25] = np.nan
    target[50:52] = np.nan
    batch = filter_roll(target, t, mode="one_euro")
    stateful = OneEuroRollFilter()
    values = [stateful.update(target[i], 0. if i == 0 else t[i] - t[i - 1])
              for i in range(len(t))]
    assert np.allclose(values, batch, atol=1e-12, rtol=0)
    assert stateful.started is True
    assert stateful.value == pytest.approx(batch[-1])


def test_unknown_roll_filter_mode_raises():
    with pytest.raises(ValueError):
        filter_roll(np.zeros(3), np.arange(3) / 30., mode="unknown")
    with pytest.raises(ValueError):
        filter_roll([0., 5.], [0., 0.033], mode="savgol")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
