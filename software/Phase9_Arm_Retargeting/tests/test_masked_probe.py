"""Unit tests for the ROG-19 masked-completion / roll-forecast probe."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import phase9_masked_probe as probe  # noqa: E402
from human_arm import measure_arm, measure_forearm_roll  # noqa: E402

SESSION = Path(__file__).resolve().parents[1] / "assets/local_validation_01_gate"


@pytest.fixture(scope="module")
def gate_session():
    frames, t, stages, scale, ref = probe.load_gate_session(SESSION)
    return {"frames": frames, "t": t, "stages": stages, "scale": scale, "ref": ref}


def test_session_loads_with_archived_counts(gate_session):
    frames = gate_session["frames"]
    ref = gate_session["ref"]
    assert len(frames) == 1229
    assert int(ref["dir_ok"].sum()) == 1124
    assert int(ref["roll_ok"].sum()) == 883
    assert int(ref["valid_frames"]) == 949
    assert np.isfinite(ref["neutral"])
    assert len(gate_session["t"]) == 1229
    assert abs(gate_session["t"][-1] - 40.974) < 1e-6


def test_masker_removes_landmarks_without_mutating(gate_session):
    frames = gate_session["frames"]
    original = frames[800]
    names_before = set(original["landmarks"])
    masked = probe.masked_frames(frames, 800, 805)
    assert set(masked[800]["landmarks"]) == names_before - set(probe.MASKED_LANDMARKS)
    assert all(name not in masked[805]["landmarks"] for name in probe.MASKED_LANDMARKS)
    assert set(frames[800]["landmarks"]) == names_before
    # Frames outside the interval keep the same landmark objects.
    assert masked[806]["landmarks"] is frames[806]["landmarks"]


def test_interval_sampling_is_deterministic_and_bounded(gate_session):
    t = gate_session["t"]
    first = probe.test_intervals(t, 5, probe.SEED)
    second = probe.test_intervals(t, 5, probe.SEED)
    assert first == second
    for length_s, n_frames, intervals in first:
        assert len(intervals) == 5
        for start, end in intervals:
            assert end - start + 1 == n_frames
            assert t[start] >= probe.TRAIN_END_S - 1e-9
            assert t[end] <= probe.TEST_END_S + 1e-9


def test_error_stats_reports_median_p95_max():
    stats = probe.error_stats([1.0, 2.0, 3.0, 4.0])
    assert stats["n"] == 4
    assert stats["median"] == pytest.approx(2.5)
    assert stats["p95"] == pytest.approx(np.percentile([1, 2, 3, 4], 95))
    assert stats["max"] == 4.0
    assert probe.error_stats([np.nan]) == {"n": 0, "median": None, "p95": None, "max": None}


def test_ridge_recovers_linear_function():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 5))
    truth = np.array([1.5, -2.0, 0.0, 0.5, 3.0])
    y = x @ truth + 0.25
    model = probe.fit_ridge(x, y[:, None], 1e-6)
    prediction = probe.predict_ridge(model, x)[:, 0]
    assert np.max(np.abs(prediction - y)) < 1e-4


def test_feature_dimensions_and_baselines(gate_session):
    ref, t = gate_session["ref"], gate_session["t"]
    valid = np.flatnonzero(ref["valid"])
    history = valid[100:100 + probe.K_CONTEXT]
    start_target = int(valid[100 + probe.K_CONTEXT])
    feature = probe.task_a_features(ref, t, history, start_target, 0.5)
    assert feature.shape == (15 * probe.K_CONTEXT + 2,)
    bundle = probe.history_bundle(ref, t, history)
    for method in ("hold", "linear", "const_velocity"):
        prediction = probe.predict_baseline(bundle, float(t[start_target]), method)
        assert prediction.shape == (7,)
        assert np.isfinite(prediction).all()
        assert np.linalg.norm(prediction[0:3]) == pytest.approx(1.0)
        assert np.linalg.norm(prediction[3:6]) == pytest.approx(1.0)
    roll_feature = probe.task_b_features(ref, t, history, np.zeros((len(t), 3)), start_target)
    assert roll_feature.shape == (6 * probe.K_CONTEXT,)


def test_reconstruct_frame_roundtrip(gate_session):
    frames, t, ref = gate_session["frames"], gate_session["t"], gate_session["ref"]
    index = int(np.flatnonzero(ref["valid"] & (t > 25.0))[0])
    frame = frames[index]
    upper = ref["segments"][index, 0]
    forearm = ref["segments"][index, 1]
    delta = float(ref["delta"][index])
    rebuilt = probe.reconstruct_frame(frame, upper, forearm, delta,
                                      ref["lengths"][index], ref["neutral"],
                                      probe.image_anchor_from_frame(frame))
    assert rebuilt is not None
    for name in probe.MASKED_LANDMARKS:
        point = rebuilt["landmarks"][name]
        assert point["visibility"] == 1.0 and point["presence"] == 1.0
    arm = measure_arm(rebuilt, "right", 0.60)
    assert arm["status"] == "visible"
    # Recompute torso-frame segments through the analytic measurement path.
    from human_arm import torso_body_points, reliable_points, normed
    body = torso_body_points(reliable_points(rebuilt, 0.60))
    upper_rebuilt = normed(body["right_elbow"] - body["right_shoulder"], .04)
    forearm_rebuilt = normed(body["right_wrist"] - body["right_elbow"], .04)
    assert np.rad2deg(np.arccos(np.clip(upper_rebuilt @ upper, -1, 1))) < 1e-4
    assert np.rad2deg(np.arccos(np.clip(forearm_rebuilt @ forearm, -1, 1))) < 1e-4
    roll = measure_forearm_roll(rebuilt, "right", 0.60)
    assert roll["status"] == "visible"
    assert abs(float(probe.wrap_deg(roll["roll_deg"] - (ref["neutral"] + delta)))) < 1e-3


def test_reconstruct_hand_roll_sets_requested_angle(gate_session):
    frames, t, ref = gate_session["frames"], gate_session["t"], gate_session["ref"]
    index = int(np.flatnonzero(ref["valid"] & (t > 25.0))[0])
    for angle in (-30.0, 15.0, 60.0):
        rebuilt = probe.reconstruct_hand_roll(frames[index], angle)
        assert rebuilt is not None
        observation = measure_forearm_roll(rebuilt, "right", 0.60)
        assert observation["status"] == "visible"
        assert abs(float(probe.wrap_deg(observation["roll_deg"] - angle))) < 1e-3
