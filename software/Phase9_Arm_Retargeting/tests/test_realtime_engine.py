"""Regression tests for the incremental Phase 9 posture engine (RT-01).

Run from software:
    /usr/bin/python3 -m pytest -q -rs Phase9_Arm_Retargeting/tests

The archived session test feeds `assets/local_validation_01_gate/pose_frames.jsonl`
frame by frame and checks the output against the stored `local_tcp_preview.npz`
(from the batch `posture_follow_preview.solve`, 1280x720 capture).  No ROS or
original video is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9 / "scripts"))
sys.path.insert(0, str(PHASE9.parent))
sys.path.insert(0, str(PHASE9.parent / "Phase8_Workspace_Analysis/scripts"))

from human_arm import read_frames  # noqa: E402
from pose_gate import GateTracker, has_hand_hints, track_signals  # noqa: E402
from realtime_engine import PostureEngine, run_session  # noqa: E402
from roll_filter import ONE_EURO_DEFAULTS, filter_series  # noqa: E402

SESSION = PHASE9 / "assets/local_validation_01_gate"
# The archived capture is 1280x720; image_xy values are normalized, so the 2D
# palm-overlap gate only needs the pixel size (no original.avi in the repo).
ARCHIVED_IMAGE_SCALE = np.array([1280., 720.], dtype=np.float32)


def _session_frames():
    path = SESSION / "pose_frames.jsonl"
    if not (path.is_file() and (SESSION / "capture.json").is_file()
            and (SESSION / "local_tcp_preview.npz").is_file()):
        pytest.skip("archived local validation session not present")
    with path.open(encoding="utf-8") as stream:
        return list(read_frames(stream))


def test_engine_matches_archived_session_frame_by_frame():
    frames = _session_frames()
    with np.load(SESSION / "local_tcp_preview.npz") as archive:
        q_ref = archive["position_preview_rad"]
        status_ref = archive["status"]
        t_ref = archive["source_time_s"]
    engine, results = run_session(SESSION, image_scale=ARCHIVED_IMAGE_SCALE,
                                  frames=frames, hints=frames)
    status = np.array([result["status"] for result in results])
    assert len(results) == len(frames) == len(q_ref)
    assert list(status) == list(status_ref)
    assert np.allclose([result["time_s"] for result in results], t_ref, atol=1e-12, rtol=0)
    assert engine.solver_failed_frames == []

    first = int(np.flatnonzero(status_ref == "tracking")[0])
    # Streaming contract: nothing is emitted before calibration completes.
    assert all(not result["calibrated"] and result["q_rad"] is None for result in results[:first])
    assert all(result["calibrated"] for result in results[first:])
    # The batch solve reports the calibrated q0 for pre-tracking frames.
    assert np.allclose(engine.q0, q_ref[0], atol=1e-9, rtol=0)
    assert engine.calibration["direction_residual"] < 3e-3
    assert engine.calibration["roll_neutral_deg"] == pytest.approx(-93.077, abs=0.01)
    assert engine.calibration["j5_sign"] == 1.0
    assert engine.roll_filter.describe() == {"mode": "fixed", "cutoff_hz": 3.0}

    q = np.stack([result["q_rad"] for result in results[first:]])
    error = np.max(np.abs(q - q_ref[first:]))
    assert error <= 1e-9, f"max joint difference {np.rad2deg(error):.3e} deg"


def _engine_roll_summary(results):
    status = np.array([result["status"] for result in results])
    q5 = np.array([np.nan if result["q_rad"] is None else np.rad2deg(result["q_rad"][4])
                   for result in results])
    delta = np.array([np.nan if result["roll_delta_deg"] is None else result["roll_delta_deg"]
                      for result in results])
    mask = (status == "tracking") & np.isfinite(q5) & np.isfinite(delta)
    error = np.abs((q5[mask] - delta[mask] + 180.) % 360. - 180.)
    return {"median": float(np.median(error)), "p95": float(np.percentile(error, 95)),
            "max": float(error.max()), "q5": q5, "delta": delta, "status": status}


def test_engine_one_euro_switch_improves_roll_and_matches_batch_filter():
    frames = _session_frames()
    base_engine, base_results = run_session(SESSION, image_scale=ARCHIVED_IMAGE_SCALE,
                                            frames=frames, hints=frames)
    engine, results = run_session(
        SESSION, image_scale=ARCHIVED_IMAGE_SCALE, frames=frames, hints=frames,
        engine=PostureEngine(image_scale=ARCHIVED_IMAGE_SCALE, roll_filter="one_euro"))
    assert engine.roll_filter.describe() == {"mode": "one_euro", **ONE_EURO_DEFAULTS}
    base = _engine_roll_summary(base_results)
    adaptive = _engine_roll_summary(results)
    assert list(adaptive["status"]) == list(base["status"])
    # The switch must change the J5 channel while leaving J1-J4 untouched.
    q_base = np.stack([np.full(5, np.nan) if r["q_rad"] is None else r["q_rad"] for r in base_results])
    q_adapt = np.stack([np.full(5, np.nan) if r["q_rad"] is None else r["q_rad"] for r in results])
    assert np.allclose(q_base[:, :4], q_adapt[:, :4], equal_nan=True, atol=1e-12, rtol=0)
    assert not np.allclose(q_base[:, 4], q_adapt[:, 4], equal_nan=True)
    assert adaptive["median"] < base["median"]
    assert adaptive["p95"] < base["p95"]
    assert adaptive["max"] <= base["max"] + 1e-6
    # Online filtered values reproduce the batch filter used by posture_follow_preview.
    times = np.array([result["time_s"] for result in results])
    target = np.array([np.nan if result["roll_delta_deg"] is None else result["roll_delta_deg"]
                       for result in results])
    reference = filter_series(target, times, mode="one_euro", **ONE_EURO_DEFAULTS)
    online = np.array([np.nan if result["roll_filtered_deg"] is None
                       else result["roll_filtered_deg"] for result in results])
    available = np.isfinite(online)
    assert available.sum() > 0
    assert np.allclose(online[available], reference[available], atol=1e-9, rtol=0)
    # Missing hand observations hold the filtered value (no extrapolation through gaps).
    held = 0
    for i in range(1, len(results)):
        if results[i]["status"] == "tracking" and results[i]["roll_delta_deg"] is None:
            assert results[i]["roll_filtered_deg"] == pytest.approx(
                results[i - 1]["roll_filtered_deg"], abs=1e-12)
            held += 1
    assert held > 0
    # J5 stays inside the 400 deg/s step window on consecutive tracking frames.
    tracking = adaptive["status"] == "tracking"
    dt = np.diff(times)
    dq5 = np.abs(np.diff(adaptive["q5"]))
    pairs = tracking[:-1] & tracking[1:]
    assert np.all(dq5[pairs] <= 400. * dt[pairs] + 1e-6)


def test_engine_holds_until_calibration_frames_are_available():
    frames = _session_frames()
    engine, results = run_session(SESSION, image_scale=ARCHIVED_IMAGE_SCALE,
                                  frames=frames[:20], hints=frames[:20])
    assert all(not result["calibrated"] for result in results)
    assert all(result["q_rad"] is None for result in results)
    assert all(result["status"] != "tracking" for result in results)
    assert engine.q is None


def test_gate_tracker_matches_batch_on_public_recording():
    path = PHASE9 / "data/sample_video_pose.jsonl"
    if not path.is_file():
        pytest.skip("public sample recording not present")
    with path.open(encoding="utf-8") as stream:
        frames = list(read_frames(stream))
    times = np.array([frame["source_time_ms"] for frame in frames]) / 1000.
    batch = track_signals(frames, frames, times, None)
    gate = GateTracker(wrist_gate=bool(has_hand_hints(frames, "right")))
    incremental = [gate.update(frame, frame, float(t), None) for frame, t in zip(frames, times, strict=True)]
    assert [obs["status"] for obs in incremental] == list(batch["status"])
    assert [obs["torso"] for obs in incremental] == list(batch["torso"])
    assert [obs["wrist"] for obs in incremental] == list(batch["wrist"])
    signal = np.array([obs["signal"] if obs["signal"] is not None else np.full(3, np.nan)
                       for obs in incremental])
    assert np.allclose(signal, batch["signal"], equal_nan=True, atol=1e-12, rtol=0)
    segments = np.array([obs["segments"] if obs["segments"] is not None else np.full((2, 3), np.nan)
                         for obs in incremental])
    assert np.allclose(segments, batch["segments"], equal_nan=True, atol=1e-12, rtol=0)
    assert np.allclose([obs["quality"] for obs in incremental], batch["quality"], atol=1e-12, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
