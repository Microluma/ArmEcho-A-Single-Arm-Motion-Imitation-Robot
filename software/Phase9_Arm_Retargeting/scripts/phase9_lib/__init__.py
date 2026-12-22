"""Shared non-ROS helpers for the Phase 9 offline analysis scripts (RT-11).

The modules in this package centralise logic that used to be copied across the
offline scripts in ``scripts/``:

* ``archive``: reading archived sessions, trajectories and capture image size;
* ``limits``: joint-limit profiles from ``software/config/limits.yaml``;
* ``metrics``: angle wrapping, similarity, summary statistics and time lag;
* ``safety``: replaying a joint trajectory through ``online_safety.SafetyChecker``.

The realtime core (``realtime_engine.py``, ``online_safety.py``, ``pose_gate.py``)
keeps its own public interfaces; scripts keep their original CLI and output
formats and call these helpers.
"""
