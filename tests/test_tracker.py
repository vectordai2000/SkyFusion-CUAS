import math
from collections import Counter

import numpy as np

from skyfusion.scenarios import build_scenario
from skyfusion.sensors import SensorModel
from skyfusion.tracker import MultiSensorTracker, Track
from skyfusion.types import Measurement, TargetRuntime


def _target(spec, position, velocity):
    return TargetRuntime(
        spec=spec,
        position=np.asarray(position, dtype=float),
        velocity=np.asarray(velocity, dtype=float),
        active=True,
    )


def test_radar_update_reduces_position_uncertainty():
    scenario = build_scenario("raid", 0)
    spec = scenario.sensors[0]
    truth = _target(scenario.targets[1], (1250.0, 420.0, 80.0), (-10.0, 8.0, 0.5))
    model = SensorModel(spec, seed=3)
    measurement = model._radar_measurement(1.0, truth)
    tracker = MultiSensorTracker()
    state = np.concatenate([truth.position, truth.velocity])
    track = Track(
        id=1,
        x=state.copy(),
        P=np.diag([120.0, 120.0, 60.0, 16.0, 16.0, 4.0]),
        t_birth=1.0,
        t_updated=1.0,
        t_state=1.0,
        hits=1,
    )
    ok, _, native = tracker._gate(track, measurement)
    assert ok
    z, R, h, H, angle_idx = native
    before = float(np.trace(track.P[:3, :3]))
    track.update(
        t=1.0,
        z=z,
        R=R,
        H=H,
        h=h,
        angle_idx=angle_idx,
        sensor_kind="radar",
        adaptive=True,
        label=None,
        q_min=1.0,
        q_max=8.0,
        nis_alpha=0.12,
    )
    after = float(np.trace(track.P[:3, :3]))
    assert after < before
    assert track.hits == 2
    assert track.source_counts["radar"] == 1


def test_three_radar_scans_confirm_and_short_lifecycle():
    scenario = build_scenario("raid", 0)
    radar_spec = scenario.sensors[0]
    model = SensorModel(radar_spec, seed=5)
    target_spec = scenario.targets[1]
    truth = _target(target_spec, (1250.0, 420.0, 80.0), (-10.0, 8.0, 0.5))
    tracker = MultiSensorTracker()
    for scan in range(3):
        t = 1.0 + scan * 2.0
        measurement = model._radar_measurement(t, truth)
        tracker.process_scan("radar", t, [measurement])
        truth.position = truth.position + truth.velocity * 2.0
    assert len(tracker.tracks) == 1
    track = tracker.tracks[0]
    assert track.status == "confirmed"
    assert track.source_counts["radar"] == 3
    assert track.t_confirmed is not None

    # No update for longer than the confirmed timeout removes the track.
    tracker.process_scan("radar", 30.0, [])
    assert tracker.tracks == []


def test_bearing_only_eo_does_not_initialise_a_track():
    tracker = MultiSensorTracker()
    measurement = Measurement(
        t=0.2,
        sensor_id="EO-01",
        sensor_kind="eo",
        values=np.array([0.2, 0.05]),
        covariance=np.eye(2) * (math.radians(0.14) ** 2),
        origin=np.array([800.0, 600.0, 18.0]),
    )
    tracker.process_scan("eo", 0.2, [measurement])
    assert tracker.tracks == []


def test_rf_evidence_only_keeps_kinematic_state_fixed():
    scenario = build_scenario("raid", 0)
    rf_spec = scenario.sensors[1]
    position = np.array([1250.0, 420.0, 80.0])
    velocity = np.array([-10.0, 8.0, 0.5])
    rel_state = np.concatenate([position - rf_spec.position, velocity])
    from skyfusion.sensors import spherical_from_state

    values = spherical_from_state(rel_state, with_rate=False)
    measurement = Measurement(
        t=1.0,
        sensor_id=rf_spec.id,
        sensor_kind="rf",
        values=values,
        covariance=np.diag([95.0**2, math.radians(2.6) ** 2, math.radians(2.6) ** 2]),
        label="multirotor",
        origin=rf_spec.position.copy(),
    )
    tracker = MultiSensorTracker(use_rf_state=False)
    state = np.concatenate([position, velocity])
    track = Track(
        id=1,
        x=state.copy(),
        P=np.diag([80.0, 80.0, 40.0, 9.0, 9.0, 2.0]),
        t_birth=0.0,
        t_updated=0.0,
        t_state=0.0,
        hits=2,
        status="confirmed",
        t_confirmed=0.0,
        source_counts=Counter({"radar": 2, "rf": 1}),
    )
    tracker.tracks = [track]
    info = tracker.process_scan("rf", 1.0, [measurement])
    assert info["n_match"] == 1
    assert np.allclose(track.x, state)  # state was not propagated or updated
    assert track.t_state == 0.0
    assert track.t_updated == 1.0
    assert track.hits == 3
    assert track.rf_detected
