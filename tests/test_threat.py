from collections import Counter

import numpy as np

from skyfusion.threat import assess_threat
from skyfusion.tracker import Track
from skyfusion.types import Asset


ASSET = Asset(name="asset", center=np.array([0.0, 0.0, 0.0]), radius=100.0)


def _track(position, velocity, probs=(0.5, 0.35, 0.15), rf=True):
    state = np.concatenate([np.asarray(position, float), np.asarray(velocity, float)])
    track = Track(
        id=1,
        x=state,
        P=np.diag([25.0, 25.0, 25.0, 4.0, 4.0, 1.0]),
        t_birth=0.0,
        t_updated=0.0,
        t_state=0.0,
        hits=5,
        status="confirmed",
        t_confirmed=0.0,
        class_log=np.log(np.asarray(probs, float)),
        rf_detected=rf,
        source_counts=Counter({"radar": 3, "rf": 1}),
    )
    return track


def test_incoming_target_scores_higher_than_receding_or_far_targets():
    incoming = assess_threat(_track([300.0, 0.0, 60.0], [-20.0, 0.0, 0.0]), ASSET)
    receding = assess_threat(_track([300.0, 0.0, 60.0], [20.0, 0.0, 0.0]), ASSET)
    far = assess_threat(_track([2500.0, 0.0, 60.0], [-20.0, 0.0, 0.0]), ASSET)
    assert incoming.score > receding.score + 20.0
    assert incoming.score > far.score + 20.0
    assert incoming.time_to_asset is not None
    assert 8.0 < incoming.time_to_asset < 12.0
    assert incoming.level in ("high", "critical")


def test_class_evidence_gate_makes_a_bird_low_threat():
    uav = assess_threat(_track([300.0, 0.0, 60.0], [-20.0, 0.0, 0.0]), ASSET)
    bird = assess_threat(
        _track(
            [300.0, 0.0, 60.0],
            [-20.0, 0.0, 0.0],
            probs=(0.015, 0.025, 0.96),
            rf=False,
        ),
        ASSET,
    )
    assert bird.uav_prob < 0.1
    assert bird.score < 15.0
    assert bird.level == "low"
    assert uav.score > bird.score + 30.0


def test_contributions_sum_to_threat_score():
    threat = assess_threat(_track([500.0, 100.0, 70.0], [-12.0, -3.0, 0.5]), ASSET)
    total = sum(threat.contributions.values())
    assert abs(total - threat.score) < 1e-6
    assert all(0.0 <= value <= 100.0 for value in threat.factors.values())
    assert any("UAV 后验概率" in reason for reason in threat.reasons)
