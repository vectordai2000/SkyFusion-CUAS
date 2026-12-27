from collections import Counter

import numpy as np

from skyfusion.allocator import Allocator
from skyfusion.threat import assess_threat
from skyfusion.tracker import Track
from skyfusion.types import Asset, ResourceSpec


def _resource(**kwargs):
    base = dict(
        id="EFF-A",
        name="单元 A",
        kind="soft",
        range_m=1000.0,
        setup_s=1.0,
        engage_s=1.0,
        cooldown_s=5.0,
        pk_by_class={"multirotor": 0.8, "fixed_wing": 0.5, "bird": 0.0},
    )
    base.update(kwargs)
    return ResourceSpec(**base)


def _track(position, velocity, probs=(0.9, 0.05, 0.05), rf=True):
    state = np.concatenate([np.asarray(position, float), np.asarray(velocity, float)])
    return Track(
        id=1,
        x=state,
        P=np.diag([16.0, 16.0, 16.0, 1.0, 1.0, 0.5]),
        t_birth=0.0,
        t_updated=0.0,
        t_state=0.0,
        hits=4,
        status="confirmed",
        t_confirmed=0.0,
        class_log=np.log(np.asarray(probs, float)),
        rf_detected=rf,
        source_counts=Counter({"radar": 3, "rf": 1}),
    )


def test_matching_beats_greedy_on_a_conflict_matrix():
    benefit = np.array([[10.0, 9.0], [9.0, 0.0]])
    matching = Allocator.matching_pairs(benefit)
    greedy = Allocator.greedy_pairs(benefit)
    match_obj = sum(benefit[i, j] for i, j in matching)
    greedy_obj = sum(benefit[i, j] for i, j in greedy)
    assert match_obj == 18.0
    assert greedy_obj == 10.0
    assert match_obj >= greedy_obj


def test_matching_is_never_worse_than_greedy_on_random_matrices():
    rng = np.random.default_rng(7)
    for _ in range(300):
        benefit = rng.gamma(
            2.0, 20.0, size=(int(rng.integers(2, 6)), int(rng.integers(2, 4)))
        )
        benefit[rng.random(benefit.shape) < 0.2] = 0.0
        mp = Allocator.matching_pairs(benefit)
        gp = Allocator.greedy_pairs(benefit)
        mo = float(sum(benefit[i, j] for i, j in mp))
        go = float(sum(benefit[i, j] for i, j in gp))
        assert mo >= go - 1e-9


def test_eo_verification_gate_and_resource_cooldown():
    asset = Asset(name="asset", center=np.array([0.0, 0.0, 0.0]), radius=150.0)
    resource = _resource()
    allocator = Allocator(
        [resource],
        asset.center,
        asset.radius,
        require_eo_verification=True,
        eo_verify_hits=2,
    )
    track = _track([700.0, 40.0, 60.0], [-15.0, 0.0, 0.0])
    track.threat = assess_threat(track, asset)
    # EO evidence absent -> not eligible, even though the threat is high.
    assert allocator.decide(0.0, [track]) == []
    track.source_counts["eo"] = 2
    assignments = allocator.decide(0.0, [track])
    assert len(assignments) == 1
    assignment = assignments[0]
    assert assignment.resource_id == "EFF-A"
    assert assignment.t_end == 2.0
    assert allocator.states["EFF-A"].busy
    assert allocator.decide(0.5, [track]) == []  # resource busy and track engaged

    allocator.finish("EFF-A", 2.0, success=True)
    assert not allocator.states["EFF-A"].busy
    assert allocator.states["EFF-A"].cooldown_end == 7.0
    assert allocator.available_resources(3.0) == []
    assert allocator.available_resources(7.1)


def test_all_zero_matrix_creates_no_assignment():
    assert Allocator.matching_pairs(np.zeros((3, 2))) == []
    assert Allocator.greedy_pairs(np.zeros((3, 2))) == []
