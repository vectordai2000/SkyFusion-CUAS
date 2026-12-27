import math

import numpy as np

from skyfusion.sensors import (
    spherical_from_state,
    spherical_jacobian,
    spherical_to_cartesian,
    wrap_angle,
)


def test_spherical_roundtrip():
    for state in [
        np.array([300.0, 420.0, 80.0, -8.0, 6.0, 1.0]),
        np.array([-250.0, 170.0, 60.0, 4.0, -3.0, 0.5]),
    ]:
        values = spherical_from_state(state)
        recovered = spherical_to_cartesian(values[:3])
        assert np.allclose(recovered, state[:3], atol=1e-8)
        # range-rate is the projection of velocity on the line of sight
        los = state[:3] / np.linalg.norm(state[:3])
        assert math.isclose(values[3], float(np.dot(state[3:], los)), rel_tol=1e-9)


def test_angle_wrap():
    assert math.isclose(abs(wrap_angle(3 * math.pi)), math.pi, abs_tol=1e-9)
    assert math.isclose(abs(wrap_angle(-3 * math.pi)), math.pi, abs_tol=1e-9)
    assert math.isclose(wrap_angle(0.4), 0.4, abs_tol=1e-12)


def test_spherical_jacobian_matches_finite_difference():
    states = [
        np.array([1200.0, 350.0, 85.0, -9.0, 7.0, 1.5]),
        np.array([500.0, -600.0, 120.0, 6.0, -4.0, -0.5]),
    ]
    eps = 1e-4
    for state in states:
        for with_rate in (False, True):
            H = spherical_jacobian(state, with_rate=with_rate)
            numeric = np.zeros_like(H)
            for i in range(6):
                delta = np.zeros(6)
                delta[i] = eps
                plus = spherical_from_state(state + delta, with_rate=with_rate)
                minus = spherical_from_state(state - delta, with_rate=with_rate)
                numeric[:, i] = (plus - minus) / (2 * eps)
            assert np.allclose(H, numeric, atol=1e-5, rtol=1e-5)
