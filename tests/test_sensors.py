import copy
import math

import numpy as np

from skyfusion.scenarios import build_scenario
from skyfusion.sensors import (
    SensorModel,
    spherical_to_cartesian,
)
from skyfusion.types import TargetRuntime


def _target(spec, position, velocity=(0, 0, 0)):
    return TargetRuntime(
        spec=spec,
        position=np.asarray(position, dtype=float),
        velocity=np.asarray(velocity, dtype=float),
        active=True,
    )


def test_measurements_are_relative_to_the_own_sensor():
    scenario = build_scenario("raid", 0)
    target_spec = scenario.targets[1]  # multirotor with RF
    truth = _target(target_spec, (1250.0, 780.0, 90.0), (-12.0, 8.0, 0.5))

    for index, spec in enumerate(scenario.sensors):
        model = SensorModel(spec, seed=100 + index)
        if spec.kind == "radar":
            measurement = model._radar_measurement(1.0, truth)
            pos = measurement.origin + spherical_to_cartesian(measurement.values[:3])
            assert np.linalg.norm(pos - truth.position) < 60.0
        elif spec.kind == "rf":
            measurement = model._rf_measurement(1.0, truth)
            pos = measurement.origin + spherical_to_cartesian(measurement.values[:3])
            assert np.linalg.norm(pos - truth.position) < 350.0
        else:
            measurement = model._eo_measurement(1.0, truth, None)
            rel = truth.position - spec.position
            true_az = math.atan2(rel[1], rel[0])
            true_el = math.atan2(rel[2], math.hypot(rel[0], rel[1]))
            assert abs(float(measurement.values[0]) - true_az) < math.radians(1.0)
            assert abs(float(measurement.values[1]) - true_el) < math.radians(1.0)
        assert np.allclose(measurement.origin, spec.position)


def test_rf_is_not_emitted_for_a_bird():
    scenario = build_scenario("raid", 0)
    rf_spec = copy.deepcopy(scenario.sensors[1])
    rf_spec.params["clutter_rate"] = 0.0
    rf_model = SensorModel(rf_spec, seed=7)
    bird = _target(scenario.targets[4], (500.0, 700.0, 60.0))
    for step in range(20):
        assert rf_model.observe(step * 1.0, [bird]) == []


def test_detection_respects_range_and_field_of_view():
    scenario = build_scenario("raid", 0)
    rf_spec = copy.deepcopy(scenario.sensors[1])
    rf_spec.params["clutter_rate"] = 0.0
    rf_model = SensorModel(rf_spec, seed=1)
    target_spec = scenario.targets[1]
    behind = _target(target_spec, (10.0, 600.0, 60.0))  # behind the RF FOV
    assert rf_model.observe(0.3, [behind]) == []
    # Out-of-range check uses a position far beyond the 1400 m limit.
    way_too_far = _target(target_spec, (1490.0, 600.0, 60.0))
    assert rf_model.observe(1.3, [way_too_far]) == []
