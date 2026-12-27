"""Shared data structures and constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

CLASSES = ("multirotor", "fixed_wing", "bird")
CLASS_LABELS = {
    "multirotor": "多旋翼",
    "fixed_wing": "固定翼",
    "bird": "鸟类",
}

RADAR = "radar"
RF = "rf"
EO = "eo"


@dataclass
class Asset:
    name: str
    center: np.ndarray
    radius: float


@dataclass
class SensorSpec:
    id: str
    kind: str
    position: np.ndarray
    scan_period: float
    offset: float
    max_range: float
    fov_half_deg: float | None = None
    boresight_az_deg: float = 0.0
    boresight_el_deg: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    speed: float


@dataclass
class TargetSpec:
    id: int
    callsign: str
    true_class: str
    rcs: float
    has_rf: bool
    signature: str | None
    priority: float
    active_from: float
    waypoints: list[Waypoint]
    is_threat: bool = True


@dataclass(frozen=True)
class ResourceSpec:
    id: str
    name: str
    kind: str
    range_m: float
    setup_s: float
    engage_s: float
    cooldown_s: float
    pk_by_class: dict[str, float]
    color: str = "#65d6ff"


@dataclass
class Scenario:
    name: str
    title: str
    map_width: float
    map_height: float
    asset: Asset
    sensors: list[SensorSpec]
    targets: list[TargetSpec]
    resources: list[ResourceSpec]
    horizon: float = 48.0
    dt: float = 0.1
    decision_period: float = 0.5
    seed: int = 0


@dataclass
class TargetRuntime:
    """Ground-truth kinematic state; never passed to the tracker."""

    spec: TargetSpec
    position: np.ndarray
    velocity: np.ndarray
    active: bool = False
    neutralized: bool = False
    reached_asset: bool = False
    waypoint_index: int = 1


@dataclass
class Measurement:
    """One sensor report. The tracker never sees ``truth_id`` or ``is_clutter``."""

    t: float
    sensor_id: str
    sensor_kind: str
    values: np.ndarray
    covariance: np.ndarray
    label: str | None = None
    signature: str | None = None
    truth_id: int | None = None
    is_clutter: bool = False
    origin: np.ndarray | None = None


@dataclass
class ThreatAssessment:
    score: float
    level: str
    uav_prob: float
    factors: dict[str, float]
    contributions: dict[str, float]
    reasons: list[str]
    time_to_asset: float | None = None
    closest_approach: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(float(self.score), 2),
            "level": self.level,
            "uav_prob": round(float(self.uav_prob), 4),
            "factors": {k: round(float(v), 4) for k, v in self.factors.items()},
            "contributions": {
                k: round(float(v), 2) for k, v in self.contributions.items()
            },
            "reasons": self.reasons,
            "time_to_asset": (
                None
                if self.time_to_asset is None
                else round(float(self.time_to_asset), 2)
            ),
            "closest_approach": (
                None
                if self.closest_approach is None
                else round(float(self.closest_approach), 1)
            ),
        }


@dataclass
class ResourceState:
    spec: ResourceSpec
    available_at: float = 0.0
    busy: bool = False
    target_track_id: int | None = None
    engagement_end: float | None = None
    cooldown_end: float | None = None
