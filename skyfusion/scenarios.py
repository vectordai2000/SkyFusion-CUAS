"""Hand-built, fully synthetic scenarios used by the simulator and benchmarks."""

from __future__ import annotations

import copy

import numpy as np

from .types import (
    Asset,
    EO,
    RADAR,
    RF,
    ResourceSpec,
    Scenario,
    SensorSpec,
    TargetSpec,
    Waypoint,
)


def _default_sensors() -> list[SensorSpec]:
    return [
        SensorSpec(
            id="RADAR-01",
            kind=RADAR,
            position=np.array([800.0, 80.0, 8.0]),
            scan_period=2.0,
            offset=1.0,
            max_range=1500.0,
            params={
                "pd_max": 0.93,
                "snr_ref": 8.0,
                "rcs_ref": 0.05,
                "ref_range": 1500.0,
                "sigma_r": 6.0,
                "sigma_az_deg": 0.35,
                "sigma_el_deg": 0.35,
                "sigma_vr": 0.9,
                "clutter_rate": 0.3,
            },
        ),
        SensorSpec(
            id="RF-01",
            kind=RF,
            position=np.array([80.0, 600.0, 6.0]),
            scan_period=1.0,
            offset=0.3,
            max_range=1400.0,
            fov_half_deg=86.0,
            boresight_az_deg=0.0,
            boresight_el_deg=8.0,
            params={
                "pd_nominal": 0.9,
                "transmit_prob": 0.88,
                "sigma_r": 95.0,
                "sigma_az_deg": 2.6,
                "sigma_el_deg": 2.6,
                "clutter_rate": 0.07,
            },
        ),
        SensorSpec(
            id="EO-01",
            kind=EO,
            position=np.array([800.0, 600.0, 18.0]),
            scan_period=0.2,
            offset=0.1,
            max_range=1150.0,
            fov_half_deg=6.5,
            boresight_az_deg=245.0,
            boresight_el_deg=8.0,
            params={
                "pd_max": 0.9,
                "sigma_az_deg": 0.14,
                "sigma_el_deg": 0.14,
            },
        ),
    ]


def _default_resources() -> list[ResourceSpec]:
    # Nominal, abstract scheduling parameters only. No real equipment data.
    return [
        ResourceSpec(
            id="EFF-A",
            name="处置单元 A · 软抑制",
            kind="soft",
            range_m=1000.0,
            setup_s=1.5,
            engage_s=2.0,
            cooldown_s=9.0,
            pk_by_class={"multirotor": 0.82, "fixed_wing": 0.55, "bird": 0.0},
            color="#55d6be",
        ),
        ResourceSpec(
            id="EFF-B",
            name="处置单元 B · 捕捉",
            kind="capture",
            range_m=450.0,
            setup_s=2.0,
            engage_s=1.5,
            cooldown_s=8.0,
            pk_by_class={"multirotor": 0.9, "fixed_wing": 0.15, "bird": 0.0},
            color="#ffc857",
        ),
        ResourceSpec(
            id="EFF-C",
            name="处置单元 C · 拦截",
            kind="intercept",
            range_m=1300.0,
            setup_s=2.5,
            engage_s=1.0,
            cooldown_s=12.0,
            pk_by_class={"multirotor": 0.76, "fixed_wing": 0.82, "bird": 0.0},
            color="#ff6b6b",
        ),
    ]


def _raid_targets() -> list[TargetSpec]:
    return [
        TargetSpec(
            id=1,
            callsign="FW-01",
            true_class="fixed_wing",
            rcs=0.12,
            has_rf=True,
            signature="FHSS-900M",
            priority=0.9,
            active_from=2.0,
            waypoints=[
                Waypoint(120, 1050, 170, 26.0),
                Waypoint(800, 600, 90, 26.0),
                Waypoint(1010, 350, 100, 26.0),
            ],
        ),
        TargetSpec(
            id=2,
            callsign="MR-02",
            true_class="multirotor",
            rcs=0.03,
            has_rf=True,
            signature="FHSS-2G4",
            priority=0.75,
            active_from=0.0,
            waypoints=[
                Waypoint(1320, 280, 75, 16.0),
                Waypoint(1060, 490, 85, 15.0),
                Waypoint(860, 590, 70, 11.0),
                Waypoint(760, 650, 60, 10.0),
            ],
        ),
        TargetSpec(
            id=3,
            callsign="FAST-03",
            true_class="multirotor",
            rcs=0.045,
            has_rf=True,
            signature="FHSS-2G4",
            priority=0.85,
            active_from=8.0,
            waypoints=[
                Waypoint(320, 80, 90, 23.0),
                Waypoint(800, 600, 80, 23.0),
                Waypoint(980, 820, 110, 22.0),
            ],
        ),
        TargetSpec(
            id=4,
            callsign="LOW-04",
            true_class="multirotor",
            rcs=0.02,
            has_rf=True,
            signature="FHSS-2G4",
            priority=0.6,
            active_from=14.0,
            waypoints=[
                Waypoint(1080, 880, 55, 13.0),
                Waypoint(880, 720, 60, 11.0),
                Waypoint(830, 640, 45, 8.0),
                Waypoint(800, 600, 40, 6.0),
                Waypoint(680, 500, 55, 8.0),
            ],
        ),
        TargetSpec(
            id=5,
            callsign="BIRD-05",
            true_class="bird",
            rcs=0.008,
            has_rf=False,
            signature=None,
            priority=0.0,
            active_from=4.0,
            waypoints=[
                Waypoint(1500, 1080, 45, 12.0),
                Waypoint(1150, 820, 65, 12.0),
                Waypoint(880, 760, 55, 12.0),
                Waypoint(450, 430, 40, 12.0),
            ],
            is_threat=False,
        ),
    ]


def _single_target() -> list[TargetSpec]:
    return [
        TargetSpec(
            id=1,
            callsign="SOLO-01",
            true_class="multirotor",
            rcs=0.035,
            has_rf=True,
            signature="FHSS-2G4",
            priority=0.8,
            active_from=0.0,
            waypoints=[
                Waypoint(1250, 300, 80, 15.0),
                Waypoint(1000, 480, 70, 13.0),
                Waypoint(850, 565, 55, 9.0),
                Waypoint(700, 700, 50, 8.0),
            ],
        )
    ]


def _jitter(targets: list[TargetSpec], rng: np.random.Generator) -> list[TargetSpec]:
    out = copy.deepcopy(targets)
    for target in out:
        dx, dy = rng.uniform(-45.0, 45.0, size=2)
        speed_scale = float(rng.uniform(0.93, 1.07))
        start_jitter = float(rng.uniform(-0.35, 0.35))
        for i, wp in enumerate(target.waypoints):
            if i == 0:
                wp.x += dx
                wp.y += dy
            else:
                wp.x += dx * 0.35
                wp.y += dy * 0.35
            wp.speed = max(4.0, wp.speed * speed_scale)
        target.active_from = max(0.0, target.active_from + start_jitter)
    return out


def build_scenario(name: str = "raid", seed: int = 0) -> Scenario:
    """Build one of the reproducible scenarios.

    All coordinates are local ENU metres. The protected asset is a point in the
    centre of a 1.6 km x 1.2 km area; sensor and target properties are nominal.
    """

    rng = np.random.default_rng(seed)
    asset = Asset(
        name="Protected Asset", center=np.array([800.0, 600.0, 0.0]), radius=150.0
    )
    if name == "raid":
        title = "多目标低空突防 / 多源融合与资源竞争"
        targets = _jitter(_raid_targets(), rng)
        horizon = 48.0
    elif name == "single":
        title = "单目标进近 / 端到端基线场景"
        targets = _jitter(_single_target(), rng)
        horizon = 42.0
    else:
        raise ValueError(f"unknown scenario: {name}")

    return Scenario(
        name=name,
        title=title,
        map_width=1600.0,
        map_height=1200.0,
        asset=asset,
        sensors=_default_sensors(),
        targets=targets,
        resources=_default_resources(),
        horizon=horizon,
        seed=seed,
    )


SCENARIOS = {"raid": "多目标低空突防", "single": "单目标进近"}
