"""Nonlinear sensor models and synthetic measurement generation."""

from __future__ import annotations

import math

import numpy as np

from .types import (
    CLASSES,
    EO,
    Measurement,
    RADAR,
    RF,
    SensorSpec,
    TargetRuntime,
)

# Observation confusion matrices: rows are true class, columns are reported class.
EO_CONFUSION = np.array(
    [
        [0.87, 0.05, 0.08],
        [0.06, 0.84, 0.10],
        [0.04, 0.10, 0.86],
    ]
)
RF_CONFUSION = np.array(
    [
        [0.92, 0.08, 0.00],
        [0.08, 0.92, 0.00],
        [0.50, 0.50, 0.00],
    ]
)


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def unit_vector(az: float, el: float) -> np.ndarray:
    return np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    )


def spherical_from_state(state: np.ndarray, with_rate: bool = True) -> np.ndarray:
    """Convert [x,y,z,vx,vy,vz] to [range, azimuth, elevation, (range-rate)]."""

    p = state[:3]
    v = state[3:6]
    r = float(np.linalg.norm(p))
    rho = float(math.hypot(p[0], p[1]))
    az = math.atan2(p[1], p[0])
    el = math.atan2(p[2], max(rho, 1e-9))
    if with_rate:
        vr = float(np.dot(p, v) / max(r, 1e-9))
        return np.array([r, az, el, vr])
    return np.array([r, az, el])


def spherical_jacobian(state: np.ndarray, with_rate: bool = True) -> np.ndarray:
    """Jacobian of :func:`spherical_from_state` with respect to the state."""

    x, y, z, vx, vy, vz = (float(v) for v in state)
    rho2 = x * x + y * y
    rho = math.sqrt(max(rho2, 1e-12))
    r2 = rho2 + z * z
    r = math.sqrt(max(r2, 1e-12))
    with_rate = with_rate
    rows = []
    rows.append([x / r, y / r, z / r, 0.0, 0.0, 0.0])
    rows.append([-y / max(rho2, 1e-12), x / max(rho2, 1e-12), 0.0, 0.0, 0.0, 0.0])
    rows.append(
        [
            -x * z / max(r2 * rho, 1e-12),
            -y * z / max(r2 * rho, 1e-12),
            rho / max(r2, 1e-12),
            0.0,
            0.0,
            0.0,
        ]
    )
    if with_rate:
        dot = x * vx + y * vy + z * vz
        row = [
            vx / r - x * dot / max(r**3, 1e-12),
            vy / r - y * dot / max(r**3, 1e-12),
            vz / r - z * dot / max(r**3, 1e-12),
            x / r,
            y / r,
            z / r,
        ]
        rows.append(row)
    return np.asarray(rows, dtype=float)


def spherical_to_cartesian(values: np.ndarray) -> np.ndarray:
    r, az, el = float(values[0]), float(values[1]), float(values[2])
    return np.array(
        [
            r * math.cos(el) * math.cos(az),
            r * math.cos(el) * math.sin(az),
            r * math.sin(el),
        ]
    )


def _inside_fov(
    sensor: SensorSpec,
    target_position: np.ndarray,
    boresight_position: np.ndarray | None = None,
) -> bool:
    if sensor.fov_half_deg is None:
        return True
    rel = target_position - sensor.position
    r = float(np.linalg.norm(rel))
    if r < 1e-6:
        return True
    if boresight_position is not None:
        bore = boresight_position - sensor.position
        bn = float(np.linalg.norm(bore))
        if bn < 1e-6:
            return True
        cosine = float(np.dot(rel, bore) / (r * bn))
    else:
        bore = unit_vector(
            math.radians(sensor.boresight_az_deg),
            math.radians(sensor.boresight_el_deg),
        )
        cosine = float(np.dot(rel, bore) / r)
    return cosine >= math.cos(math.radians(sensor.fov_half_deg))


class SensorModel:
    """Stateless measurement generator with a private RNG stream per sensor."""

    def __init__(self, spec: SensorSpec, seed: int) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(seed)

    def _radar_measurement(self, t: float, target: TargetRuntime) -> Measurement:
        state = np.concatenate([target.position, target.velocity])
        rel_state = state.copy()
        rel_state[:3] -= self.spec.position
        true_values = spherical_from_state(rel_state, with_rate=True)
        noise = np.array(
            [
                self.rng.normal(0.0, self.spec.params["sigma_r"]),
                self.rng.normal(0.0, math.radians(self.spec.params["sigma_az_deg"])),
                self.rng.normal(0.0, math.radians(self.spec.params["sigma_el_deg"])),
                self.rng.normal(0.0, self.spec.params["sigma_vr"]),
            ]
        )
        values = true_values + noise
        values[1] = wrap_angle(values[1])
        covariance = np.diag(
            [
                self.spec.params["sigma_r"] ** 2,
                math.radians(self.spec.params["sigma_az_deg"]) ** 2,
                math.radians(self.spec.params["sigma_el_deg"]) ** 2,
                self.spec.params["sigma_vr"] ** 2,
            ]
        )
        return Measurement(
            t=t,
            sensor_id=self.spec.id,
            sensor_kind=RADAR,
            values=values,
            covariance=covariance,
            truth_id=target.spec.id,
            origin=self.spec.position.copy(),
        )

    def _radar_clutter(self, t: float) -> Measurement:
        r = math.sqrt(self.rng.uniform(0.0, 1.0)) * self.spec.max_range
        az = self.rng.uniform(-math.pi, math.pi)
        el = math.radians(self.rng.uniform(3.0, 42.0))
        vr = self.rng.normal(0.0, 5.0)
        values = np.array([r, az, el, vr])
        covariance = np.diag(
            [
                self.spec.params["sigma_r"] ** 2,
                math.radians(self.spec.params["sigma_az_deg"]) ** 2,
                math.radians(self.spec.params["sigma_el_deg"]) ** 2,
                self.spec.params["sigma_vr"] ** 2,
            ]
        )
        return Measurement(
            t=t,
            sensor_id=self.spec.id,
            sensor_kind=RADAR,
            values=values,
            covariance=covariance,
            is_clutter=True,
            origin=self.spec.position.copy(),
        )

    def _rf_measurement(self, t: float, target: TargetRuntime) -> Measurement:
        state = np.concatenate([target.position, target.velocity])
        rel_state = state.copy()
        rel_state[:3] -= self.spec.position
        true_values = spherical_from_state(rel_state, with_rate=False)
        noise = np.array(
            [
                self.rng.normal(0.0, self.spec.params["sigma_r"]),
                self.rng.normal(0.0, math.radians(self.spec.params["sigma_az_deg"])),
                self.rng.normal(0.0, math.radians(self.spec.params["sigma_el_deg"])),
            ]
        )
        values = true_values + noise
        values[1] = wrap_angle(values[1])
        covariance = np.diag(
            [
                self.spec.params["sigma_r"] ** 2,
                math.radians(self.spec.params["sigma_az_deg"]) ** 2,
                math.radians(self.spec.params["sigma_el_deg"]) ** 2,
            ]
        )
        true_idx = CLASSES.index(target.spec.true_class)
        reported_idx = int(self.rng.choice(3, p=RF_CONFUSION[true_idx]))
        return Measurement(
            t=t,
            sensor_id=self.spec.id,
            sensor_kind=RF,
            values=values,
            covariance=covariance,
            label=CLASSES[reported_idx],
            signature=target.spec.signature,
            truth_id=target.spec.id,
            origin=self.spec.position.copy(),
        )

    def _rf_clutter(self, t: float) -> Measurement:
        half = math.radians(self.spec.fov_half_deg or 90.0)
        base_az = math.radians(self.spec.boresight_az_deg)
        base_el = math.radians(self.spec.boresight_el_deg)
        az = base_az + self.rng.uniform(-half, half)
        el = float(
            np.clip(
                base_el + self.rng.uniform(-0.5, 0.5),
                math.radians(-5.0),
                math.radians(85.0),
            )
        )
        r = math.sqrt(self.rng.uniform(0.0, 1.0)) * self.spec.max_range
        values = np.array([r, wrap_angle(az), el])
        covariance = np.diag(
            [
                self.spec.params["sigma_r"] ** 2,
                math.radians(self.spec.params["sigma_az_deg"]) ** 2,
                math.radians(self.spec.params["sigma_el_deg"]) ** 2,
            ]
        )
        label = "multirotor" if self.rng.random() < 0.5 else "fixed_wing"
        return Measurement(
            t=t,
            sensor_id=self.spec.id,
            sensor_kind=RF,
            values=values,
            covariance=covariance,
            label=label,
            signature="FHSS-2G4" if label == "multirotor" else "FHSS-900M",
            is_clutter=True,
            origin=self.spec.position.copy(),
        )

    def _eo_measurement(
        self, t: float, target: TargetRuntime, boresight_position: np.ndarray | None
    ) -> Measurement:
        state = np.concatenate([target.position, target.velocity])
        rel_state = state.copy()
        rel_state[:3] -= self.spec.position
        true_values = spherical_from_state(rel_state, with_rate=False)[1:3]
        noise = np.array(
            [
                self.rng.normal(0.0, math.radians(self.spec.params["sigma_az_deg"])),
                self.rng.normal(0.0, math.radians(self.spec.params["sigma_el_deg"])),
            ]
        )
        values = true_values + noise
        values[0] = wrap_angle(values[0])
        covariance = np.diag(
            [
                math.radians(self.spec.params["sigma_az_deg"]) ** 2,
                math.radians(self.spec.params["sigma_el_deg"]) ** 2,
            ]
        )
        true_idx = CLASSES.index(target.spec.true_class)
        reported_idx = int(self.rng.choice(3, p=EO_CONFUSION[true_idx]))
        return Measurement(
            t=t,
            sensor_id=self.spec.id,
            sensor_kind=EO,
            values=values,
            covariance=covariance,
            label=CLASSES[reported_idx],
            truth_id=target.spec.id,
            origin=self.spec.position.copy(),
        )

    def observe(
        self,
        t: float,
        targets: list[TargetRuntime],
        boresight_position: np.ndarray | None = None,
    ) -> list[Measurement]:
        spec = self.spec
        measurements: list[Measurement] = []
        active = [
            target for target in targets if target.active and not target.neutralized
        ]

        if spec.kind == RADAR:
            for target in active:
                r = float(np.linalg.norm(target.position - spec.position))
                if r > spec.max_range:
                    continue
                snr = (
                    spec.params["snr_ref"]
                    * (target.spec.rcs / spec.params["rcs_ref"])
                    * (spec.params["ref_range"] / max(r, 40.0)) ** 4
                )
                pd = float(
                    np.clip(spec.params["pd_max"] * snr / (1.0 + snr), 0.02, 0.95)
                )
                if self.rng.random() < pd:
                    measurements.append(self._radar_measurement(t, target))
            clutter_n = self.rng.poisson(spec.params["clutter_rate"])
            for _ in range(int(clutter_n)):
                measurements.append(self._radar_clutter(t))
            return measurements

        if spec.kind == RF:
            for target in active:
                if not target.spec.has_rf:
                    continue
                r = float(np.linalg.norm(target.position - spec.position))
                if r > spec.max_range or not _inside_fov(spec, target.position):
                    continue
                if self.rng.random() >= spec.params["transmit_prob"]:
                    continue
                pd = float(
                    np.clip(
                        spec.params["pd_nominal"]
                        * (1.08 - 0.38 * (r / spec.max_range) ** 2),
                        0.25,
                        0.95,
                    )
                )
                if self.rng.random() < pd:
                    measurements.append(self._rf_measurement(t, target))
            clutter_n = self.rng.poisson(spec.params["clutter_rate"])
            for _ in range(int(clutter_n)):
                measurements.append(self._rf_clutter(t))
            return measurements

        if spec.kind == EO:
            for target in active:
                r = float(np.linalg.norm(target.position - spec.position))
                if r > spec.max_range:
                    continue
                if not _inside_fov(spec, target.position, boresight_position):
                    continue
                pd = float(
                    np.clip(
                        spec.params["pd_max"]
                        * (1.1 - 0.35 * (r / spec.max_range) ** 2),
                        0.35,
                        0.95,
                    )
                )
                if self.rng.random() < pd:
                    measurements.append(
                        self._eo_measurement(t, target, boresight_position)
                    )
            return measurements

        raise ValueError(f"unsupported sensor kind: {spec.kind}")
