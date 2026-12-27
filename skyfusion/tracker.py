"""Multi-sensor multi-target tracking: gating, assignment and adaptive EKF.

Design choices (deliberately simple enough to defend in an interview):

* One 6-D constant-velocity state per track and nonlinear measurement models
  for radar / RF / EO in each sensor's native coordinates.
* Radar anchors track birth. RF updates the state with its (large) measurement
  covariance and also contributes class evidence; ``use_rf_state=False`` keeps
  RF as an evidence-only sensor for ablation. Bearing-only EO updates the state
  after radar has anchored range.
* Global nearest-neighbour association solved with the Hungarian algorithm.
* Innovation-based adaptive process noise (not an IMM).
* M/N confirmation with time-based coasting/deletion.
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .sensors import (
    EO_CONFUSION,
    RF_CONFUSION,
    spherical_from_state,
    spherical_jacobian,
    spherical_to_cartesian,
    wrap_angle,
)
from .types import CLASSES, EO, Measurement, RADAR, RF, ThreatAssessment

CLASS_PRIOR = np.array([0.50, 0.35, 0.15])
LOG_PRIOR = np.log(CLASS_PRIOR)


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    t_birth: float
    t_updated: float
    t_state: float
    hits: int = 1
    status: str = "tentative"
    q_sigma: float = 5.0
    nis_ewma: float = 1.0
    class_log: np.ndarray = field(default_factory=lambda: LOG_PRIOR.copy())
    rf_detected: bool = False
    source_counts: Counter = field(default_factory=Counter)
    threat: ThreatAssessment | None = None
    t_confirmed: float | None = None

    def class_probs(self) -> np.ndarray:
        shifted = self.class_log - np.max(self.class_log)
        p = np.exp(shifted)
        return p / np.sum(p)

    @property
    def uav_prob(self) -> float:
        return float(self.class_probs()[0] + self.class_probs()[1])

    def predict_to(self, t: float, adaptive: bool = True) -> None:
        dt = t - self.t_state
        if dt <= 1e-12:
            return
        sigma_a = float(self.q_sigma) if adaptive else 2.0
        F = np.eye(6)
        F[:3, 3:6] = np.eye(3) * dt
        q = sigma_a**2
        block = np.array(
            [
                [dt**3 / 3.0, dt**2 / 2.0],
                [dt**2 / 2.0, dt],
            ]
        )
        Q = q * np.kron(block, np.eye(3))
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t_state = t

    def update(
        self,
        t: float,
        z: np.ndarray,
        R: np.ndarray,
        H: np.ndarray,
        h: np.ndarray,
        angle_idx: list[int],
        sensor_kind: str,
        adaptive: bool,
        label: str | None,
        q_min: float,
        q_max: float,
        nis_alpha: float,
    ) -> float:
        nu = z - h
        for idx in angle_idx:
            nu[idx] = wrap_angle(float(nu[idx]))
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T) + np.eye(S.shape[0]) * 1e-9
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ nu
        I = np.eye(6)
        A = I - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        nis = float(nu @ np.linalg.solve(S, nu))
        dof = len(z)
        if adaptive:
            self.nis_ewma = (1.0 - nis_alpha) * self.nis_ewma + nis_alpha * (nis / dof)
            ratio = float(np.clip((self.nis_ewma - 1.15) / 4.5, 0.0, 1.0))
            self.q_sigma = q_min + (q_max - q_min) * ratio
        else:
            self.q_sigma = 2.0
        self.t_updated = t
        self.t_state = max(self.t_state, t)
        self.hits += 1
        self.source_counts[sensor_kind] += 1
        if sensor_kind == RF:
            self.rf_detected = True
        if label is not None:
            self._fuse_class(sensor_kind, label)
        return nis

    def _fuse_class(self, sensor_kind: str, label: str) -> None:
        if label not in CLASSES:
            return
        col = CLASSES.index(label)
        if sensor_kind == EO:
            likelihood = np.maximum(EO_CONFUSION[:, col], 1e-6)
        elif sensor_kind == RF:
            emission = np.array([0.95, 0.95, 0.015])
            likelihood = np.maximum(RF_CONFUSION[:, col], 1e-6) * emission
        else:
            return
        self.class_log = self.class_log + np.log(likelihood)
        self.class_log -= np.max(self.class_log)

    def add_evidence(self, t: float, sensor_kind: str, label: str | None) -> None:
        """Add detection/classification evidence without a kinematic update.

        Used for RF when its coarse localisation is retained as a cue/ID source
        but not trusted as a position measurement.
        """

        self.t_updated = t
        self.hits += 1
        self.source_counts[sensor_kind] += 1
        if sensor_kind == RF:
            self.rf_detected = True
        if label is not None:
            self._fuse_class(sensor_kind, label)


class MultiSensorTracker:
    def __init__(
        self,
        adaptive_q: bool = True,
        q_min: float = 1.0,
        q_max: float = 8.0,
        nis_alpha: float = 0.12,
        confirm_hits: int = 3,
        use_rf_state: bool = True,
        eo_state_min_radar_hits: int = 3,
        tentative_timeout: float = 12.0,
        confirmed_timeout: float = 6.0,
        max_tracks: int = 80,
        max_range_for_birth: float = 1800.0,
    ) -> None:
        self.adaptive_q = adaptive_q
        self.q_min = q_min
        self.q_max = q_max
        self.nis_alpha = nis_alpha
        self.confirm_hits = confirm_hits
        self.use_rf_state = use_rf_state
        self.eo_state_min_radar_hits = eo_state_min_radar_hits
        self.tentative_timeout = tentative_timeout
        self.confirmed_timeout = confirmed_timeout
        self.max_tracks = max_tracks
        self.max_range_for_birth = max_range_for_birth
        self.tracks: list[Track] = []
        self.next_id = 1
        self.scan_stats: list[dict] = []

    # ------------------------------------------------------------------ gating
    @staticmethod
    def _native(
        measurement: Measurement,
    ) -> tuple[np.ndarray, np.ndarray, list[int], bool]:
        if measurement.sensor_kind == RADAR:
            return (
                measurement.values[0:4],
                measurement.covariance[0:4, 0:4],
                [1, 2],
                True,
            )
        if measurement.sensor_kind == RF:
            return (
                measurement.values[0:3],
                measurement.covariance[0:3, 0:3],
                [1, 2],
                False,
            )
        if measurement.sensor_kind == EO:
            return (
                measurement.values[0:2],
                measurement.covariance[0:2, 0:2],
                [0, 1],
                False,
            )
        raise ValueError(f"unsupported sensor: {measurement.sensor_kind}")

    def _predicted_measurement(
        self, track: Track, measurement: Measurement
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
        z, R, angle_idx, with_rate = self._native(measurement)
        origin = (
            np.zeros(3)
            if measurement.origin is None
            else np.asarray(measurement.origin, dtype=float)
        )
        rel_state = track.x.copy()
        rel_state[:3] -= origin
        if measurement.sensor_kind == EO:
            h = spherical_from_state(rel_state, with_rate=False)[1:3]
            H = spherical_jacobian(rel_state, with_rate=False)[1:3, :]
        elif measurement.sensor_kind == RF:
            h = spherical_from_state(rel_state, with_rate=False)
            H = spherical_jacobian(rel_state, with_rate=False)
        else:
            h = spherical_from_state(rel_state, with_rate=with_rate)
            H = spherical_jacobian(rel_state, with_rate=with_rate)
        return z, R, h, H, angle_idx

    def _gate(
        self, track: Track, measurement: Measurement
    ) -> tuple[
        bool, float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]
    ]:
        z, R, h, H, angle_idx = self._predicted_measurement(track, measurement)
        nu = z - h
        for idx in angle_idx:
            nu[idx] = wrap_angle(float(nu[idx]))
        S = H @ track.P @ H.T + R
        S = 0.5 * (S + S.T) + np.eye(S.shape[0]) * 1e-9
        d2 = float(nu @ np.linalg.solve(S, nu))
        threshold = {4: 40.0, 3: 32.0, 2: 24.0}.get(len(z), 24.0)
        # Mahalanobis gating alone is too permissive for a young track with a
        # huge covariance (it can "steal" another target's measurement). Add
        # conservative physical gates in each sensor's native coordinates.
        if measurement.sensor_kind == RADAR:
            rng = max(float(measurement.values[0]), 100.0)
            physics_ok = (
                abs(float(nu[0])) <= 300.0
                and rng * abs(float(nu[1])) <= 140.0
                and rng * abs(float(nu[2])) <= 140.0
                and abs(float(nu[3])) <= 35.0
            )
        elif measurement.sensor_kind == RF:
            rng = max(float(measurement.values[0]), 100.0)
            physics_ok = (
                abs(float(nu[0])) <= 450.0
                and rng * abs(float(nu[1])) <= 250.0
                and rng * abs(float(nu[2])) <= 250.0
            )
        else:
            physics_ok = math.hypot(float(nu[0]), float(nu[1])) <= math.radians(4.0)
        return (d2 <= threshold and physics_ok), d2, (z, R, h, H, angle_idx)

    @staticmethod
    def _assign(cost: np.ndarray, valid: np.ndarray) -> list[tuple[int, int]]:
        """Square padded assignment so every track/measurement may stay unmatched."""

        n, m = cost.shape
        if n == 0 or m == 0:
            return []
        big = 1e6
        N = n + m
        C = np.full((N, N), big)
        # Every feasible pair is worth far more than the diagnostic d^2 term, so
        # the solver maximises cardinality first and then minimises d^2.
        C[:n, :m] = np.where(valid, cost - 1e6, big)
        C[:n, m:][np.arange(n), np.arange(n)] = 0.0
        C[n:, :m][np.arange(m), np.arange(m)] = 0.0
        C[n:, m:] = 0.0
        rows, cols = linear_sum_assignment(C)
        pairs: list[tuple[int, int]] = []
        for r, c in zip(rows, cols):
            if r < n and c < m and valid[r, c]:
                pairs.append((int(r), int(c)))
        return pairs

    # --------------------------------------------------------------- lifecycle
    def _birth(self, measurement: Measurement, t: float) -> None:
        if len(self.tracks) >= self.max_tracks:
            return
        if measurement.sensor_kind != RADAR:
            return  # RF is too coarse for 3D birth; bearing-only EO cannot set range
        origin = (
            np.zeros(3)
            if measurement.origin is None
            else np.asarray(measurement.origin, dtype=float)
        )
        rel_pos = spherical_to_cartesian(measurement.values[0:3])
        pos = rel_pos + origin
        if np.linalg.norm(pos) > self.max_range_for_birth:
            return
        # Jacobian of the position part at the raw range/az/el measurement.
        raw_state = np.array([rel_pos[0], rel_pos[1], rel_pos[2], 0.0, 0.0, 0.0])
        Jpos = spherical_jacobian(raw_state, with_rate=False)[:3, :3]
        Ppos = Jpos @ measurement.covariance[:3, :3] @ Jpos.T
        P = np.zeros((6, 6))
        P[:3, :3] = Ppos + np.eye(3) * 4.0
        # A finite generic low-speed-air-target velocity prior is important:
        # with bearing-only EO updates, an "uninformative" velocity covariance
        # creates position-velocity cross-covariance that can be misread as
        # vertical acceleration.
        velocity = np.zeros(3)
        r = float(np.linalg.norm(rel_pos))
        if r > 1e-6:
            velocity = (rel_pos / r) * float(measurement.values[3]) * 0.6
        P[3:, 3:] = np.eye(3) * (12.0**2)
        track = Track(
            id=self.next_id,
            x=np.concatenate([pos, velocity]),
            P=P,
            t_birth=t,
            t_updated=t,
            t_state=t,
            hits=1,
            status="tentative",
            q_sigma=2.5 if self.adaptive_q else 2.0,
        )
        track.source_counts[measurement.sensor_kind] += 1
        self.tracks.append(track)
        self.next_id += 1

    def _prune(self, t: float) -> None:
        kept: list[Track] = []
        for track in self.tracks:
            if track.status == "tentative":
                if t - track.t_birth > self.tentative_timeout:
                    continue
            elif t - track.t_updated > self.confirmed_timeout:
                continue
            kept.append(track)
        self.tracks = kept

    def remove_track(self, track_id: int) -> None:
        self.tracks = [track for track in self.tracks if track.id != track_id]

    def _maybe_confirm(self, track: Track, t: float) -> None:
        if track.status != "tentative":
            return
        # Three coherent observations are required before a track is exposed to
        # the decision layer. A 2-hit radar+RF shortcut was tested and produced
        # too many ghost tracks under the synthetic clutter rate.
        if track.hits >= self.confirm_hits and track.source_counts.get("radar", 0) >= 2:
            track.status = "confirmed"
            if track.t_confirmed is None:
                track.t_confirmed = t

    def _associate(
        self,
        tracks: list[Track],
        measurements: list[Measurement],
    ) -> tuple[list[tuple[int, int]], dict[tuple[int, int], tuple]]:
        if not tracks or not measurements:
            return [], {}
        cost = np.full((len(tracks), len(measurements)), 1e6)
        valid = np.zeros_like(cost, dtype=bool)
        cached: dict[tuple[int, int], tuple] = {}
        for i, track in enumerate(tracks):
            for j, meas in enumerate(measurements):
                ok, d2, native = self._gate(track, meas)
                if ok:
                    valid[i, j] = True
                    cost[i, j] = d2
                    cached[(i, j)] = native
        return self._assign(cost, valid), cached

    # ------------------------------------------------------------------- scan
    def process_scan(
        self, sensor_kind: str, t: float, measurements: list[Measurement]
    ) -> dict:
        started = time.perf_counter()
        self._prune(t)

        # RF evidence-only branch: use predicted copies for gating, but commit
        # detection/class evidence without touching the kinematic filter state.
        if sensor_kind == RF and not self.use_rf_state:
            info = {
                "n_tracks": len(self.tracks),
                "n_measurements": len(measurements),
                "n_match": 0,
                "n_birth": 0,
                "assigned": [],
            }
            copies: list[Track] = []
            for track in self.tracks:
                copied = copy.deepcopy(track)
                copied.predict_to(t, adaptive=self.adaptive_q)
                copies.append(copied)
            pairs, _ = self._associate(copies, measurements)
            for i, j in pairs:
                track = self.tracks[i]
                meas = measurements[j]
                track.add_evidence(t, meas.sensor_kind, meas.label)
                self._maybe_confirm(track, t)
                info["assigned"].append((track.id, meas.truth_id))
            info["n_match"] = len(pairs)
            self._prune(t)
            info["n_tracks_after"] = len(self.tracks)
            info["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
            self.scan_stats.append(info)
            return info

        for track in self.tracks:
            track.predict_to(t, adaptive=self.adaptive_q)

        info = {
            "n_tracks": len(self.tracks),
            "n_measurements": len(measurements),
            "n_match": 0,
            "n_birth": 0,
            "assigned": [],
        }
        pairs, cached = self._associate(self.tracks, measurements)

        matched_tracks: set[int] = set()
        matched_measurements: set[int] = set()
        for i, j in pairs:
            track = self.tracks[i]
            meas = measurements[j]
            # A bearing-only EO update is only applied once radar has anchored
            # range on at least three scans. Before that EO contributes class
            # evidence but cannot safely pull the kinematic state.
            if (
                meas.sensor_kind == EO
                and track.source_counts.get("radar", 0) < self.eo_state_min_radar_hits
            ):
                track.add_evidence(t, meas.sensor_kind, meas.label)
                self._maybe_confirm(track, t)
                matched_tracks.add(i)
                matched_measurements.add(j)
                info["assigned"].append((track.id, meas.truth_id))
                continue
            z, R, h, H, angle_idx = cached[(i, j)]
            track.update(
                t=t,
                z=z,
                R=R,
                H=H,
                h=h,
                angle_idx=angle_idx,
                sensor_kind=meas.sensor_kind,
                adaptive=self.adaptive_q,
                label=meas.label,
                q_min=self.q_min,
                q_max=self.q_max,
                nis_alpha=self.nis_alpha,
            )
            self._maybe_confirm(track, t)
            matched_tracks.add(i)
            matched_measurements.add(j)
            info["assigned"].append((track.id, meas.truth_id))
        info["n_match"] = len(pairs)

        # Radar-anchored birth: RF and EO reports update existing tracks only.
        for j, meas in enumerate(measurements):
            if j in matched_measurements:
                continue
            before = len(self.tracks)
            if meas.sensor_kind == RADAR:
                self._birth(meas, t)
                if len(self.tracks) > before:
                    info["n_birth"] += 1

        self._prune(t)
        info["n_tracks_after"] = len(self.tracks)
        info["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
        self.scan_stats.append(info)
        return info

    # --------------------------------------------------------------- snapshots
    def snapshot(self, t: float) -> list[Track]:
        out: list[Track] = []
        for track in self.tracks:
            copied = copy.deepcopy(track)
            copied.predict_to(t, adaptive=self.adaptive_q)
            out.append(copied)
        return out

    def timing_summary(self) -> dict:
        elapsed = [s["elapsed_ms"] for s in self.scan_stats]
        if not elapsed:
            return {"scans": 0, "mean_ms": 0.0, "p95_ms": 0.0}
        return {
            "scans": len(elapsed),
            "mean_ms": float(np.mean(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95)),
        }
