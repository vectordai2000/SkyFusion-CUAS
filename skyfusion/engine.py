"""Closed-loop simulation engine: truth, sensors, tracking, threat and allocation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .allocator import Allocator
from .metrics import TrackingEvaluator
from .scenarios import build_scenario
from .sensors import SensorModel
from .threat import assess_threat
from .tracker import MultiSensorTracker, Track
from .types import CLASSES, EO, TargetRuntime

SENSOR_NAMES = {"radar": "雷达", "rf": "射频", "eo": "光电"}


@dataclass
class SimulationConfig:
    scenario: str = "raid"
    seed: int = 0
    sensors: tuple[str, ...] | None = None
    adaptive_q: bool = True
    use_rf_state: bool = True
    strategy: str = "matching"
    enable_engagement: bool = True
    evaluate_all_tracks: bool = False
    record_frames: bool = True
    frame_period: float = 0.2
    metric_period: float = 0.5
    horizon: float | None = None
    variant: str = "full"


def _r(values: Any, digits: int = 2) -> list[float]:
    return [round(float(value), digits) for value in np.asarray(values).ravel()]


class Engine:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.scenario = build_scenario(config.scenario, config.seed)
        if config.horizon is not None:
            self.scenario.horizon = float(config.horizon)
        self.horizon = float(self.scenario.horizon)
        self.dt = float(self.scenario.dt)
        self.rng_outcome = np.random.default_rng(config.seed * 7919 + 13)
        self.tracker = MultiSensorTracker(
            adaptive_q=config.adaptive_q, use_rf_state=config.use_rf_state
        )
        allowed = set(config.sensors) if config.sensors is not None else None
        eo_selected = EO in allowed if allowed is not None else True
        self.allocator = Allocator(
            self.scenario.resources,
            self.scenario.asset.center,
            self.scenario.asset.radius,
            strategy=config.strategy,
            require_eo_verification=eo_selected,
            eo_verify_hits=2,
        )
        self.evaluator = TrackingEvaluator(
            self.horizon, include_tentative=config.evaluate_all_tracks
        )
        self.enable_engagement = bool(config.enable_engagement)

        self.runtimes: list[TargetRuntime] = []
        for spec in self.scenario.targets:
            first = spec.waypoints[0]
            position = np.array([first.x, first.y, first.z], dtype=float)
            if len(spec.waypoints) > 1:
                second = spec.waypoints[1]
                delta = np.array([second.x, second.y, second.z]) - position
                norm = float(np.linalg.norm(delta))
                velocity = delta / norm * second.speed if norm > 1e-9 else np.zeros(3)
            else:
                velocity = np.zeros(3)
            self.runtimes.append(
                TargetRuntime(spec=spec, position=position, velocity=velocity)
            )

        self.sensor_models: list[SensorModel] = []
        self.due: dict[float, list[int]] = {}
        for idx, spec in enumerate(self.scenario.sensors):
            if allowed is not None and spec.kind not in allowed:
                continue
            model = SensorModel(spec, seed=config.seed * 1009 + idx * 97 + 17)
            model_idx = len(self.sensor_models)
            self.sensor_models.append(model)
            t = spec.offset
            while t <= self.horizon + 1e-9:
                self.due.setdefault(round(t, 4), []).append(model_idx)
                t += spec.scan_period

        self.decision_times = self._times_from(self.scenario.decision_period)
        self.sample_times = self._times_from(config.metric_period)
        self.frame_times = self._times_from(config.frame_period)
        self.events: list[dict[str, Any]] = []
        self.engagement_log: dict[int, dict[str, Any]] = {}
        self.threat_timeline: list[dict[str, Any]] = []
        self.neutralized_truth_ids: set[int] = set()
        self.leak_truth_ids: set[int] = set()
        self.seen_confirmed_ids: set[int] = set()
        self.max_threat_seen = 0.0

    def _times_from(self, period: float) -> set[float]:
        n = int(math.floor(self.horizon / period + 1e-9))
        return {round(k * period, 4) for k in range(n + 1)}

    # ---------------------------------------------------------------- lifecycle
    def _add_event(self, t: float, kind: str, text: str, **extra: Any) -> None:
        event: dict[str, Any] = {"t": round(float(t), 2), "kind": kind, "text": text}
        event.update(extra)
        self.events.append(event)

    def _activate_targets(self, t: float) -> None:
        for truth in self.runtimes:
            if (
                not truth.active
                and not truth.neutralized
                and t >= truth.spec.active_from - 1e-9
            ):
                truth.active = True
                self._add_event(
                    t,
                    "activate",
                    f"目标 {truth.spec.callsign} 进入监视区",
                    target_id=truth.spec.id,
                )

    def _step_targets(self, dt: float, next_time: float) -> None:
        for truth in self.runtimes:
            if not truth.active or truth.neutralized:
                continue
            remaining = dt
            waypoints = truth.spec.waypoints
            guard = 0
            while remaining > 1e-9 and guard < 6:
                guard += 1
                if truth.waypoint_index >= len(waypoints):
                    truth.velocity = np.zeros(3)
                    break
                wp = waypoints[truth.waypoint_index]
                target = np.array([wp.x, wp.y, wp.z], dtype=float)
                delta = target - truth.position
                distance = float(np.linalg.norm(delta))
                if distance < 1e-9:
                    truth.waypoint_index += 1
                    continue
                direction = delta / distance
                speed = float(wp.speed)
                truth.velocity = direction * speed
                if speed * remaining >= distance:
                    truth.position = target
                    remaining -= distance / max(speed, 1e-9)
                    truth.waypoint_index += 1
                    if truth.waypoint_index >= len(waypoints):
                        truth.velocity = np.zeros(3)
                else:
                    truth.position = truth.position + direction * speed * remaining
                    remaining = 0.0
                self._check_asset_entry(truth, next_time)

    def _check_asset_entry(self, truth: TargetRuntime, event_time: float) -> None:
        if (
            not truth.spec.is_threat
            or not truth.active
            or truth.neutralized
            or truth.reached_asset
        ):
            return
        d = float(
            np.hypot(
                truth.position[0] - self.scenario.asset.center[0],
                truth.position[1] - self.scenario.asset.center[1],
            )
        )
        if d <= self.scenario.asset.radius:
            truth.reached_asset = True
            self.leak_truth_ids.add(truth.spec.id)
            self._add_event(
                event_time,
                "breach",
                f"{truth.spec.callsign} 进入保护区半径 {self.scenario.asset.radius:.0f} m",
                target_id=truth.spec.id,
            )

    # ---------------------------------------------------------------- sensors
    def _eo_boresight(self, t: float, model: SensorModel) -> np.ndarray | None:
        spec = model.spec
        snap = self.tracker.snapshot(t)
        best: Track | None = None
        best_score = -1.0
        for track in snap:
            if track.status != "confirmed":
                continue
            if t - track.t_updated > 3.5:
                continue
            if float(np.linalg.norm(track.x[:3] - spec.position)) > spec.max_range:
                continue
            score = assess_threat(track, self.scenario.asset).score
            if score > best_score:
                best_score = score
                best = track
        return None if best is None else best.x[:3].copy()

    def _process_sensors(self, t: float) -> None:
        for model_idx in self.due.get(t, []):
            model = self.sensor_models[model_idx]
            boresight = None
            if model.spec.kind == EO:
                boresight = self._eo_boresight(t, model)
            measurements = model.observe(t, self.runtimes, boresight)
            self.tracker.process_scan(model.spec.kind, t, measurements)
            # Confirmation events describe sensor-level evidence, not truth IDs.
            for track in self.tracker.tracks:
                if (
                    track.status == "confirmed"
                    and track.id not in self.seen_confirmed_ids
                ):
                    self.seen_confirmed_ids.add(track.id)
                    sources = "/".join(
                        SENSOR_NAMES.get(kind, kind)
                        for kind in track.source_counts.keys()
                    )
                    self._add_event(
                        t,
                        "confirm",
                        f"航迹 T{track.id:02d} 确认 · 证据来源：{sources}",
                        track_id=track.id,
                    )

    # ------------------------------------------------------------- engagement
    def _complete_due_engagements(self, t: float) -> None:
        for resource_id in self.allocator.due_engagements(t):
            assignment = self.allocator.active.get(resource_id)
            if assignment is None:
                continue
            spec = self.allocator.states[resource_id].spec
            snap_by_id = {track.id: track for track in self.tracker.snapshot(t)}
            track = snap_by_id.get(assignment.track_id)
            truth_target: TargetRuntime | None = None
            if track is not None:
                candidates = [
                    truth
                    for truth in self.runtimes
                    if truth.active and not truth.neutralized
                ]
                if candidates:
                    truth_target = min(
                        candidates,
                        key=lambda truth: float(
                            np.linalg.norm(truth.position - track.x[:3])
                        ),
                    )
                    if (
                        float(np.linalg.norm(truth_target.position - track.x[:3]))
                        > 160.0
                    ):
                        truth_target = None

            success = False
            note = ""
            if truth_target is None or track is None:
                note = "无对应真实目标（疑似虚警或航迹已消失）"
            else:
                dist_asset = float(
                    np.hypot(
                        truth_target.position[0] - self.scenario.asset.center[0],
                        truth_target.position[1] - self.scenario.asset.center[1],
                    )
                )
                if dist_asset > spec.range_m * 1.05:
                    note = "目标已超出处置单元作用范围"
                else:
                    pk = float(spec.pk_by_class.get(truth_target.spec.true_class, 0.0))
                    if self.rng_outcome.random() < pk:
                        success = True
                    else:
                        note = "处置未奏效，目标仍在跟踪中"

            if success and truth_target is not None:
                truth_target.neutralized = True
                truth_target.active = False
                truth_target.velocity = np.zeros(3)
                self.neutralized_truth_ids.add(truth_target.spec.id)
                self.tracker.remove_track(assignment.track_id)

            finished = self.allocator.finish(resource_id, t, success)
            log = self.engagement_log.get(finished.id)
            if log is not None:
                log["status"] = finished.status
                log["t_completed"] = round(t, 3)
                log["success"] = bool(success)
                log["note"] = note
                if truth_target is not None:
                    log["target_id"] = truth_target.spec.id

            if success and truth_target is not None:
                self._add_event(
                    t,
                    "success",
                    f"{spec.id} 处置成功：{truth_target.spec.callsign} 被判定失效",
                    resource_id=spec.id,
                    track_id=assignment.track_id,
                    target_id=truth_target.spec.id,
                )
            else:
                self._add_event(
                    t,
                    "failed",
                    f"{spec.id} 处置未成功：{note}",
                    resource_id=spec.id,
                    track_id=assignment.track_id,
                )

    def _decide(self, t: float) -> None:
        snap = self.tracker.snapshot(t)
        by_id = {track.id: track for track in self.tracker.tracks}
        for track in snap:
            if track.status == "confirmed":
                assessment = assess_threat(track, self.scenario.asset)
                track.threat = assessment
                original = by_id.get(track.id)
                if original is not None:
                    original.threat = assessment
        new_assignments = self.allocator.decide(t, snap)
        for assignment in new_assignments:
            spec = self.allocator.states[assignment.resource_id].spec
            log = {
                "id": assignment.id,
                "resource_id": assignment.resource_id,
                "resource_name": spec.name,
                "track_id": assignment.track_id,
                "t_start": round(t, 3),
                "t_decided": round(t, 3),
                "t_end": round(assignment.t_end, 3),
                "setup_s": spec.setup_s,
                "engage_s": spec.engage_s,
                "score": round(assignment.score, 2),
                "p_success": round(assignment.p_success, 3),
                "status": "active",
                "t_completed": None,
                "success": None,
                "note": "",
            }
            self.engagement_log[assignment.id] = log
            self._add_event(
                t,
                "assign",
                f"{spec.id} → T{assignment.track_id:02d} · 威胁 {assignment.score:.0f} · 预估成功率 {assignment.p_success:.2f}",
                resource_id=spec.id,
                track_id=assignment.track_id,
                assignment_id=assignment.id,
            )

    # ---------------------------------------------------------------- records
    def _track_to_dict(self, track: Track, t: float) -> dict[str, Any]:
        p2 = track.P[:2, :2]
        if track.status == "confirmed":
            if track.threat is None:
                track.threat = assess_threat(track, self.scenario.asset)
        probs = track.class_probs()
        return {
            "id": track.id,
            "x": [round(float(v), 2) for v in track.x],
            "cov2": _r([p2[0, 0], p2[0, 1], p2[1, 1]], 1),
            "status": track.status,
            "coasting": bool(t - track.t_updated > 2.3),
            "age": round(t - track.t_birth, 2),
            "hits": int(track.hits),
            "sources": {
                SENSOR_NAMES.get(kind, kind): int(count)
                for kind, count in track.source_counts.items()
            },
            "class_probs": {
                name: round(float(probs[i]), 4) for i, name in enumerate(CLASSES)
            },
            "uav_prob": round(float(probs[0] + probs[1]), 4),
            "rf_detected": bool(track.rf_detected),
            "threat": track.threat.to_dict() if track.threat is not None else None,
        }

    def _make_frame(self, t: float) -> dict[str, Any]:
        snap = self.tracker.snapshot(t)
        tracks = [self._track_to_dict(track, t) for track in snap]
        truths = [
            {
                "id": truth.spec.id,
                "callsign": truth.spec.callsign,
                "class": truth.spec.true_class,
                "threat": bool(truth.spec.is_threat),
                "x": _r(truth.position, 1),
            }
            for truth in self.runtimes
            if truth.active and not truth.neutralized
        ]
        confirmed_threats = [
            track["threat"]["score"]
            for track in tracks
            if track["status"] == "confirmed" and track["threat"] is not None
        ]
        return {
            "t": round(float(t), 2),
            "truth": truths,
            "tracks": tracks,
            "engagements": self.allocator.active_snapshot(t),
            "stats": {
                "confirmed": sum(
                    1 for track in tracks if track["status"] == "confirmed"
                ),
                "tentative": sum(
                    1 for track in tracks if track["status"] == "tentative"
                ),
                "max_threat": (
                    round(max(confirmed_threats), 1) if confirmed_threats else 0.0
                ),
                "mean_threat": (
                    round(float(np.mean(confirmed_threats)), 1)
                    if confirmed_threats
                    else 0.0
                ),
                "neutralized": len(self.neutralized_truth_ids),
                "leaks": len(self.leak_truth_ids),
                "engaging": len(self.allocator.active),
            },
        }

    # ------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        steps = int(round(self.horizon / self.dt))
        frames: list[dict[str, Any]] = []
        for step in range(steps + 1):
            t = round(step * self.dt, 4)
            if step > 0 and self.enable_engagement:
                self._complete_due_engagements(t)
            self._activate_targets(t)
            self._process_sensors(t)
            if t in self.decision_times and self.enable_engagement:
                self._decide(t)
            if t in self.sample_times:
                snapshot = self.tracker.snapshot(t)
                for track in snapshot:
                    if track.status == "confirmed":
                        track.threat = assess_threat(track, self.scenario.asset)
                self.evaluator.observe(t, self.runtimes, snapshot)
                scores = [
                    track.threat.score
                    for track in snapshot
                    if track.status == "confirmed" and track.threat is not None
                ]
                self.threat_timeline.append(
                    {
                        "t": round(t, 2),
                        "max": round(max(scores), 1) if scores else 0.0,
                        "mean": round(float(np.mean(scores)), 1) if scores else 0.0,
                        "confirmed": len(scores),
                    }
                )
                if scores:
                    self.max_threat_seen = max(self.max_threat_seen, max(scores))
            if self.config.record_frames and t in self.frame_times:
                frames.append(self._make_frame(t))
            if step < steps:
                self._step_targets(self.dt, round((step + 1) * self.dt, 4))

        metrics = self._final_metrics()
        return self._result(metrics, frames)

    def _final_metrics(self) -> dict[str, Any]:
        summary = self.evaluator.summary()
        uav_specs = [spec for spec in self.scenario.targets if spec.is_threat]
        neutralized = len(self.neutralized_truth_ids)
        leaks = len(self.leak_truth_ids)
        finished = [
            log for log in self.engagement_log.values() if log["status"] != "active"
        ]
        successes = sum(1 for log in finished if log["status"] == "success")
        active_time = sum(
            (log["setup_s"] + log["engage_s"]) for log in self.engagement_log.values()
        )
        summary.update(
            {
                "variant": self.config.variant,
                "scenario": self.config.scenario,
                "seed": self.config.seed,
                "sensors": [m.spec.kind for m in self.sensor_models],
                "adaptive_q": bool(self.config.adaptive_q),
                "rf_state_fusion": bool(self.config.use_rf_state),
                "engagement_enabled": self.enable_engagement,
                "evaluate_all_tracks": bool(self.config.evaluate_all_tracks),
                "allocation_strategy": self.config.strategy,
                "horizon_s": self.horizon,
                "uav_targets": len(uav_specs),
                "neutralized_uav": neutralized,
                "neutralization_rate_pct": 100.0 * neutralized / max(len(uav_specs), 1),
                "leaks": leaks,
                "leak_rate_pct": 100.0 * leaks / max(len(uav_specs), 1),
                "engagements": len(self.engagement_log),
                "engagements_completed": len(finished),
                "engagement_successes": successes,
                "engagement_success_rate_pct": (
                    100.0 * successes / len(finished) if finished else None
                ),
                "max_threat_score": round(self.max_threat_seen, 2),
                "resource_active_time_s": round(active_time, 2),
                "resource_utilization_pct": 100.0
                * active_time
                / max(len(self.scenario.resources) * self.horizon, 1e-9),
                "tracker_timing_ms": self.tracker.timing_summary(),
                "allocator_timing_ms": self.allocator.timing_summary(),
                "allocation_gain": self.allocator.matching_gain_summary(),
            }
        )
        return summary

    def _result(
        self, metrics: dict[str, Any], frames: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return {
            "scenario": {
                "name": self.scenario.name,
                "title": self.scenario.title,
                "horizon": self.horizon,
                "seed": self.config.seed,
                "map": {
                    "width": self.scenario.map_width,
                    "height": self.scenario.map_height,
                },
                "asset": {
                    "name": self.scenario.asset.name,
                    "center": _r(self.scenario.asset.center, 1),
                    "radius": self.scenario.asset.radius,
                },
                "targets": [
                    {
                        "id": spec.id,
                        "callsign": spec.callsign,
                        "class": spec.true_class,
                        "is_threat": spec.is_threat,
                        "priority": spec.priority,
                        "active_from": round(spec.active_from, 2),
                    }
                    for spec in self.scenario.targets
                ],
                "sensors": [
                    {
                        "id": model.spec.id,
                        "kind": model.spec.kind,
                        "position": _r(model.spec.position, 1),
                        "max_range": model.spec.max_range,
                        "scan_period": model.spec.scan_period,
                        "fov_half_deg": model.spec.fov_half_deg,
                        "boresight_az_deg": model.spec.boresight_az_deg,
                        "boresight_el_deg": model.spec.boresight_el_deg,
                    }
                    for model in self.sensor_models
                ],
                "resources": [
                    {
                        **asdict(spec),
                        "position": _r(self.scenario.asset.center, 1),
                    }
                    for spec in self.scenario.resources
                ],
            },
            "config": asdict(self.config),
            "metrics": metrics,
            "frames": frames,
            "events": self.events,
            "engagements": list(self.engagement_log.values()),
            "threat_timeline": self.threat_timeline,
        }


def simulate(config: SimulationConfig | None = None) -> dict[str, Any]:
    return Engine(config or SimulationConfig()).run()
