"""Rolling-horizon, risk-weighted assignment of abstract countermeasure resources."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracker import Track
from .types import CLASSES, ResourceSpec, ResourceState


@dataclass
class Assignment:
    id: int
    resource_id: str
    track_id: int
    t_decided: float
    t_end: float
    score: float
    p_success: float
    status: str = "active"
    t_completed: float | None = None


class Allocator:
    def __init__(
        self,
        resources: list[ResourceSpec],
        asset_center: np.ndarray,
        asset_radius: float = 150.0,
        strategy: str = "matching",
        require_eo_verification: bool = False,
        eo_verify_hits: int = 2,
    ) -> None:
        self.resources = {spec.id: spec for spec in resources}
        self.states = {spec.id: ResourceState(spec) for spec in resources}
        self.asset_center = np.asarray(asset_center, dtype=float)
        self.asset_radius = float(asset_radius)
        self.strategy = strategy
        self.require_eo_verification = bool(require_eo_verification)
        self.eo_verify_hits = int(eo_verify_hits)
        self.active: dict[str, Assignment] = {}
        self.history: list[Assignment] = []
        self.next_assignment_id = 1
        self.decision_ms: list[float] = []
        self.objectives: list[dict] = []

    def available_resources(self, t: float) -> list[ResourceState]:
        result: list[ResourceState] = []
        for state in self.states.values():
            if state.busy:
                continue
            if state.cooldown_end is not None and t < state.cooldown_end - 1e-9:
                continue
            result.append(state)
        return result

    def _candidate_benefit(
        self, t: float, track: Track, state: ResourceState
    ) -> tuple[float, float]:
        threat = track.threat
        spec = state.spec
        if threat is None or threat.score < 35.0 or threat.uav_prob < 0.55:
            return 0.0, 0.0
        probs = track.class_probs()
        p_success = float(
            sum(
                probs[i] * spec.pk_by_class.get(name, 0.0)
                for i, name in enumerate(CLASSES)
            )
        )
        if p_success < 0.05:
            return 0.0, 0.0
        # Predicted horizontal position at the end of the nominal engagement.
        p_now = track.x[:3].astype(float)
        v = track.x[3:6].astype(float)
        p_end = p_now + v * (spec.setup_s + spec.engage_s)
        dist_end = float(
            np.hypot(p_end[0] - self.asset_center[0], p_end[1] - self.asset_center[1])
        )
        if dist_end > spec.range_m:
            return 0.0, 0.0
        if (
            threat.time_to_asset is not None
            and threat.time_to_asset <= spec.setup_s + spec.engage_s + 0.15
        ):
            return 0.0, 0.0
        # Predicted position must not already be inside the protected radius.
        if (
            float(
                np.hypot(
                    p_now[0] - self.asset_center[0],
                    p_now[1] - self.asset_center[1],
                )
            )
            <= self.asset_radius
        ):
            return 0.0, 0.0
        benefit = float(threat.score * p_success)
        return benefit, p_success

    def _build_benefit(
        self, t: float, tracks: list[Track], states: list[ResourceState]
    ) -> tuple[np.ndarray, np.ndarray]:
        benefits = np.zeros((len(tracks), len(states)), dtype=float)
        p_success = np.zeros_like(benefits)
        for i, track in enumerate(tracks):
            for j, state in enumerate(states):
                value, prob = self._candidate_benefit(t, track, state)
                benefits[i, j] = value
                p_success[i, j] = prob
        return benefits, p_success

    @staticmethod
    def greedy_pairs(benefits: np.ndarray) -> list[tuple[int, int]]:
        n, m = benefits.shape
        if n == 0 or m == 0:
            return []
        track_order = sorted(
            range(n), key=lambda i: float(np.max(benefits[i])), reverse=True
        )
        used_resources: set[int] = set()
        pairs: list[tuple[int, int]] = []
        for i in track_order:
            choices = [
                (benefits[i, j], j)
                for j in range(m)
                if j not in used_resources and benefits[i, j] > 0.0
            ]
            if not choices:
                continue
            _, j = max(choices)
            used_resources.add(j)
            pairs.append((i, j))
        return pairs

    @staticmethod
    def matching_pairs(benefits: np.ndarray) -> list[tuple[int, int]]:
        n, m = benefits.shape
        if n == 0 or m == 0:
            return []
        N = n + m
        C = np.full((N, N), 1e6, dtype=float)
        feasible = benefits > 0.0
        C[:n, :m] = np.where(feasible, -benefits, 1e6)
        C[:n, m:][np.arange(n), np.arange(n)] = 0.0
        C[n:, :m][np.arange(m), np.arange(m)] = 0.0
        C[n:, m:] = 0.0
        rows, cols = linear_sum_assignment(C)
        pairs: list[tuple[int, int]] = []
        for r, c in zip(rows, cols):
            if r < n and c < m and feasible[r, c]:
                pairs.append((int(r), int(c)))
        return pairs

    def decide(self, t: float, tracks: list[Track]) -> list[Assignment]:
        started = time.perf_counter()
        engaged_track_ids = {assignment.track_id for assignment in self.active.values()}
        eligible = [
            track
            for track in tracks
            if track.status == "confirmed"
            and track.threat is not None
            and track.id not in engaged_track_ids
            and (t - track.t_updated) <= 2.6
            and (
                not self.require_eo_verification
                or track.source_counts.get("eo", 0) >= self.eo_verify_hits
            )
        ]
        states = self.available_resources(t)
        benefits, p_success = self._build_benefit(t, eligible, states)
        if benefits.size == 0 or float(np.max(benefits)) <= 0.0:
            self.decision_ms.append((time.perf_counter() - started) * 1000.0)
            self.objectives.append({"t": t, "matching": 0.0, "greedy": 0.0})
            return []

        matching_pairs = self.matching_pairs(benefits)
        greedy_pairs = self.greedy_pairs(benefits)
        matching_obj = float(sum(benefits[i, j] for i, j in matching_pairs))
        greedy_obj = float(sum(benefits[i, j] for i, j in greedy_pairs))
        self.objectives.append({"t": t, "matching": matching_obj, "greedy": greedy_obj})

        pairs = matching_pairs if self.strategy == "matching" else greedy_pairs
        new_assignments: list[Assignment] = []
        for i, j in pairs:
            track = eligible[i]
            state = states[j]
            spec = state.spec
            assignment = Assignment(
                id=self.next_assignment_id,
                resource_id=spec.id,
                track_id=track.id,
                t_decided=t,
                t_end=t + spec.setup_s + spec.engage_s,
                score=float(track.threat.score),
                p_success=float(p_success[i, j]),
            )
            self.next_assignment_id += 1
            state.busy = True
            state.target_track_id = track.id
            state.engagement_end = assignment.t_end
            self.active[spec.id] = assignment
            new_assignments.append(assignment)

        self.decision_ms.append((time.perf_counter() - started) * 1000.0)
        return new_assignments

    def finish(self, resource_id: str, t: float, success: bool) -> Assignment:
        assignment = self.active.pop(resource_id)
        assignment.status = "success" if success else "failed"
        assignment.t_completed = t
        self.history.append(assignment)
        state = self.states[resource_id]
        state.busy = False
        state.target_track_id = None
        state.engagement_end = None
        state.cooldown_end = t + state.spec.cooldown_s
        return assignment

    def due_engagements(self, t: float) -> list[str]:
        return [
            resource_id
            for resource_id, assignment in self.active.items()
            if assignment.t_end <= t + 1e-9
        ]

    def active_snapshot(self, t: float) -> list[dict]:
        snapshot: list[dict] = []
        for resource_id, assignment in self.active.items():
            state = self.states[resource_id]
            spec = state.spec
            t_engage = assignment.t_end - spec.engage_s
            snapshot.append(
                {
                    "resource_id": resource_id,
                    "track_id": assignment.track_id,
                    "phase": "prepare" if t < t_engage else "engage",
                    "remaining": max(0.0, assignment.t_end - t),
                    "p_success": round(assignment.p_success, 3),
                    "score": round(assignment.score, 1),
                }
            )
        for spec in self.resources.values():
            state = self.states[spec.id]
            if state.cooldown_end is not None and t < state.cooldown_end:
                snapshot.append(
                    {
                        "resource_id": spec.id,
                        "track_id": None,
                        "phase": "cooldown",
                        "remaining": max(0.0, state.cooldown_end - t),
                        "p_success": 0.0,
                        "score": 0.0,
                    }
                )
        return snapshot

    def timing_summary(self) -> dict:
        if not self.decision_ms:
            return {"decisions": 0, "mean_ms": 0.0, "p95_ms": 0.0}
        return {
            "decisions": len(self.decision_ms),
            "mean_ms": float(np.mean(self.decision_ms)),
            "p95_ms": float(np.percentile(self.decision_ms, 95)),
        }

    def matching_gain_summary(self) -> dict:
        positive = [o for o in self.objectives if o["greedy"] > 1e-9]
        if not positive:
            return {"decision_rounds": 0, "mean_gain_pct": 0.0, "max_gain_pct": 0.0}
        gains = [100.0 * (o["matching"] - o["greedy"]) / o["greedy"] for o in positive]
        return {
            "decision_rounds": len(positive),
            "mean_gain_pct": float(np.mean(gains)),
            "max_gain_pct": float(np.max(gains)),
        }
