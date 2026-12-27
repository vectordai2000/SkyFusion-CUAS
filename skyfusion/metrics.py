"""Online tracking metrics with truth-only matching at evaluation time."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracker import Track
from .types import TargetRuntime


def _gated_matches(
    truth_positions: list[np.ndarray],
    track_positions: list[np.ndarray],
    gate: float = 220.0,
) -> list[tuple[int, int]]:
    n, m = len(truth_positions), len(track_positions)
    if n == 0 or m == 0:
        return []
    D = np.linalg.norm(
        np.asarray(truth_positions)[:, None, :]
        - np.asarray(track_positions)[None, :, :],
        axis=2,
    )
    N = n + m
    C = np.full((N, N), 1e6, dtype=float)
    C[:n, :m] = np.where(D <= gate, D - 1e6, 1e6)
    C[:n, m:][np.arange(n), np.arange(n)] = 0.0
    C[n:, :m][np.arange(m), np.arange(m)] = 0.0
    C[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(C)
    pairs: list[tuple[int, int]] = []
    for r, c in zip(rows, cols):
        if r < n and c < m and D[r, c] <= gate:
            pairs.append((int(r), int(c)))
    return pairs


class TrackingEvaluator:
    def __init__(self, horizon: float, include_tentative: bool = False) -> None:
        self.horizon = float(horizon)
        self.include_tentative = bool(include_tentative)
        self.samples = 0
        self.truth_samples = 0
        self.matched_samples = 0
        self.pos_sq_sum = 0.0
        self.vel_sq_sum = 0.0
        self.matched_pairs = 0
        self.class_correct = 0
        self.confirmed_false_samples = 0
        self.seen_confirmed_ids: set[int] = set()
        self.ever_matched_ids: set[int] = set()
        self.first_match_t: dict[int, float] = {}
        self.confirmed_first_match_t: dict[int, float] = {}
        self.last_track_for_truth: dict[int, int] = {}
        self.last_match_sample: dict[int, int] = {}
        self.id_switches = 0
        self.truth_meta: dict[int, dict] = {}
        self.post_acquisition_total = 0
        self.post_acquisition_matched = 0
        self.uav_truth_samples = 0
        self.uav_matched_samples = 0
        self.eo_verified_pairs = 0
        self.eo_verified_correct = 0

    def observe(
        self,
        t: float,
        truths: list[TargetRuntime],
        snapshot: list[Track],
    ) -> None:
        active_truth = [
            truth for truth in truths if truth.active and not truth.neutralized
        ]
        confirmed = [track for track in snapshot if track.status == "confirmed"]
        eligible = list(snapshot) if self.include_tentative else confirmed
        self.samples += 1
        self.truth_samples += len(active_truth)
        for truth in active_truth:
            if truth.spec.id in self.first_match_t:
                self.post_acquisition_total += 1
            if truth.spec.is_threat:
                self.uav_truth_samples += 1
        for track in confirmed:
            self.seen_confirmed_ids.add(track.id)

        truth_positions = [truth.position for truth in active_truth]
        track_positions = [track.x[:3] for track in eligible]
        pairs = _gated_matches(truth_positions, track_positions)
        matched_truth: set[int] = set()
        matched_track: set[int] = set()
        sample_idx = self.samples - 1

        for i, j in pairs:
            truth = active_truth[i]
            track = eligible[j]
            matched_truth.add(i)
            matched_track.add(j)
            self.matched_samples += 1
            self.matched_pairs += 1
            err = track.x[:3] - truth.position
            self.pos_sq_sum += float(np.dot(err, err))
            verr = track.x[3:6] - truth.velocity
            self.vel_sq_sum += float(np.dot(verr, verr))
            if argmax_class(track) == truth.spec.true_class:
                self.class_correct += 1
            tid = truth.spec.id
            if track.source_counts.get("eo", 0) >= 2:
                self.eo_verified_pairs += 1
                if argmax_class(track) == truth.spec.true_class:
                    self.eo_verified_correct += 1
            self.ever_matched_ids.add(track.id)
            self.truth_meta[tid] = {
                "active_from": truth.spec.active_from,
                "class": truth.spec.true_class,
                "is_threat": truth.spec.is_threat,
            }
            if tid not in self.first_match_t:
                self.first_match_t[tid] = t
                self.post_acquisition_total += 1
            if track.status == "confirmed" and tid not in self.confirmed_first_match_t:
                self.confirmed_first_match_t[tid] = t
            self.post_acquisition_matched += 1
            if truth.spec.is_threat:
                self.uav_matched_samples += 1
            # Only count a switch when the truth was also matched at the previous sample.
            previous = self.last_track_for_truth.get(tid)
            if (
                previous is not None
                and previous != track.id
                and self.last_match_sample.get(tid) == sample_idx - 1
            ):
                self.id_switches += 1
            self.last_track_for_truth[tid] = track.id
            self.last_match_sample[tid] = sample_idx

        matched_ids = {eligible[j].id for j in matched_track}
        unmatched_tracks = sum(1 for track in confirmed if track.id not in matched_ids)
        self.confirmed_false_samples += unmatched_tracks

    def summary(self) -> dict:
        n_pairs = max(self.matched_pairs, 1)
        pos_rmse = math.sqrt(self.pos_sq_sum / n_pairs) if self.matched_pairs else None
        vel_rmse = math.sqrt(self.vel_sq_sum / n_pairs) if self.matched_pairs else None
        continuity = 100.0 * self.matched_samples / max(self.truth_samples, 1)
        false_ids = len(self.seen_confirmed_ids - self.ever_matched_ids)
        delays = [
            self.first_match_t[tid] - meta["active_from"]
            for tid, meta in self.truth_meta.items()
            if tid in self.first_match_t
        ]
        confirmed_delays = [
            self.confirmed_first_match_t[tid] - meta["active_from"]
            for tid, meta in self.truth_meta.items()
            if tid in self.confirmed_first_match_t
        ]
        uav_confirmed_delays = [
            self.confirmed_first_match_t[tid] - meta["active_from"]
            for tid, meta in self.truth_meta.items()
            if tid in self.confirmed_first_match_t and meta["is_threat"]
        ]
        return {
            "position_rmse_m": pos_rmse,
            "velocity_rmse_mps": vel_rmse,
            "track_continuity_pct": continuity,
            "post_acquisition_continuity_pct": (
                100.0 * self.post_acquisition_matched / self.post_acquisition_total
                if self.post_acquisition_total
                else None
            ),
            "uav_track_continuity_pct": (
                100.0 * self.uav_matched_samples / max(self.uav_truth_samples, 1)
            ),
            "false_track_ids": false_ids,
            "false_tracks_per_min": false_ids / max(self.horizon / 60.0, 1e-9),
            "mean_unmatched_confirmed_tracks": self.confirmed_false_samples
            / max(self.samples, 1),
            "mean_first_track_delay_s": float(np.mean(delays)) if delays else None,
            "mean_confirmation_delay_s": (
                float(np.mean(confirmed_delays)) if confirmed_delays else None
            ),
            "mean_confirmation_delay_uav_s": (
                float(np.mean(uav_confirmed_delays)) if uav_confirmed_delays else None
            ),
            "classification_accuracy_pct": (
                100.0 * self.class_correct / self.matched_pairs
                if self.matched_pairs
                else None
            ),
            "classification_accuracy_after_eo_pct": (
                100.0 * self.eo_verified_correct / self.eo_verified_pairs
                if self.eo_verified_pairs
                else None
            ),
            "id_switches": int(self.id_switches),
            "active_truth_samples": int(self.truth_samples),
            "confirmed_track_ids_seen": len(self.seen_confirmed_ids),
            "matched_pairs": int(self.matched_pairs),
        }


def argmax_class(track: Track) -> str:
    classes = ("multirotor", "fixed_wing", "bird")
    return classes[int(np.argmax(track.class_probs()))]
