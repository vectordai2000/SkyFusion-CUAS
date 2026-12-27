"""Interpretable, geometry-grounded threat assessment for tracked objects."""

from __future__ import annotations

import math

import numpy as np

from .tracker import Track
from .types import Asset, ThreatAssessment

WEIGHTS = {
    "proximity": 0.27,
    "closing": 0.22,
    "urgency": 0.20,
    "speed": 0.12,
    "altitude": 0.08,
    "rf": 0.05,
    "quality": 0.06,
}

FACTOR_NAMES = {
    "proximity": "CPA 逼近度",
    "closing": "径向接近速度",
    "urgency": "时间压力",
    "speed": "速度",
    "altitude": "低空程度",
    "rf": "射频证据",
    "quality": "航迹质量",
}


def level_for(score: float) -> str:
    if score >= 75.0:
        return "critical"
    if score >= 55.0:
        return "high"
    if score >= 35.0:
        return "medium"
    return "low"


def assess_threat(
    track: Track, asset: Asset, horizon: float = 20.0
) -> ThreatAssessment:
    p = track.x[:3]
    v = track.x[3:6]
    d = (p[:2] - asset.center[:2]).astype(float)
    vxy = v[:2].astype(float)
    dist_now = float(np.linalg.norm(d))
    speed2 = float(np.dot(vxy, vxy))
    speed = float(np.hypot(vxy[0], vxy[1]))
    radius = float(asset.radius)

    raw_tau = float(-np.dot(d, vxy) / speed2) if speed2 > 1e-9 else 0.0
    tau = float(np.clip(raw_tau, 0.0, horizon))
    cpa = float(np.linalg.norm(d + tau * vxy))
    approaching_now = float(np.dot(d, vxy)) < 0.0
    closing_speed = max(0.0, -float(np.dot(d, vxy)) / max(dist_now, 1e-6))

    time_to_asset: float | None = None
    if dist_now <= radius:
        cpa = 0.0
        time_to_asset = 0.0
    elif speed2 > 1e-9:
        # Solve |d + v*t|^2 = R^2 for the earliest future zone entry.
        b = float(np.dot(d, vxy))
        c = float(np.dot(d, d) - radius * radius)
        disc = b * b - speed2 * c
        if disc >= 0.0 and b < 0.0:
            t_hit = (-b - math.sqrt(max(disc, 0.0))) / speed2
            if -1e-6 <= t_hit <= horizon:
                time_to_asset = max(0.0, t_hit)
    if time_to_asset is None and cpa <= radius and raw_tau >= 0.0:
        # Numerical edge case: CPA is inside the zone but root slightly outside horizon.
        time_to_asset = max(0.0, min(raw_tau, horizon))

    proximity = 1.0 / (1.0 + max(cpa - radius, 0.0) / 120.0)
    closing = float(np.clip(closing_speed / 25.0, 0.0, 1.0))
    if time_to_asset is not None:
        urgency = float(np.clip(1.0 - time_to_asset / horizon, 0.0, 1.0))
    else:
        urgency = 0.0
    speed_factor = float(np.clip(speed / 35.0, 0.0, 1.0))
    altitude_factor = float(np.clip(1.15 - float(p[2]) / 250.0, 0.15, 1.0))
    rf_factor = 1.0 if track.rf_detected else 0.25
    pos_sigma = math.sqrt(max(float(np.trace(track.P[:3, :3])) / 3.0, 1e-9))
    quality = float(np.clip(1.0 / (1.0 + (pos_sigma / 150.0) ** 2), 0.05, 1.0))

    factors = {
        "proximity": proximity,
        "closing": closing,
        "urgency": urgency,
        "speed": speed_factor,
        "altitude": altitude_factor,
        "rf": rf_factor,
        "quality": quality,
    }
    probs = track.class_probs()
    uav_prob = float(probs[0] + probs[1])
    gate = 0.15 + 0.85 * uav_prob
    base = sum(WEIGHTS[name] * factors[name] for name in WEIGHTS)
    score = float(np.clip(100.0 * base * gate, 0.0, 100.0))
    contributions = {
        name: 100.0 * WEIGHTS[name] * factors[name] * gate for name in WEIGHTS
    }

    reasons: list[str] = []
    if time_to_asset is not None:
        if cpa > 1.0:
            reasons.append(
                f"匀速外推 {time_to_asset:.1f} s 后进入保护区（CPA {cpa:.0f} m）"
            )
        else:
            reasons.append("目标已进入保护区范围")
    elif approaching_now:
        margin = max(cpa - radius, 0.0)
        reasons.append(f"预测最近点距保护区边缘 {margin:.0f} m，暂未穿越")
    else:
        reasons.append("当前航向未指向保护区")
    reasons.append(f"径向接近速度 {closing_speed:.1f} m/s，航迹置信度 {quality:.2f}")
    if uav_prob < 0.5:
        reasons.append(f"当前类别证据不支持 UAV（UAV 后验概率 {uav_prob:.2f}）")
    elif track.rf_detected:
        reasons.append(f"检测到射频链路，UAV 后验概率 {uav_prob:.2f}")
    else:
        reasons.append(f"尚无射频证据，UAV 后验概率 {uav_prob:.2f}")
    if p[2] < 120.0 and speed > 10.0:
        reasons.append(f"低空高速目标：高度 {p[2]:.0f} m，速度 {speed:.1f} m/s")

    return ThreatAssessment(
        score=score,
        level=level_for(score),
        uav_prob=uav_prob,
        factors=factors,
        contributions=contributions,
        reasons=reasons,
        time_to_asset=time_to_asset,
        closest_approach=cpa,
    )
