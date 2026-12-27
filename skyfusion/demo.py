"""Build the self-contained interactive demo page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import SimulationConfig, simulate


def choose_preview_time(frames: list[dict[str, Any]], horizon: float) -> float:
    """Pick a representative paused frame for the first screen.

    The score prefers a populated map with active engagements and high-threat
    confirmed tracks, while avoiding a nearly finished timeline.
    """

    best_t = min(12.0, horizon / 2.0)
    best_score = -1e9
    for frame in frames:
        t = float(frame["t"])
        if t < 8.0 or t > horizon - 6.0:
            continue
        tracks = frame["tracks"]
        confirmed = [tr for tr in tracks if tr["status"] == "confirmed"]
        high = sum(
            1 for tr in confirmed if tr["threat"] and tr["threat"]["score"] >= 55.0
        )
        active = sum(
            1
            for engagement in frame["engagements"]
            if engagement["phase"] in ("prepare", "engage")
        )
        score = (
            3.0 * len(confirmed)
            + 2.0 * active
            + 1.2 * high
            - 1.2 * frame["stats"]["neutralized"]
            + 0.3 * len(frame["truth"])
        )
        if score > best_score:
            best_score = score
            best_t = t
    return round(float(best_t), 1)


def build_demo(
    seed: int = 0,
    out: str | Path = "index.html",
    preview_t: float | None = None,
) -> dict[str, Any]:
    config = SimulationConfig(
        seed=seed,
        record_frames=True,
        frame_period=0.2,
        variant="demo",
    )
    result = simulate(config)
    horizon = float(result["scenario"]["horizon"])
    if preview_t is None:
        preview_t = choose_preview_time(result["frames"], horizon)
    preview_t = max(0.0, min(float(preview_t), horizon))
    result["meta"] = {
        "title": "SkyFusion-CUAS",
        "subtitle": "反无人机多源融合感知与处置决策仿真",
        "seed": int(seed),
        "preview_t": float(preview_t),
        "scenario_title": result["scenario"]["title"],
        "synthetic_only": True,
    }
    payload = json.dumps(
        result, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    if template.count("__SKYFUSION_DATA__") != 1:
        raise RuntimeError("dashboard template placeholder missing or duplicated")
    html = template.replace("__SKYFUSION_DATA__", payload)
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return result
