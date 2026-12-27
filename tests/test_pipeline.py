import json
import re

from skyfusion.demo import build_demo
from skyfusion.engine import SimulationConfig, simulate


def test_demo_pipeline_runs_end_to_end():
    result = simulate(SimulationConfig(seed=0, record_frames=True))
    metrics = result["metrics"]
    assert metrics["uav_targets"] == 4
    assert metrics["neutralized_uav"] == 4
    assert metrics["leaks"] == 0
    assert metrics["false_track_ids"] == 0
    assert metrics["mean_confirmation_delay_uav_s"] < 5.0
    assert metrics["classification_accuracy_after_eo_pct"] > 95.0
    assert 0.0 < metrics["position_rmse_m"] < 25.0
    assert len(result["frames"]) == 241
    frame = next(f for f in result["frames"] if abs(f["t"] - 18.0) < 0.11)
    assert frame["stats"]["confirmed"] >= 2
    assert any(track["threat"] is not None for track in frame["tracks"])


def test_same_seed_is_reproducible():
    cfg = SimulationConfig(seed=3, record_frames=False, horizon=16.0)
    first = simulate(cfg)["metrics"]
    second = simulate(cfg)["metrics"]
    for key in [
        "neutralized_uav",
        "leaks",
        "engagements",
        "position_rmse_m",
        "mean_confirmation_delay_uav_s",
    ]:
        assert first[key] == second[key]


def test_demo_builder_embeds_valid_json(tmp_path):
    out = tmp_path / "demo.html"
    result = build_demo(seed=0, out=out)
    html = out.read_text(encoding="utf-8")
    assert "__SKYFUSION_DATA__" not in html
    assert "SKYFUSION" in html
    match = re.search(
        r'<script id="demo-data" type="application/json">(.*?)</script>',
        html,
        flags=re.S,
    )
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["meta"]["seed"] == 0
    assert payload["meta"]["synthetic_only"] is True
    assert len(payload["frames"]) == len(result["frames"])
    assert 0 <= payload["meta"]["preview_t"] <= 48
