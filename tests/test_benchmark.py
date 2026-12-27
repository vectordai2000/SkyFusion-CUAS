from skyfusion.benchmark import (
    allocator_stress_test,
    render_markdown,
    run_benchmark,
)


def test_allocator_stress_and_markdown_render():
    stress = allocator_stress_test(trials=80, seed=42)
    assert stress["trials_with_feasible_assignment"] > 0
    assert stress["mean_gain_pct"] >= 0.0


def test_small_benchmark_smoke():
    report = run_benchmark(seeds=1, allocator_trials=20, verbose=False)
    assert report["meta"]["seed_count"] == 1
    assert len(report["variants"]) == 6
    assert "full" in report["tracking"]["summary"]
    assert report["tracking"]["summary"]["full"]["position_rmse_m"]["mean"] is not None
    assert "neutralized_uav" in report["system"]["summary"]["full"]
    markdown = render_markdown(report)
    assert "# Benchmark Results" in markdown
    assert "开环跟踪评测" in markdown
