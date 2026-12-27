"""Command line entry points for the demo and benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import run_benchmark, write_benchmark
from .demo import build_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skyfusion",
        description="SkyFusion-CUAS: counter-UAS fusion and decision simulation demo.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser(
        "demo", help="generate the self-contained interactive dashboard"
    )
    demo.add_argument("--seed", type=int, default=0, help="scenario random seed")
    demo.add_argument("--out", default="index.html", help="output HTML path")
    demo.add_argument(
        "--preview-t",
        type=float,
        default=None,
        help="paused preview time in seconds (default: auto)",
    )

    bench = sub.add_parser(
        "benchmark", help="run multi-seed benchmarks and write reports"
    )
    bench.add_argument("--seeds", type=int, default=30, help="number of random seeds")
    bench.add_argument(
        "--allocator-trials",
        type=int,
        default=1000,
        help="trials for the offline assignment stress test",
    )
    bench.add_argument(
        "--out-dir", default="results", help="directory for benchmark outputs"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        result = build_demo(args.seed, args.out, args.preview_t)
        metrics = result["metrics"]
        print(f"[demo] wrote {Path(args.out).resolve()}")
        print(
            "[demo] "
            f"neutralized {metrics['neutralized_uav']}/{metrics['uav_targets']} UAVs, "
            f"leaks {metrics['leaks']}, "
            f"confirm delay {metrics['mean_confirmation_delay_uav_s']:.2f} s, "
            f"position RMSE {metrics['position_rmse_m']:.2f} m"
        )
        return 0

    report = run_benchmark(args.seeds, args.allocator_trials, verbose=True)
    paths = write_benchmark(report, args.out_dir)
    print(f"[benchmark] wrote {paths['json'].resolve()}")
    print(f"[benchmark] wrote {paths['markdown'].resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
