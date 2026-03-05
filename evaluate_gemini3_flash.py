#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path

DATASETS = {
    "random_images": "random",
    "top_left_images": "topleft",
    "top_right_images": "topright",
    "bottom_right_images": "bottomright",
    "bottom_left_images": "bottomleft",
}


def run() -> int:
    parser = argparse.ArgumentParser(description="Run Gemini 3 Flash benchmark on all datasets.")
    parser.add_argument(
        "--datasets_root",
        default="generated_datasets",
        help="Root folder containing dataset subfolders.",
    )
    parser.add_argument(
        "--results_dir",
        default="results",
        help="Directory to store CSV/XLSX outputs.",
    )
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--thinking_level",
        default="medium",
        choices=["minimal", "low", "medium", "high"],
    )
    args = parser.parse_args()

    datasets_root = Path(args.datasets_root)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    benchmark_script = Path("vlm_calls/benchmark_gemini.py")

    for folder, short_name in DATASETS.items():
        image_dir = datasets_root / folder
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing dataset directory: {image_dir}")
        base_name = f"gemini3flash_{short_name}_results"
        out_csv = results_dir / f"{base_name}.csv"
        out_xlsx = results_dir / f"{base_name}.xlsx"

        cmd = [
            "python3",
            str(benchmark_script),
            "--image_dir",
            str(image_dir),
            "--model",
            "gemini-3-flash-preview",
            "--thinking_level",
            args.thinking_level,
            "--concurrency",
            str(args.concurrency),
            "--out_csv",
            str(out_csv),
            "--out_xlsx",
            str(out_xlsx),
        ]
        subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
