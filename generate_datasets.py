import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multiple tagged circle datasets with preset configurations."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("generated_datasets"),
        help="Root folder to store the generated dataset directories.",
    )
    return parser.parse_args()


def build_n_list(start: int, stop: int, step: int) -> str:
    values = list(range(start, stop + 1, step))
    return ",".join(str(v) for v in values)


def run_job(
    *,
    output_dir: Path,
    n_shapes_list: str,
    num_images_per_n: int,
    answer_mode: str,
    target_ratio: float = 0.2,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(Path(__file__).parent / "dataset" / "dataset_generator.py"),
        "--num-images-per-n",
        str(num_images_per_n),
        "--n-shapes-list",
        n_shapes_list,
        "--target-ratio",
        str(target_ratio),
        "--answer-mode",
        answer_mode,
        "--output-dir",
        str(output_dir),
    ]

    print("\nRunning:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    root = args.output_root

    jobs = [
        dict(
            output_dir=root / "random_images",
            n_shapes_list=build_n_list(10, 100, 10),
            num_images_per_n=50,
            answer_mode="random",
        ),
        dict(
            output_dir=root / "top_left_images",
            n_shapes_list="75",
            num_images_per_n=20,
            answer_mode="top_left_corner",
        ),
        dict(
            output_dir=root / "top_right_images",
            n_shapes_list="75",
            num_images_per_n=20,
            answer_mode="top_right_corner",
        ),
        dict(
            output_dir=root / "bottom_right_images",
            n_shapes_list="75",
            num_images_per_n=20,
            answer_mode="bottom_right_corner",
        ),
        dict(
            output_dir=root / "bottom_left_images",
            n_shapes_list="75",
            num_images_per_n=20,
            answer_mode="bottom_left_corner",
        ),
        dict(
            output_dir=root / "top_left_images_extended",
            n_shapes_list=build_n_list(50, 150, 10),
            num_images_per_n=200,
            answer_mode="top_left_corner",
        ),
        dict(
            output_dir=root / "bottom_right_images_extended",
            n_shapes_list=build_n_list(50, 150, 10),
            num_images_per_n=200,
            answer_mode="bottom_right_corner",
        ),
    ]

    for job in jobs:
        run_job(**job)

    print("\nAll datasets generated under:", root.resolve())


if __name__ == "__main__":
    main()
