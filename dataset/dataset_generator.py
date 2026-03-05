import argparse
import json
import random
from pathlib import Path
from typing import Optional

from generate_photo import generate_tagged_circles_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate tagged circle images and metadata.")
    parser.add_argument(
        "--num-images-per-n",
        type=int,
        required=True,
        help="Number of images to generate for each n in the list.",
    )
    parser.add_argument(
        "--n-shapes-list",
        type=str,
        required=True,
        help="Comma-separated list of circle counts, e.g. '10,20,30'.",
    )
    targets_group = parser.add_mutually_exclusive_group()
    targets_group.add_argument(
        "--n-targets",
        type=int,
        default=None,
        help="Exact number of target circles to use for all n values.",
    )
    targets_group.add_argument(
        "--target-ratio",
        type=float,
        default=None,
        help="Proportion of target circles relative to n (e.g. 0.5 for half).",
    )
    parser.add_argument(
        "--answer-mode",
        type=str,
        default="random",
        help=(
            "Answer placement mode: random, top_left_corner, top_right_corner, "
            "bottom_left_corner, bottom_right_corner."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("generated_images"),
        help="Directory to save generated images and metadata.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Seed for reproducible batches.",
    )
    return parser.parse_args()


def parse_n_shapes_list(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        values.append(int(cleaned))
    if not values:
        raise ValueError("n-shapes-list must contain at least one integer value.")
    return values


def resolve_n_targets(n_shapes: int, *, exact: Optional[int], ratio: Optional[float]) -> int:
    if exact is not None:
        if not (1 <= exact <= n_shapes - 1):
            raise ValueError(f"Exact n-targets must be in [1, {n_shapes - 1}] for n={n_shapes}.")
        return exact
    if ratio is not None:
        if ratio <= 0:
            raise ValueError("target-ratio must be > 0.")
        computed = int(round(n_shapes * ratio))
        return max(1, min(n_shapes - 1, computed))
    return max(1, min(n_shapes - 1, n_shapes // 5))


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    n_shapes_list = parse_n_shapes_list(args.n_shapes_list)

    # Deterministic seed stream for repeatability of the whole batch
    batch_rng = random.Random(args.seed)

    # Default rendering params (same spirit as the generator example)
    base_kwargs = dict(
        cell_size=150,
        target_gap_px=22,
        nontarget_exceed_answer_by_px=18,
        tag_radius_px=16,
        tag_gap_px=12,
        distractor_prob=0.75,
        tag_buffer_px=6,
        tag_angle_tries=30,
    )

    for n_shapes in n_shapes_list:
        n_targets = resolve_n_targets(n_shapes, exact=args.n_targets, ratio=args.target_ratio)

        for k in range(args.num_images_per_n):
            # Per-image seed (so you can reproduce single images later)
            seed = batch_rng.randrange(0, 2**31 - 1)

            # Retry a few times in case constraints collide for some random seed.
            # If it fails, we slightly increase cell_size to make placement easier.
            cell_size = base_kwargs["cell_size"]
            success = False
            last_err = None

            for _ in range(6):
                try:
                    img, ans, meta = generate_tagged_circles_image(
                        n_shapes=n_shapes,
                        n_target_shapes=n_targets,
                        answer_mode=args.answer_mode,
                        seed=seed,
                        **{**base_kwargs, "cell_size": cell_size},
                    )
                    success = True
                    break
                except RuntimeError as exc:
                    last_err = exc
                    cell_size = int(cell_size * 1.12) + 2  # give it more room and retry

            if not success:
                print(
                    f"[SKIP] n={n_shapes} t={n_targets} k={k} seed={seed} failed: {last_err}"
                )
                continue

            # Save image + metadata
            stem = (
                f"tagged_circles_labels1toN_N{n_shapes}_T{n_targets}_MODE{args.answer_mode}"
                f"_K{k:02d}_SEED{seed}_ANS{ans}"
            )
            img_path = out_dir / f"{stem}.png"
            meta_path = out_dir / f"{stem}.json"

            img.save(img_path)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            print("Saved:", img_path.name)

    print("\nDone. Output folder:", out_dir.resolve())


if __name__ == "__main__":
    main()
