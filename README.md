# VLM Spatial Reasoning Complexity Analysis

This repository generates tagged-circle image datasets and evaluates vision-language models on
spatial reasoning prompts. The focus is on producing images with labeled circles and a subset
of tagged targets, then benchmarking model accuracy and token usage on those images.

## Repository layout

- `dataset/`: dataset generator and rendering utilities.
- `generate_datasets.py`: convenience script to build multiple preset datasets.
- `evaluate_*.py`: batch runners for different model families.
- `vlm_calls/`: model-specific benchmarking scripts.
- `os.env.example`: template for API keys (copy to `os.env`).

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install pillow openai openpyxl aiohttp
```

Copy the environment template and fill in the API keys you plan to use:

```bash
cp os.env.example os.env
```

## Create the images (dataset generation)

### Single dataset (custom settings)

Generate a small dataset with 3 images each for 10 and 20 circles:

```bash
python dataset/dataset_generator.py \
  --num-images-per-n 3 \
  --n-shapes-list 10,20 \
  --target-ratio 0.2 \
  --answer-mode random \
  --output-dir generated_images
```

Key options:

- `--n-shapes-list`: comma-separated list of circle counts.
- `--n-targets`: fixed number of target circles (mutually exclusive with `--target-ratio`).
- `--target-ratio`: proportion of targets relative to total circles.
- `--answer-mode`: `random`, `top_left_corner`, `top_right_corner`,
  `bottom_left_corner`, `bottom_right_corner`.
- `--seed`: seed for reproducible batches.

Each image is saved alongside a JSON metadata file with the same stem in the output directory.

### Preset datasets (recommended)

Use the bundled presets to produce multiple datasets in one run:

```bash
python generate_datasets.py --output-root generated_datasets
```

This creates subfolders such as `random_images/`, `top_left_images/`, etc.

## Run model evaluations

Each evaluation script iterates over the dataset subfolders and writes CSV/XLSX results to
`results/` by default. Ensure `os.env` (or environment variables) contains the relevant API keys.

```bash
python evaluate_gpt5_mini.py --datasets_root generated_datasets --results_dir results
python evaluate_gemini3_flash.py --datasets_root generated_datasets --results_dir results
python evaluate_qwen3vl_thinking_235b.py --datasets_root generated_datasets --results_dir results
```

Adjust concurrency if needed:

```bash
python evaluate_gpt5_mini.py --concurrency 10
```

