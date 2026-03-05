#!/usr/bin/env python3
"""
Parallel evaluator for the 'tagged circles' dataset.

Reads:
  generated_images/*.png
  generated_images/*.json (same stem)

Writes:
  eval_results.csv
  eval_results.xlsx

Usage:
  # set OPENAI_API_KEY in os.env or export it directly
  python eval_dataset_parallel.py --image_dir generated_images --model gpt-5-mini --concurrency 8
"""

import argparse
import asyncio
import base64
import csv
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

# OpenAI SDK
from openai import AsyncOpenAI


def load_os_env(start_dir: Optional[Path] = None) -> None:
    start_dir = (start_dir or Path.cwd()).resolve()
    for parent in (start_dir, *start_dir.parents):
        env_path = parent / "os.env"
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[len("export "):].strip()
            if "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip()
            if value and value[0] in ('"', "'") and value[-1] == value[0]:
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)


load_os_env()

# ---- Prompt (tighter: improves parsing)
PROMPT = (
    "Task: Return the number inside the LARGEST circle among the circles that are connected "
    "by a line to a small hollow circle (tag). "
    "Answer ONLY the number or NONE."
)

# ---- Regex: your labels are 1..100, but keep it general-ish
INT_RE = re.compile(r"\b(\d{1,4})\b")
NONE_RE = re.compile(r"\bNONE\b", re.IGNORECASE)


def encode_image_as_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime is None:
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def safe_get_usage(resp: Any) -> Dict[str, Optional[int]]:
    """
    Extract token usage including reasoning_tokens (if provided).
    reasoning_tokens is typically found under usage.output_tokens_details.reasoning_tokens. :contentReference[oaicite:0]{index=0}
    """
    usage = getattr(resp, "usage", None)
    out: Dict[str, Optional[int]] = {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
    }

    if usage is None:
        return out

    # dict-style
    if isinstance(usage, dict):
        out["input_tokens"] = usage.get("input_tokens")
        out["output_tokens"] = usage.get("output_tokens")
        out["total_tokens"] = usage.get("total_tokens")
        out_details = usage.get("output_tokens_details") or {}
        if isinstance(out_details, dict):
            out["reasoning_tokens"] = out_details.get("reasoning_tokens")
        return out

    # attribute-style
    out["input_tokens"] = getattr(usage, "input_tokens", None)
    out["output_tokens"] = getattr(usage, "output_tokens", None)
    out["total_tokens"] = getattr(usage, "total_tokens", None)
    out_details = getattr(usage, "output_tokens_details", None)
    if out_details is not None:
        out["reasoning_tokens"] = getattr(out_details, "reasoning_tokens", None)
    return out


def parse_model_answer(text: str) -> Optional[int]:
    """
    Returns:
      int if a number is found
      None if NONE is found or parsing fails
    """
    if not text:
        return None
    if NONE_RE.search(text):
        return None
    nums = INT_RE.findall(text)
    if not nums:
        return None
    try:
        return int(nums[-1])
    except Exception:
        return None


def load_existing_csv(path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Return mapping stem -> row dict, so we can resume.
    """
    if not path.exists():
        return {}
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            stem = r.get("stem")
            if stem:
                rows[stem] = r
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "stem",
        "image_path",
        "json_path",
        "n_shapes",
        "n_target_shapes",
        "ground_truth",
        "model_answer",
        "correct",
        "reasoning_tokens",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "latency_s",
        "raw_output",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def autosize_columns(ws, max_width: int = 70) -> None:
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        max_len = 0
        for cell in ws[letter]:
            v = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(v))
        ws.column_dimensions[letter].width = min(max_len + 2, max_width)


def write_xlsx(path: Path, rows: List[Dict[str, Any]]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "results"

    headers = [
        "stem",
        "image_path",
        "json_path",
        "n_shapes",
        "n_target_shapes",
        "ground_truth",
        "model_answer",
        "correct",
        "reasoning_tokens",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "latency_s",
        "raw_output",
        "error",
    ]
    ws.append(headers)

    header_font = Font(bold=True)
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=i)
        c.font = header_font
        c.alignment = Alignment(vertical="top", wrap_text=True)

    for r in rows:
        ws.append([r.get(h) for h in headers])

    ws.freeze_panes = "A2"
    # Wrap text for raw_output/error columns
    for row in ws.iter_rows(min_row=2, min_col=1, max_col=ws.max_column):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=(cell.column >= 14))

    autosize_columns(ws)

    # Simple summary sheet
    s = wb.create_sheet("summary")
    total = len(rows)
    correct = sum(int(r.get("correct") or 0) for r in rows)
    acc = (correct / total) if total else 0.0
    avg_rtoks = (
        sum(int(r["reasoning_tokens"]) for r in rows if str(r.get("reasoning_tokens")).isdigit())
        / max(1, sum(1 for r in rows if str(r.get("reasoning_tokens")).isdigit()))
    )
    s.append(["total", total])
    s.append(["correct", correct])
    s.append(["accuracy", acc])
    s.append(["avg_reasoning_tokens", avg_rtoks])

    wb.save(path)


@dataclass
class Item:
    img_path: Path
    json_path: Path
    stem: str
    n_shapes: int
    n_target_shapes: int
    ground_truth: int


async def call_with_retries(
    client: AsyncOpenAI,
    *,
    model: str,
    prompt: str,
    image_data_url: str,
    reasoning_effort: str,
    max_retries: int = 6,
) -> Tuple[Optional[Any], Optional[str], float]:
    """
    Returns: (resp, error_string, latency_s)
    Retries on transient failures / rate limits with exponential backoff. :contentReference[oaicite:1]{index=1}
    """
    base = 0.8
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = await client.responses.create(
                model=model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": image_data_url},
                        ],
                    }
                ],
                reasoning={"effort": reasoning_effort},
            )
            latency = time.perf_counter() - t0
            return resp, None, latency
        except Exception as e:
            latency = time.perf_counter() - t0
            # exponential backoff + jitter
            sleep_s = (base * (2 ** attempt)) * (0.6 + 0.8 * (attempt / max(1, max_retries - 1)))
            sleep_s = min(sleep_s, 20.0)
            if attempt == max_retries - 1:
                return None, f"{type(e).__name__}: {e}", latency
            await asyncio.sleep(sleep_s)


async def eval_one(
    client: AsyncOpenAI,
    item: Item,
    *,
    model: str,
    reasoning_effort: str,
    sem: asyncio.Semaphore,
) -> Dict[str, Any]:
    async with sem:
        row: Dict[str, Any] = {
            "stem": item.stem,
            "image_path": str(item.img_path),
            "json_path": str(item.json_path),
            "n_shapes": item.n_shapes,
            "n_target_shapes": item.n_target_shapes,
            "ground_truth": item.ground_truth,
            "model_answer": None,
            "correct": 0,
            "reasoning_tokens": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "latency_s": None,
            "raw_output": None,
            "error": None,
        }

        image_data_url = encode_image_as_data_url(item.img_path)

        resp, err, latency = await call_with_retries(
            client,
            model=model,
            prompt=PROMPT,
            image_data_url=image_data_url,
            reasoning_effort=reasoning_effort,
        )
        row["latency_s"] = latency

        if err or resp is None:
            row["error"] = err or "Unknown error"
            return row

        text = (getattr(resp, "output_text", "") or "").strip()
        row["raw_output"] = text

        pred = parse_model_answer(text)
        row["model_answer"] = pred if pred is not None else "NONE"
        row["correct"] = int(pred == item.ground_truth)

        usage = safe_get_usage(resp)
        row.update(usage)

        return row


def collect_items(image_dir: Path) -> List[Item]:
    items: List[Item] = []
    for img_path in sorted(image_dir.glob("*.png")):
        json_path = img_path.with_suffix(".json")
        if not json_path.exists():
            continue
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        items.append(
            Item(
                img_path=img_path,
                json_path=json_path,
                stem=img_path.stem,
                n_shapes=int(meta.get("n_shapes")),
                n_target_shapes=int(meta.get("n_target_shapes")),
                ground_truth=int(meta.get("answer")),
            )
        )
    return items


async def main_async(args: argparse.Namespace) -> None:
    image_dir = Path(args.image_dir)
    out_csv = Path(args.out_csv)
    out_xlsx = Path(args.out_xlsx)

    existing = load_existing_csv(out_csv) if args.resume else {}
    items = collect_items(image_dir)

    # Filter already-done stems
    if existing:
        items = [it for it in items if it.stem not in existing]

    if args.max_images is not None:
        items = items[: args.max_images]

    print(f"Found {len(items)} pending images (resume={args.resume}).")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Put it in os.env or export it.")

    client = AsyncOpenAI(api_key=api_key)
    sem = asyncio.Semaphore(args.concurrency)

    tasks = [
        eval_one(
            client,
            it,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            sem=sem,
        )
        for it in items
    ]

    new_rows: List[Dict[str, Any]] = []
    # stream completion so you see progress
    for coro in asyncio.as_completed(tasks):
        r = await coro
        new_rows.append(r)
        done = len(new_rows)
        if done % 10 == 0 or done == len(tasks):
            ok = sum(int(x.get("correct") or 0) for x in new_rows)
            print(f"Progress: {done}/{len(tasks)}  (acc so far: {ok/max(1,done):.3f})")

    # Merge existing + new
    merged_map: Dict[str, Dict[str, Any]] = {}
    for stem, r in existing.items():
        merged_map[stem] = dict(r)
    for r in new_rows:
        merged_map[str(r["stem"])] = r

    merged_rows = [merged_map[k] for k in sorted(merged_map.keys())]

    write_csv(out_csv, merged_rows)
    write_xlsx(out_xlsx, merged_rows)

    total = len(merged_rows)
    correct = sum(int(r.get("correct") or 0) for r in merged_rows)
    print(f"\nDONE. Wrote:\n  {out_csv}\n  {out_xlsx}")
    print(f"Overall accuracy: {correct}/{total} = {correct/max(1,total):.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", type=str, default="generated_images_6")
    p.add_argument("--model", type=str, default="gpt-5-mini")
    p.add_argument("--reasoning_effort", type=str, default="medium", choices=["low", "medium", "high"])
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--out_csv", type=str, default="eval_results_gpt5-mini_corner_100_br_correct.csv")
    p.add_argument("--out_xlsx", type=str, default="eval_results_gpt5-mini_corner_100_br_correct.xlsx")
    p.add_argument("--max_images", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Note: if you hit 429s, lower --concurrency and/or add delays. :contentReference[oaicite:2]{index=2}
    asyncio.run(main_async(args))
