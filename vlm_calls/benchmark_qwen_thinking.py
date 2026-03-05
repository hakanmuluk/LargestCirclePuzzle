#!/usr/bin/env python3
"""
Parallel evaluator for the tagged-circles dataset using a VLM via OpenRouter OpenAI-compatible API.

What it does
------------
Reads:
  generated_images/*.png
  generated_images/*.json

Writes:
  eval_results_qwen.csv
  eval_results_qwen.xlsx

Setup:
  # set OPENROUTER_API_KEY in os.env or export it directly

Token accounting (as requested):
  reasoning_tokens := completion_tokens (output tokens)

Important note:
  We DO NOT stream responses, because OpenRouter/model/provider often omit `usage` in streaming.
  Non-stream responses are much more reliable for recording completion_tokens.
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
from typing import Any, Dict, List, Optional

from openai import OpenAI
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter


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


# -------------------------
# OpenRouter defaults
# -------------------------
load_os_env()

MODEL_DEFAULT = "qwen/qwen3-vl-235b-a22b-thinking"   # change as you like
BASE_URL_DEFAULT = "https://openrouter.ai/api/v1"

# Optional (OpenRouter rankings/analytics)
SITE_URL_DEFAULT = "https://example.com"
SITE_NAME_DEFAULT = "tagged-circles-eval"

# Default provider selection (optional).
# You can override/extend via --extra_body_json
DEFAULT_EXTRA_BODY: Dict[str, Any] = {
    # Example: force a provider (edit or remove if you don't want provider pinning)
    # "provider": {"only": ["novita"], "allow_fallbacks": False}
}

PROMPT = (
    "Task: Return the number inside the LARGEST circle among the circles that are connected "
    "by a line to a small hollow circle (tag). "
    "Answer ONLY the number or NONE."
)

INT_RE = re.compile(r"\b(\d{1,4})\b")
NONE_RE = re.compile(r"\bNONE\b", re.IGNORECASE)


# ============================================================
# Helpers
# ============================================================
def encode_image_as_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime is None:
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def parse_model_answer(text: str) -> Optional[int]:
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


def safe_usage(resp: Any) -> Dict[str, Optional[int]]:
    """
    Extract token usage.

    As requested:
      reasoning_tokens := completion_tokens (output tokens)
    """
    out = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
    }

    usage = getattr(resp, "usage", None)
    if usage is None:
        return out

    def finalize() -> Dict[str, Optional[int]]:
        out["reasoning_tokens"] = out["completion_tokens"]
        return out

    # dict-style usage
    if isinstance(usage, dict):
        out["prompt_tokens"] = usage.get("prompt_tokens") or usage.get("input_tokens")
        out["completion_tokens"] = usage.get("completion_tokens") or usage.get("output_tokens")
        out["total_tokens"] = usage.get("total_tokens")
        return finalize()

    # attribute-style usage
    out["prompt_tokens"] = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", None)
    out["completion_tokens"] = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", None)
    out["total_tokens"] = getattr(usage, "total_tokens", None)
    return finalize()


def load_existing_csv(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("stem"):
                rows[r["stem"]] = r
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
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
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "reasoning_char_len",
        "latency_s",
        "raw_answer",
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
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "reasoning_char_len",
        "latency_s",
        "raw_answer",
        "error",
    ]
    ws.append(headers)

    header_font = Font(bold=True)
    for i in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=i)
        c.font = header_font
        c.alignment = Alignment(vertical="top", wrap_text=True)

    for r in rows:
        ws.append([r.get(h) for h in headers])

    ws.freeze_panes = "A2"
    for row in ws.iter_rows(min_row=2, max_col=ws.max_column):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=(cell.column >= 15))

    autosize_columns(ws)

    s = wb.create_sheet("summary")
    total = len(rows)
    correct = sum(int(r.get("correct") or 0) for r in rows)
    acc = correct / total if total else 0.0
    s.append(["total", total])
    s.append(["correct", correct])
    s.append(["accuracy", acc])

    wb.save(path)


# ============================================================
# Dataset items
# ============================================================
@dataclass
class Item:
    img_path: Path
    json_path: Path
    stem: str
    n_shapes: int
    n_target_shapes: int
    ground_truth: int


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
                n_shapes=int(meta["n_shapes"]),
                n_target_shapes=int(meta["n_target_shapes"]),
                ground_truth=int(meta["answer"]),
            )
        )
    return items


# ============================================================
# OpenRouter request (NON-STREAM for reliable usage)
# ============================================================
def _openrouter_call_sync(
    client: OpenAI,
    *,
    model: str,
    prompt: str,
    image_path: Path,
    extra_headers: Dict[str, str],
    extra_body: Dict[str, Any],
    max_retries: int,
) -> Dict[str, Any]:
    image_url = encode_image_as_data_url(image_path)

    last_err: Optional[str] = None
    base_sleep = 0.8

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
                stream=False,  # <-- critical for usage (prompt/completion tokens)
                extra_headers=extra_headers,
                extra_body=extra_body or {},
            )

            raw_answer = (resp.choices[0].message.content or "").strip()
            u = safe_usage(resp)

            return {
                "raw_answer": raw_answer,
                "reasoning_char_len": 0,  # (we're not streaming reasoning_content)
                **u,
                "error": None,
            }

        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt == max_retries - 1:
                break
            time.sleep(min(20.0, base_sleep * (2 ** attempt)))

    return {
        "raw_answer": "",
        "reasoning_char_len": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
        "error": last_err or "Unknown error",
    }


# ============================================================
# Evaluation
# ============================================================
async def eval_one(
    client: OpenAI,
    item: Item,
    *,
    model: str,
    extra_headers: Dict[str, str],
    extra_body: Dict[str, Any],
    sem: asyncio.Semaphore,
    max_retries: int,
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
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "reasoning_char_len": None,
            "latency_s": None,
            "raw_answer": None,
            "error": None,
        }

        t0 = time.perf_counter()
        resp = await asyncio.to_thread(
            _openrouter_call_sync,
            client,
            model=model,
            prompt=PROMPT,
            image_path=item.img_path,
            extra_headers=extra_headers,
            extra_body=extra_body,
            max_retries=max_retries,
        )
        row["latency_s"] = time.perf_counter() - t0

        row["raw_answer"] = resp.get("raw_answer", "")
        row["reasoning_char_len"] = resp.get("reasoning_char_len", 0)

        row["prompt_tokens"] = resp.get("prompt_tokens")
        row["completion_tokens"] = resp.get("completion_tokens")
        row["total_tokens"] = resp.get("total_tokens")
        row["reasoning_tokens"] = resp.get("reasoning_tokens")  # == completion_tokens

        row["error"] = resp.get("error")

        pred = parse_model_answer(row["raw_answer"])
        row["model_answer"] = pred if pred is not None else "NONE"
        row["correct"] = int(pred == item.ground_truth)

        return row


async def main_async(args: argparse.Namespace) -> None:
    image_dir = Path(args.image_dir)
    out_csv = Path(args.out_csv)
    out_xlsx = Path(args.out_xlsx)

    existing = load_existing_csv(out_csv) if args.resume else {}
    items = collect_items(image_dir)

    if existing:
        items = [it for it in items if it.stem not in existing]

    if args.max_images is not None:
        items = items[: args.max_images]

    print(f"Found {len(items)} pending images (resume={args.resume}).")

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY environment variable.")

    client = OpenAI(api_key=api_key, base_url=args.base_url)

    extra_headers = {
        "HTTP-Referer": args.site_url,
        "X-Title": args.site_name,
    }

    # Merge DEFAULT_EXTRA_BODY + user-provided JSON
    extra_body: Dict[str, Any] = dict(DEFAULT_EXTRA_BODY)
    if args.extra_body_json:
        try:
            extra_body_update = json.loads(args.extra_body_json)
            if not isinstance(extra_body_update, dict):
                raise ValueError("extra_body_json must be a JSON object (dict).")
            extra_body.update(extra_body_update)
        except Exception as e:
            raise RuntimeError(f"Failed to parse --extra_body_json: {e}")

    sem = asyncio.Semaphore(args.concurrency)

    tasks = [
        eval_one(
            client,
            it,
            model=args.model,
            extra_headers=extra_headers,
            extra_body=extra_body,
            sem=sem,
            max_retries=args.max_retries,
        )
        for it in items
    ]

    new_rows: List[Dict[str, Any]] = []
    for coro in asyncio.as_completed(tasks):
        r = await coro
        new_rows.append(r)

        done = len(new_rows)
        if done % 10 == 0 or done == len(tasks):
            ok = sum(int(x.get("correct") or 0) for x in new_rows)
            print(f"Progress: {done}/{len(tasks)}  (acc so far: {ok/max(1,done):.3f})")

    # Merge with existing rows (resume)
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
    p.add_argument("--model", type=str, default=MODEL_DEFAULT)
    p.add_argument("--base_url", type=str, default=BASE_URL_DEFAULT)

    p.add_argument("--site_url", type=str, default=SITE_URL_DEFAULT)
    p.add_argument("--site_name", type=str, default=SITE_NAME_DEFAULT)

    # Allow arbitrary JSON to be passed into extra_body (provider selection, routing, etc.)
    p.add_argument("--extra_body_json", type=str, default="", help="JSON dict merged into extra_body")

    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--max_retries", type=int, default=6)

    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")

    p.add_argument("--out_csv", type=str, default="eval_results_qwen_corner_100_br_correct.csv")
    p.add_argument("--out_xlsx", type=str, default="eval_results_qwen_corner_100_br_correct.xlsx")
    p.add_argument("--max_images", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))
