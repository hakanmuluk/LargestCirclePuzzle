#!/usr/bin/env python3
"""
Parallel evaluator for the tagged-circles dataset using Gemini 3 Flash Preview.

Reads:
  generated_images/*.png
  generated_images/*.json (same stem)

Writes:
  eval_results_gemini.csv
  eval_results_gemini.xlsx

Setup (Gemini Developer API):
  pip install -U google-genai openpyxl
  # set GEMINI_API_KEY in os.env or export it directly

Run:
  python eval_dataset_parallel_gemini.py --image_dir generated_images --concurrency 8
"""

import argparse
import asyncio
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

from google import genai
from google.genai import types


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

MODEL_DEFAULT = "gemini-3-flash-preview"

PROMPT = (
    "Task: Return the number inside the LARGEST circle among the circles that are connected "
    "by a line to a small hollow circle (tag). "
    "Answer ONLY the number or NONE."
)

INT_RE = re.compile(r"\b(\d{1,4})\b")
NONE_RE = re.compile(r"\bNONE\b", re.IGNORECASE)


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


def guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "image/png"


def safe_get_usage_metadata(resp: Any) -> Dict[str, Optional[int]]:
    """
    Normalize usage metadata fields across possible SDK casing.

    Expected fields include:
      - prompt_token_count
      - candidates_token_count
      - thoughts_token_count
      - total_token_count

    Docs describe these as available via usageMetadata on the response. (naming varies by surface)
    """
    out = {
        "prompt_token_count": None,
        "candidates_token_count": None,
        "thoughts_token_count": None,
        "total_token_count": None,
    }

    um = getattr(resp, "usage_metadata", None) or getattr(resp, "usageMetadata", None)
    if um is None:
        return out

    # dict-style
    if isinstance(um, dict):
        out["prompt_token_count"] = um.get("prompt_token_count") or um.get("promptTokenCount")
        out["candidates_token_count"] = um.get("candidates_token_count") or um.get("candidatesTokenCount")
        out["thoughts_token_count"] = um.get("thoughts_token_count") or um.get("thoughtsTokenCount")
        out["total_token_count"] = um.get("total_token_count") or um.get("totalTokenCount")
        return out

    # attribute-style
    out["prompt_token_count"] = getattr(um, "prompt_token_count", None) or getattr(um, "promptTokenCount", None)
    out["candidates_token_count"] = getattr(um, "candidates_token_count", None) or getattr(um, "candidatesTokenCount", None)
    out["thoughts_token_count"] = getattr(um, "thoughts_token_count", None) or getattr(um, "thoughtsTokenCount", None)
    out["total_token_count"] = getattr(um, "total_token_count", None) or getattr(um, "totalTokenCount", None)
    return out


def load_existing_csv(path: Path) -> Dict[str, Dict[str, Any]]:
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
        "thoughts_token_count",     # <- reasoning tokens analogue
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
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
        "thoughts_token_count",
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "latency_s",
        "raw_output",
        "error",
    ]
    ws.append(headers)

    header_font = Font(bold=True)
    for i, _h in enumerate(headers, 1):
        c = ws.cell(row=1, column=i)
        c.font = header_font
        c.alignment = Alignment(vertical="top", wrap_text=True)

    for r in rows:
        ws.append([r.get(h) for h in headers])

    ws.freeze_panes = "A2"
    for row in ws.iter_rows(min_row=2, min_col=1, max_col=ws.max_column):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=(cell.column >= 14))

    autosize_columns(ws)

    # summary
    s = wb.create_sheet("summary")
    total = len(rows)
    correct = sum(int(r.get("correct") or 0) for r in rows)
    acc = (correct / total) if total else 0.0
    rtoks_vals = [
        int(r["thoughts_token_count"])
        for r in rows
        if str(r.get("thoughts_token_count", "")).isdigit()
    ]
    avg_rtoks = (sum(rtoks_vals) / len(rtoks_vals)) if rtoks_vals else 0.0

    s.append(["total", total])
    s.append(["correct", correct])
    s.append(["accuracy", acc])
    s.append(["avg_thoughts_token_count", avg_rtoks])

    wb.save(path)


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
                n_shapes=int(meta.get("n_shapes")),
                n_target_shapes=int(meta.get("n_target_shapes")),
                ground_truth=int(meta.get("answer")),
            )
        )
    return items


def _gemini_call_sync(
    client: genai.Client,
    *,
    model: str,
    prompt: str,
    image_path: Path,
    thinking_level: str,
) -> Any:
    """
    Synchronous Gemini request.

    Image is sent as bytes using Part.from_bytes(...) (inline image data). (Docs show this pattern.) 
    """
    img_bytes = image_path.read_bytes()
    mime = guess_mime(image_path)

    image_part = types.Part.from_bytes(data=img_bytes, mime_type=mime)

    level_enum = getattr(types, "ThinkingLevel", None)
    if level_enum is not None:
        cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(
                thinking_level=getattr(level_enum, thinking_level.upper())
            )
        )
    else:
        cfg = types.GenerateContentConfig()


    # The docs show contents can be [image_part, "text"] or ["text", image_part]. We'll do [image, text].
    resp = client.models.generate_content(
        model=model,
        contents=[image_part, prompt],
        config=cfg,
    )
    return resp


async def eval_one(
    client: genai.Client,
    item: Item,
    *,
    model: str,
    thinking_level: str,
    sem: asyncio.Semaphore,
    max_retries: int = 6,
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
            "thoughts_token_count": None,
            "prompt_token_count": None,
            "candidates_token_count": None,
            "total_token_count": None,
            "latency_s": None,
            "raw_output": None,
            "error": None,
        }

        base_sleep = 0.8
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                resp = await asyncio.to_thread(
                    _gemini_call_sync,
                    client,
                    model=model,
                    prompt=PROMPT,
                    image_path=item.img_path,
                    thinking_level=thinking_level,
                )
                row["latency_s"] = time.perf_counter() - t0

                text = (getattr(resp, "text", None) or "").strip()
                row["raw_output"] = text

                pred = parse_model_answer(text)
                row["model_answer"] = pred if pred is not None else "NONE"
                row["correct"] = int(pred == item.ground_truth)

                usage = safe_get_usage_metadata(resp)
                row.update(usage)

                return row

            except Exception as e:
                row["latency_s"] = time.perf_counter() - t0
                if attempt == max_retries - 1:
                    row["error"] = f"{type(e).__name__}: {e}"
                    return row
                sleep_s = min(20.0, base_sleep * (2 ** attempt))
                await asyncio.sleep(sleep_s)

        row["error"] = "Unknown error"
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

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")
    client = genai.Client(api_key=api_key)
    sem = asyncio.Semaphore(args.concurrency)

    tasks = [
        eval_one(
            client,
            it,
            model=args.model,
            thinking_level=args.thinking_level,
            sem=sem,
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
    # Gemini 3 Flash supports: minimal/low/medium/high :contentReference[oaicite:5]{index=5}
    p.add_argument("--thinking_level", type=str, default="medium",
                   choices=["minimal", "low", "medium", "high"])
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--out_csv", type=str, default="eval_results_gemini_corner_100_br_correct.csv")
    p.add_argument("--out_xlsx", type=str, default="eval_results_gemini_corner_100_br_correct.xlsx")
    p.add_argument("--max_images", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))
