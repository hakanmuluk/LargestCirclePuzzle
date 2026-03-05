import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

ANSWER_MODES = {
    "random",
    "top_left_corner",
    "top_right_corner",
    "bottom_left_corner",
    "bottom_right_corner",
}


# ============================================================
# Rendering helpers
# ============================================================

def pick_font(font_size: int) -> ImageFont.FreeTypeFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "arial.ttf",
    ]:
        try:
            return ImageFont.truetype(path, font_size)
        except Exception:
            pass
    return ImageFont.load_default()


def pastel_color(rng: random.Random) -> Tuple[int, int, int]:
    base = 155
    return (
        base + rng.randint(0, 90),
        base + rng.randint(0, 90),
        base + rng.randint(0, 90),
    )


@dataclass
class Circle:
    cx: int
    cy: int
    r: int
    label: int
    is_target: bool  # circles connected to a SMALL CIRCLE TAG
    fill: Tuple[int, int, int]


# ============================================================
# Tag drawing (fixed-size tags)
# ============================================================

def regular_polygon(
    cx: float, cy: float, rad: float, n_sides: int, rot: float = 0.0
) -> List[Tuple[float, float]]:
    return [
        (
            cx + rad * math.cos(rot + 2 * math.pi * k / n_sides),
            cy + rad * math.sin(rot + 2 * math.pi * k / n_sides),
        )
        for k in range(n_sides)
    ]


def draw_tag_shape(
    draw: ImageDraw.ImageDraw,
    kind: str,
    x: float,
    y: float,
    rad: float,
    rng: random.Random,
    *,
    width: int = 3,
) -> None:
    """
    Draw a fixed-size tag shape centered at (x,y). `rad` is constant across circles.
    Kinds: "small_circle", "triangle", "square", "pentagon", "hexagon", "plus"
    """
    rot = 2 * math.pi * rng.random()
    if kind == "small_circle":
        draw.ellipse([x - rad, y - rad, x + rad, y + rad], outline=(0, 0, 0), width=width)
    elif kind == "triangle":
        draw.polygon(regular_polygon(x, y, rad, 3, rot), outline=(0, 0, 0), width=width)
    elif kind == "square":
        draw.polygon(regular_polygon(x, y, rad, 4, rot), outline=(0, 0, 0), width=width)
    elif kind == "pentagon":
        draw.polygon(regular_polygon(x, y, rad, 5, rot), outline=(0, 0, 0), width=width)
    elif kind == "hexagon":
        draw.polygon(regular_polygon(x, y, rad, 6, rot), outline=(0, 0, 0), width=width)
    elif kind == "plus":
        L = rad
        draw.line([(x - L, y), (x + L, y)], fill=(0, 0, 0), width=width)
        draw.line([(x, y - L), (x, y + L)], fill=(0, 0, 0), width=width)
    else:
        # fallback: small circle outline
        draw.ellipse([x - rad, y - rad, x + rad, y + rad], outline=(0, 0, 0), width=width)


# ============================================================
# Collision-aware + ALWAYS-IN-BOUNDS tag placement
# ============================================================

def choose_tag_angle(
    c: Circle,
    circles: List[Circle],
    placed_tags: List[Tuple[float, float]],
    *,
    W: int,
    H: int,
    tag_radius_px: int,
    tag_gap_px: int,
    buffer_px: int,
    rng: random.Random,
    n_tries: int = 30,
    min_gap_px: int = 2,   # allow shrinking gap
    gap_step_px: int = 2,  # shrink step
) -> Tuple[float, float, float, float, int]:
    """
    Returns (ux, uy, tx, ty, used_gap_px) such that:
      - tag center is strictly inside canvas
      - tag doesn't overlap other circles
      - tag doesn't overlap already-placed tags
    If needed, reduces the connector gap down to min_gap_px.
    """
    angles = [2 * math.pi * rng.random() for _ in range(n_tries)]

    # a few deterministic "inward-ish" directions
    center_ang = math.atan2((H / 2) - c.cy, (W / 2) - c.cx)
    angles += [center_ang, center_ang + math.pi / 2, center_ang - math.pi / 2, center_ang + math.pi]

    def ok_at(tx: float, ty: float) -> bool:
        # hard in-bounds
        if tx - tag_radius_px < 0 or tx + tag_radius_px > W or ty - tag_radius_px < 0 or ty + tag_radius_px > H:
            return False

        # no overlap with other circles
        for oc in circles:
            if oc is c:
                continue
            d = math.hypot(tx - oc.cx, ty - oc.cy)
            if d < (tag_radius_px + oc.r + buffer_px):
                return False

        # no overlap with already placed tags
        for (px, py) in placed_tags:
            d = math.hypot(tx - px, ty - py)
            if d < (2 * tag_radius_px + buffer_px):
                return False

        return True

    # Try full gap then shrink if necessary
    for gap in range(tag_gap_px, min_gap_px - 1, -gap_step_px):
        for ang in angles:
            ux, uy = math.cos(ang), math.sin(ang)
            tx = c.cx + (c.r + gap + tag_radius_px) * ux
            ty = c.cy + (c.r + gap + tag_radius_px) * uy
            if ok_at(tx, ty):
                return ux, uy, tx, ty, gap

    # Dense sweep with minimal gap
    gap = min_gap_px
    for k in range(72):  # 5-degree increments
        ang = 2 * math.pi * (k / 72.0)
        ux, uy = math.cos(ang), math.sin(ang)
        tx = c.cx + (c.r + gap + tag_radius_px) * ux
        ty = c.cy + (c.r + gap + tag_radius_px) * uy
        if ok_at(tx, ty):
            return ux, uy, tx, ty, gap

    raise RuntimeError(
        "Could not place a tag without collisions/in-bounds. "
        "Increase margin/cell_size, reduce max radii, reduce tag size, or reduce n_shapes."
    )


# ============================================================
# Main generator
# ============================================================

def _normalize_answer_mode(answer_mode: str) -> str:
    normalized = answer_mode.strip().lower().replace(" ", "_")
    if normalized not in ANSWER_MODES:
        raise ValueError(f"answer_mode must be one of {sorted(ANSWER_MODES)} (got {answer_mode!r}).")
    return normalized


def _resolve_answer_cell(
    answer_mode: str, rows: int, cols: int, rng: random.Random
) -> Tuple[Tuple[int, int], bool]:
    if answer_mode == "top_left_corner":
        return (0, 0), False
    if answer_mode == "top_right_corner":
        return (0, cols - 1), False
    if answer_mode == "bottom_left_corner":
        return (rows - 1, 0), False
    if answer_mode == "bottom_right_corner":
        return (rows - 1, cols - 1), False
    return (rng.randrange(rows), rng.randrange(cols)), True


def generate_tagged_circles_image(
    n_shapes: int,
    n_target_shapes: int,  # circles that will have SMALL CIRCLE TAG
    *,
    answer_mode: str = "random",
    # Layout (grid-based => circles never overlap)
    cell_size: int = 150,
    margin: int = 30,
    jitter_frac: float = 0.10,
    pad_within_cell: int = 18,
    # Circle size/readability
    min_r: int = 34,
    text_stroke: int = 4,
    # Guarantees (sizes)
    target_gap_px: int = 18,  # answer target circle >= other target max + this
    nontarget_exceed_answer_by_px: int = 14,  # at least one non-target >= answer + this
    # Radius ranges
    answer_target_range: Tuple[float, float] = (0.68, 0.82),
    other_target_max_frac: float = 0.55,
    # Non-target mixture
    nontarget_small_range: Tuple[float, float] = (0.35, 0.55),
    nontarget_mid_range: Tuple[float, float] = (0.55, 0.80),
    nontarget_large_range: Tuple[float, float] = (0.82, 1.00),
    nontarget_mode_probs: Tuple[float, float, float] = (0.30, 0.40, 0.30),
    # Tag rendering (fixed size + clean line)
    tag_radius_px: int = 16,  # fixed tag size for all circles
    tag_gap_px: int = 12,      # gap between circle boundary and tag boundary
    tag_line_width: int = 3,
    tag_shape_width: int = 3,
    # Tag collision handling
    tag_buffer_px: int = 6,
    tag_angle_tries: int = 30,
    # Distractors
    distractor_prob: float = 0.70,
    seed: Optional[int] = None,
) -> Tuple[Image.Image, int, Dict]:
    """
    Task: "Return the number in the LARGEST circle among those connected to a SMALL CIRCLE TAG."

    Supports up to n_shapes=200 (grid expands with sqrt(n_shapes)).
    Returns: (PIL image, answer_label, metadata)
    """

    # ✅ UPDATED: allow up to 200
    if not (5 <= n_shapes <= 200):
        raise ValueError("n_shapes must be in [5, 200].")
    if not (1 <= n_target_shapes <= n_shapes - 1):
        raise ValueError("Need at least one target circle and one non-target circle.")

    answer_mode = _normalize_answer_mode(answer_mode)
    rng = random.Random(seed)

    # labels are exactly 1..n_shapes (shuffled)
    labels = list(range(1, n_shapes + 1))
    rng.shuffle(labels)

    # grid
    cols = math.ceil(math.sqrt(n_shapes))
    rows = math.ceil(n_shapes / cols)
    jitter = int(cell_size * jitter_frac)

    # radii bounds inside a cell
    normal_max_r = (cell_size - pad_within_cell) // 2
    normal_max_r = max(normal_max_r, min_r + 10)

    # auto-increase margin to ensure tags can be placed in-bounds even near edges
    required_margin = int(
        max(
            margin,
            (normal_max_r + tag_gap_px + tag_radius_px + tag_buffer_px + jitter)
            - (cell_size // 2)
            + tag_radius_px
            + 2,
        )
    )
    margin = required_margin

    width = margin * 2 + cols * cell_size
    height = margin * 2 + rows * cell_size

    # cells and answer placement
    all_cells = [(r, c) for r in range(rows) for c in range(cols)]
    answer_cell, allow_answer_jitter = _resolve_answer_cell(answer_mode, rows, cols, rng)

    if answer_cell not in all_cells:
        raise RuntimeError("Computed answer cell does not exist in the grid (unexpected).")

    other_pool = [rc for rc in all_cells if rc != answer_cell]
    rng.shuffle(other_pool)

    # rows*cols >= n_shapes by construction
    cells = [answer_cell] + other_pool[: n_shapes - 1]
    other_cells = cells[1:]

    def cell_center(rc: Tuple[int, int], *, apply_jitter: bool = True) -> Tuple[int, int]:
        rr, cc = rc
        cx = margin + cc * cell_size + cell_size // 2
        cy = margin + rr * cell_size + cell_size // 2
        if apply_jitter and jitter > 0:
            cx += rng.randint(-jitter, jitter)
            cy += rng.randint(-jitter, jitter)
        return cx, cy

    # answer radius must leave room for a bigger non-target
    r_ans_upper_cap = normal_max_r - max(1, nontarget_exceed_answer_by_px)
    if r_ans_upper_cap < min_r + 5:
        raise ValueError(
            "Constraints too tight; increase cell_size or decrease min_r/nontarget_exceed_answer_by_px."
        )

    a_lo, a_hi = answer_target_range
    r_ans_lo = max(min_r, int(normal_max_r * a_lo))
    r_ans_hi = min(r_ans_upper_cap, int(normal_max_r * a_hi))
    if r_ans_hi < r_ans_lo:
        r_ans_lo = max(min_r, r_ans_upper_cap - 6)
        r_ans_hi = r_ans_upper_cap
    r_ans = rng.randint(r_ans_lo, r_ans_hi)

    # other target circles must be smaller by gap
    other_target_max_r = min(int(normal_max_r * other_target_max_frac), r_ans - target_gap_px)
    other_target_max_r = max(min_r, other_target_max_r)
    if other_target_max_r >= r_ans:
        other_target_max_r = max(min_r, r_ans - max(6, target_gap_px))

    def sample_nontarget_r() -> int:
        a, b, cprob = nontarget_mode_probs  # cprob unused but kept for clarity
        u = rng.random()
        if u < a:
            lo, hi = nontarget_small_range
        elif u < a + b:
            lo, hi = nontarget_mid_range
        else:
            lo, hi = nontarget_large_range
        rr = int(normal_max_r * rng.uniform(lo, hi))
        return max(min_r, min(rr, normal_max_r))

    # labels split
    target_labels = labels[:n_target_shapes]
    nontarget_labels = labels[n_target_shapes:]
    answer_label = rng.choice(target_labels)

    circles: List[Circle] = []

    # answer circle (target)
    acx, acy = cell_center(answer_cell, apply_jitter=allow_answer_jitter)
    circles.append(
        Circle(cx=acx, cy=acy, r=r_ans, label=answer_label, is_target=True, fill=pastel_color(rng))
    )

    # other target circles
    remaining_target_labels = [x for x in target_labels if x != answer_label]
    rng.shuffle(remaining_target_labels)
    other_targets: List[Circle] = []
    for lab in remaining_target_labels:
        rr = rng.randint(min_r, other_target_max_r) if other_target_max_r >= min_r else min_r
        other_targets.append(Circle(cx=0, cy=0, r=rr, label=lab, is_target=True, fill=pastel_color(rng)))

    # non-target circles
    rng.shuffle(nontarget_labels)
    nontargets: List[Circle] = []
    for lab in nontarget_labels:
        rr = sample_nontarget_r()
        nontargets.append(Circle(cx=0, cy=0, r=rr, label=lab, is_target=False, fill=pastel_color(rng)))

    # force at least one non-target bigger than answer
    idx = rng.randrange(len(nontargets))
    forced = min(normal_max_r, r_ans + max(1, nontarget_exceed_answer_by_px))
    if forced <= r_ans:
        forced = min(normal_max_r, r_ans + 1)
    nontargets[idx].r = max(nontargets[idx].r, forced)

    # place remaining circles
    others = other_targets + nontargets
    rng.shuffle(others)
    if len(others) != len(other_cells):
        raise RuntimeError("Internal mismatch: circle count vs cell count.")
    for c, rc in zip(others, other_cells):
        c.cx, c.cy = cell_center(rc, apply_jitter=True)
        circles.append(c)

    # ground truth: largest target circle by radius
    target_only = [c for c in circles if c.is_target]
    target_only.sort(key=lambda cc: cc.r, reverse=True)
    answer = target_only[0].label

    # render
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    distractor_kinds = ["triangle", "square", "pentagon", "hexagon", "plus"]  # non-target tags
    placed_tags: List[Tuple[float, float]] = []

    for c in circles:
        # circle
        x0, y0 = c.cx - c.r, c.cy - c.r
        x1, y1 = c.cx + c.r, c.cy + c.r
        draw.ellipse([x0, y0, x1, y1], fill=c.fill, outline=(0, 0, 0), width=3)

        # decide whether to draw a tag
        draw_tag = c.is_target or (rng.random() < distractor_prob)

        if draw_tag:
            ux, uy, tx, ty, used_gap = choose_tag_angle(
                c,
                circles,
                placed_tags,
                W=width,
                H=height,
                tag_radius_px=tag_radius_px,
                tag_gap_px=tag_gap_px,
                buffer_px=tag_buffer_px,
                rng=rng,
                n_tries=tag_angle_tries,
            )
            placed_tags.append((tx, ty))

            # connector: boundary-to-boundary (circle edge to tag edge gap)
            lx0 = c.cx + c.r * ux
            ly0 = c.cy + c.r * uy
            lx1 = c.cx + (c.r + used_gap) * ux
            ly1 = c.cy + (c.r + used_gap) * uy
            draw.line([(lx0, ly0), (lx1, ly1)], fill=(0, 0, 0), width=tag_line_width)

            # tag shape
            if c.is_target:
                draw_tag_shape(draw, "small_circle", tx, ty, tag_radius_px, rng, width=tag_shape_width)
            else:
                kind = rng.choice(distractor_kinds)
                draw_tag_shape(draw, kind, tx, ty, tag_radius_px, rng, width=tag_shape_width)

        # number LAST (so it stays on top)
        text = str(c.label)
        font_size = int(max(24, min(92, c.r * 0.80)))
        font = pick_font(font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            (c.cx - tw // 2, c.cy - th // 2),
            text,
            font=font,
            fill=(0, 0, 0),
            stroke_width=text_stroke,
            stroke_fill=(255, 255, 255),
        )

    meta = {
        "n_shapes": n_shapes,
        "n_target_shapes": n_target_shapes,
        "image_size": (width, height),
        "cell_size": cell_size,
        "margin": margin,
        "answer": answer,
        "answer_mode": answer_mode,
        "answer_cell": {"row": answer_cell[0], "col": answer_cell[1]},
        "task": "largest circle among those connected to a small-circle tag",
        "label_set": "1..n_shapes",
        "constraints": {
            "target_gap_px": target_gap_px,
            "nontarget_exceed_answer_by_px": nontarget_exceed_answer_by_px,
            "tag_radius_px": tag_radius_px,
            "tag_gap_px": tag_gap_px,
            "tag_buffer_px": tag_buffer_px,
            "tag_angle_tries": tag_angle_tries,
        },
        "circles": [
            {
                "cx": cc.cx,
                "cy": cc.cy,
                "r": cc.r,
                "label": cc.label,
                "is_target": cc.is_target,
                "area": math.pi * (cc.r ** 2),
            }
            for cc in circles
        ],
        "tag_centers": [{"x": x, "y": y} for (x, y) in placed_tags],
    }

    return img, answer, meta


# ============================================================
# Example
# ============================================================

if __name__ == "__main__":
    n, t = 200, 60  
    img, ans, meta = generate_tagged_circles_image(
        n_shapes=n,
        n_target_shapes=t,
        answer_mode="random",
        cell_size=150,
        target_gap_px=22,
        nontarget_exceed_answer_by_px=18,
        tag_radius_px=16,
        tag_gap_px=12,
        distractor_prob=0.75,
        tag_buffer_px=6,
        tag_angle_tries=30,
        seed=None,
    )
    out = f"tagged_circles_labels1toN_N{n}_T{t}_ANS{ans}.png"
    img.save(out)
    print("Saved:", out)
    print("Answer:", ans)
    print("Image size:", meta["image_size"])
    print("Margin used:", meta["margin"])
    print("Answer mode:", meta["answer_mode"])
    print("Answer cell:", meta["answer_cell"])
