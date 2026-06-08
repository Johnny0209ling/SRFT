from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROLE_COLORS = {
    "header": ((33, 150, 243, 75), (13, 71, 161, 230)),
    "item": ((76, 175, 80, 70), (27, 94, 32, 220)),
    "amount": ((156, 39, 176, 70), (74, 20, 140, 220)),
    "total": ((244, 67, 54, 75), (183, 28, 28, 230)),
    "unit": ((255, 152, 0, 75), (230, 81, 0, 230)),
    "other": ((158, 158, 158, 45), (97, 97, 97, 190)),
}

STRUCTURE_COLORS = {
    "header": ((33, 150, 243, 75), (13, 71, 161, 230)),
    "normal": ((76, 175, 80, 45), (27, 94, 32, 180)),
    "spanning": ((255, 152, 0, 95), (230, 81, 0, 235)),
}


def load_font(size: int = 12) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def resolve_image_path(project_dir: Path, image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    return project_dir / path


def bbox(cell: dict) -> list[float]:
    return cell.get("corrected_bbox") or cell.get("bbox") or [0, 0, 0, 0]


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], label: str, font: ImageFont.ImageFont) -> None:
    x, y = xy
    tw, th = text_size(draw, label, font)
    draw.rectangle((x, y, x + tw + 4, y + th + 3), fill=(255, 255, 255, 205))
    draw.text((x + 2, y + 1), label, fill=(20, 20, 20, 255), font=font)


def draw_neutral_grid(img: Image.Image, cells: list[dict]) -> Image.Image:
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out, "RGBA")
    for cell in cells:
        draw.rectangle(bbox(cell), outline=(70, 70, 70, 150), width=2)
    return out


def draw_role_overlay(img: Image.Image, cells: list[dict]) -> Image.Image:
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out, "RGBA")
    font = load_font(11)
    for cell in cells:
        box = bbox(cell)
        role = str(cell.get("role") or "other")
        fill, outline = ROLE_COLORS.get(role, ROLE_COLORS["other"])
        draw.rectangle(box, fill=fill, outline=outline, width=2)
        if box[2] - box[0] >= 34 and box[3] - box[1] >= 12:
            draw_label(draw, (box[0] + 2, box[1] + 2), role, font)
    return out


def draw_structure_overlay(img: Image.Image, record: dict) -> Image.Image:
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out, "RGBA")
    font = load_font(11)
    for cell in record.get("cells", []):
        box = bbox(cell)
        colspan = int(cell.get("colspan") or 1)
        has_span = bool(cell.get("has_spanning_evidence"))
        is_header = bool(cell.get("is_column_header"))
        if colspan > 1 or has_span:
            fill, outline = STRUCTURE_COLORS["spanning"]
        elif is_header:
            fill, outline = STRUCTURE_COLORS["header"]
        else:
            fill, outline = STRUCTURE_COLORS["normal"]
        draw.rectangle(box, fill=fill, outline=outline, width=2)
        if box[2] - box[0] >= 44 and box[3] - box[1] >= 12:
            role = str(cell.get("role") or "")
            label = f"{role} c{colspan}" if role else f"c{colspan}"
            draw_label(draw, (box[0] + 2, box[1] + 2), label, font)

    for span in record.get("spanning_annotations", []):
        span_box = span.get("bbox")
        if not span_box:
            continue
        draw.rectangle(span_box, outline=(198, 40, 40, 245), width=3)
    return out


def draw_legend(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    entries: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]],
    font: ImageFont.ImageFont,
) -> None:
    cursor = x
    for label, fill, outline in entries:
        draw.rectangle((cursor, y, cursor + 18, y + 12), fill=fill, outline=outline, width=2)
        draw.text((cursor + 24, y - 1), label, fill=(25, 25, 25, 255), font=font)
        tw, _ = text_size(draw, label, font)
        cursor += 38 + tw


def make_canvas(
    left: Image.Image,
    right: Image.Image,
    left_title: str,
    right_title: str,
    legend_entries: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]],
) -> Image.Image:
    gap = 24
    top = 48
    bottom = 34
    width = left.width + right.width + gap
    height = max(left.height, right.height) + top + bottom
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas, "RGBA")
    subtitle_font = load_font(14)
    legend_font = load_font(12)

    draw.text((12, 16), left_title, fill=(40, 40, 40, 255), font=subtitle_font)
    draw.text((left.width + gap + 12, 16), right_title, fill=(40, 40, 40, 255), font=subtitle_font)
    draw_legend(draw, 12, height - 24, legend_entries, legend_font)
    canvas.paste(left, (0, top))
    canvas.paste(right, (left.width + gap, top))
    return canvas


def write_module_a(project_dir: Path, records: list[dict], out_dir: Path, max_images: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    legend = [(role, fill, outline) for role, (fill, outline) in ROLE_COLORS.items()]
    count = 0
    for record in records[:max_images]:
        image = Image.open(resolve_image_path(project_dir, record["image_path"])).convert("RGB")
        left = draw_neutral_grid(image, record.get("cells", []))
        right = draw_role_overlay(image, record.get("cells", []))
        canvas = make_canvas(
            left,
            right,
            "TATR-v1.1-Fin",
            "FCSR",
            legend,
        )
        canvas.save(out_dir / f"{record['image_id']}_module_a_role_overlay.png")
        count += 1
    return count


def write_module_c(project_dir: Path, baseline_records: list[dict], refined_records: list[dict], out_dir: Path, max_images: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    refined_by_id = {record["image_id"]: record for record in refined_records}
    legend = [
        ("column header", *STRUCTURE_COLORS["header"]),
        ("normal cell", *STRUCTURE_COLORS["normal"]),
        ("spanning/colspan evidence", *STRUCTURE_COLORS["spanning"]),
    ]
    count = 0
    for baseline in baseline_records:
        if count >= max_images:
            break
        refined = refined_by_id.get(baseline["image_id"])
        if refined is None:
            continue
        image = Image.open(resolve_image_path(project_dir, baseline["image_path"])).convert("RGB")
        left = draw_structure_overlay(image, baseline)
        right = draw_structure_overlay(image, refined)
        canvas = make_canvas(
            left,
            right,
            "TATR-v1.1-Fin",
            "SG-HSSR",
            legend,
        )
        canvas.save(out_dir / f"{baseline['image_id']}_module_c_baseline_vs_refined.png")
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Create Module A and Module C comparison visualizations.")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--module_a_input", default="experiments/abc/b_plus_a_predictions.json")
    parser.add_argument("--module_c_baseline", default="experiments/abc/raw_b_header_spanning_baseline.json")
    parser.add_argument("--module_c_refined", default="experiments/abc/baseline_plus_A_B_C_predictions.json")
    parser.add_argument("--module_a_out", default="figures/module_a_role_overlay")
    parser.add_argument("--module_c_out", default="figures/module_c_baseline_vs_refined")
    parser.add_argument("--max_images", type=int, default=20)
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    module_a_records = json.loads((project_dir / args.module_a_input).read_text(encoding="utf-8"))
    c_baseline_records = json.loads((project_dir / args.module_c_baseline).read_text(encoding="utf-8"))
    c_refined_records = json.loads((project_dir / args.module_c_refined).read_text(encoding="utf-8"))

    a_count = write_module_a(project_dir, module_a_records, project_dir / args.module_a_out, args.max_images)
    c_count = write_module_c(project_dir, c_baseline_records, c_refined_records, project_dir / args.module_c_out, args.max_images)
    print(f"Wrote {a_count} Module A visualizations to {project_dir / args.module_a_out}")
    print(f"Wrote {c_count} Module C comparison visualizations to {project_dir / args.module_c_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


