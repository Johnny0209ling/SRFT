from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_side_by_side(baseline_path: Path, plus_b_path: Path, out_path: Path, image_id: str) -> None:
    baseline = Image.open(baseline_path).convert("RGB")
    plus_b = Image.open(plus_b_path).convert("RGB")

    gap = 28
    top = 76
    bottom = 26
    width = baseline.width + plus_b.width + gap
    height = max(baseline.height, plus_b.height) + top + bottom
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(18)
    subtitle_font = load_font(14)
    note_font = load_font(12)

    draw.text((12, 10), f"Module B visualization: {image_id}", fill=(20, 20, 20), font=title_font)
    draw.text((12, 42), "Baseline", fill=(198, 40, 40), font=subtitle_font)
    draw.text((baseline.width + gap + 12, 42), "Baseline + Module B", fill=(25, 95, 210), font=subtitle_font)
    draw.text(
        (12, height - 20),
        "Red/left: original baseline structure. Blue/right: structure after multi-scale fusion in Module B.",
        fill=(60, 60, 60),
        font=note_font,
    )

    canvas.paste(baseline, (0, top))
    canvas.paste(plus_b, (baseline.width + gap, top))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create side-by-side Module B visualizations.")
    parser.add_argument("--input_dir", default="figures/baseline_vs_B")
    parser.add_argument("--out_dir", default="figures/module_b_baseline_vs_plus_b")
    parser.add_argument("--image_id", default="")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    baseline_paths = sorted(input_dir.glob("*_baseline.png"))
    written = 0
    for baseline_path in baseline_paths:
        image_id = baseline_path.name.removesuffix("_baseline.png")
        if args.image_id and image_id != args.image_id:
            continue
        plus_b_path = input_dir / f"{image_id}_plus_B.png"
        if not plus_b_path.exists():
            continue
        make_side_by_side(
            baseline_path,
            plus_b_path,
            out_dir / f"{image_id}_module_b_side_by_side.png",
            image_id,
        )
        written += 1
    print(f"Wrote {written} side-by-side Module B visualizations to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


