from __future__ import annotations

import argparse
from PIL import Image

from core.common import objects_to_cells, read_json, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert raw TATR-style objects into unified cell predictions.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = read_json(args.input)
    converted = []
    for record in records:
        width = record.get("width")
        height = record.get("height")
        if (not width or not height) and record.get("image_path"):
            with Image.open(record["image_path"]) as image:
                width, height = image.size
        cells = record.get("cells") or objects_to_cells(record.get("raw_objects", []), record["image_id"], width, height)
        converted.append({**record, "width": width, "height": height, "cells": cells})
    write_json(args.out, converted)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


