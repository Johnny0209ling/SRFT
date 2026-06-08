from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import assign_text_from_words, structure_tar_path, write_json
else:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from core.common import assign_text_from_words, structure_tar_path, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Attach FinTabNet.c word text to predicted TATR cells.")
    parser.add_argument("--input", required=True, help="TATR prediction JSON.")
    parser.add_argument("--data_dir", default="data/FinTabNet.c")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    tar_path = structure_tar_path(args.data_dir)
    attached = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for record in records:
            image_id = record.get("image_id", "")
            words_member = f"FinTabNet.c-Structure/words/{image_id}_words.json"
            try:
                with tf.extractfile(words_member) as wf:
                    words = json.loads(wf.read().decode("utf-8")) if wf is not None else []
            except KeyError:
                words = []
            assign_text_from_words(record.get("cells", []), words)
            attached += sum(bool(str(cell.get("text", "")).strip()) for cell in record.get("cells", []))

    write_json(args.out, records)
    print(json.dumps({"input": args.input, "out": args.out, "cells_with_text": attached}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


