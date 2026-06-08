from __future__ import annotations

import math
import re
from typing import Any

from .role_rules import TOTAL_KEYWORDS, UNIT_KEYWORDS, clean_text


POSITION_FEATURES = [
    "row_id",
    "col_id",
    "row_norm",
    "col_norm",
    "is_top_area",
    "is_left_area",
    "is_right_area",
]

GEOMETRY_FEATURES = [
    "x0_norm",
    "y0_norm",
    "x1_norm",
    "y1_norm",
    "cell_width_norm",
    "cell_height_norm",
    "cell_area_norm",
    "x_center_norm",
    "y_center_norm",
    "aspect_ratio",
]


def text_pattern_features(text: Any) -> dict[str, float]:
    value = clean_text(text)
    length = max(len(value), 1)
    lower = value.lower()
    return {
        "text_len": float(len(value)),
        "digit_ratio": sum(ch.isdigit() for ch in value) / length,
        "alpha_ratio": sum(ch.isalpha() for ch in value) / length,
        "has_percent": float("%" in value),
        "has_comma": float("," in value),
        "has_parentheses": float("(" in value or ")" in value),
        "has_negative_sign": float("-" in value),
        "has_total_keyword": float(any(keyword in lower for keyword in TOTAL_KEYWORDS)),
        "has_unit_keyword": float(any(keyword in lower for keyword in UNIT_KEYWORDS)),
        "has_year": float(bool(re.search(r"\b(19|20)\d{2}\b", value))),
        "is_empty": float(value == ""),
    }


TEXT_PATTERN_FEATURES = list(text_pattern_features("").keys())


def position_features(row_id: int, col_id: int, max_row: int, max_col: int) -> dict[str, float]:
    row_norm = row_id / max(float(max_row), 1.0)
    col_norm = col_id / max(float(max_col), 1.0)
    return {
        "row_id": float(row_id),
        "col_id": float(col_id),
        "row_norm": row_norm,
        "col_norm": col_norm,
        "is_top_area": float(row_norm <= 0.2),
        "is_left_area": float(col_norm <= 0.2),
        "is_right_area": float(col_norm >= 0.8),
    }


def geometry_features(bbox: list[float], image_width: float, image_height: float) -> dict[str, float]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    width = max(x1 - x0, 0.0)
    height = max(y1 - y0, 0.0)
    image_area = max(image_width * image_height, 1.0)
    return {
        "x0_norm": x0 / max(image_width, 1.0),
        "y0_norm": y0 / max(image_height, 1.0),
        "x1_norm": x1 / max(image_width, 1.0),
        "y1_norm": y1 / max(image_height, 1.0),
        "cell_width_norm": width / max(image_width, 1.0),
        "cell_height_norm": height / max(image_height, 1.0),
        "cell_area_norm": (width * height) / image_area,
        "x_center_norm": ((x0 + x1) / 2.0) / max(image_width, 1.0),
        "y_center_norm": ((y0 + y1) / 2.0) / max(image_height, 1.0),
        "aspect_ratio": width / max(height, 1.0),
    }


def feature_names(feature_set: str) -> list[str]:
    if feature_set == "text":
        return TEXT_PATTERN_FEATURES
    if feature_set == "text_position":
        return TEXT_PATTERN_FEATURES + POSITION_FEATURES
    if feature_set == "text_geometry":
        return TEXT_PATTERN_FEATURES + GEOMETRY_FEATURES
    if feature_set == "full":
        return TEXT_PATTERN_FEATURES + POSITION_FEATURES + GEOMETRY_FEATURES
    raise ValueError(f"Unknown feature set: {feature_set}")


def extract_numeric_features(row: dict[str, Any], feature_set: str) -> list[float]:
    bbox = [float(v) for v in str(row.get("bbox", "0 0 0 0")).replace(",", " ").split()]
    if len(bbox) != 4:
        bbox = [0.0, 0.0, 0.0, 0.0]
    pieces = {}
    pieces.update(text_pattern_features(row.get("text", "")))
    pieces.update(
        position_features(
            int(float(row.get("row_id", 0))),
            int(float(row.get("col_id", 0))),
            int(float(row.get("max_row", 0))),
            int(float(row.get("max_col", 0))),
        )
    )
    pieces.update(
        geometry_features(
            bbox,
            float(row.get("image_width", 1) or 1),
            float(row.get("image_height", 1) or 1),
        )
    )
    values = [float(pieces[name]) for name in feature_names(feature_set)]
    return [0.0 if math.isnan(v) or math.isinf(v) else v for v in values]


