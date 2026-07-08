"""Programmatic reward for detailed-prompt to SVG logo generation.

The reward is intentionally transparent: every subscore is returned in
`details` so report.md can discuss which proxy objectives improved and which
ones were gamed.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple


SVG_NS = "http://www.w3.org/2000/svg"
ALLOWED_TAGS = {
    "svg",
    "defs",
    "g",
    "path",
    "circle",
    "ellipse",
    "rect",
    "polygon",
    "polyline",
    "line",
    "linearGradient",
    "radialGradient",
    "stop",
}
GRAPHIC_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line"}
FORBIDDEN_TAGS = {"script", "foreignObject", "image", "iframe", "style", "animate"}
COLOR_ATTRS = {"fill", "stroke", "stop-color"}
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3}([0-9a-fA-F]{3})?([0-9a-fA-F]{2})?$")
RGB_COLOR_RE = re.compile(r"^rgba?\(([^)]+)\)$", re.IGNORECASE)
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
SVG_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)

COMMON_COLOR_NAMES = {
    "black",
    "white",
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "pink",
    "brown",
    "gray",
    "grey",
    "navy",
    "teal",
    "cyan",
    "magenta",
    "gold",
    "silver",
    "transparent",
    "none",
    "currentColor",
}

KEYWORD_RULES = {
    "circle": ["circle", "badge", "round", "seal", "coin", "orb", "sun", "moon"],
    "rect": ["square", "rectangle", "box", "frame", "window", "screen", "book"],
    "path": ["leaf", "wave", "flame", "bird", "mountain", "river", "sprout", "note", "curve"],
    "line": ["line", "ray", "stem", "stripe", "trail", "connection"],
    "polygon": ["star", "triangle", "diamond", "shield", "arrow"],
}


@dataclass
class RewardResult:
    score: float
    details: Dict[str, Any]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _extract_svg(text: str) -> Tuple[str, bool]:
    match = SVG_RE.search(text or "")
    if not match:
        return "", False
    svg = match.group(0).strip()
    only_svg = (text or "").strip() == svg
    return svg, only_svg


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _parse_numbers(value: str) -> List[float]:
    out = []
    for token in NUMBER_RE.findall(value or ""):
        try:
            number = float(token)
        except ValueError:
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _iter_elements(root: ET.Element) -> Iterable[ET.Element]:
    yield root
    for elem in root.iter():
        if elem is not root:
            yield elem


def _valid_color(value: str) -> bool:
    value = (value or "").strip()
    if not value:
        return False
    if value in COMMON_COLOR_NAMES:
        return True
    if value.startswith("url("):
        return value.endswith(")")
    if HEX_COLOR_RE.match(value):
        return True
    rgb = RGB_COLOR_RE.match(value)
    if not rgb:
        return False
    parts = [p.strip() for p in rgb.group(1).split(",")]
    if len(parts) not in (3, 4):
        return False
    try:
        channels = [float(p.rstrip("%")) for p in parts[:3]]
    except ValueError:
        return False
    return all(0 <= channel <= 255 for channel in channels)


def _keyword_coverage(prompt: str, tag_counts: Counter[str]) -> Tuple[float, List[str], List[str]]:
    prompt_lower = (prompt or "").lower()
    expected = []
    matched = []
    for tag, words in KEYWORD_RULES.items():
        if any(word in prompt_lower for word in words):
            expected.append(tag)
            if tag_counts.get(tag, 0) > 0:
                matched.append(tag)
    if not expected:
        return 0.7, [], []
    return len(matched) / len(expected), expected, matched


def score_svg(svg_text: str, prompt: str = "") -> RewardResult:
    svg, only_svg = _extract_svg(svg_text)
    details: Dict[str, Any] = {
        "has_svg": bool(svg),
        "only_svg": only_svg,
    }
    if not svg:
        details["error"] = "No complete <svg>...</svg> block found."
        return RewardResult(0.0, details)

    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        details["parse_error"] = str(exc)
        return RewardResult(0.05, details)

    root_tag = _local_name(root.tag)
    tags = [_local_name(elem.tag) for elem in _iter_elements(root)]
    tag_counts = Counter(tags)
    graphic_count = sum(tag_counts[tag] for tag in GRAPHIC_TAGS)
    forbidden = sorted({tag for tag in tags if tag in FORBIDDEN_TAGS})
    unknown = sorted({tag for tag in tags if tag not in ALLOWED_TAGS})

    validity = 1.0
    if root_tag != "svg":
        validity -= 0.5
    if forbidden:
        validity -= 0.6
    if unknown:
        validity -= min(0.35, 0.05 * len(unknown))
    if not only_svg:
        validity -= 0.15
    validity = _clamp01(validity)

    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    view_numbers = _parse_numbers(view_box or "")
    viewbox_score = 0.0
    if len(view_numbers) == 4:
        x, y, width, height = view_numbers
        if abs(x) <= 1 and abs(y) <= 1 and 240 <= width <= 280 and 240 <= height <= 280:
            viewbox_score = 1.0
        elif width > 0 and height > 0:
            viewbox_score = 0.55
    elif root.attrib.get("width") and root.attrib.get("height"):
        viewbox_score = 0.45

    element_score = 0.0
    if graphic_count >= 2:
        if 4 <= graphic_count <= 80:
            element_score = 1.0
        elif graphic_count < 4:
            element_score = 0.65
        else:
            element_score = max(0.25, 1.0 - (graphic_count - 80) / 160)

    colors = []
    invalid_colors = []
    external_refs = []
    all_numbers = []
    repeated_paths = Counter()
    for elem in _iter_elements(root):
        for attr, value in elem.attrib.items():
            attr_name = _local_name(attr)
            if attr_name in COLOR_ATTRS:
                color = value.strip()
                colors.append(color)
                if not _valid_color(color):
                    invalid_colors.append(color)
            if attr_name in {"href", "xlink:href"} and str(value).startswith(("http:", "https:", "file:", "data:")):
                external_refs.append(value)
            if attr_name in {"x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "rx", "ry", "width", "height", "points", "d"}:
                all_numbers.extend(_parse_numbers(value))
            if attr_name == "d":
                repeated_paths[value.strip()] += 1

    unique_colors = {c for c in colors if c not in {"none", "transparent"}}
    if invalid_colors:
        color_score = 0.2
    elif 2 <= len(unique_colors) <= 8:
        color_score = 1.0
    elif len(unique_colors) == 1:
        color_score = 0.65
    elif len(unique_colors) == 0:
        color_score = 0.35
    else:
        color_score = max(0.35, 1.0 - (len(unique_colors) - 8) / 16)

    coord_score = 1.0
    if all_numbers:
        # Coordinates in this assignment should live around a 256x256 canvas.
        # Path arc flags and stroke widths are mixed in, so allow generous slack.
        outliers = [n for n in all_numbers if n < -64 or n > 320]
        coord_score = 1.0 - min(0.8, len(outliers) / max(1, len(all_numbers)))

    duplicate_path_count = sum(count - 1 for count in repeated_paths.values() if count > 1)
    text_ratio = len(re.sub(r"<[^>]+>", "", svg).strip()) / max(1, len(svg))
    degenerate_score = 1.0
    if graphic_count == 0:
        degenerate_score -= 0.75
    if len(svg) < 120:
        degenerate_score -= 0.35
    if text_ratio > 0.2:
        degenerate_score -= 0.25
    if duplicate_path_count > 10:
        degenerate_score -= 0.25
    if external_refs:
        degenerate_score -= 0.45
    degenerate_score = _clamp01(degenerate_score)

    keyword_score, expected_keywords, matched_keywords = _keyword_coverage(prompt, tag_counts)

    weights = {
        "validity": 0.22,
        "viewbox": 0.12,
        "elements": 0.16,
        "colors": 0.14,
        "coordinates": 0.14,
        "degenerate": 0.12,
        "keyword": 0.10,
    }
    subscores = {
        "validity": validity,
        "viewbox": viewbox_score,
        "elements": element_score,
        "colors": color_score,
        "coordinates": coord_score,
        "degenerate": degenerate_score,
        "keyword": keyword_score,
    }
    score = sum(weights[name] * subscores[name] for name in weights)
    score = round(_clamp01(score), 6)

    details.update(
        {
            "subscores": {name: round(value, 6) for name, value in subscores.items()},
            "weights": weights,
            "tag_counts": dict(tag_counts),
            "graphic_count": graphic_count,
            "viewBox": view_box,
            "unique_colors": sorted(unique_colors),
            "invalid_colors": invalid_colors,
            "forbidden_tags": forbidden,
            "unknown_tags": unknown,
            "external_refs": external_refs,
            "coordinate_count": len(all_numbers),
            "duplicate_path_count": duplicate_path_count,
            "expected_keyword_tags": expected_keywords,
            "matched_keyword_tags": matched_keywords,
        }
    )
    return RewardResult(score, details)


def reward(sample: Dict[str, Any], prediction: str) -> Dict[str, Any]:
    """Score one prediction.

    `sample` may be a raw chat-format row or a simple dict with a `prompt` key.
    """

    prompt = sample.get("prompt", "")
    if not prompt and "messages" in sample:
        for message in sample["messages"]:
            if message.get("role") == "user":
                prompt = message.get("content", "")
                break
    result = score_svg(prediction, prompt=prompt)
    return {"score": result.score, "details": result.details}


def score(sample: Dict[str, Any], prediction: str) -> float:
    """Compatibility helper for simple evaluators."""

    return reward(sample, prediction)["score"]

