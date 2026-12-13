"""Minimal Prometheus exposition-format parser.

Robust to absent metrics, comments, labels and NaN/Inf. We only extract what we
need and never invent values. No external dependency.
"""

from __future__ import annotations

import math
import re

_SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[-+0-9.eE]+|NaN|nan|[+-]?Inf|[+-]?inf)"
    r"(?:\s+(?P<timestamp>[-+]?\d+(?:\.\d+)?))?\s*$"
)


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Return {metric_name: [(labels, value), ...]}."""

    out: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        name = m.group("name")
        labels = _parse_labels(m.group("labels") or "")
        value = _to_float(m.group("value"))
        if value is None:
            continue
        out.setdefault(name, []).append((labels, value))
    return out


def _parse_labels(s: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    # Simple label parser; sufficient for standard exposition format.
    for m in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"', s):
        labels[m.group(1)] = m.group(2).replace('\\"', '"').replace("\\\\", "\\")
    return labels


def _to_float(s: str) -> float | None:
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def first_value(metrics: dict[str, list[tuple[dict[str, str], float]]], *names: str) -> float | None:
    """Return the first scalar value found for any of ``names``."""

    for name in names:
        samples = metrics.get(name)
        if samples:
            return samples[0][1]
    return None


def sum_value(metrics: dict[str, list[tuple[dict[str, str], float]]], *names: str) -> float | None:
    """Sum across label sets for the first name present."""

    for name in names:
        samples = metrics.get(name)
        if samples:
            return sum(v for _, v in samples)
    return None
