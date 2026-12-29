"""Lightweight, thread-safe Prometheus-style metrics collector."""

from __future__ import annotations

import math
import re
import threading
from collections import defaultdict

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_INVALID_METRIC_CHARS_RE = re.compile(r"[^a-zA-Z0-9_:]")
_INVALID_LABEL_CHARS_RE = re.compile(r"[^a-zA-Z0-9_]")


def _sanitize_metric_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("Metric name must be a non-empty string")
    if _METRIC_NAME_RE.match(name):
        return name
    sanitized = _INVALID_METRIC_CHARS_RE.sub("_", name)
    if not sanitized or sanitized[0].isdigit():
        sanitized = f"_{sanitized}"
    return sanitized


def _sanitize_label_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("Label name must be a non-empty string")
    if _LABEL_NAME_RE.match(name):
        return name
    sanitized = _INVALID_LABEL_CHARS_RE.sub("_", name)
    if not sanitized or sanitized[0].isdigit():
        sanitized = f"_{sanitized}"
    return sanitized


def _format_value(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return str(value)


def _escape_label_value(value: object) -> str:
    """Escape a Prometheus label value."""
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace('"', '\\"')
    text = text.replace("\n", "\\n")
    return f'"{text}"'


class MetricsCollector:
    """A minimal Prometheus-compatible metrics registry.

    Supports counters and gauges with optional labels. No external dependencies.
    """

    def __init__(self, prefix: str = "harness") -> None:
        self.prefix = _sanitize_metric_name(prefix) if prefix else ""
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)

    def inc(self, name: str, value: float = 1.0, **labels: object) -> None:
        """Increment a counter metric."""
        safe_name = _sanitize_metric_name(name)
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Counter increment for {safe_name!r} must be finite, got {value!r}")
        if value < 0:
            raise ValueError(
                f"Counter increment for {safe_name!r} must be non-negative, got {value!r}"
            )
        label_key = self._label_key(labels)
        with self._lock:
            if safe_name in self._gauges:
                raise ValueError(f"Metric {safe_name!r} is already registered as a gauge")
            self._counters[safe_name][label_key] += value

    def set(self, name: str, value: float, **labels: object) -> None:
        """Set a gauge metric."""
        safe_name = _sanitize_metric_name(name)
        label_key = self._label_key(labels)
        with self._lock:
            if safe_name in self._counters:
                raise ValueError(f"Metric {safe_name!r} is already registered as a counter")
            self._gauges[safe_name][label_key] = value

    def get(self, name: str, **labels: object) -> float:
        """Return the current value of a counter or gauge."""
        safe_name = _sanitize_metric_name(name)
        label_key = self._label_key(labels)
        with self._lock:
            if safe_name in self._counters:
                return self._counters[safe_name].get(label_key, 0.0)
            return self._gauges[safe_name].get(label_key, 0.0)

    def _full_name(self, name: str) -> str:
        return f"{self.prefix}_{name}" if self.prefix else name

    def render(self) -> str:
        """Render all metrics in Prometheus exposition format."""
        lines: list[str] = []
        emitted: set[str] = set()
        with self._lock:
            for name, values in sorted(self._counters.items()):
                full_name = self._full_name(name)
                if full_name in emitted:
                    continue
                emitted.add(full_name)
                lines.append(f"# HELP {full_name} Total count")
                lines.append(f"# TYPE {full_name} counter")
                for label_key, value in sorted(values.items()):
                    labels_str = self._format_labels(label_key)
                    lines.append(f"{full_name}{labels_str} {_format_value(value)}")
            for name, values in sorted(self._gauges.items()):
                full_name = self._full_name(name)
                if full_name in emitted:
                    continue
                emitted.add(full_name)
                lines.append(f"# HELP {full_name} Current value")
                lines.append(f"# TYPE {full_name} gauge")
                for label_key, value in sorted(values.items()):
                    labels_str = self._format_labels(label_key)
                    lines.append(f"{full_name}{labels_str} {_format_value(value)}")
        return "\n".join(lines) + "\n"

    def _label_key(self, labels: dict[str, object]) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((_sanitize_label_name(k), str(v)) for k, v in labels.items()))

    def _format_labels(self, label_key: tuple[tuple[str, str], ...]) -> str:
        if not label_key:
            return ""
        parts = [f"{k}={_escape_label_value(v)}" for k, v in label_key]
        return "{" + ",".join(parts) + "}"
