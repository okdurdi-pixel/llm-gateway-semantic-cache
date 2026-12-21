"""Prometheus-style metrics exposition (text format, no dependencies).

Counters are monotonic; ``render()`` emits ``# HELP`` / ``# TYPE`` lines
plus labelled samples, scrapeable by Prometheus as-is.
"""
from __future__ import annotations

import threading
from collections import defaultdict


def _labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
    return "{" + inner + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple], float] = {}
        self._help: dict[str, str] = {}

    def _key(self, name: str, labels: dict[str, str] | None):
        return name, tuple(sorted((labels or {}).items()))

    def inc(self, name: str, labels: dict[str, str] | None = None,
            amount: float = 1.0, help_text: str = "") -> None:
        with self._lock:
            if help_text:
                self._help[name] = help_text
            self._counters[self._key(name, labels)] += amount

    def set_gauge(self, name: str, value: float,
                  labels: dict[str, str] | None = None, help_text: str = "") -> None:
        with self._lock:
            if help_text:
                self._help[name] = help_text
            self._gauges[self._key(name, labels)] = value

    def get(self, name: str, labels: dict[str, str] | None = None) -> float:
        with self._lock:
            key = self._key(name, labels)
            return self._counters.get(key, self._gauges.get(key, 0.0))

    def render(self) -> str:
        with self._lock:
            lines: list[str] = []
            seen: set[str] = set()
            for store, kind in ((self._counters, "counter"), (self._gauges, "gauge")):
                for (name, label_tuple), value in sorted(store.items()):
                    if name not in seen:
                        if name in self._help:
                            lines.append(f"# HELP {name} {self._help[name]}")
                        lines.append(f"# TYPE {name} {kind}")
                        seen.add(name)
                    lines.append(f"{name}{_labels(dict(label_tuple))} {value:g}")
            return "\n".join(lines) + ("\n" if lines else "")
