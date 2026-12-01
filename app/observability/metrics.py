import re
from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Self

# Prometheus metric names must match [a-zA-Z_:][a-zA-Z0-9_:]* -- this
# codebase's own metric names use "." and "/" freely (e.g.
# "http.GET./chat/stream"), so they need sanitizing before they can be
# exposed in Prometheus text format at all.
_INVALID_PROMETHEUS_CHARS = re.compile(r"[^a-zA-Z0-9_:]")


def _prometheus_metric_name(name: str) -> str:
    sanitized = _INVALID_PROMETHEUS_CHARS.sub("_", name)
    return sanitized if re.match(r"^[a-zA-Z_:]", sanitized) else f"_{sanitized}"


@dataclass
class MetricStore:
    counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    timings: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    histograms: "HistogramStore" = field(default_factory=lambda: HistogramStore())
    gauges: dict[str, float] = field(default_factory=dict)

    def increment(self, name: str, value: int = 1) -> None:
        self.counters[name] += value

    def set_gauge(self, name: str, value: float) -> None:
        self.gauges[name] = value

    def observe_ms(self, name: str, value: float) -> None:
        self.timings[name].append(value)
        self.timings[name] = self.timings[name][-500:]

    def snapshot(self) -> dict[str, Any]:
        timing_snapshot = {}
        for name, values in self.timings.items():
            if not values:
                continue
            timing_snapshot[name] = {
                "count": len(values),
                "avg_ms": round(sum(values) / len(values), 2),
                "max_ms": round(max(values), 2),
            }
        return {
            "counters": dict(self.counters),
            "timings": timing_snapshot,
            "gauges": dict(self.gauges),
        }

    def to_prometheus_text(self) -> str:
        """Prometheus exposition format over this same in-process store.

        This does NOT make metrics survive a restart by itself -- counters
        still reset to zero on every process start, same as `snapshot()`.
        What it fixes is "no persistent export": scrape this with an actual
        Prometheus server (or any compatible agent) on an interval, and
        history lives in ITS time-series storage, external to and surviving
        this process's restarts -- the standard way this problem is solved,
        rather than teaching this in-process store to persist itself.
        """
        lines: list[str] = []
        for name, value in sorted(self.counters.items()):
            metric = _prometheus_metric_name(name)
            lines.append(f"# TYPE {metric} counter")
            lines.append(f"{metric} {value}")
        for name, gauge_value in sorted(self.gauges.items()):
            metric = _prometheus_metric_name(name)
            lines.append(f"# TYPE {metric} gauge")
            lines.append(f"{metric} {gauge_value:g}")
        for name, values in sorted(self.timings.items()):
            if not values:
                continue
            metric = _prometheus_metric_name(name)
            lines.append(f"# TYPE {metric}_count gauge")
            lines.append(f"{metric}_count {len(values)}")
            lines.append(f"# TYPE {metric}_avg_ms gauge")
            lines.append(f"{metric}_avg_ms {sum(values) / len(values):.2f}")
            lines.append(f"# TYPE {metric}_max_ms gauge")
            lines.append(f"{metric}_max_ms {max(values):.2f}")
        return "\n".join(lines) + "\n" + self.histograms.to_prometheus_text()


# Upper bounds in seconds; spans a health probe (ms) to a slow LLM call (minutes).
LATENCY_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
)  # fmt: skip
# Hard cap on distinct label combinations per histogram. Labels must already be
# low-cardinality (route templates, provider names); this is the backstop so a
# bug or an attacker can never grow the store without bound.
MAX_SERIES_PER_HISTOGRAM = 200
OVERFLOW_LABEL = (("series", "other"),)


@dataclass
class _Series:
    buckets: list[int] = field(default_factory=lambda: [0] * len(LATENCY_BUCKETS))
    count: int = 0
    total: float = 0.0


@dataclass
class HistogramStore:
    """Prometheus histograms (cumulative buckets, `_sum`, `_count`) so
    percentiles can be computed with `histogram_quantile()`."""

    series: dict[str, dict[tuple[tuple[str, str], ...], _Series]] = field(default_factory=dict)

    def observe(self, name: str, seconds: float, labels: tuple[tuple[str, str], ...] = ()) -> None:
        by_labels = self.series.setdefault(name, {})
        if labels not in by_labels and len(by_labels) >= MAX_SERIES_PER_HISTOGRAM:
            labels = OVERFLOW_LABEL
        entry = by_labels.setdefault(labels, _Series())
        entry.count += 1
        entry.total += seconds
        for index, bound in enumerate(LATENCY_BUCKETS):
            if seconds <= bound:
                entry.buckets[index] += 1

    @staticmethod
    def _label_text(labels: tuple[tuple[str, str], ...], extra: str = "") -> str:
        parts = [f'{k}="{_escape(v)}"' for k, v in labels]
        if extra:
            parts.append(extra)
        return "{" + ",".join(parts) + "}" if parts else ""

    def to_prometheus_text(self) -> str:
        lines: list[str] = []
        for name, by_labels in sorted(self.series.items()):
            metric = _prometheus_metric_name(name)
            lines.append(f"# TYPE {metric} histogram")
            for labels, entry in sorted(by_labels.items()):
                for bound, cumulative in zip(LATENCY_BUCKETS, entry.buckets, strict=True):
                    le = 'le="' + str(bound) + '"'
                    lines.append(f"{metric}_bucket{self._label_text(labels, le)} {cumulative}")
                inf = 'le="+Inf"'
                lines.append(f"{metric}_bucket{self._label_text(labels, inf)} {entry.count}")
                lines.append(f"{metric}_sum{self._label_text(labels)} {entry.total:.6f}")
                lines.append(f"{metric}_count{self._label_text(labels)} {entry.count}")
        return "\n".join(lines) + "\n" if lines else ""


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


metrics = MetricStore()
histograms = metrics.histograms


class Timer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.started = 0.0

    def __enter__(self) -> "Self":
        self.started = perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        elapsed = perf_counter() - self.started
        metrics.observe_ms(self.name, elapsed * 1000)
        # Same measurement as a histogram: `foo_latency_ms` -> `foo_latency_seconds`.
        histograms.observe(self.name.removesuffix("_ms") + "_seconds", elapsed)
