"""Histogram exposition: valid cumulative buckets, bounded series."""

from app.observability.metrics import (
    LATENCY_BUCKETS,
    MAX_SERIES_PER_HISTOGRAM,
    HistogramStore,
    Timer,
    histograms,
    metrics,
)


def test_buckets_are_cumulative_and_sum_count_match() -> None:
    store = HistogramStore()
    for value in (0.004, 0.2, 0.2, 3.0, 500.0):
        store.observe("demo_seconds", value, (("route", "/x"),))
    text = store.to_prometheus_text()
    assert "# TYPE demo_seconds histogram" in text
    assert 'demo_seconds_bucket{route="/x",le="0.005"} 1' in text
    assert 'demo_seconds_bucket{route="/x",le="0.25"} 3' in text
    assert 'demo_seconds_bucket{route="/x",le="+Inf"} 5' in text
    assert 'demo_seconds_count{route="/x"} 5' in text
    assert 'demo_seconds_sum{route="/x"} 503.404000' in text
    counts = [int(line.rsplit(" ", 1)[1]) for line in text.splitlines() if "_bucket" in line]
    assert counts == sorted(counts) and len(counts) == len(LATENCY_BUCKETS) + 1


def test_label_cardinality_is_capped() -> None:
    store = HistogramStore()
    for i in range(MAX_SERIES_PER_HISTOGRAM * 3):
        store.observe("capped_seconds", 0.1, (("route", f"/r{i}"),))
    assert len(store.series["capped_seconds"]) == MAX_SERIES_PER_HISTOGRAM + 1  # + "other"
    assert 'series="other"' in store.to_prometheus_text()


def test_label_values_are_escaped() -> None:
    store = HistogramStore()
    store.observe("esc_seconds", 0.1, (("route", 'a"b\nc'),))
    assert 'route="a\\"b c"' in store.to_prometheus_text()


def test_timer_feeds_a_seconds_histogram_and_it_is_exported() -> None:
    with Timer("unit_probe_latency_ms"):
        pass
    assert "unit_probe_latency_seconds" in histograms.series
    assert "unit_probe_latency_seconds_bucket" in metrics.to_prometheus_text()
