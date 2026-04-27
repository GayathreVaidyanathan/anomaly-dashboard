import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import generate_baseline, get_next_reading, init_stream, append_reading, SENSORS
from src.model import AnomalyDetector, label_stream
from src.alerts import get_severity, generate_alert, update_alert_log, summarize_alerts


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def baseline_df():
    return generate_baseline(n=200)


@pytest.fixture
def detector(baseline_df):
    d = AnomalyDetector()
    d.fit(baseline_df)
    return d


@pytest.fixture
def stream_df():
    return init_stream(n_initial=30)


# ── Data tests ────────────────────────────────────────────────────────────────
class TestData:

    def test_baseline_shape(self, baseline_df):
        assert len(baseline_df) == 200
        assert all(s in baseline_df.columns for s in SENSORS)

    def test_baseline_has_timestamp(self, baseline_df):
        assert "timestamp" in baseline_df.columns

    def test_baseline_no_nulls(self, baseline_df):
        assert baseline_df[SENSORS].isnull().sum().sum() == 0

    def test_get_next_reading_keys(self):
        reading = get_next_reading()
        assert all(s in reading for s in SENSORS)
        assert "timestamp" in reading
        assert "injected_anomaly" in reading

    def test_get_next_reading_types(self):
        reading = get_next_reading()
        for s in SENSORS:
            assert isinstance(reading[s], float)

    def test_anomaly_injection_rate(self):
        readings = [get_next_reading(anomaly_probability=1.0) for _ in range(20)]
        assert all(r["injected_anomaly"] for r in readings)

    def test_no_anomaly_injection(self):
        readings = [get_next_reading(anomaly_probability=0.0) for _ in range(20)]
        assert not any(r["injected_anomaly"] for r in readings)

    def test_init_stream_shape(self, stream_df):
        assert len(stream_df) == 30
        assert all(s in stream_df.columns for s in SENSORS)

    def test_append_reading(self, stream_df):
        reading = get_next_reading()
        new_df = append_reading(stream_df, reading, max_rows=300)
        assert len(new_df) == 31

    def test_append_reading_max_rows(self, stream_df):
        reading = get_next_reading()
        new_df = append_reading(stream_df, reading, max_rows=20)
        assert len(new_df) == 20


# ── Model tests ───────────────────────────────────────────────────────────────
class TestAnomalyDetector:

    def test_fit_sets_is_fitted(self, baseline_df):
        d = AnomalyDetector()
        assert not d.is_fitted
        d.fit(baseline_df)
        assert d.is_fitted

    def test_predict_returns_bool_array(self, detector, stream_df):
        result = detector.predict(stream_df)
        assert result.dtype == bool
        assert len(result) == len(stream_df)

    def test_score_returns_float_array(self, detector, stream_df):
        scores = detector.score(stream_df)
        assert len(scores) == len(stream_df)
        assert all(isinstance(s, float) for s in scores)

    def test_predict_single_returns_tuple(self, detector):
        reading = get_next_reading()
        is_anomaly, score = detector.predict_single(reading)
        assert isinstance(is_anomaly, bool)
        assert isinstance(score, float)

    def test_normal_data_low_anomaly_rate(self, detector, baseline_df):
        preds = detector.predict(baseline_df)
        anomaly_rate = preds.sum() / len(preds)
        assert anomaly_rate < 0.15

    def test_health_score_range(self, detector, stream_df):
        score = detector.health_score(stream_df)
        assert 0.0 <= score <= 100.0

    def test_health_score_clean_data_high(self, detector, baseline_df):
        score = detector.health_score(baseline_df)
        assert score > 70.0

    def test_unfitted_predict_raises(self, stream_df):
        d = AnomalyDetector()
        with pytest.raises(RuntimeError):
            d.predict(stream_df)

    def test_unfitted_score_raises(self, stream_df):
        d = AnomalyDetector()
        with pytest.raises(RuntimeError):
            d.score(stream_df)

    def test_label_stream_adds_columns(self, detector, stream_df):
        labeled = label_stream(stream_df, detector)
        assert "is_anomaly" in labeled.columns
        assert "anomaly_score" in labeled.columns


# ── Alert tests ───────────────────────────────────────────────────────────────
class TestAlerts:

    def test_severity_critical(self):
        assert get_severity(-0.30) == "critical"

    def test_severity_warning(self):
        assert get_severity(-0.15) == "warning"

    def test_severity_info(self):
        assert get_severity(-0.06) == "info"

    def test_generate_alert_keys(self):
        reading = get_next_reading()
        alert = generate_alert(reading, -0.25)
        for key in ["timestamp", "severity", "emoji", "color", "message", "anomaly_score"]:
            assert key in alert

    def test_generate_alert_critical(self):
        reading = get_next_reading()
        alert = generate_alert(reading, -0.30)
        assert alert["severity"] == "critical"

    def test_update_alert_log_appends(self):
        reading = get_next_reading()
        log = update_alert_log([], reading, is_anomaly=True, anomaly_score=-0.25)
        assert len(log) == 1

    def test_update_alert_log_no_append_if_normal(self):
        reading = get_next_reading()
        log = update_alert_log([], reading, is_anomaly=False, anomaly_score=-0.03)
        assert len(log) == 0

    def test_update_alert_log_max_size(self):
        reading = get_next_reading()
        log = []
        for _ in range(60):
            log = update_alert_log(log, reading, is_anomaly=True, anomaly_score=-0.25, max_alerts=50)
        assert len(log) == 50

    def test_summarize_alerts(self):
        reading = get_next_reading()
        log = []
        log = update_alert_log(log, reading, is_anomaly=True, anomaly_score=-0.30)
        log = update_alert_log(log, reading, is_anomaly=True, anomaly_score=-0.15)
        summary = summarize_alerts(log)
        assert summary["total"] == 2
        assert summary["critical"] == 1
        assert summary["warning"] == 1