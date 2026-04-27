import pandas as pd
from datetime import datetime


# ── Severity levels ───────────────────────────────────────────────────────────
SEVERITY_THRESHOLDS = {
    "critical": -0.20,
    "warning":  -0.10,
    "info":     -0.05,
}

SEVERITY_COLORS = {
    "critical": "#ff4444",
    "warning":  "#f5c842",
    "info":     "#6ec6f5",
}

SEVERITY_EMOJI = {
    "critical": "🔴",
    "warning":  "🟡",
    "info":     "🔵",
}


# ── Severity scoring ──────────────────────────────────────────────────────────
def get_severity(anomaly_score: float) -> str:
    """Map an anomaly score to a severity level."""
    if anomaly_score <= SEVERITY_THRESHOLDS["critical"]:
        return "critical"
    elif anomaly_score <= SEVERITY_THRESHOLDS["warning"]:
        return "warning"
    else:
        return "info"


# ── Alert generation ──────────────────────────────────────────────────────────
def generate_alert(reading: dict, anomaly_score: float) -> dict:
    """Generate a structured alert from an anomalous reading."""
    severity = get_severity(anomaly_score)
    return {
        "timestamp":     reading.get("timestamp", datetime.now()),
        "severity":      severity,
        "emoji":         SEVERITY_EMOJI[severity],
        "color":         SEVERITY_COLORS[severity],
        "anomaly_score": round(anomaly_score, 4),
        "temperature":   reading.get("temperature"),
        "pressure":      reading.get("pressure"),
        "vibration":     reading.get("vibration"),
        "message":       _build_message(reading, severity),
    }


def _build_message(reading: dict, severity: str) -> str:
    """Build a human-readable alert message."""
    t = reading.get("temperature", 0)
    p = reading.get("pressure", 0)
    v = reading.get("vibration", 0)

    if severity == "critical":
        return (
            f"CRITICAL anomaly detected — "
            f"temp={t:.1f}°C, pressure={p:.1f}bar, vibration={v:.3f}g. "
            f"Immediate inspection required."
        )
    elif severity == "warning":
        return (
            f"Warning — unusual sensor pattern detected. "
            f"temp={t:.1f}°C, pressure={p:.1f}bar, vibration={v:.3f}g."
        )
    else:
        return (
            f"Minor deviation noted. "
            f"temp={t:.1f}°C, pressure={p:.1f}bar, vibration={v:.3f}g."
        )


# ── Alert log management ──────────────────────────────────────────────────────
def update_alert_log(
    alert_log: list,
    reading: dict,
    is_anomaly: bool,
    anomaly_score: float,
    max_alerts: int = 50,
) -> list:
    """Append a new alert to the log if anomaly detected. Keeps rolling window."""
    if is_anomaly:
        alert = generate_alert(reading, anomaly_score)
        alert_log = [alert] + alert_log
        if len(alert_log) > max_alerts:
            alert_log = alert_log[:max_alerts]
    return alert_log


def summarize_alerts(alert_log: list) -> dict:
    """Count alerts by severity."""
    summary = {"critical": 0, "warning": 0, "info": 0, "total": len(alert_log)}
    for alert in alert_log:
        sev = alert.get("severity", "info")
        if sev in summary:
            summary[sev] += 1
    return summary