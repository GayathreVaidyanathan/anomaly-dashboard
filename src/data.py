import numpy as np
import pandas as pd
from datetime import datetime, timedelta


# ── Constants ─────────────────────────────────────────────────────────────────
SENSORS = ["temperature", "pressure", "vibration"]

NORMAL_PARAMS = {
    "temperature": {"mean": 75.0,  "std": 3.0},
    "pressure":    {"mean": 120.0, "std": 5.0},
    "vibration":   {"mean": 0.5,   "std": 0.1},
}

ANOMALY_PARAMS = {
    "temperature": {"mean": 95.0,  "std": 8.0},
    "pressure":    {"mean": 150.0, "std": 15.0},
    "vibration":   {"mean": 1.8,   "std": 0.4},
}


# ── Baseline data (for training) ──────────────────────────────────────────────
def generate_baseline(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate clean normal sensor readings for model training."""
    np.random.seed(seed)
    rows = []
    start = datetime.now() - timedelta(minutes=n)

    for i in range(n):
        row = {"timestamp": start + timedelta(minutes=i)}
        for sensor in SENSORS:
            p = NORMAL_PARAMS[sensor]
            row[sensor] = np.random.normal(p["mean"], p["std"])
        rows.append(row)

    return pd.DataFrame(rows)


# ── Live stream simulation ────────────────────────────────────────────────────
def get_next_reading(anomaly_probability: float = 0.08) -> dict:
    """Simulate a single new sensor reading, occasionally injecting anomalies."""
    is_anomaly = np.random.random() < anomaly_probability
    params = ANOMALY_PARAMS if is_anomaly else NORMAL_PARAMS

    reading = {"timestamp": datetime.now(), "injected_anomaly": is_anomaly}
    for sensor in SENSORS:
        p = params[sensor]
        reading[sensor] = round(np.random.normal(p["mean"], p["std"]), 4)

    return reading


def append_reading(df: pd.DataFrame, reading: dict, max_rows: int = 300) -> pd.DataFrame:
    """Append a new reading to the stream dataframe, keeping a rolling window."""
    new_row = pd.DataFrame([reading])
    df = pd.concat([df, new_row], ignore_index=True)
    if len(df) > max_rows:
        df = df.iloc[-max_rows:].reset_index(drop=True)
    return df


def init_stream(n_initial: int = 50) -> pd.DataFrame:
    """Initialize the live stream with some warm-up normal readings."""
    rows = []
    start = datetime.now() - timedelta(seconds=n_initial)

    for i in range(n_initial):
        row = {"timestamp": start + timedelta(seconds=i), "injected_anomaly": False}
        for sensor in SENSORS:
            p = NORMAL_PARAMS[sensor]
            row[sensor] = round(np.random.normal(p["mean"], p["std"]), 4)
        rows.append(row)

    return pd.DataFrame(rows)