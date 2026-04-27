import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.data import SENSORS


# ── Model class ───────────────────────────────────────────────────────────────
class AnomalyDetector:
    """Isolation Forest wrapper for real-time anomaly detection."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> None:
        """Train on baseline normal data."""
        X = df[SENSORS].values
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict anomalies for a dataframe of readings.
        Returns array of booleans — True means anomaly.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        X = df[SENSORS].values
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)
        return preds == -1

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """
        Return raw anomaly scores (more negative = more anomalous).
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        X = df[SENSORS].values
        X_scaled = self.scaler.transform(X)
        return self.model.score_samples(X_scaled)

    def predict_single(self, reading: dict) -> tuple[bool, float]:
        """
        Predict anomaly for a single reading dict.
        Returns (is_anomaly, anomaly_score).
        """
        df = pd.DataFrame([reading])
        is_anomaly = self.predict(df)[0]
        score = self.score(df)[0]
        return bool(is_anomaly), float(score)

    def health_score(self, df: pd.DataFrame, window: int = 50) -> float:
        """
        Compute a 0-100 health score based on anomaly rate in recent window.
        100 = perfectly healthy, 0 = all anomalies.
        """
        if not self.is_fitted or len(df) == 0:
            return 100.0
        recent = df.tail(window)
        anomalies = self.predict(recent)
        anomaly_rate = anomalies.sum() / len(anomalies)
        return round((1 - anomaly_rate) * 100, 1)


# ── Helpers ───────────────────────────────────────────────────────────────────
def label_stream(df: pd.DataFrame, detector: AnomalyDetector) -> pd.DataFrame:
    """
    Add 'is_anomaly' and 'anomaly_score' columns to a stream dataframe.
    Only labels rows that don't already have these columns.
    """
    df = df.copy()
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = False
    if "anomaly_score" not in df.columns:
        df["anomaly_score"] = 0.0

    unlabeled = df[SENSORS].notna().all(axis=1)
    if unlabeled.any():
        df.loc[unlabeled, "is_anomaly"] = detector.predict(df[unlabeled])
        df.loc[unlabeled, "anomaly_score"] = detector.score(df[unlabeled])

    return df