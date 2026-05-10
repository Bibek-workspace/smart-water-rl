"""
monitoring/drift_monitor.py

Concept-drift and performance-drift monitoring for the deployed RL agent.

Implements:
  - Reward drift detection (CUSUM algorithm)
  - Water-waste drift detection
  - Prediction logging to a local JSON store
  - Alerting via simple threshold logic
"""

import json
import os
import time
import datetime
from pathlib import Path
from typing import List, Optional
from collections import deque

import numpy as np
from pipelines.logger import get_logger

logger = get_logger(__name__)

LOG_FILE     = Path("logs/prediction_log.jsonl")
METRICS_FILE = Path("logs/drift_metrics.json")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
class CUSUMDetector:
    """
    Cumulative Sum (CUSUM) change-point detector.
    Signals when a metric has drifted from its reference mean.

    Reference: Page, E. S. (1954). Continuous inspection schemes.
    """

    def __init__(self, reference_mean: float, delta: float = 0.5,
                 threshold: float = 5.0, window: int = 100):
        """
        Args:
            reference_mean: Expected mean value (baseline).
            delta:          Sensitivity slack (half the detectable shift).
            threshold:      CUSUM alarm threshold (higher = fewer false alarms).
            window:         Rolling window for computing reference stats.
        """
        self.ref_mean  = reference_mean
        self.delta     = delta
        self.threshold = threshold
        self.window    = window

        self._cusum_pos = 0.0    # upper CUSUM (detects increase)
        self._cusum_neg = 0.0    # lower CUSUM (detects decrease)
        self._buffer    = deque(maxlen=window)

    def update(self, value: float) -> bool:
        """
        Feed a new observation. Returns True if drift is detected.
        """
        self._buffer.append(value)
        z = value - self.ref_mean

        self._cusum_pos = max(0.0, self._cusum_pos + z - self.delta)
        self._cusum_neg = min(0.0, self._cusum_neg + z + self.delta)

        alarm = (self._cusum_pos > self.threshold or
                 abs(self._cusum_neg) > self.threshold)
        if alarm:
            self.reset()
        return alarm

    def reset(self):
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0

    @property
    def current_mean(self) -> Optional[float]:
        return float(np.mean(self._buffer)) if self._buffer else None


# ---------------------------------------------------------------------------
class PerformanceMonitor:
    """
    Tracks per-request predictions and monitors for performance drift.
    Logs to JSONL for auditability and triggers alerts when drift is detected.
    """

    def __init__(
        self,
        reward_ref_mean:  float = 0.0,
        overflow_ref_mean: float = 100.0,
        shortage_ref_mean: float = 50.0,
        alert_callback=None,
    ):
        self.reward_detector   = CUSUMDetector(reference_mean=reward_ref_mean)
        self.overflow_detector = CUSUMDetector(reference_mean=overflow_ref_mean,
                                               threshold=3.0)
        self.shortage_detector = CUSUMDetector(reference_mean=shortage_ref_mean,
                                               threshold=3.0)
        self.alert_callback    = alert_callback or self._default_alert
        self._n_predictions    = 0
        self._n_alerts         = 0

    # ------------------------------------------------------------------
    def log_prediction(
        self,
        tank_levels: List[float],
        action:      List[int],
        reward:      float,
        overflow:    float,
        shortage:    float,
        energy:      float,
        request_id:  Optional[str] = None,
    ) -> dict:
        """
        Record a single prediction and check for drift.

        Returns:
            Dict with 'drifted' flag and 'alerts' list.
        """
        self._n_predictions += 1
        ts = datetime.datetime.utcnow().isoformat()
        record = {
            "request_id":  request_id or f"req_{self._n_predictions:06d}",
            "timestamp":   ts,
            "tank_levels": tank_levels,
            "action":      action,
            "reward":      reward,
            "overflow":    overflow,
            "shortage":    shortage,
            "energy":      energy,
        }

        # Write to append-only JSONL log
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")

        # Drift checks
        alerts = []
        if self.reward_detector.update(reward):
            msg = f"[DRIFT ALERT] Reward drift detected at step {self._n_predictions}"
            alerts.append(msg)
            self.alert_callback(msg)

        if self.overflow_detector.update(overflow):
            msg = f"[DRIFT ALERT] Overflow drift detected at step {self._n_predictions}"
            alerts.append(msg)
            self.alert_callback(msg)

        if self.shortage_detector.update(shortage):
            msg = f"[DRIFT ALERT] Shortage drift detected at step {self._n_predictions}"
            alerts.append(msg)
            self.alert_callback(msg)

        self._n_alerts += len(alerts)

        return {
            "drifted": len(alerts) > 0,
            "alerts":  alerts,
            "n_predictions": self._n_predictions,
            "reward_running_mean":   self.reward_detector.current_mean,
            "overflow_running_mean": self.overflow_detector.current_mean,
        }

    # ------------------------------------------------------------------
    def get_stats(self) -> dict:
        return {
            "n_predictions": self._n_predictions,
            "n_alerts":      self._n_alerts,
            "reward_mean":   self.reward_detector.current_mean,
            "overflow_mean": self.overflow_detector.current_mean,
            "shortage_mean": self.shortage_detector.current_mean,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _default_alert(message: str) -> None:
        logger.warning(message)

    # ------------------------------------------------------------------
    def save_stats(self) -> None:
        with open(METRICS_FILE, "w") as f:
            json.dump(self.get_stats(), f, indent=2)
        logger.info(f"Drift stats saved → {METRICS_FILE}")


# ---------------------------------------------------------------------------
# Singleton instance (reused by FastAPI app)
# ---------------------------------------------------------------------------
_monitor: Optional[PerformanceMonitor] = None


def get_monitor() -> PerformanceMonitor:
    global _monitor
    if _monitor is None:
        _monitor = PerformanceMonitor()
    return _monitor
