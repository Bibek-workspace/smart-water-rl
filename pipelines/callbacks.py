"""
pipelines/callbacks.py

Custom Stable-Baselines3 callbacks:
  - WaterMetricsCallback : logs domain-specific metrics per rollout
  - MLflowCallback       : syncs SB3 metrics to an active MLflow run
  - CheckpointCallback   : saves model checkpoints at regular intervals
"""

import os
import time
import numpy as np
import mlflow
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import VecEnv
from typing import Optional
from pipelines.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
class WaterMetricsCallback(BaseCallback):
    """
    Tracks water-domain metrics (overflow, shortage, energy, wastage)
    accumulated across all parallel environments during training.
    Metrics are logged to TensorBoard and printed at each rollout end.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episode_overflows: list  = []
        self._episode_shortages: list  = []
        self._episode_energies:  list  = []
        self._episode_wastages:  list  = []

    def _on_step(self) -> bool:
        # SB3 stores per-step info dicts in self.locals["infos"]
        for info in self.locals.get("infos", []):
            if "total_overflow" in info:
                self._episode_overflows.append(info["total_overflow"])
                self._episode_shortages.append(info["total_shortage"])
                self._episode_energies.append(info["total_energy"])
                self._episode_wastages.append(info["total_wastage"])
        return True

    def _on_rollout_end(self) -> None:
        if not self._episode_overflows:
            return
        mean_overflow = float(np.mean(self._episode_overflows))
        mean_shortage = float(np.mean(self._episode_shortages))
        mean_energy   = float(np.mean(self._episode_energies))
        mean_wastage  = float(np.mean(self._episode_wastages))

        # Log to TensorBoard via SB3's logger
        self.logger.record("water/mean_overflow",  mean_overflow)
        self.logger.record("water/mean_shortage",  mean_shortage)
        self.logger.record("water/mean_energy",    mean_energy)
        self.logger.record("water/mean_wastage",   mean_wastage)

        logger.info(
            f"[step={self.num_timesteps}] overflow={mean_overflow:.1f} "
            f"shortage={mean_shortage:.1f} energy={mean_energy:.1f} "
            f"wastage={mean_wastage:.1f}"
        )

        # Reset accumulators
        self._episode_overflows.clear()
        self._episode_shortages.clear()
        self._episode_energies.clear()
        self._episode_wastages.clear()


# ---------------------------------------------------------------------------
class MLflowCallback(BaseCallback):
    """
    Logs training metrics from SB3's internal logger to an active MLflow run.
    Expects mlflow.start_run() to already be active in the calling script.
    """

    def __init__(self, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            # Pull latest metrics from SB3's KV-store logger
            metrics = self.logger.name_to_value
            step = self.num_timesteps
            for k, v in metrics.items():
                try:
                    mlflow.log_metric(k.replace("/", "_"), float(v), step=step)
                except Exception:
                    pass   # silently skip non-numeric metrics
        return True


# ---------------------------------------------------------------------------
class TimedCheckpointCallback(BaseCallback):
    """
    Saves model checkpoints every `save_freq` timesteps.
    Keeps only the most recent `keep_checkpoints` files to save disk space.
    """

    def __init__(self, save_freq: int, save_path: str,
                 keep_checkpoints: int = 5, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq        = save_freq
        self.save_path        = save_path
        self.keep_checkpoints = keep_checkpoints
        self._saved_models:   list = []
        os.makedirs(save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            filename = os.path.join(
                self.save_path,
                f"rl_model_{self.num_timesteps}_steps"
            )
            self.model.save(filename)
            self._saved_models.append(filename)
            logger.info(f"Checkpoint saved → {filename}.zip")

            # Prune old checkpoints
            while len(self._saved_models) > self.keep_checkpoints:
                old = self._saved_models.pop(0)
                old_file = old + ".zip"
                if os.path.exists(old_file):
                    os.remove(old_file)
                    logger.info(f"Pruned old checkpoint: {old_file}")
        return True
