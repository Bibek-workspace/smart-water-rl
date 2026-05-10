"""
train.py

Entry-point for training the PPO agent on the Smart Water Management environment.

Usage:
    python train.py
    python train.py --config configs/ppo_config.yaml --timesteps 200000
    python train.py --resume models/best_model/best_model.zip

MLflow experiment tracking is enabled automatically.
TensorBoard logs are written to logs/tensorboard/.
"""

import argparse
import os
import time
from typing import Optional
from pathlib import Path

import mlflow
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from sim.water_env import WaterManagementEnv
from pipelines.callbacks import (
    WaterMetricsCallback,
    MLflowCallback,
    TimedCheckpointCallback,
)
from pipelines.config_loader import load_config, get_env_config, get_training_config
from pipelines.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on Smart Water Management")
    parser.add_argument("--config",     default="configs/ppo_config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--timesteps",  type=int, default=None,
                        help="Override total_timesteps from config")
    parser.add_argument("--resume",     default=None,
                        help="Path to a saved model ZIP to resume from")
    parser.add_argument("--seed",       type=int, default=42,
                        help="Random seed for reproducibility")
    return parser.parse_args()


# ---------------------------------------------------------------------------
def make_env_fn(env_cfg: dict, rank: int = 0, seed: int = 42):
    """Factory function for creating monitored environment instances."""
    def _init():
        cfg = {**env_cfg, "seed": seed + rank}
        env = WaterManagementEnv(config=cfg)
        env = Monitor(env)      # wraps env to record episode stats
        return env
    return _init


# ---------------------------------------------------------------------------
def build_model(cfg: dict, env, resume_path: Optional[str] = None) -> PPO:
    """Construct or reload a PPO model."""
    train_cfg  = get_training_config(cfg)
    policy_cfg = cfg.get("policy", {})
    log_cfg    = cfg.get("logging", {})

    # Build policy_kwargs from config
    activation_map = {"tanh": "torch.nn.Tanh", "relu": "torch.nn.ReLU"}
    import torch.nn as nn
    act_fn = nn.Tanh if policy_cfg.get("activation_fn", "tanh") == "tanh" else nn.ReLU

    policy_kwargs = {
        "net_arch": {
            "pi": policy_cfg.get("net_arch", {}).get("pi", [256, 256]),
            "vf": policy_cfg.get("net_arch", {}).get("vf", [256, 256]),
        },
        "activation_fn": act_fn,
    }

    tb_log = log_cfg.get("tensorboard_log", "logs/tensorboard")
    Path(tb_log).mkdir(parents=True, exist_ok=True)

    if resume_path:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        model = PPO.load(
            resume_path,
            env=env,
            tensorboard_log=tb_log,
            verbose=train_cfg.get("verbose", 1),
        )
        model.set_env(env)
    else:
        model = PPO(
            policy           = policy_cfg.get("type", "MlpPolicy"),
            env              = env,
            learning_rate    = train_cfg.get("learning_rate", 3e-4),
            n_steps          = train_cfg.get("n_steps", 2048),
            batch_size       = train_cfg.get("batch_size", 64),
            n_epochs         = train_cfg.get("n_epochs", 10),
            gamma            = train_cfg.get("gamma", 0.99),
            gae_lambda       = train_cfg.get("gae_lambda", 0.95),
            clip_range       = train_cfg.get("clip_range", 0.2),
            ent_coef         = train_cfg.get("ent_coef", 0.01),
            vf_coef          = train_cfg.get("vf_coef", 0.5),
            max_grad_norm    = train_cfg.get("max_grad_norm", 0.5),
            normalize_advantage = train_cfg.get("normalize_advantage", True),
            policy_kwargs    = policy_kwargs,
            tensorboard_log  = tb_log,
            verbose          = train_cfg.get("verbose", 1),
        )

    return model


# ---------------------------------------------------------------------------
def build_callbacks(cfg: dict, eval_env) -> CallbackList:
    """Assemble all training callbacks."""
    train_cfg  = cfg.get("training", {})
    ckpt_cfg   = cfg.get("checkpointing", {})
    eval_cfg   = cfg.get("evaluation", {})
    paths_cfg  = cfg.get("paths", {})

    # Evaluation callback (saves best model automatically)
    best_model_path = ckpt_cfg.get("best_model_save_path", "models/best_model")
    Path(best_model_path).mkdir(parents=True, exist_ok=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = best_model_path,
        log_path             = "logs/eval",
        eval_freq            = eval_cfg.get("eval_freq", 10000),
        n_eval_episodes      = eval_cfg.get("n_eval_episodes", 10),
        deterministic        = eval_cfg.get("deterministic", True),
        render               = False,
        verbose              = 1,
    )

    # Domain-specific metrics
    water_cb = WaterMetricsCallback(verbose=1)

    # MLflow sync
    mlflow_cb = MLflowCallback(log_freq=1000)

    # Checkpoint saver
    ckpt_cb = TimedCheckpointCallback(
        save_freq        = ckpt_cfg.get("save_freq", 50000),
        save_path        = os.path.join(paths_cfg.get("model_dir", "models"), "checkpoints"),
        keep_checkpoints = ckpt_cfg.get("keep_checkpoints", 5),
    )

    return CallbackList([eval_cb, water_cb, mlflow_cb, ckpt_cb])


# ---------------------------------------------------------------------------
def log_mlflow_params(cfg: dict) -> None:
    """Log hyperparameters flat to MLflow."""
    train_cfg = get_training_config(cfg)
    env_cfg   = get_env_config(cfg)
    flat_params = {
        **{f"train_{k}": v for k, v in train_cfg.items() if not isinstance(v, dict)},
        **{f"env_{k}":   v for k, v in env_cfg.items()   if not isinstance(v, (dict, list))},
    }
    mlflow.log_params(flat_params)


# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    # --- Load config ---
    cfg = load_config(args.config)
    train_cfg = get_training_config(cfg)
    env_cfg   = get_env_config(cfg)
    log_cfg   = cfg.get("logging", {})
    exp_cfg   = cfg.get("experiment", {})

    total_timesteps = args.timesteps or train_cfg.get("total_timesteps", 500_000)
    n_envs          = train_cfg.get("n_envs", 4)

    logger.info(f"Config loaded from: {args.config}")
    logger.info(f"Training for {total_timesteps:,} timesteps with {n_envs} parallel envs")

    # --- Create vectorised training environments ---
    train_env = make_vec_env(
        env_id        = WaterManagementEnv,
        n_envs        = n_envs,
        seed          = args.seed,
        env_kwargs    = {"config": env_cfg},
        wrapper_class = Monitor,
    )
    # Normalise observations and rewards for stable training
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Single eval environment (no normalisation reset needed)
    eval_env = make_vec_env(

        env_id     = WaterManagementEnv,
        n_envs     = 1,
        seed       = args.seed + 100,
        env_kwargs = {"config": env_cfg},
    )

    eval_env = VecNormalize(

        eval_env,
        norm_obs=True,
        norm_reward=False,
        training=False,
    )

    # --- MLflow tracking ---
    mlflow.set_tracking_uri(log_cfg.get("mlflow_tracking_uri", "http://localhost:5000"))
    mlflow.set_experiment(exp_cfg.get("name", "smart-water-rl"))

    with mlflow.start_run(run_name=f"ppo_run_{int(time.time())}",
                          tags={t: "true" for t in exp_cfg.get("tags", [])}):
        log_mlflow_params(cfg)
        mlflow.log_artifact(args.config, artifact_path="config")

        # --- Build model ---
        model = build_model(cfg, train_env, resume_path=args.resume)

        # --- Build callbacks ---
        callbacks = build_callbacks(cfg, eval_env)

        # --- Train ---
        logger.info("Starting training …")
        start = time.time()
        model.learn(
            total_timesteps = total_timesteps,
            callback        = callbacks,
            log_interval    = log_cfg.get("log_interval", 1),
            reset_num_timesteps = args.resume is None,
        )
        elapsed = time.time() - start
        logger.info(f"Training complete in {elapsed / 60:.1f} min")

        # --- Save final model + VecNormalize stats ---
        Path("models").mkdir(exist_ok=True)
        final_model_path = "models/final_model"
        model.save(final_model_path)
        train_env.save("models/vec_normalize.pkl")

        mlflow.log_artifact(f"{final_model_path}.zip", artifact_path="models")
        mlflow.log_metric("training_duration_minutes", elapsed / 60)
        logger.info(f"Final model saved → {final_model_path}.zip")

    train_env.close()
    eval_env.close()
    logger.info("All done.")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from typing import Optional
    main()
