"""
evaluate.py

Evaluation pipeline for the trained PPO agent.

Runs the agent for multiple episodes, collects domain-specific metrics,
generates summary statistics, and saves plots to reports/.

Usage:
    python evaluate.py --model models/best_model/best_model.zip
    python evaluate.py --model models/final_model.zip --episodes 50
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering for Docker / CI
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from sim.water_env import WaterManagementEnv
from pipelines.config_loader import load_config, get_env_config
from pipelines.logger import get_logger

logger = get_logger(__name__)
REPORTS_DIR = Path("reports")


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Water-RL agent")
    parser.add_argument("--model",    default="models/best_model/best_model.zip",
                        help="Path to saved model ZIP")
    parser.add_argument("--config",   default="configs/ppo_config.yaml")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Number of evaluation episodes")
    parser.add_argument("--vec_norm", default="models/vec_normalize.pkl",
                        help="Path to VecNormalize stats (optional)")
    parser.add_argument("--no_mlflow", action="store_true",
                        help="Skip MLflow logging")
    return parser.parse_args()


# ---------------------------------------------------------------------------
def run_evaluation(
    model: PPO,
    env_cfg: dict,
    n_episodes: int = 20,
    deterministic: bool = True,
) -> List[Dict[str, Any]]:
    """
    Run the agent for n_episodes and collect per-episode metrics.

    Returns:
        List of info dicts, one per episode (final step info).
    """
    results = []

    for ep in range(n_episodes):
        env = WaterManagementEnv(config=env_cfg)
        obs, _ = env.reset(seed=ep)

        ep_reward   = 0.0
        ep_overflow = 0.0
        ep_shortage = 0.0
        ep_energy   = 0.0
        ep_wastage  = 0.0
        step_rewards = []
        tank_level_history = []

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ep_reward += reward
            step_rewards.append(reward)
            tank_level_history.append(info["tank_levels"])

        # Collect final episode metrics
        results.append({
            "episode":         ep + 1,
            "total_reward":    ep_reward,
            "total_overflow":  info["total_overflow"],
            "total_shortage":  info["total_shortage"],
            "total_energy":    info["total_energy"],
            "total_wastage":   info["total_wastage"],
            "n_steps":         info["step"],
            "step_rewards":    step_rewards,
            "tank_levels":     tank_level_history,
        })

        logger.info(
            f"Episode {ep+1:3d}/{n_episodes} | "
            f"Reward={ep_reward:8.1f} | "
            f"Overflow={info['total_overflow']:7.1f}L | "
            f"Shortage={info['total_shortage']:7.1f}L | "
            f"Energy={info['total_energy']:6.1f}U"
        )
        env.close()

    return results


# ---------------------------------------------------------------------------
def compute_summary(results: List[Dict]) -> Dict[str, float]:
    """Aggregate evaluation results into summary statistics."""
    def _stat(key: str) -> Dict[str, float]:
        vals = [r[key] for r in results]
        return {
            f"{key}_mean":   float(np.mean(vals)),
            f"{key}_std":    float(np.std(vals)),
            f"{key}_min":    float(np.min(vals)),
            f"{key}_max":    float(np.max(vals)),
            f"{key}_median": float(np.median(vals)),
        }

    summary = {}
    for metric in ["total_reward", "total_overflow", "total_shortage",
                   "total_energy", "total_wastage", "n_steps"]:
        summary.update(_stat(metric))

    # Water efficiency ratio: demand met / total demand proxy
    avg_shortage = summary["total_shortage_mean"]
    avg_overflow = summary["total_overflow_mean"]
    # Lower is better for both; compute combined waste score
    summary["water_waste_score"] = avg_shortage + avg_overflow
    summary["energy_efficiency"] = 1.0 / (summary["total_energy_mean"] + 1e-6)

    return summary


# ---------------------------------------------------------------------------
def plot_results(results: List[Dict], save_dir: Path) -> None:
    """Generate and save evaluation visualisation plots."""
    save_dir.mkdir(parents=True, exist_ok=True)

    episodes     = [r["episode"]        for r in results]
    rewards      = [r["total_reward"]   for r in results]
    overflows    = [r["total_overflow"]  for r in results]
    shortages    = [r["total_shortage"]  for r in results]
    energies     = [r["total_energy"]    for r in results]
    wastages     = [r["total_wastage"]   for r in results]

    # ---- Figure 1: Key metrics across episodes ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Smart Water RL – Evaluation Metrics", fontsize=16, fontweight="bold")

    ax_pairs = [
        (axes[0][0], episodes, rewards,   "Total Reward",   "royalblue"),
        (axes[0][1], episodes, overflows, "Total Overflow (L)", "tomato"),
        (axes[0][2], episodes, shortages, "Total Shortage (L)", "darkorange"),
        (axes[1][0], episodes, energies,  "Total Energy (U)",   "mediumseagreen"),
        (axes[1][1], episodes, wastages,  "Total Wastage (L)",  "orchid"),
    ]

    for ax, x, y, title, color in ax_pairs:
        ax.plot(x, y, marker="o", color=color, linewidth=1.5, markersize=4)
        ax.axhline(np.mean(y), linestyle="--", color="grey", alpha=0.6, label=f"Mean={np.mean(y):.1f}")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    # Bar chart: waste breakdown
    ax = axes[1][2]
    categories = ["Overflow", "Shortage", "Wastage", "Energy/10"]
    values     = [np.mean(overflows), np.mean(shortages),
                  np.mean(wastages),  np.mean(energies) / 10]
    bars = ax.bar(categories, values, color=["tomato","darkorange","orchid","mediumseagreen"])
    ax.set_title("Mean Waste / Loss Breakdown", fontweight="bold")
    ax.set_ylabel("Value")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    metrics_path = save_dir / "eval_metrics.png"
    plt.savefig(metrics_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved → {metrics_path}")

    # ---- Figure 2: Tank level heatmap for last episode ----
    last_result = results[-1]
    tank_arr = np.array(last_result["tank_levels"]).T   # shape: (n_tanks, n_steps)

    fig2, axes2 = plt.subplots(tank_arr.shape[0], 1,
                               figsize=(14, 3 * tank_arr.shape[0]),
                               sharex=True)
    if tank_arr.shape[0] == 1:
        axes2 = [axes2]

    fig2.suptitle("Tank Level Trajectory – Last Episode", fontsize=14, fontweight="bold")
    colors = ["royalblue", "tomato", "mediumseagreen", "darkorange"]
    for i, (ax, levels) in enumerate(zip(axes2, tank_arr)):
        steps = range(len(levels))
        ax.fill_between(steps, levels, alpha=0.3, color=colors[i % len(colors)])
        ax.plot(steps, levels, color=colors[i % len(colors)], linewidth=1.2)
        ax.axhline(50,   color="red",    linestyle="--", linewidth=0.8, label="Min Level (50L)")
        ax.axhline(1000, color="orange", linestyle="--", linewidth=0.8, label="Capacity (1000L)")
        ax.set_ylabel(f"Tank {i} (L)")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1050)
    axes2[-1].set_xlabel("Step")

    tank_path = save_dir / "tank_trajectories.png"
    plt.tight_layout()
    plt.savefig(tank_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved → {tank_path}")

    # ---- Figure 3: Reward distribution histogram ----
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    ax3.hist(rewards, bins=10, color="royalblue", edgecolor="white", alpha=0.85)
    ax3.axvline(np.mean(rewards), color="red", linestyle="--", label=f"Mean={np.mean(rewards):.1f}")
    ax3.set_title("Reward Distribution across Evaluation Episodes", fontweight="bold")
    ax3.set_xlabel("Total Episode Reward")
    ax3.set_ylabel("Frequency")
    ax3.legend()
    ax3.grid(alpha=0.3)

    dist_path = save_dir / "reward_distribution.png"
    plt.tight_layout()
    plt.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved → {dist_path}")


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)

    # Load config
    cfg     = load_config(args.config)
    env_cfg = get_env_config(cfg)
    log_cfg = cfg.get("logging", {})
    exp_cfg = cfg.get("experiment", {})

    # Load model
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")
    logger.info(f"Loading model from: {args.model}")
    model = PPO.load(args.model)

    # Run evaluation
    logger.info(f"Running {args.episodes} evaluation episodes …")
    results = run_evaluation(model, env_cfg, n_episodes=args.episodes)

    # Compute and print summary
    summary = compute_summary(results)
    logger.info("\n===== EVALUATION SUMMARY =====")
    for k, v in sorted(summary.items()):
        logger.info(f"  {k:<35s}: {v:.4f}")

    # Save summary JSON
    summary_path = REPORTS_DIR / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved → {summary_path}")

    # Generate plots
    plot_results(results, REPORTS_DIR)

    # Log to MLflow
    if not args.no_mlflow:
        mlflow.set_tracking_uri(log_cfg.get("mlflow_tracking_uri", "http://localhost:5000"))
        mlflow.set_experiment(exp_cfg.get("name", "smart-water-rl"))
        with mlflow.start_run(run_name="evaluation"):
            mlflow.log_metrics(summary)
            mlflow.log_artifact(str(summary_path), artifact_path="reports")
            for plot in REPORTS_DIR.glob("*.png"):
                mlflow.log_artifact(str(plot), artifact_path="reports")
            logger.info("Metrics and plots logged to MLflow.")

    logger.info("Evaluation complete.")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
