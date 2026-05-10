"""
pipelines/generate_data.py

Stage 1 of the DVC pipeline.
Generates synthetic water demand profiles and saves them to data/processed/.
These profiles can be used to parameterise the environment and for
offline analysis / model development.

Usage:
    python pipelines/generate_data.py --config configs/ppo_config.yaml
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.config_loader import load_config, get_env_config
from pipelines.logger import get_logger

logger = get_logger(__name__)
OUTPUT_DIR = Path("data/processed")


# ---------------------------------------------------------------------------
def generate_demand_profiles(
    n_tanks:     int,
    base_demand: list,
    noise_std:   float,
    peak_prob:   float,
    peak_mult:   float,
    n_steps:     int   = 500,
    n_episodes:  int   = 100,
    seed:        int   = 42,
) -> pd.DataFrame:
    """
    Generate a DataFrame of synthetic demand profiles.
    Each row represents one (episode, step, tank) demand observation.
    """
    rng = np.random.default_rng(seed)
    records = []

    for ep in range(n_episodes):
        for step in range(n_steps):
            for tank in range(n_tanks):
                base  = base_demand[tank]
                noise = rng.normal(0, noise_std)
                demand = max(0.0, base + noise)
                if rng.random() < peak_prob:
                    demand *= peak_mult
                records.append({
                    "episode": ep,
                    "step":    step,
                    "tank":    tank,
                    "demand":  round(demand, 4),
                    "is_peak": demand > base * 1.5,
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ppo_config.yaml")
    args = parser.parse_args()

    cfg     = load_config(args.config)
    env_cfg = get_env_config(cfg)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Generating synthetic demand profiles …")
    df = generate_demand_profiles(
        n_tanks     = env_cfg.get("n_tanks", 3),
        base_demand = env_cfg.get("base_demand", [20, 25, 15]),
        noise_std   = env_cfg.get("demand_noise_std", 5.0),
        peak_prob   = env_cfg.get("demand_peak_prob", 0.1),
        peak_mult   = env_cfg.get("demand_peak_multiplier", 3.0),
    )

    out_path = OUTPUT_DIR / "demand_profiles.csv"
    df.to_csv(out_path, index=False)

    logger.info(f"Generated {len(df):,} demand observations → {out_path}")
    logger.info(f"Demand stats:\n{df.groupby('tank')['demand'].describe()}")


if __name__ == "__main__":
    main()
