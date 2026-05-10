"""
api/main.py

FastAPI application exposing the trained RL agent as a REST service.

Endpoints:
  GET  /health          → liveness check
  GET  /model/info      → loaded model metadata
  POST /predict         → get pump/valve action for given tank state
  POST /simulate        → run a full episode simulation
  GET  /monitor/stats   → drift monitor statistics
"""

import os
import time
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from sim.water_env import WaterManagementEnv, DEFAULT_CONFIG
from monitoring.drift_monitor import get_monitor
from pipelines.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title        = "Smart Water Management RL API",
    description  = "REST API for the PPO-based water distribution control agent.",
    version      = "1.0.0",
    docs_url     = "/docs",
    redoc_url    = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ---------------------------------------------------------------------------
# Model state (loaded at startup)
# ---------------------------------------------------------------------------
MODEL_PATH    = os.getenv("MODEL_PATH",   "models/best_model/best_model.zip")
VEC_NORM_PATH = os.getenv("VEC_NORM_PATH","models/vec_normalize.pkl")

_model:       Optional[PPO]          = None
_vec_norm:    Optional[VecNormalize] = None
_model_meta:  Dict[str, Any]         = {}
_startup_time = time.time()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    tank_levels: List[float] = Field(
        ..., description="Current water level in each tank (litres)",
        example=[600.0, 400.0, 300.0]
    )
    demand: List[float] = Field(
        ..., description="Current demand estimate per tank (litres/step)",
        example=[20.0, 25.0, 15.0]
    )
    pump_states: List[float]  = Field(default=[0.0, 0.0, 0.0],
                                      description="Current pump ON/OFF states")
    valve_states: List[float] = Field(default=[0.0, 0.0, 0.0],
                                      description="Current valve OPEN/CLOSE states")
    total_overflow: float     = Field(default=0.0)
    step: int                 = Field(default=0)
    max_steps: int            = Field(default=500)


class PredictResponse(BaseModel):
    actions:    List[int]          # [pump_0, valve_0, pump_1, valve_1, ...]
    pump_cmds:  List[str]          # ["ON" / "OFF"] per pump
    valve_cmds: List[str]          # ["OPEN" / "CLOSE"] per valve
    drift_info: Dict[str, Any]


class SimulateRequest(BaseModel):
    n_steps:   int  = Field(default=100, ge=1, le=500)
    seed:      int  = Field(default=42)
    env_config: Optional[Dict[str, Any]] = None


class SimulateResponse(BaseModel):
    total_reward:   float
    total_overflow: float
    total_shortage: float
    total_energy:   float
    total_wastage:  float
    n_steps:        int
    mean_tank_levels: List[float]


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def load_model():
    global _model, _vec_norm, _model_meta

    if Path(MODEL_PATH).exists():
        logger.info(f"Loading model: {MODEL_PATH}")
        _model = PPO.load(MODEL_PATH)
        _model_meta = {
            "path":        MODEL_PATH,
            "loaded_at":   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_envs":      getattr(_model, "n_envs", 1),
            "policy_type": str(type(_model.policy).__name__),
        }
        logger.info("Model loaded successfully.")
    else:
        logger.warning(f"Model not found at {MODEL_PATH} – /predict will return 503.")

    if Path(VEC_NORM_PATH).exists():
        _vec_norm = VecNormalize.load(
            VEC_NORM_PATH,
            DummyVecEnv([lambda: WaterManagementEnv()])
        )
        _vec_norm.training = False
        _vec_norm.norm_reward = False
        logger.info("VecNormalize stats loaded.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
def health_check():
    """Liveness and readiness check."""
    return {
        "status":       "healthy",
        "uptime_sec":   round(time.time() - _startup_time, 1),
        "model_loaded": _model is not None,
    }


@app.get("/model/info", tags=["System"])
def model_info():
    """Return metadata about the currently loaded model."""
    if not _model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _model_meta


@app.post("/predict", response_model=PredictResponse, tags=["Agent"])
def predict(req: PredictRequest):
    """
    Given the current state of the water system, return the RL agent's
    recommended pump/valve actions.
    """
    if not _model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    n = len(req.tank_levels)
    max_steps = req.max_steps or 500
    t = req.step / max_steps
    sin_t = np.sin(2 * np.pi * t)
    cos_t = np.cos(2 * np.pi * t)

    # Reconstruct observation vector (must match WaterManagementEnv._get_obs())
    obs = np.concatenate([
        req.tank_levels,
        req.demand,
        req.pump_states,
        req.valve_states,
        [sum(req.pump_states) * DEFAULT_CONFIG["pump_energy_cost"],
         req.total_overflow,
         sin_t, cos_t],
    ]).astype(np.float32)

    # Normalise if VecNormalize stats are available
    if _vec_norm is not None:
        obs = _vec_norm.normalize_obs(obs)

    # Model expects batch dimension
    actions, _ = _model.predict(obs[np.newaxis], deterministic=True)
    actions = actions[0].tolist()

    pumps  = [int(actions[i])   for i in range(0, len(actions), 2)]
    valves = [int(actions[i])   for i in range(1, len(actions), 2)]

    pump_cmds  = ["ON"   if p else "OFF"   for p in pumps]
    valve_cmds = ["OPEN" if v else "CLOSE" for v in valves]

    # Log to drift monitor
    monitor = get_monitor()
    drift_info = monitor.log_prediction(
        tank_levels = req.tank_levels,
        action      = actions,
        reward      = 0.0,     # reward not known at prediction time
        overflow    = req.total_overflow,
        shortage    = 0.0,
        energy      = sum(pumps) * DEFAULT_CONFIG["pump_energy_cost"],
    )

    return PredictResponse(
        actions    = actions,
        pump_cmds  = pump_cmds,
        valve_cmds = valve_cmds,
        drift_info = drift_info,
    )


@app.post("/simulate", response_model=SimulateResponse, tags=["Agent"])
def simulate(req: SimulateRequest):
    """
    Run a full simulation episode with the trained agent and return aggregate stats.
    Useful for what-if analysis and dashboard integration.
    """
    if not _model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    env_cfg = {**DEFAULT_CONFIG, **(req.env_config or {})}
    env = WaterManagementEnv(config=env_cfg)
    obs, _ = env.reset(seed=req.seed)

    total_reward = 0.0
    tank_levels_history = []
    steps = 0

    for _ in range(req.n_steps):
        action, _ = _model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        tank_levels_history.append(info["tank_levels"])
        steps += 1
        if terminated or truncated:
            break

    mean_levels = np.mean(tank_levels_history, axis=0).tolist()
    env.close()

    return SimulateResponse(
        total_reward    = round(total_reward, 2),
        total_overflow  = round(info["total_overflow"], 2),
        total_shortage  = round(info["total_shortage"], 2),
        total_energy    = round(info["total_energy"],   2),
        total_wastage   = round(info["total_wastage"],  2),
        n_steps         = steps,
        mean_tank_levels = [round(l, 1) for l in mean_levels],
    )


@app.get("/monitor/stats", tags=["Monitoring"])
def monitor_stats():
    """Return current drift monitor statistics."""
    return get_monitor().get_stats()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
