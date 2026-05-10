# 💧 Smart Water Management using Reinforcement Learning & MLOps

> **Intelligent, data-driven water distribution for smart cities — powered by PPO, MLflow, DVC, FastAPI, and Docker.**

[![CI/CD](https://github.com/YOUR_ORG/smart-water-rl/actions/workflows/ci_cd.yml/badge.svg)](https://github.com/YOUR_ORG/smart-water-rl/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Problem Statement

India's urban water systems face a critical efficiency crisis: manual valve/pump operations lead to overflow, chronic shortages, and electricity wastage. This project builds a **Reinforcement Learning agent** that autonomously manages a multi-tank water distribution network — minimising overflow, preventing shortages, and reducing energy consumption — under dynamic demand conditions.

---

## 🏗️ Architecture Diagram

```
External Supply
      │
      ▼
┌─────────────┐    pump    ┌─────────────┐    pump    ┌─────────────┐
│   Tank 0    │──────────►│   Tank 1    │──────────►│   Tank 2    │
│             │            │             │            │             │
│  valve↓     │            │  valve↓     │            │  valve↓     │
└─────────────┘            └─────────────┘            └─────────────┘
      │                          │                          │
      ▼                          ▼                          ▼
 Distribution              Distribution              Distribution
  (Demand)                  (Demand)                  (Demand)

              ┌────────────────────────────┐
              │     RL Agent (PPO)         │
              │  Observes: levels, demand  │
              │  Actions:  pump/valve cmds │
              │  Reward:   efficiency score│
              └────────────────────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
          MLflow      TensorBoard   FastAPI
         Tracking      Training     Serving
```

---

## 📁 Project Structure

```
smart-water-rl/
│
├── sim/                         # RL Environment
│   ├── __init__.py
│   └── water_env.py             # WaterManagementEnv (Gymnasium-compatible)
│
├── models/                      # Saved model checkpoints (tracked by DVC)
│   ├── best_model/
│   ├── checkpoints/
│   └── vec_normalize.pkl
│
├── experiments/                 # Ad-hoc experiment scripts & notebooks
│
├── configs/
│   ├── ppo_config.yaml          # All hyperparameters in one place
│   └── mlflow_config.yaml       # MLflow / logging config
│
├── pipelines/
│   ├── __init__.py
│   ├── callbacks.py             # Custom SB3 callbacks
│   ├── config_loader.py         # YAML config utilities
│   ├── generate_data.py         # DVC Stage 1: synthetic demand data
│   └── logger.py                # Centralised logging
│
├── monitoring/
│   ├── __init__.py
│   └── drift_monitor.py         # CUSUM drift detection + prediction logging
│
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI app (predict, simulate, monitor)
│
├── dashboards/                  # (Optional) Streamlit / Grafana config
│
├── data/
│   ├── raw/                     # Raw data files (DVC-tracked)
│   └── processed/               # Feature-engineered outputs (DVC-tracked)
│
├── notebooks/                   # Jupyter exploratory notebooks
│
├── tests/
│   ├── unit/
│   │   └── test_water_env.py    # Environment unit tests
│   └── integration/
│       └── test_api.py          # FastAPI integration tests
│
├── deployment/
│   ├── k8s/                     # Kubernetes manifests (optional)
│   └── scripts/                 # Deployment helper scripts
│
├── logs/                        # Runtime logs (gitignored)
├── reports/                     # Evaluation plots & JSON summaries
│
├── .github/workflows/
│   └── ci_cd.yml                # GitHub Actions CI/CD pipeline
│
├── dvc.yaml                     # DVC pipeline definition
├── .dvc/config                  # DVC remote config
├── train.py                     # Main training entrypoint
├── evaluate.py                  # Evaluation + reporting entrypoint
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # Full stack: API + MLflow + TensorBoard
├── requirements.txt             # Python dependencies
├── pyproject.toml               # ruff / black / isort config
├── pytest.ini                   # Pytest configuration
└── README.md                    # This file
```

---

## 🧠 Reinforcement Learning Design

### State Space (Observation)
| Feature | Shape | Description |
|---------|-------|-------------|
| Tank levels | `(n_tanks,)` | Current water volume in each tank (litres) |
| Demand | `(n_tanks,)` | Current water demand per tank |
| Pump states | `(n_tanks,)` | Binary ON/OFF per pump |
| Valve states | `(n_tanks,)` | Binary OPEN/CLOSE per valve |
| Energy consumed | `(1,)` | Energy units consumed this step |
| Total overflow | `(1,)` | Cumulative overflow this episode |
| Time (sin/cos) | `(2,)` | Cyclical time encoding |

### Action Space
`MultiDiscrete([2, 2] × n_tanks)` — alternating **[pump_i, valve_i]** per tank.

### Reward Function
```
R = Σ health_score(tank_i)
  - overflow_penalty × overflow_litres
  - shortage_penalty × unmet_demand
  - wastage_penalty  × overflow_litres
  - energy_penalty   × energy_consumed
  + efficiency_bonus (if zero overflow AND zero shortage)
```

### Algorithm: PPO (Proximal Policy Optimisation)
- Policy network: `MLP [256, 256]` with `tanh` activation
- Value network: `MLP [256, 256]`
- Clip range: 0.2 | Entropy coef: 0.01 | GAE λ: 0.95

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/YOUR_ORG/smart-water-rl.git
cd smart-water-rl

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. DVC Setup (data versioning)

```bash
# Initialize DVC (already done — .dvc/ exists)
dvc init --no-scm      # if repo already has git

# Run the full DVC pipeline (data gen → train → evaluate)
dvc repro

# Push data & models to remote (configure .dvc/config first)
dvc push
```

### 3. Train the RL Agent

```bash
# Default training (500k steps)
python train.py

# Custom config / timesteps
python train.py --config configs/ppo_config.yaml --timesteps 200000

# Resume from checkpoint
python train.py --resume models/checkpoints/rl_model_100000_steps.zip
```

**Monitor training in TensorBoard:**
```bash
tensorboard --logdir logs/tensorboard
# Open http://localhost:6006
```

### 4. Evaluate the Agent

```bash
python evaluate.py --model models/best_model/best_model.zip --episodes 20
# Plots saved to reports/
```

### 5. Run MLflow UI

```bash
mlflow server --host 0.0.0.0 --port 5000
# Open http://localhost:5000
```

### 6. Run FastAPI Server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000/docs
```

**Example prediction request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tank_levels":  [600.0, 400.0, 300.0],
    "demand":       [20.0,  25.0,  15.0],
    "pump_states":  [0.0,   0.0,   0.0],
    "valve_states": [0.0,   0.0,   0.0],
    "total_overflow": 0.0,
    "step": 50
  }'
```

**Response:**
```json
{
  "actions":    [1, 1, 1, 0, 0, 1],
  "pump_cmds":  ["ON",  "ON",  "OFF"],
  "valve_cmds": ["OPEN","OFF", "OPEN"],
  "drift_info": {"drifted": false, "alerts": [], "n_predictions": 1}
}
```

---

## 🐳 Docker

```bash
# Build and start all services (API + MLflow + TensorBoard)
docker compose up -d

# Run training inside container
docker compose --profile train up trainer

# View logs
docker compose logs -f api

# Stop everything
docker compose down
```

**Service URLs:**
| Service | URL |
|---------|-----|
| FastAPI | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| TensorBoard | http://localhost:6006 |

---

## 🔄 CI/CD Pipeline (GitHub Actions)

| Job | Trigger | Description |
|-----|---------|-------------|
| **Lint** | Every push/PR | ruff + black + isort checks |
| **Test** | Every push/PR | pytest (Python 3.10 & 3.11) + coverage |
| **Build & Push** | Push to `main` | Docker image → GitHub Container Registry |
| **Retrain** | Manual dispatch | DVC pull → train → upload artifact |

---

## 📊 MLflow Experiment Tracking

All training runs log:
- Hyperparameters (learning rate, batch size, network arch, …)
- Training metrics (mean reward, overflow, shortage, energy)
- Model artifacts (best_model.zip, vec_normalize.pkl)
- Evaluation summary (JSON)
- Config file snapshot

---

## 🌊 Drift Monitoring

The `PerformanceMonitor` class in `monitoring/drift_monitor.py` implements:
- **CUSUM detector** on reward, overflow, and shortage signals
- Per-prediction JSONL audit log (`logs/prediction_log.jsonl`)
- Configurable alert thresholds and callbacks
- `/monitor/stats` endpoint for live dashboard integration

---

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=sim --cov=api --cov=pipelines --cov-report=html

# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v
```

---

## 🛠️ Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| PPO over DQN | Continuous-friendly, stable training, handles MultiDiscrete naturally |
| VecNormalize | Normalises obs/reward across parallel envs for stable gradient flow |
| CUSUM drift detection | Statistically principled, parameter-efficient, real-time capable |
| Multi-stage Dockerfile | Separates training (large) from API (lean) image; reduces deploy size |
| DVC pipeline | Reproducible ML: data + model versions linked to code commits |
| MLflow auto-logging | Captures every run's params, metrics, artifacts without boilerplate |

---

## 👥 Team

| Name | Role |
|------|------|
| Bibek | RL Environment, Training Pipeline, MLOps, API, DevOps |
| Ganesh Kumar Mahato | Evaluation, Monitoring, Documentation |

---

## 📚 References

- [Stable-Baselines3 Docs](https://stable-baselines3.readthedocs.io/)
- [Gymnasium API](https://gymnasium.farama.org/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [DVC Documentation](https://dvc.org/doc)
- PPO Paper: Schulman et al. (2017). *Proximal Policy Optimization Algorithms.*
- CUSUM: Page, E. S. (1954). *Continuous Inspection Schemes.*
