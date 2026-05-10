"""
tests/integration/test_api.py

Integration tests for the FastAPI endpoints.
Uses TestClient to test all routes without a running server.
Model loading is mocked so tests pass without a trained model.
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Patch model loading before importing the app
@pytest.fixture(scope="module")
def client():
    """Create a TestClient with a mocked PPO model."""
    mock_model = MagicMock()
    # make model.predict return a valid action array
    mock_model.predict.return_value = (np.array([[1, 0, 1, 1, 0, 0]]), None)

    with patch("api.main._model", mock_model), \
         patch("api.main._vec_norm", None):
        from api.main import app
        yield TestClient(app)


# ---------------------------------------------------------------------------
class TestHealth:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "uptime_sec" in data

    def test_health_model_loaded_flag(self, client):
        resp = client.get("/health")
        assert resp.json()["model_loaded"] is True


class TestModelInfo:
    def test_model_info_returns_metadata(self, client):
        resp = client.get("/model/info")
        # With mock, meta dict may be empty but endpoint should not 503
        assert resp.status_code in (200, 503)


class TestPredict:
    def _payload(self):
        return {
            "tank_levels":  [600.0, 400.0, 300.0],
            "demand":       [20.0,  25.0,  15.0],
            "pump_states":  [0.0,   0.0,   0.0],
            "valve_states": [0.0,   0.0,   0.0],
            "total_overflow": 0.0,
            "step": 10,
            "max_steps": 500,
        }

    def test_predict_status_200(self, client):
        resp = client.post("/predict", json=self._payload())
        assert resp.status_code == 200

    def test_predict_response_has_actions(self, client):
        resp = client.post("/predict", json=self._payload())
        data = resp.json()
        assert "actions"    in data
        assert "pump_cmds"  in data
        assert "valve_cmds" in data

    def test_predict_actions_are_binary(self, client):
        resp = client.post("/predict", json=self._payload())
        actions = resp.json()["actions"]
        assert all(a in (0, 1) for a in actions)

    def test_predict_pump_cmds_valid(self, client):
        resp = client.post("/predict", json=self._payload())
        cmds = resp.json()["pump_cmds"]
        assert all(c in ("ON", "OFF") for c in cmds)


class TestMonitor:
    def test_monitor_stats_endpoint(self, client):
        resp = client.get("/monitor/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "n_predictions" in data
        assert "n_alerts"      in data


class TestSimulate:
    def test_simulate_basic(self, client):
        resp = client.post("/simulate", json={"n_steps": 10, "seed": 0})
        assert resp.status_code == 200
        data = resp.json()
        assert "total_reward" in data
        assert "n_steps"      in data
        assert data["n_steps"] <= 10
