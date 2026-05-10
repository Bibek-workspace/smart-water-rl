"""
tests/unit/test_water_env.py

Unit tests for the WaterManagementEnv Gymnasium environment.
Tests cover: reset, step, observation/action spaces,
reward structure, overflow/shortage logic.
"""

import pytest
import numpy as np
from gymnasium.utils.env_checker import check_env

from sim.water_env import WaterManagementEnv, DEFAULT_CONFIG


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def env():
    """Create a fresh environment for each test."""
    e = WaterManagementEnv(config={"max_steps": 50, "seed": 0})
    yield e
    e.close()


@pytest.fixture
def env_3tank():
    return WaterManagementEnv(config={"n_tanks": 3, "max_steps": 100, "seed": 1})


# ---------------------------------------------------------------------------
# Space correctness
# ---------------------------------------------------------------------------
class TestSpaces:
    def test_observation_space_shape(self, env):
        n = env.n
        expected_dim = n * 4 + 4
        assert env.observation_space.shape == (expected_dim,)

    def test_action_space_structure(self, env):
        n = env.n
        assert len(env.action_space.nvec) == 2 * n
        assert all(nv == 2 for nv in env.action_space.nvec)

    def test_sample_action_valid(self, env):
        for _ in range(50):
            action = env.action_space.sample()
            assert env.action_space.contains(action)

    def test_observation_within_bounds(self, env):
        obs, _ = env.reset()
        lo = env.observation_space.low
        hi = env.observation_space.high
        assert np.all(obs >= lo - 1e-5), "Obs below lower bound"
        assert np.all(obs <= hi + 1e-5), "Obs above upper bound"


# ---------------------------------------------------------------------------
# Reset behaviour
# ---------------------------------------------------------------------------
class TestReset:
    def test_reset_returns_obs_and_info(self, env):
        obs, info = env.reset()
        assert isinstance(obs,  np.ndarray)
        assert isinstance(info, dict)

    def test_reset_clears_counters(self, env):
        env.reset()
        # Take some steps to accumulate metrics
        for _ in range(5):
            env.step(env.action_space.sample())
        # Reset again
        _, info = env.reset()
        assert info["step"]           == 0
        assert info["total_overflow"] == 0.0
        assert info["total_shortage"] == 0.0

    def test_reset_seed_reproducibility(self, env):
        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=42)
        np.testing.assert_array_equal(obs1, obs2)

    def test_reset_different_seeds_differ(self, env):
        obs1, _ = env.reset(seed=1)
        obs2, _ = env.reset(seed=99)
        assert not np.array_equal(obs1, obs2)


# ---------------------------------------------------------------------------
# Step behaviour
# ---------------------------------------------------------------------------
class TestStep:
    def test_step_returns_five_tuple(self, env):
        env.reset()
        result = env.step(env.action_space.sample())
        assert len(result) == 5, "step() must return (obs, reward, term, trunc, info)"

    def test_reward_is_scalar(self, env):
        env.reset()
        _, reward, *_ = env.step(env.action_space.sample())
        assert isinstance(reward, (float, np.floating))

    def test_step_count_increments(self, env):
        env.reset()
        for i in range(1, 6):
            _, _, _, _, info = env.step(env.action_space.sample())
            assert info["step"] == i

    def test_truncation_at_max_steps(self, env):
        """Episode must truncate at max_steps."""
        env.reset()
        truncated = False
        for _ in range(env.cfg["max_steps"] + 5):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                break
        assert truncated, "Episode should truncate at max_steps"

    def test_tank_levels_non_negative(self, env_3tank):
        """Tank levels must never go below zero."""
        env_3tank.reset()
        for _ in range(200):
            _, _, term, trunc, info = env_3tank.step(env_3tank.action_space.sample())
            levels = info["tank_levels"]
            assert all(l >= 0.0 for l in levels), f"Negative level found: {levels}"
            if term or trunc:
                break

    def test_tank_levels_do_not_exceed_capacity(self, env_3tank):
        """Tank levels must never exceed capacity."""
        cap = env_3tank.cfg["tank_capacity"]
        env_3tank.reset()
        for _ in range(200):
            _, _, term, trunc, info = env_3tank.step(env_3tank.action_space.sample())
            levels = info["tank_levels"]
            assert all(l <= cap + 1e-4 for l in levels), f"Level > capacity: {levels}"
            if term or trunc:
                break


# ---------------------------------------------------------------------------
# Reward logic
# ---------------------------------------------------------------------------
class TestReward:
    def test_overflow_reduces_reward(self, env_3tank):
        """Pumping all tanks when full should incur negative reward."""
        cfg = {**DEFAULT_CONFIG, "supply_refill_rate": 200.0, "max_steps": 10}
        e = WaterManagementEnv(config=cfg)
        obs, _ = e.reset(seed=0)
        # Force all tanks full first
        e._tank_levels[:] = e.cfg["tank_capacity"]
        # All pumps ON → overflow penalty
        all_on = np.ones(2 * e.n, dtype=int)
        _, reward, *_ = e.step(all_on)
        assert reward < 0, "Overflow should produce negative reward"
        e.close()

    def test_all_off_no_energy_penalty(self, env):
        """With all pumps/valves OFF, energy penalty should be zero."""
        env.reset()
        all_off = np.zeros(2 * env.n, dtype=int)
        _, reward, _, _, info = env.step(all_off)
        assert info["energy"] == 0.0


# ---------------------------------------------------------------------------
# Gymnasium API compliance
# ---------------------------------------------------------------------------
def test_gymnasium_api_compliance():
    """check_env validates the Gymnasium API contract."""
    env = WaterManagementEnv(config={"max_steps": 20})
    check_env(env, warn=True, skip_render_check=True)
    env.close()


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def test_render_ansi():
    env = WaterManagementEnv(config={"max_steps": 5}, render_mode="ansi")
    env.reset()
    env.step(env.action_space.sample())
    out = env.render()
    assert isinstance(out, str)
    assert "Tank" in out
    env.close()
