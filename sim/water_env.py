"""
smart_water_rl/sim/water_env.py

Gymnasium-compatible RL environment for Smart Water Management.
Simulates a multi-tank water distribution system with pumps, valves,
dynamic demand, overflow prevention, and energy tracking.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "n_tanks": 3,                    # number of tanks in the system
    "tank_capacity": 1000.0,         # litres per tank
    "tank_min_level": 50.0,          # critical low level (litres)
    "pump_flow_rate": 50.0,          # litres per step when pump is ON
    "valve_flow_rate": 30.0,         # litres per step through each valve
    "base_demand": [20.0, 25.0, 15.0],  # baseline consumption per tank per step
    "demand_noise_std": 5.0,         # stochastic demand variation (litres)
    "demand_peak_prob": 0.1,         # probability of a demand spike per step
    "demand_peak_multiplier": 3.0,   # spike multiplier
    "leakage_rate": 0.005,           # fractional leakage per litre stored per step
    "pump_energy_cost": 1.0,         # energy units per pump activation per step
    "valve_energy_cost": 0.3,        # energy units per valve activation per step
    "overflow_penalty": 10.0,        # reward penalty per litre overflowed
    "shortage_penalty": 15.0,        # reward penalty per litre of unmet demand
    "wastage_penalty": 5.0,          # reward penalty per litre wasted (overflow)
    "energy_penalty": 0.1,           # reward penalty per energy unit consumed
    "efficiency_bonus": 2.0,         # bonus per step when all tanks are healthy
    "max_steps": 500,                # episode length
    "supply_refill_rate": 80.0,      # litres per step from external supply to tank 0
    "seed": None,
}


class WaterManagementEnv(gym.Env):
    """
    Multi-tank water management environment.

    Observation space  (per tank × n_tanks + global features):
        [tank_level_0..N, demand_0..N, pump_state_0..N, valve_state_0..N,
         energy_consumed_this_step, overflow_this_step, time_of_day_sin, time_of_day_cos]

    Action space (MultiDiscrete):
        For each tank: pump ON/OFF (2) × valve open/close (2)
        Total discrete actions = 4^n_tanks  (encoded as MultiDiscrete)
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    # ------------------------------------------------------------------
    def __init__(self, config: Optional[Dict] = None, render_mode: Optional[str] = None):
        super().__init__()

        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.render_mode = render_mode
        self.n = self.cfg["n_tanks"]

        # --- Spaces ---
        # Observation: tank levels + demands + pump states + valve states
        #              + energy + overflow_flag + sin/cos time
        obs_dim = self.n * 4 + 4   # 4 features per tank + 4 global
        low  = np.zeros(obs_dim, dtype=np.float32)
        high = np.concatenate([
            np.full(self.n, self.cfg["tank_capacity"]),   # levels
            np.full(self.n, self.cfg["base_demand"][0] * self.cfg["demand_peak_multiplier"] * 3),  # demand
            np.ones(self.n),   # pump states (binary)
            np.ones(self.n),   # valve states (binary)
            np.array([self.n * self.cfg["pump_energy_cost"],  # energy
                      self.n * self.cfg["tank_capacity"],      # overflow
                      1.0, 1.0]),                              # sin, cos time
        ]).astype(np.float32)

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Action: pump + valve decision per tank  → MultiDiscrete [2, 2, 2, 2, ...]
        self.action_space = spaces.MultiDiscrete([2, 2] * self.n)

        # --- Internal state (initialised in reset) ---
        self._tank_levels: np.ndarray = np.array([])
        self._pump_states: np.ndarray = np.array([])
        self._valve_states: np.ndarray = np.array([])
        self._demand: np.ndarray = np.array([])
        self._step_count: int = 0
        self._total_overflow: float = 0.0
        self._total_wastage: float = 0.0
        self._total_energy: float = 0.0
        self._total_shortage: float = 0.0

        # RNG
        self.np_random: np.random.Generator = np.random.default_rng(self.cfg["seed"])

    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None
              ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        cap = self.cfg["tank_capacity"]
        # Start tanks at 40–70 % capacity
        self._tank_levels = self.np_random.uniform(0.4 * cap, 0.7 * cap, self.n).astype(np.float32)
        self._pump_states  = np.zeros(self.n, dtype=np.float32)
        self._valve_states = np.zeros(self.n, dtype=np.float32)
        self._demand       = self._sample_demand()
        self._step_count   = 0
        self._total_overflow  = 0.0
        self._total_wastage   = 0.0
        self._total_energy    = 0.0
        self._total_shortage  = 0.0

        info = self._build_info(reward=0.0, overflow=0.0, shortage=0.0, energy=0.0)
        return self._get_obs(), info

    # ------------------------------------------------------------------
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one timestep.

        Args:
            action: array of shape (2*n_tanks,) with alternating [pump_i, valve_i] values.

        Returns:
            obs, reward, terminated, truncated, info
        """
        self._step_count += 1

        # --- Parse actions ---
        pumps  = action[0::2].astype(float)   # indices 0, 2, 4 …
        valves = action[1::2].astype(float)   # indices 1, 3, 5 …
        self._pump_states  = pumps
        self._valve_states = valves

        # --- Supply: external refill into tank 0 ---
        self._tank_levels[0] += self.cfg["supply_refill_rate"]

        # --- Pump flow: tank i pumps INTO tank i+1 when pump is ON ---
        for i in range(self.n - 1):
            if pumps[i]:
                transferred = min(self.cfg["pump_flow_rate"], self._tank_levels[i])
                self._tank_levels[i]     -= transferred
                self._tank_levels[i + 1] += transferred

        # --- Valve outflow: each tank loses valve_flow_rate to "distribution" ---
        for i in range(self.n):
            if valves[i]:
                outflow = min(self.cfg["valve_flow_rate"], self._tank_levels[i])
                self._tank_levels[i] -= outflow

        # --- Demand consumption ---
        demand = self._sample_demand()
        self._demand = demand
        shortage = 0.0
        for i in range(self.n):
            consumed = min(demand[i], self._tank_levels[i])
            self._tank_levels[i] -= consumed
            shortage += max(0.0, demand[i] - consumed)

        # --- Leakage simulation ---
        leakage = self._tank_levels * self.cfg["leakage_rate"]
        self._tank_levels = np.maximum(0.0, self._tank_levels - leakage)

        # --- Overflow clamping ---
        overflow = 0.0
        cap = self.cfg["tank_capacity"]
        for i in range(self.n):
            if self._tank_levels[i] > cap:
                overflow += self._tank_levels[i] - cap
                self._tank_levels[i] = cap

        # --- Energy consumption ---
        energy = (pumps.sum() * self.cfg["pump_energy_cost"]
                  + valves.sum() * self.cfg["valve_energy_cost"])

        # --- Accumulate totals ---
        self._total_overflow += overflow
        self._total_wastage  += overflow          # overflowed water is wasted
        self._total_energy   += energy
        self._total_shortage += shortage

        # --- Reward calculation ---
        reward = self._compute_reward(overflow, shortage, energy)

        # --- Termination logic ---
        # Episode terminates if ALL tanks drop critically low (system failure)
        catastrophic = bool(np.all(self._tank_levels < self.cfg["tank_min_level"]))
        terminated = catastrophic
        truncated  = (self._step_count >= self.cfg["max_steps"])

        obs  = self._get_obs()
        info = self._build_info(reward, overflow, shortage, energy)

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def _compute_reward(self, overflow: float, shortage: float, energy: float) -> float:
        """
        Shaped reward encouraging:
          + water level health (tanks in safe range)
          - overflow (wasted water)
          - shortage (unmet demand)
          - energy (unnecessary pump/valve activations)
          + efficiency bonus when everything is healthy
        """
        cfg = self.cfg
        cap = cfg["tank_capacity"]
        low = cfg["tank_min_level"]

        # Health score: how many tanks are in the "safe" zone (20–90 % capacity)
        health_rewards = 0.0
        for level in self._tank_levels:
            ratio = level / cap
            if ratio > 0.9:   # near overflow
                health_rewards -= 1.0
            elif ratio > 0.2: # healthy
                health_rewards += 1.0
            else:             # near empty
                health_rewards -= 2.0

        overflow_pen  = cfg["overflow_penalty"]  * overflow
        shortage_pen  = cfg["shortage_penalty"]  * shortage
        wastage_pen   = cfg["wastage_penalty"]   * overflow   # double-counts intentionally
        energy_pen    = cfg["energy_penalty"]    * energy

        bonus = cfg["efficiency_bonus"] if (overflow == 0 and shortage == 0) else 0.0

        reward = health_rewards + bonus - overflow_pen - shortage_pen - wastage_pen - energy_pen
        return float(reward)

    # ------------------------------------------------------------------
    def _sample_demand(self) -> np.ndarray:
        """Generate stochastic water demand for each tank this timestep."""
        base   = np.array(self.cfg["base_demand"], dtype=np.float32)
        noise  = self.np_random.normal(0, self.cfg["demand_noise_std"], self.n).astype(np.float32)
        demand = np.maximum(0.0, base + noise)

        # Random demand spikes (simulates peak usage hours / burst events)
        for i in range(self.n):
            if self.np_random.random() < self.cfg["demand_peak_prob"]:
                demand[i] *= self.cfg["demand_peak_multiplier"]

        return demand

    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        """Build the observation vector."""
        # Time encoding (cyclical)
        t = self._step_count / self.cfg["max_steps"]
        sin_t = np.sin(2 * np.pi * t)
        cos_t = np.cos(2 * np.pi * t)

        obs = np.concatenate([
            self._tank_levels,
            self._demand,
            self._pump_states,
            self._valve_states,
            [self._pump_states.sum() * self.cfg["pump_energy_cost"],
             self._total_overflow,
             sin_t, cos_t],
        ]).astype(np.float32)
        return obs

    # ------------------------------------------------------------------
    def _build_info(self, reward: float, overflow: float,
                    shortage: float, energy: float) -> Dict[str, Any]:
        return {
            "step":            self._step_count,
            "tank_levels":     self._tank_levels.copy().tolist(),
            "demand":          self._demand.copy().tolist(),
            "overflow":        overflow,
            "shortage":        shortage,
            "energy":          energy,
            "total_overflow":  self._total_overflow,
            "total_shortage":  self._total_shortage,
            "total_energy":    self._total_energy,
            "total_wastage":   self._total_wastage,
            "reward":          reward,
        }

    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode == "ansi":
            return self._render_ansi()
        # "human" mode: print to stdout
        print(self._render_ansi())

    def _render_ansi(self) -> str:
        lines = [f"\n=== Step {self._step_count} ==="]
        for i, (lvl, dem) in enumerate(zip(self._tank_levels, self._demand)):
            bar_len = int(50 * lvl / self.cfg["tank_capacity"])
            bar = "█" * bar_len + "░" * (50 - bar_len)
            p_icon = "🟢" if self._pump_states[i]  else "🔴"
            v_icon = "🟢" if self._valve_states[i] else "🔴"
            lines.append(
                f"  Tank-{i}: [{bar}] {lvl:6.1f}L  "
                f"Demand:{dem:5.1f}L  Pump:{p_icon}  Valve:{v_icon}"
            )
        lines.append(
            f"  Overflow:{self._total_overflow:.1f}L  "
            f"Shortage:{self._total_shortage:.1f}L  "
            f"Energy:{self._total_energy:.1f}U"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def close(self):
        pass


# ---------------------------------------------------------------------------
# Quick sanity test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    env = WaterManagementEnv(render_mode="human")
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")

    total_reward = 0.0
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        env.render()
        if terminated or truncated:
            break

    print(f"\nTotal reward over episode: {total_reward:.2f}")
    print(f"Final info: {info}")
    env.close()
