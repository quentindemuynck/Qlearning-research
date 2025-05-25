# This is only used to select and load environments with particular settings so
# that main.py can keep clean

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Dict
import gym
import json
import numpy as np

@dataclass
class Environment:
    name: str
    q_table_file: str
    bins : list[int]
    parameters: Dict[str, Any] = field(default_factory=dict)

    def make(self) -> gym.Env:
        return gym.make(self.name, **self.parameters)

    def _qtable_path(self) -> Path:
        base_dir = Path(__file__).parent
        qt_dir = base_dir / "QTables"
        qt_dir.mkdir(parents=True, exist_ok=True)
        return qt_dir / self.q_table_file

    def load_q_table(self,
                     default_shape: Optional[tuple] = None,
                     dtype: Any = float) -> Optional[np.ndarray]:
        """
        If the .json file exists and is valid JSON, load it as a NumPy array.
        Otherwise, if default_shape is provided, create zeros of that shape,
        save them immediately, and return them.  If no default_shape, return None.
        """
        path = self._qtable_path()

        # missing or empty file so initialize if we're given shape
        if not path.exists() or path.stat().st_size == 0:
            if default_shape is not None:
                q = np.zeros(default_shape, dtype=dtype)
                self.save_q_table(q)
                return q
            return None

        # try loading JSON
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            arr = np.array(data, dtype=dtype)
            # if shape mismatch, reinitialize
            if default_shape is not None and arr.shape != default_shape:
                raise ValueError("shape mismatch")
            return arr
        except Exception:
            # on any error, reinitialize if we can
            if default_shape is not None:
                q = np.zeros(default_shape, dtype=dtype)
                self.save_q_table(q)
                return q
            return None

    def save_q_table(self, q_table: np.ndarray) -> None:
        """
        Save the NumPy array as pretty-printed JSON.
        """
        path = self._qtable_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        # convert to nested lists
        data = q_table.tolist()
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)




# 1. CartPole
cart_pole_env = Environment(
    name="CartPole-v1",
    q_table_file="cartpole_q_table.json",
    bins=[10, 10, 20, 20],
    parameters={"max_episode_steps": 500, "render_mode": "rgb_array"}
)

# 2. MountainCar
mountain_car_env = Environment(
    name="MountainCar-v0",
    q_table_file="mountaincar_q_table.json",
    bins=[20, 20],
    parameters={"max_episode_steps": 1000, "render_mode": "rgb_array"}  # defaults
)

# 3. FrozenLake
frozen_lake_env = Environment(
    name="FrozenLake-v1",
    q_table_file="frozenlake_q_table.json",
    bins=[4, 4],
    parameters={"is_slippery": False, "render_mode": "rgb_array"}
)

taxi_env = Environment(
    name="Taxi-v3",
    q_table_file="taxi_q_table.json",
    bins=[],  # unused for Discrete spaces
    parameters={"render_mode": "rgb_array"}
)

# 5. Blackjack
blackjack_env = Environment(
    name="Blackjack-v1",
    q_table_file="blackjack_q_table.json",
    bins=[],  # unused for discrete observations (player_sum, dealer_card, usable_ace)
    parameters={"render_mode": "rgb_array"}
)

# 7. Lunar Lander
lunar_lander_env = Environment(
    name="LunarLander-v2",
    q_table_file="lunarlander_q_table.json",
    # 8 continuous dims (x, y, x_dot, y_dot, angle, angular_vel, leg1, leg2)
    # let’s use 10 bins per dimension
    bins=[10]*8,
    parameters={"max_episode_steps": 1000, "render_mode": "rgb_array"}
)


selected_environment = frozen_lake_env

