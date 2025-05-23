# This is only used to select and load environments with particular settings so
# that main.py can keep clean

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any
import gym
import pickle


@dataclass
class Environment:
    name : str
    q_table_file : str
    parameters: Dict[str, Any] = field(default_factory=dict)


    #creates the environment
    def make(self):
        env = gym.make(self.name, **self.parameters)
        return env

    def _qtable_path(self) -> Path:
        # Base dir = folder containing this script
        base_dir = Path(__file__).parent
        qt_dir = base_dir / "QTables"
        qt_dir.mkdir(exist_ok=True)  # make sure QTables/ exists
        return qt_dir / self.q_table_file  # e.g. QTables/cartpole.pkl


    def load_q_table(self) -> Dict:
        path = self._qtable_path()
        if not path.exists():
        # create an empty Q-table file
            with path.open("wb") as f:
                pickle.dump({}, f)
            return {}
    # otherwise load and return
        with path.open("rb") as f:
            return pickle.load(f)

    def save_q_table(self, q_table: Dict) -> None:
        path = self._qtable_path()
        with path.open("wb") as f:
            pickle.dump(q_table, f)


# 1. CartPole
cart_pole_env = Environment(
    name="CartPole-v1",
    q_table_file="cartpole_q_table.pkl",
    parameters={"max_episode_steps": 500, "render_mode": "human"}
)

# 2. MountainCar
mountain_car_env = Environment(
    name="MountainCar-v0",
    q_table_file="mountaincar_q_table.pkl",
    parameters={"render_mode": "human"}  # defaults
)

# 3. FrozenLake
frozen_lake_env = Environment(
    name="FrozenLake-v1",
    q_table_file="frozenlake_q_table.pkl",
    parameters={"is_slippery": False, "render_mode": "human"}
)

# 4. Acrobot
acrobot_env = Environment(
    name="Acrobot-v1",
    q_table_file="acrobot_q_table.pkl",
    parameters={"render_mode": "human"}
)

# 5. LunarLander
lunar_lander_env = Environment(
    name="LunarLander-v2",
    q_table_file="lunarlander_q_table.pkl",
    parameters={"render_mode": "human"}
)

selected_environment = cart_pole_env