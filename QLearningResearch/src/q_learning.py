import gym
import numpy as np
np.bool8 = np.bool_
import environment_selector
from typing import Union, Sequence, Tuple, Callable

bins_per_dim = 20
#make a finite space out of an infinite space (needed good info for this one :))
def create_discretizer(
    box_space: gym.spaces.Box,
    bins_per_dim: Union[int, Sequence[int]] = 20,
    fallback_range: float = 1.0
) -> Tuple[Sequence[np.ndarray], Callable[[np.ndarray], Tuple[int, ...]]]:
    """
    Create a discretization for a continuous Box space.

    Args:
      box_space:    gym.spaces.Box
      bins_per_dim: either
                     - int: same bin count for every dimension
                     - sequence of ints: one entry per dimension
      fallback_range: float used for infinities or degenerate dims

    Returns:
      - bins_list:  list of 1D numpy arrays of bin edges, length = dims
      - discretize: function mapping a D‐vector obs -> D‐tuple of bin indices
    """
    # how many continuous dims we have
    dims = int(np.prod(box_space.shape)) if box_space.shape else 1
    # allow 1‐D or multi‐D boxes; flatten shape to total dims
    # (you could also insist shape == (dims,) here)

    # normalize bins_per_dim to a list of length == dims
    if isinstance(bins_per_dim, int):
        counts = [bins_per_dim] * dims
    else:
        if len(bins_per_dim) != dims:
            raise ValueError(
                f"bins_per_dim must be an int or a sequence of length {dims}, "
                f"but got {bins_per_dim!r}"
            )
        counts = list(bins_per_dim)

    # build the list of bin‐edge arrays
    bins_list = []
    for count, low, high in zip(counts, box_space.low.flat, box_space.high.flat):
        # handle infinite or degenerate ranges
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            lo, hi = -fallback_range, +fallback_range
        else:
            lo, hi = low, high

        # count = desired number of discrete bins
        # so we need count-1 splits
        edges = np.linspace(lo, hi, count - 1)
        bins_list.append(edges)

    def discretize(obs: np.ndarray) -> Tuple[int, ...]:
        """
        Map a continuous observation into a tuple of bin indices.
        """
        obs_flat = obs.flat if obs.ndim > 1 else obs
        return tuple(
            np.digitize(o, bins_list[i])
            for i, o in enumerate(obs_flat)
        )

    return bins_list, discretize

def train(env : environment_selector.Environment, gym_env : gym.Env, render: bool = False):
    # values to play with
    episodes = 100000
    learning_rate = 0.8
    discount_factor = 0.999999
    exploration_prob: float = 1 # starts at one
    exploration_prob_min = 0.3
    episodes_before_log = 2000

    n_actions = gym_env.action_space.n
    bins_list = env.bins

    #Prepare discretization or direct indexing
    if isinstance(gym_env.observation_space, gym.spaces.Discrete):
        n_states = gym_env.observation_space.n
        to_state = lambda o: int(o)
        table_shape = (n_states, n_actions)

    elif isinstance(gym_env.observation_space, gym.spaces.Box):
        _, to_state = create_discretizer(
            gym_env.observation_space,
            bins_per_dim= bins_list,
            fallback_range=1.0
        )
        # shape = (bins, bins, ..., actions)
        dims = len(gym_env.observation_space.high)
        table_shape = tuple(bins_list) + (n_actions,)
        print(f"Table shape: {table_shape} and dimensions: {dims}" )

    else:
        raise ValueError("Unsupported observation space type")

    q_table = env.load_q_table(default_shape=table_shape)
    if q_table is None:
        q_table = np.zeros(table_shape, dtype=float)
        env.save_q_table(q_table)


    # TRAINING STARTS HERE:
    rewards = []
    for ep in range(1, episodes + 1):
        obs, _ = gym_env.reset()
        state = to_state(obs)
        total_reward = 0.0
        done = False
        step = 0
        while not done:
            step += 1
            if(render):
                gym_env.render()
            #check if it should do a random move (explore) or if it should do the best move
            if np.random.rand() < exploration_prob:
                action = gym_env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_obs, reward, terminated, truncated, info = gym_env.step(action)
            done = terminated or truncated
            next_state = to_state(next_obs)

            idx = state + (action,) if isinstance(state, tuple) else (state, action)
            best_next = np.max(q_table[next_state])
            q_table[idx] += learning_rate * (reward + discount_factor * best_next - q_table[idx])

            state = next_state
            total_reward += reward

            rewards.append(reward)
            # Less exploring because we learned something :)
            exploration_prob = max(discount_factor * exploration_prob, exploration_prob_min)

            #logging
        if ep % episodes_before_log == 0:
            avg = np.mean(rewards[-episodes_before_log:])
            print(f"Episode {ep:>5}: avg reward (last {episodes_before_log}) = {avg:.2f}, exploration probability = {exploration_prob:.3f}")
            print(f"Steps: {step} last episode")

    #SAVING THE DATATATATATTTA
    env.save_q_table(q_table)
    return q_table

def plot_debug():
    return


