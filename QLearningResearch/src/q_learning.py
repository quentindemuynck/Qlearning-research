import gym
import numpy as np

np.bool8 = np.bool_
import environment_selector
from typing import Union, Sequence, Tuple, Callable
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")

plt.ion()
fig, ax = plt.subplots()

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
        _all_points = np.linspace(lo, hi, count + 1)  # e.g. 11 points for 10 bins
        edges = _all_points[1:-1]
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


def train(env: environment_selector.Environment, gym_env: gym.Env, should_render: bool, draw_each_step : int = 1, pause_time : float = 0.5):
    # values to play with
    episodes = 5000
    learning_rate = 0.1
    discount_factor = 0.95
    exploration_down_over_time = 0.9994
    exploration_prob: float = 1  # starts at one
    exploration_prob_min = 0.01
    episodes_before_log = 500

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
            bins_per_dim=bins_list,
            fallback_range=1.0
        )
        # shape = (bins, bins, ..., actions)
        dims = len(gym_env.observation_space.high)
        table_shape = tuple(bins_list) + (n_actions,)
        print(f"Table shape: {table_shape} and dimensions: {dims}")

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

                # check if it should do a random move (explore) or if it should do the best move
            if np.random.rand() < exploration_prob:
                action = gym_env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_obs, reward, terminated, truncated, info = gym_env.step(action)
            done = terminated or truncated
            next_state = to_state(next_obs)

            total_reward += reward

            idx = state + (action,) if isinstance(state, tuple) else (state, action)
            current_q = q_table[idx]
            best_next = 0 if done else np.max(q_table[next_state])
            td_target = reward + discount_factor * best_next
            q_table[idx] += learning_rate * (td_target - current_q)

            state = next_state

            if ep % episodes_before_log == 1 and should_render is True and step % draw_each_step == 0:
                # grab the rgb_array frame
                frame = gym_env.render()

                # show it on the same axes
                ax.clear()
                ax.imshow(frame)
                ax.set_title(f"Episode {ep}")
                ax.axis("off")

                # draw & flush—no pause() needed
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(pause_time)

        rewards.append(total_reward)

        exploration_prob = max(exploration_down_over_time * exploration_prob, exploration_prob_min)
        #logging
        if ep % episodes_before_log == 0:
            avg = np.mean(rewards[-episodes_before_log:])
            print(
                f"Episode {ep:>5}: avg reward (last {episodes_before_log}) = {avg:.2f}, exploration probability = {exploration_prob:.3f}")
            print(f"Steps: {step} last episode")

    #SAVING THE DATATATATATTTA
    env.save_q_table(q_table)
    gym_env.close()
    return q_table


def plot_debug():
    return


def test_discretizer(box, bins):
    bins_list, disc = create_discretizer(box, bins_per_dim=bins)
    dims = len(box.low)

    # 1) edges length matches bins
    expected = bins if isinstance(bins, int) else bins
    for i, edges in enumerate(bins_list):
        assert len(edges) == expected[i] - 1

    # 2) low maps to 0, high maps to max index
    low_idx = disc(box.low)
    high_idx = disc(box.high)
    for i in range(dims):
        assert low_idx[i] == 0
        assert high_idx[i] == expected[i] - 1
    for _ in range(5):
        obs = np.random.uniform(box.low, box.high)
        bins_list, discretize = create_discretizer(box, bins_per_dim=bins)
        print(obs, "→", discretize(obs))

    print("Discretizer passed basic sanity checks.")
