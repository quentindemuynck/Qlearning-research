import gym
import numpy as np
import environment_selector

learning_rate = 0.8
discount_factor = 0.95
exploration_prob = 0.2
epochs = 1000
bins_per_dim = 20

#make a finite space out of an infinite space (needed good info for this one :))
def create_discretizer(box_space: gym.spaces.Box, bins_per_dim=20,
                       fallback_range: float = 1.0):
    bins_list = []
    for low, high in zip(box_space.low, box_space.high):
        # If either bound is non-finite or degenerate, use fallback
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low_i, high_i = -fallback_range, +fallback_range
        else:
            low_i, high_i = low, high

        # now safe to linspace
        bins = np.linspace(low_i, high_i, bins_per_dim - 1)
        bins_list.append(bins)

    def discretize(obs):
        # obs: 1-D array of length D
        return tuple(np.digitize(obs[i], bins_list[i])
                     for i in range(len(obs)))

    return bins_list, discretize

def train(env : environment_selector.Environment, gym_env : gym.Env):
    n_actions = gym_env.action_space.n

    #Prepare discretization or direct indexing
    if isinstance(gym_env.observation_space, gym.spaces.Discrete):
        n_states = gym_env.observation_space.n
        to_state = lambda o: int(o)
        table_shape = (n_states, n_actions)

    elif isinstance(gym_env.observation_space, gym.spaces.Box):
        _, to_state = create_discretizer(
            gym_env.observation_space,
            bins_per_dim=bins_per_dim,
            fallback_range=1.0
        )
        # shape = (bins, bins, ..., actions)
        dims = gym_env.observation_space.shape[0]
        table_shape = (bins_per_dim,) * dims + (n_actions,)

    else:
        raise ValueError("Unsupported observation space type")

    q_table = env.load_q_table(default_shape=table_shape)
    if q_table is None:
        q_table = np.zeros(table_shape, dtype=float)
        env.save_q_table(q_table)


    # TRAINING STARTS HERE:

    #SAVING THE DATATATATATTTA
    env.save_q_table(q_table)
    return q_table


