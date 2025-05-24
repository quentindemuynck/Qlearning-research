import gym
import numpy as np
np.bool8 = np.bool_
import environment_selector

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

def train(env : environment_selector.Environment, gym_env : gym.Env, render: bool = False):
    # values to play with
    episodes = 10000
    learning_rate = 0.8
    discount_factor = 0.999999
    exploration_prob: float = 1 # starts at one
    exploration_prob_min = 0.3
    episodes_before_log = 2000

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
        dims = len(gym_env.observation_space.high)
        table_shape = (bins_per_dim,) * dims + (n_actions,)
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


