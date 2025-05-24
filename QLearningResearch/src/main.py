import environment_selector
import numpy as np
import q_learning
import gym
def main():

    for x in range(20):
        config = environment_selector.selected_environment


        render = True

        if render is True:
            config.parameters['render_mode'] = 'rgb_array'


        gym_env = config.make()


        q_learning.train(config, gym_env, render, 2, 0.00001)
#temporarly to see if the window pops
    try:
        while True:
            done = False
    except KeyboardInterrupt:
        pass
    finally:
        gym_env.close()

    # When done:
    gym_env.close()


if __name__ == "__main__":
    main()
