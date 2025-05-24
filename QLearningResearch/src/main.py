import environment_selector
import numpy as np
import q_learning
def main():
    config = environment_selector.selected_environment
    gym_env = config.make()

    q_learning.train(config, gym_env, False)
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
