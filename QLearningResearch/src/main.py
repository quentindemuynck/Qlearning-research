import environment_selector
def main():
    config = environment_selector.selected_environment
    gym_env = config.make()
    _ = gym_env.reset()
    q_table = config.load_q_table()

#temporarly to see if the window pops
    try:
        while True:
            gym_env.render()
    except KeyboardInterrupt:
        pass
    finally:
        gym_env.close()

    # When done:
    config.save_q_table(q_table)
    gym_env.close()


if __name__ == "__main__":
    main()
