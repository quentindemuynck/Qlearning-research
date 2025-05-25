import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use("TkAgg")       # must come before pyplot import
import matplotlib.pyplot as plt

import time
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import environment_selector
import q_learning
from collections import deque
import gym

# ─── Your constants ────────────────────────────────────────────────────────────
AVAILABLE_ENVS = {
    "CartPole-v0":    environment_selector.cart_pole_env,
    "CartPole-v1": environment_selector.cart_pole_env,
    "FrozenLake-v1":  environment_selector.frozen_lake_env,
    "MountainCar-v0": environment_selector.mountain_car_env,
    "Taxi-v3":        environment_selector.taxi_env,
    "Blackjack": environment_selector.blackjack_env,
}
DEFAULTS = {
    "episodes":      5000,
    "learning_rate": 0.1,
    "discount":      0.95,
    "expl_decay":    0.9994,
    "exp_min":       0.01,
    "log_int":       500,
    "draw_step":     1,
    "pause":         0.0001,
    "render":        True,
    "exploration_probability": 1.0,
}

# This queue carries completed‐episode batches from the worker → GUI
frame_queue = queue.Queue()
stats_queue = queue.Queue()

def make_render_callback(episodes_before_log, draw_each_step):
    state = {"ep": None, "frames": []}

    def render_cb(frame, ep, step):
        # Sentinel to flush final episode:
        if frame is None:
            if state["frames"]:
                frame_queue.put((state["ep"], state["frames"]))
                state["frames"] = []
            return

        # First call in this episode?
        if state["ep"] is None:
            state["ep"] = ep

        # Episode rollover?
        if ep != state["ep"]:
            frame_queue.put((state["ep"], state["frames"]))
            state["ep"]     = ep
            state["frames"] = []

        state["frames"].append(frame)

    return render_cb


def run_training(env_obj, params, ax_stats, canvas):
    try:
        gym_env = env_obj.make()
        render_cb = make_render_callback(
            params["log_interval"],
            params["draw_each_step"]
        )

        # Suppose train() signature now takes render_callback(frame, ep, step)
        q_learning.train(
            env_obj,
            gym_env,
            stats_queue=stats_queue,
            should_render=bool(params["render"]),
            draw_each_step=params["draw_each_step"],
            pause_time=params["pause_time"],
            episodes=params["episodes"],
            learning_rate=params["learning_rate"],
            discount_factor=params["discount_factor"],
            exploration_down_over_time=params["exploration_decay"],
            exploration_prob_min=params["exp_min"],
            episodes_before_log=params["log_interval"],
            exploration_prob=params["exploration_probability"],
            render_callback=render_cb,
            ax_stats=ax_stats,
            canvas=canvas,
        )

        # Flush the final episode’s frames
        render_cb(None, params["episodes"] + 1, params["draw_each_step"])

    except Exception as e:
        root.after(0, messagebox.showerror, "Training Error", str(e))

pending_episodes = deque()
is_playing = False

def poll_queue():
    # 1) Drain the frame queue into pending_episodes
    while True:
        try:
            ep_num, frames = frame_queue.get_nowait()
            pending_episodes.append((ep_num, frames))
        except queue.Empty:
            break

    # 2) Drain the stats queue and redraw stats
    while True:
        try:
            aggr = stats_queue.get_nowait()
            plot_aggregated(root.ax_stats, aggr)
            root.canvas.draw_idle()
        except queue.Empty:
            break

    # 3) If we're not already playing, start the next episode
    global is_playing
    if not is_playing and pending_episodes:
        ep_num, frames = pending_episodes.popleft()
        is_playing = True
        play_episode(ep_num, frames)

    # 4) Re-arm the poll
    root.after(50, poll_queue)

def plot_aggregated(ax, aggr_ep_rewards):
    """
    ax: a matplotlib.axes.Axes instance
    aggr_ep_rewards: dict with keys 'episode','avg','max','min'
    """
    ax.clear()
    ep = aggr_ep_rewards['episode']
    ax.plot(ep, aggr_ep_rewards['avg'], label='Average')
    ax.plot(ep, aggr_ep_rewards['max'], label='Max')
    ax.plot(ep, aggr_ep_rewards['min'], label='Min')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Episode rewards over time')
    ax.legend(loc='best')
    # redraw only that panel
    ax.figure.canvas.draw_idle()
def _draw_stats(aggr_ep_rewards):
    """This runs in the main thread."""
    plot_aggregated(root.ax_stats, aggr_ep_rewards)
    root.canvas.draw_idle()

    # then playback next frame and re-schedule
    start_next_episode()
    root.after(50, poll_queue)

def start_next_episode():
    global is_playing
    if is_playing:
        return            # still in the middle of a playback
    if not pending_episodes:
        return            # nothing to play yet

    ep_num, frames = pending_episodes.popleft()
    is_playing = True
    play_episode(ep_num, frames)

def play_episode(ep_num, frames):
    ax.clear()
    ax.set_title(f"Episode {ep_num}")
    ax.axis("off")

    # show the first frame once
    im = ax.imshow(frames[0], animated=True)
    root.canvas.draw_idle()

    pause_ms = int(pause_var.get() * 1000)  # convert seconds to milliseconds

    def animate_frame(i):
        global is_playing
        if i >= len(frames):
            # done—unlock and immediately queue the next episode
            is_playing = False
            start_next_episode()
            return

        # update just the pixel buffer
        im.set_data(frames[i])
        # tell TkAgg to redraw _only_ the image artists
        root.canvas.draw_idle()

        # schedule the next frame
        root.after(pause_ms, lambda: animate_frame(i + 1))

    # kick off the animation
    is_playing = True
    root.after(pause_ms, lambda: animate_frame(1))

def on_run_click():
    params = {
        "render":            render_var.get(),
        "draw_each_step":    draw_step_var.get(),
        "pause_time":        pause_var.get(),
        "episodes":          ep_var.get(),
        "learning_rate":     lr_var.get(),
        "discount_factor":   df_var.get(),
        "exploration_decay": decay_var.get(),
        "exp_min":           expmin_var.get(),
        "log_interval":      logint_var.get(),
        "exploration_probability":  expprob_var.get(),
    }
    env_obj = AVAILABLE_ENVS[env_var.get()]
    threading.Thread(target=run_training, args=(env_obj, params, root.ax_stats, root.canvas), daemon=True).start()

# ─── Build the GUI ────────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Q-Learning Trainer")
frm  = ttk.Frame(root, padding=10)
frm.grid()


# Environment selector
tk.Label(frm, text="Environment:").grid(column=0, row=0, sticky="e")
env_var = tk.StringVar(value="FrozenLake-v1")
ttk.OptionMenu(frm, env_var, *AVAILABLE_ENVS.keys()).grid(column=1, row=0, sticky="w")

# Render checkbox
render_var = tk.BooleanVar(value=DEFAULTS["render"])
ttk.Checkbutton(frm, text="Render frames?", variable=render_var).grid(
    column=0, row=1, columnspan=2, pady=(5,15)
)

# Sliders…
def add_slider(label, var, row, **kw):
    tk.Label(frm, text=label).grid(column=0, row=row, sticky="e")
    s = tk.Scale(frm, variable=var, orient=tk.HORIZONTAL, length=200, showvalue=True, **kw)
    s.set(var.get())
    s.grid(column=1, row=row, sticky="w")
    return s

draw_step_var = tk.IntVar( value=DEFAULTS["draw_step"])
pause_var     = tk.DoubleVar(value=DEFAULTS["pause"])
ep_var        = tk.IntVar( value=DEFAULTS["episodes"])
lr_var        = tk.DoubleVar(value=DEFAULTS["learning_rate"])
df_var        = tk.DoubleVar(value=DEFAULTS["discount"])
decay_var     = tk.DoubleVar(value=DEFAULTS["expl_decay"])
expmin_var    = tk.DoubleVar(value=DEFAULTS["exp_min"])
logint_var    = tk.IntVar( value=DEFAULTS["log_int"])
expprob_var   = tk.DoubleVar(value=DEFAULTS["exploration_probability"])

add_slider("Draw each Nth step:", draw_step_var, row=2, **{"from_":1,   "to":100, "resolution":1})
add_slider("Pause (s):",          pause_var,     row=3, **{"from_":0.0, "to":0.5, "resolution":0.0001})
add_slider("Episodes:",           ep_var,        row=4, **{"from_":1000, "to":50000, "resolution":100})
add_slider("Learning rate:",      lr_var,        row=5, **{"from_":0.0001, "to":1.0, "resolution":0.0001})
add_slider("Discount factor:",    df_var,        row=6, **{"from_":0.0,   "to":1.0, "resolution":0.01})
add_slider("Expl. decay:",        decay_var,     row=7, **{"from_":0.9,   "to":1.0, "resolution":0.0001})
add_slider("Min expl prob:",      expmin_var,    row=8, **{"from_":0.0,   "to":1.0, "resolution":0.01})
add_slider("Log every N eps:",    logint_var,    row=9, **{"from_":10,     "to":2000, "resolution":1})
add_slider("Exploration prob:",   expprob_var,   row=10,**{"from_":0.0,   "to":1.0, "resolution":0.001})

# Matplotlib canvas
# Now make one figure with two panels side by side:
fig, (ax, ax_stats) = plt.subplots(
    nrows=1, ncols=2, figsize=(10, 4),
    gridspec_kw={"width_ratios": [3, 2]},  # make the animation panel a bit bigger
    constrained_layout=True
)

# Embed that figure in our Tk window:
canvas = FigureCanvasTkAgg(fig, master=frm)
canvas.get_tk_widget().grid(column=2, row=0, rowspan=12, padx=10)

# Store those axes (and canvas) on root so on_run_click can grab them:
root.ax   = ax
root.ax_stats = ax_stats
root.canvas   = canvas

# Start polling & run button
root.after(50, poll_queue)
ttk.Button(frm, text="Run Training", command=on_run_click).grid(
    column=0, row=11, columnspan=2, pady=(15,0)
)

root.mainloop()
