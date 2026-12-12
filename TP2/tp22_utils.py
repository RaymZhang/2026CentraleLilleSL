"""
Helper functions for TP2.2 (Fitted Q Iteration and DQN on MountainCar, bonus on MinAtar).

You do not need to modify this file. Each function is explained in the notebook
before it is used; `help(function)` prints its documentation.
"""

import time
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from IPython.display import HTML, display
from matplotlib import animation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ACTION_NAMES = ["Push left", "No push", "Push right"]


# --------------------------------------------------------------------------------------
# General
# --------------------------------------------------------------------------------------
def set_plot_style():
    """Reset matplotlib to its defaults (ignoring any personal matplotlibrc, e.g. LaTeX
    rendering or huge fonts) and apply a clean, readable style for the TP's figures."""
    plt.rcdefaults()
    plt.rcParams.update({
        "text.usetex": False,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "figure.figsize": (8, 4.5),
        "figure.constrained_layout.use": True,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "animation.embed_limit": 50,
    })


def make_env(render_mode=None):
    """A MountainCar-v0 environment (episodes are truncated after 200 steps)."""
    return gym.make("MountainCar-v0", render_mode=render_mode)


def linear_schedule(start, end, duration, t):
    """Value at time t of a schedule going linearly from `start` (t = 0) to `end`
    (t = duration), then staying at `end`."""
    return end + (start - end) * max(0.0, 1.0 - t / duration)


# --------------------------------------------------------------------------------------
# Policies and evaluation
# --------------------------------------------------------------------------------------
def torch_q_function(q_net):
    """Turn a torch Q-network into a function: array of observations (n, d) -> array (n, n_actions)."""

    def q_fn(obs):
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=DEVICE)
            return q_net(x).cpu().numpy()

    return q_fn


def greedy_policy(q_fn):
    """Greedy policy obs -> argmax_a Q(obs, a), for q_fn: array (n, d) -> array (n, n_actions)."""
    return lambda obs: int(np.argmax(q_fn(np.asarray(obs)[None])[0]))


def evaluate_policy(policy, n_episodes=10, seed=1000, env=None):
    """Play `n_episodes` episodes of MountainCar-v0 (original reward) with `policy`
    (a function obs -> action).

    Returns a dict with the mean return, the success rate (flag reached before the
    time limit) and the list of returns. The original reward is -1 per step, so the
    return is minus the number of steps (-200 = failure)."""
    env = env or make_env()
    returns, successes = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, ret, terminated = False, 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs))
            ret += reward
            done = terminated or truncated
        returns.append(ret)
        successes.append(terminated)
    return {"mean_return": float(np.mean(returns)), "success_rate": float(np.mean(successes)), "returns": returns}


# --------------------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------------------
def plot_value_function(q_fn, title="", n_grid=150, env=None, trajectory=True, seed=0):
    """Plot V(s) = max_a Q(s, a) and the greedy action on a grid of (position, velocity).

    `q_fn` maps an array of observations (n, 2) to an array of Q-values (n, 3).
    The colors are clipped to the 2%-98% quantiles of V (so that the high values near the
    flag do not hide the rest) and contour lines of V are drawn. If `trajectory` is True,
    the path followed in the phase plane by the greedy policy of q_fn (one episode,
    starting from the red dot) is drawn on both panels."""
    env = env or make_env()
    low, high = env.observation_space.low, env.observation_space.high
    pos = np.linspace(low[0], high[0], n_grid)
    vel = np.linspace(low[1], high[1], n_grid)
    P, Vv = np.meshgrid(pos, vel)
    q = q_fn(np.stack([P.ravel(), Vv.ravel()], axis=1)).reshape(n_grid, n_grid, -1)
    v = q.max(-1)
    vmin, vmax = np.percentile(v, [2, 98])
    extent = [low[0], high[0], low[1], high[1]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    im = axes[0].imshow(v, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    if vmax > vmin:
        axes[0].contour(P, Vv, v, levels=np.linspace(vmin, vmax, 12), colors="w", linewidths=0.5, alpha=0.6)
    fig.colorbar(im, ax=axes[0])
    axes[0].set_title(r"$V(s) = \max_a Q(s, a)$")
    cmap = plt.matplotlib.colors.ListedColormap(["#4c9be8", "#dddddd", "#f2b134"])
    axes[1].imshow(q.argmax(-1), origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=0, vmax=2)
    handles = [plt.matplotlib.patches.Patch(color=cmap(i), label=ACTION_NAMES[i]) for i in range(3)]
    if trajectory:
        obs, _, _, _ = run_episode(greedy_policy(q_fn), seed=seed)
        for ax in axes:
            ax.plot(obs[:, 0], obs[:, 1], "r-", lw=1.5)
            ax.plot(obs[0, 0], obs[0, 1], "ro", ms=4)
        handles.append(plt.matplotlib.lines.Line2D([], [], color="r", label="Greedy trajectory"))
    axes[1].legend(handles=handles, loc="upper left", fontsize=8)
    axes[1].set_title("Greedy action")
    for ax in axes:
        ax.axvline(0.5, color="r", ls="--", lw=1)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_xlabel("Position")
        ax.set_ylabel("Velocity")
    fig.suptitle(title)
    plt.show()


def value_grid(q_fn, n_grid=100, env=None):
    """V(s) = max_a Q(s, a) and the greedy action on a grid of (position, velocity).
    Returns a dict with "V" and "action", two arrays (n_grid, n_grid) indexed by
    [velocity, position]. Used to record the value function during training
    (see animate_value_functions)."""
    env = env or make_env()
    low, high = env.observation_space.low, env.observation_space.high
    P, Vv = np.meshgrid(np.linspace(low[0], high[0], n_grid), np.linspace(low[1], high[1], n_grid))
    q = np.asarray(q_fn(np.stack([P.ravel(), Vv.ravel()], axis=1))).reshape(n_grid, n_grid, -1)
    return {"V": q.max(-1), "action": q.argmax(-1)}


def animate_value_functions(snapshots, title="", interval=300, env=None, dpi=72):
    """Animation of the value function along training.

    `snapshots` is a list of (iteration, value_grid(q_fn)). Each frame shows V(s) = max_a Q(s, a)
    with its contour lines and the greedy action, like plot_value_function. The colour scale of V
    is recomputed at each frame (2%-98% quantiles of that frame): the values grow in magnitude
    along the iterations, and a fixed scale would hide the early frames."""
    env = env or make_env()
    low, high = env.observation_space.low, env.observation_space.high
    extent = [low[0], high[0], low[1], high[1]]
    n_grid = snapshots[0][1]["V"].shape[0]
    P, Vv = np.meshgrid(np.linspace(low[0], high[0], n_grid), np.linspace(low[1], high[1], n_grid))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    im = axes[0].imshow(snapshots[0][1]["V"], origin="lower", extent=extent, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=axes[0])
    axes[0].set_title(r"$V(s) = \max_a Q(s, a)$")
    cmap = plt.matplotlib.colors.ListedColormap(["#4c9be8", "#dddddd", "#f2b134"])
    im_a = axes[1].imshow(snapshots[0][1]["action"], origin="lower", extent=extent, aspect="auto", cmap=cmap,
                          vmin=0, vmax=2)
    handles = [plt.matplotlib.patches.Patch(color=cmap(i), label=ACTION_NAMES[i]) for i in range(3)]
    axes[1].legend(handles=handles, loc="upper left", fontsize=8)
    axes[1].set_title("Greedy action")
    for ax in axes:
        ax.axvline(0.5, color="r", ls="--", lw=1)
        ax.set_xlabel("Position")
        ax.set_ylabel("Velocity")
    suptitle = fig.suptitle("")
    contours = []

    def draw(i):
        iteration, grid = snapshots[i]
        v = grid["V"]
        vmin, vmax = np.percentile(v, [2, 98])
        if vmax <= vmin:  # flat value function (first iterations): any non-empty scale
            vmin, vmax = v.min() - 0.5, v.max() + 0.5
        im.set_data(v)
        im.set_clim(vmin, vmax)
        im_a.set_data(grid["action"])
        while contours:
            contours.pop().remove()
        if v.max() > v.min():
            contours.append(axes[0].contour(P, Vv, v, levels=np.linspace(vmin, vmax, 12), colors="w",
                                            linewidths=0.5, alpha=0.6))
        suptitle.set_text(f"{title}, iteration {iteration}" if title else f"Iteration {iteration}")
        return [im, im_a]

    anim = animation.FuncAnimation(fig, draw, frames=len(snapshots), interval=interval)
    plt.close(fig)
    # the frames are embedded in the notebook: keep them light (JPEG, low resolution)
    with plt.rc_context({"savefig.dpi": dpi, "animation.frame_format": "jpeg"}):
        return HTML(anim.to_jshtml())


def run_episode(policy, seed=0, env=None, render=False):
    """Play one episode with `policy`; returns (observations, actions, rewards, frames)."""
    env = env or make_env(render_mode="rgb_array" if render else None)
    obs, _ = env.reset(seed=seed)
    observations, actions, rewards, frames = [obs], [], [], []
    if render:
        frames.append(env.render())
    done = False
    while not done:
        a = policy(obs)
        obs, r, terminated, truncated, _ = env.step(a)
        observations.append(obs)
        actions.append(a)
        rewards.append(r)
        if render:
            frames.append(env.render())
        done = terminated or truncated
    return np.array(observations), np.array(actions), np.array(rewards), frames


def show_episode(policy, seed=0, animate=True, every=3, env=None):
    """Play one episode of MountainCar with `policy` (obs -> action) and show
    the position, velocity and actions over time, plus an animation of the car
    (one frame every `every` steps)."""
    render_env = env or make_env(render_mode="rgb_array" if animate else None)
    obs, actions, rewards, frames = run_episode(policy, seed, render_env, render=animate)
    n = len(actions)
    success = obs[-1, 0] >= 0.5
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    axes[0].plot(obs[:, 0])
    axes[0].axhline(0.5, color="r", ls="--", lw=1, label="Flag")
    axes[0].set_title("Position")
    axes[0].legend()
    axes[1].plot(obs[:, 1])
    axes[1].set_title("Velocity")
    axes[2].plot(actions, ".", ms=3)
    axes[2].set_yticks([0, 1, 2], ["Left", "None", "Right"])
    axes[2].set_title("Action")
    for ax in axes:
        ax.set_xlabel("Step")
    fig.suptitle(f"{n} steps, " + ("flag reached" if success else "flag NOT reached"))
    plt.show()
    if animate:
        display(animate_frames(frames[::every]))


def animate_frames(frames, interval=60):
    """HTML animation (with play controls) of a list of RGB frames."""
    fig, ax = plt.subplots(figsize=(4, 2.7))
    ax.axis("off")
    im = ax.imshow(frames[0])
    anim = animation.FuncAnimation(fig, lambda i: [im.set_data(frames[i])], frames=len(frames), interval=interval)
    plt.close(fig)
    return HTML(anim.to_jshtml())


def _band(evaluations, key, band):
    """Mean of the evaluation episodes and a band: 95% confidence interval of the mean
    (band="ci") or 25%-75% quantiles of the episodes (band="quartiles")."""
    values = [np.asarray(e[key], dtype=float) for e in evaluations]
    mean = np.array([v.mean() for v in values])
    if band == "quartiles":
        low = np.array([np.percentile(v, 25) for v in values])
        high = np.array([np.percentile(v, 75) for v in values])
    else:
        half = np.array([1.96 * v.std() / np.sqrt(len(v)) for v in values])
        low, high = mean - half, mean + half
    return mean, low, high


def _plot_evaluations(ax_return, ax_success, x, evaluations, band, label):
    """Plot the evaluation returns and success rates with their uncertainty bands."""
    mean, low, high = _band(evaluations, "returns", band)
    line, = ax_return.plot(x, mean, "o-", ms=3, label=label)
    ax_return.fill_between(x, low, high, color=line.get_color(), alpha=0.2)
    if ax_success is not None:
        succ = [{"s": np.asarray(e["returns"]) > -200} for e in evaluations]
        mean, low, high = _band(succ, "s", "ci")
        ax_success.plot(x, mean, "o-", ms=3, color=line.get_color())
        ax_success.fill_between(x, np.clip(low, 0, 1), np.clip(high, 0, 1), color=line.get_color(), alpha=0.2)
    return line


def moving_average_ci(x, window):
    """Moving average of x over `window` points and the half-width of a 95% confidence
    interval of each window mean (1.96 * moving std / sqrt(window))."""
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        window = max(len(x), 1)
    k = np.ones(window) / window
    mean = np.convolve(x, k, mode="valid")
    var = np.maximum(np.convolve(x ** 2, k, mode="valid") - mean ** 2, 0)
    return mean, 1.96 * np.sqrt(var / window)


def plot_moving_average(ax, x_values, values, window, **kwargs):
    """Plot the moving average of `values` with a shaded 95% confidence interval.
    x_values: x coordinate of each value (or None for 0, 1, 2, ...)."""
    mean, half = moving_average_ci(values, window)
    if x_values is None:
        x = np.arange(len(values))[len(values) - len(mean):]
    else:
        x = np.asarray(x_values)[len(values) - len(mean):]
    line, = ax.plot(x, mean, **kwargs)
    ax.fill_between(x, mean - half, mean + half, color=line.get_color(), alpha=0.2)
    return line


def plot_learning_curves(loggers, title="", window=10, band="ci"):
    """Compare training runs. `loggers` is a dict {name: TrainingLogger}.

    Left: return of the evaluation episodes (greedy policy, ORIGINAL reward) vs environment steps.
    Middle: success rate of the evaluation episodes.
    Right: length of the training episodes (moving average over `window` episodes, with a 95%
    confidence interval; 200 = time limit reached).
    Shaded areas: 95% confidence intervals of the means (band="ci"), or 25%-75% quantiles
    of the evaluation returns (band="quartiles")."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for name, log in loggers.items():
        steps = [e["step"] for e in log.evaluations]
        line = _plot_evaluations(axes[0], axes[1], steps, log.evaluations, band, name)
        if len(log.episode_lengths) >= window:
            plot_moving_average(axes[2], np.cumsum(log.episode_lengths), log.episode_lengths, window,
                                color=line.get_color())
    axes[0].set_title("Evaluation return (original reward)")
    axes[1].set_title("Evaluation success rate")
    axes[2].set_title("Training episode length (moving average)")
    axes[0].legend()
    for ax in axes:
        ax.set_xlabel("Environment steps")
    fig.suptitle(title)
    plt.show()


# --------------------------------------------------------------------------------------
# Fitted Q Iteration
# --------------------------------------------------------------------------------------
def collect_random_transitions(n_transitions=50_000, episode_length=20, seed=0, env=None):
    """Dataset of transitions (s, a, r, s', terminated) for Fitted Q Iteration.

    To cover the whole state space, each short episode starts from a state drawn
    uniformly in [-1.2, 0.5] x [-0.07, 0.07] (we "hack" the simulator by setting
    env.unwrapped.state), then plays `episode_length` uniformly random actions.
    The rewards are those of `env` (so a reward wrapper is taken into account).

    Returns a dict of arrays: obs (n, 2), actions (n,), rewards (n,), next_obs (n, 2), terminated (n,)."""
    env = env or make_env()
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    data = {k: [] for k in ["obs", "actions", "rewards", "next_obs", "terminated"]}
    while len(data["obs"]) < n_transitions:
        env.reset()
        state = np.array([rng.uniform(-1.2, 0.5), rng.uniform(-0.07, 0.07)])
        env.unwrapped.state = state.copy()
        obs = state.astype(np.float32)
        for _ in range(episode_length):
            a = env.action_space.sample()
            next_obs, r, terminated, truncated, _ = env.step(a)
            for k, v in zip(data, [obs, a, r, next_obs, terminated]):
                data[k].append(v)
            obs = next_obs
            if terminated or truncated:
                break
    return {k: np.array(v[:n_transitions]) for k, v in data.items()}


def plot_fqi_history(histories, title="", band="ci"):
    """Compare runs of Fitted Q Iteration. `histories` is a dict {name: list of dicts with keys
    "iteration" and "returns" (returns of the evaluation episodes)}, as returned by fitted_q_iteration.
    Shaded areas: 95% confidence intervals (band="ci") or 25%-75% quantiles (band="quartiles")."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for name, hist in histories.items():
        it = [h["iteration"] for h in hist]
        _plot_evaluations(axes[0], axes[1], it, hist, band, name)
    axes[0].set_title("Evaluation return (original reward)")
    axes[1].set_title("Evaluation success rate")
    axes[0].legend()
    for ax in axes:
        ax.set_xlabel("FQI iteration")
    fig.suptitle(title)
    plt.show()


# --------------------------------------------------------------------------------------
# DQN
# --------------------------------------------------------------------------------------
class ReplayBuffer:
    """Circular buffer storing the last `capacity` transitions.

    push(obs, action, reward, next_obs, terminated) adds a transition;
    sample(batch_size) returns a dict of torch tensors (on DEVICE) for a uniformly
    random minibatch:
        "obs" (B, *obs_shape) float, "actions" (B,) long, "rewards" (B,) float,
        "next_obs" (B, *obs_shape) float, "terminated" (B,) float (1.0 if s' is terminal)."""

    def __init__(self, capacity, obs_shape, seed=0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.position, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def push(self, obs, action, reward, next_obs, terminated):
        i = self.position
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, terminated
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self._batch(idx)

    def _batch(self, idx):
        t = lambda x: torch.as_tensor(x[idx], device=DEVICE)
        return {"obs": t(self.obs), "actions": t(self.actions), "rewards": t(self.rewards),
                "next_obs": t(self.next_obs), "terminated": t(self.terminated)}

    def __len__(self):
        return self.size


class QNetwork(nn.Module):
    """MLP Q-network: observation (B, d) -> Q-values (B, n_actions).

    The observations are first rescaled to [-1, 1] with the bounds of the observation
    space (the raw velocity of MountainCar is ~100 times smaller than the position,
    which makes the training much harder without this rescaling)."""

    def __init__(self, observation_space, n_actions, hidden=64):
        super().__init__()
        low = torch.as_tensor(observation_space.low, dtype=torch.float32)
        high = torch.as_tensor(observation_space.high, dtype=torch.float32)
        self.register_buffer("center", (high + low) / 2)
        self.register_buffer("scale", (high - low) / 2)
        d = observation_space.shape[0]
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net((x - self.center) / self.scale)


class TrainingLogger:
    """Records what happens during a training run.

    - episode_end(length, success, ret=None): called at the end of each training episode
      (ret = return of the episode, by default -length, the original MountainCar return);
    - evaluate(step, q_net): evaluates the greedy policy of q_net on `n_eval_episodes`
      episodes of the ORIGINAL MountainCar (whatever reward is used for training)
      and prints a summary line (mean return +- half-width of a 95% confidence interval).
    Attributes: episode_lengths, episode_successes, evaluations (list of dicts)."""

    def __init__(self, n_eval_episodes=20, eval_fn=None, verbose=True):
        self.episode_lengths, self.episode_successes, self.evaluations = [], [], []
        self.episode_returns = []
        self.n_eval_episodes = n_eval_episodes
        self.eval_fn = eval_fn or (lambda q_net, n: evaluate_policy(greedy_policy(torch_q_function(q_net)), n))
        self.verbose = verbose
        self.start = time.time()

    def episode_end(self, length, success, ret=None):
        self.episode_lengths.append(length)
        self.episode_successes.append(bool(success))
        self.episode_returns.append(-length if ret is None else ret)

    def evaluate(self, step, q_net):
        res = self.eval_fn(q_net, self.n_eval_episodes)
        res = {"step": step, "mean_return": res["mean_return"], "success_rate": res["success_rate"],
               "returns": list(res["returns"])}
        self.evaluations.append(res)
        if self.verbose:
            n = len(self.episode_successes)
            ci = 1.96 * np.std(res["returns"]) / np.sqrt(len(res["returns"]))
            print(f"step {step:7d} | {time.time() - self.start:5.0f} s | training episodes {n:4d} "
                  f"(successes {sum(self.episode_successes):4d}) | eval return {res['mean_return']:7.1f} "
                  f"+- {ci:4.1f}, success {res['success_rate']:.0%}")
        return res


# --------------------------------------------------------------------------------------
# Bonus: MinAtar
# --------------------------------------------------------------------------------------
def make_minatar_env(game="Breakout"):
    """A MinAtar game (Breakout, SpaceInvaders, Asterix, Freeway, Seaquest) as a gymnasium env.

    Observations are boolean arrays (10, 10, n_channels): one 10x10 image per kind of object
    (paddle, ball, trail of the ball, bricks for Breakout). Uses the minimal action set."""
    from minatar.gym import register_envs

    env_id = f"MinAtar/{game}-v1"
    if env_id not in gym.registry:
        register_envs()
    return gym.make(env_id)


class MinAtarQNetwork(nn.Module):
    """Small CNN for MinAtar (as in Young & Tian, 2019): conv 16 filters 3x3 -> 128 -> n_actions.

    Input (B, 10, 10, C) (the raw observations), output (B, n_actions).
    With dueling=True the head is split in a state value V(s) and advantages A(s, a):
        Q(s, a) = V(s) + A(s, a) - mean_a' A(s, a')."""

    def __init__(self, in_channels, n_actions, dueling=False):
        super().__init__()
        self.dueling = dueling
        self.conv = nn.Sequential(nn.Conv2d(in_channels, 16, kernel_size=3, stride=1), nn.ReLU(), nn.Flatten())
        n_flat = 16 * 8 * 8
        if dueling:
            self.value = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU(), nn.Linear(128, 1))
            self.advantage = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU(), nn.Linear(128, n_actions))
        else:
            self.head = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU(), nn.Linear(128, n_actions))

    def forward(self, x):
        h = self.conv(x.float().permute(0, 3, 1, 2))
        if self.dueling:
            a = self.advantage(h)
            return self.value(h) + a - a.mean(dim=1, keepdim=True)
        return self.head(h)


class SumTree:
    """Binary tree whose leaves hold priorities and internal nodes the sums of their children:
    sampling proportionally to the priorities and updating one priority cost O(log n)."""

    def __init__(self, capacity):
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity *= 2
        self.tree = np.zeros(2 * self.capacity)

    def update(self, idx, priority):
        i = np.asarray(idx) + self.capacity
        self.tree[i] = priority
        i //= 2
        while np.any(i >= 1):
            i = np.unique(i[i >= 1])
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]
            i //= 2

    def total(self):
        return self.tree[1]

    def find(self, values):
        """Leaf indices such that the cumulative priority reaches `values` (vectorized)."""
        i = np.ones(len(values), dtype=np.int64)
        values = np.array(values, dtype=float)
        while i[0] < self.capacity:
            left = 2 * i
            go_right = values > self.tree[left]
            values -= np.where(go_right, self.tree[left], 0.0)
            i = np.where(go_right, left + 1, left)
        return i - self.capacity


class ReplayBufferPlus(ReplayBuffer):
    """Replay buffer with n-step returns and (optionally) prioritized replay.

    - n-step: the stored transitions are (s_t, a_t, R_t, s_{t+k}, terminated) with
      R_t = r_t + gamma r_{t+1} + ... + gamma^{k-1} r_{t+k-1}, where k = n_step, or less if the
      episode ends before. The batch contains "discounts" = gamma^k, to use in the target
      y = R + discounts * (1 - terminated) * max_a Q_target(s', a).
    - prioritized (Schaul et al., 2016): transition i is sampled with probability
      proportional to p_i^alpha, p_i = |TD error| + eps, and the batch contains importance
      sampling "weights" (normalized by their max) to correct the bias; call
      update_priorities(batch["indices"], td_errors) after each update.
      Without prioritization, the weights are all 1.

    Use push(obs, action, reward, next_obs, terminated, truncated) at every step."""

    def __init__(self, capacity, obs_shape, gamma=0.99, n_step=1, prioritized=False,
                 alpha=0.6, beta=0.4, seed=0, obs_dtype=np.float32):
        super().__init__(capacity, obs_shape, seed)
        self.obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.gamma, self.n_step = gamma, n_step
        self.prioritized, self.alpha, self.beta = prioritized, alpha, beta
        self.tree = SumTree(capacity) if prioritized else None
        self.max_priority = 1.0
        self.pending = []  # last transitions of the current episode, not yet stored

    def _store(self, obs, action, ret, next_obs, terminated, k):
        i = self.position
        super().push(obs, action, ret, next_obs, terminated)
        self.discounts[i] = self.gamma ** k
        if self.prioritized:
            self.tree.update([i], self.max_priority ** self.alpha)

    def push(self, obs, action, reward, next_obs, terminated, truncated=False):
        self.pending.append((obs, action, reward))
        if len(self.pending) == self.n_step or terminated or truncated:
            # store the oldest pending transition (all of them if the episode ends)
            while self.pending:
                ret = sum(self.gamma ** j * r for j, (_, _, r) in enumerate(self.pending))
                o, a, _ = self.pending[0]
                self._store(o, a, ret, next_obs, terminated, len(self.pending))
                self.pending.pop(0)
                if not (terminated or truncated):
                    break

    def sample(self, batch_size):
        if not self.prioritized:
            idx = self.rng.integers(0, self.size, size=batch_size)
            weights = np.ones(batch_size, dtype=np.float32)
        else:
            total = self.tree.total()
            values = (np.arange(batch_size) + self.rng.random(batch_size)) * total / batch_size
            idx = np.minimum(self.tree.find(values), self.size - 1)
            probs = self.tree.tree[idx + self.tree.capacity] / total
            weights = (self.size * probs) ** (-self.beta)
            weights = (weights / weights.max()).astype(np.float32)
        batch = self._batch(idx)
        batch["discounts"] = torch.as_tensor(self.discounts[idx], device=DEVICE)
        batch["weights"] = torch.as_tensor(weights, device=DEVICE)
        batch["indices"] = idx
        return batch

    def update_priorities(self, indices, td_errors):
        if self.prioritized:
            p = np.abs(np.asarray(td_errors)) + 1e-3
            self.max_priority = max(self.max_priority, float(p.max()))
            self.tree.update(indices, p ** self.alpha)


def evaluate_minatar(q_net, n_episodes=5, game="Breakout", epsilon=0.01, max_steps=10_000, seed=1000):
    """Mean return of the (almost) greedy policy of q_net on a MinAtar game
    (epsilon = 0.01 of random actions, as usual for Atari evaluations)."""
    env = make_minatar_env(game)
    rng = np.random.default_rng(seed)
    q_fn = torch_q_function(q_net)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        ret, done, t = 0.0, False, 0
        while not done and t < max_steps:
            a = int(rng.integers(env.action_space.n)) if rng.random() < epsilon else int(np.argmax(q_fn(obs[None])[0]))
            obs, r, terminated, truncated, _ = env.step(a)
            ret += r
            t += 1
            done = terminated or truncated
        returns.append(ret)
    return {"mean_return": float(np.mean(returns)), "success_rate": float("nan"), "returns": returns}


def train_dqn_plus(env, make_q_net, loss_fn, n_steps=300_000, gamma=0.99, lr=2.5e-4, batch_size=32,
                   buffer_size=100_000, learning_starts=5_000, train_freq=1, target_update=1_000,
                   eps_start=1.0, eps_end=0.01, eps_decay_steps=100_000, n_step=1, prioritized=False,
                   eval_every=25_000, n_eval_episodes=20, game="Breakout", seed=0, checkpoint=None):
    """DQN with options, for MinAtar (the same algorithm as the train_dqn you wrote in part B).

    - make_q_net(): returns a new Q-network;
    - loss_fn(q_net, target_net, batch) -> loss, or (loss, td_errors) (td_errors are needed
      with prioritized replay), batch being a dict from ReplayBufferPlus.sample (it contains the
      keys of ReplayBuffer.sample, plus "discounts" and "weights");
    - n_step, prioritized: options of the replay buffer (see ReplayBufferPlus).
    If `checkpoint` is a file name, the Q-network and the logger are saved there at each evaluation.
    Returns (q_net, logger)."""
    import copy

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q_net = make_q_net().to(DEVICE)
    target_net = copy.deepcopy(q_net)
    target_net.requires_grad_(False)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr, eps=1.5e-4)
    buffer = ReplayBufferPlus(buffer_size, env.observation_space.shape, gamma, n_step, prioritized,
                              seed=seed, obs_dtype=np.bool_)
    logger = TrainingLogger(n_eval_episodes, eval_fn=lambda q, n: evaluate_minatar(q, n, game))
    q_fn = torch_q_function(q_net)
    obs, _ = env.reset(seed=seed)
    ep_len, ep_ret = 0, 0.0
    for step in range(1, n_steps + 1):
        epsilon = linear_schedule(eps_start, eps_end, eps_decay_steps, step)
        if rng.random() < epsilon:
            action = int(rng.integers(env.action_space.n))
        else:
            action = int(np.argmax(q_fn(obs[None])[0]))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.push(obs, action, reward, next_obs, terminated, truncated)
        obs = next_obs
        ep_len, ep_ret = ep_len + 1, ep_ret + reward
        if terminated or truncated:
            logger.episode_end(ep_len, False, ep_ret)
            obs, _ = env.reset()
            ep_len, ep_ret = 0, 0.0
        if step >= learning_starts and step % train_freq == 0:
            if prioritized:  # anneal the importance sampling exponent to 1
                buffer.beta = linear_schedule(1.0, 0.4, n_steps, n_steps - step)
            batch = buffer.sample(batch_size)
            out = loss_fn(q_net, target_net, batch)
            loss, td_errors = out if isinstance(out, tuple) else (out, None)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10)
            optimizer.step()
            if td_errors is not None:
                buffer.update_priorities(batch["indices"], td_errors.detach().cpu().numpy())
        if step % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())
        if step % eval_every == 0:
            logger.evaluate(step, q_net)
            if checkpoint:
                save_checkpoint(checkpoint, q_net, logger)
    return q_net, logger


def save_checkpoint(path, q_net, logger):
    """Save a Q-network and its training logger in one file."""
    torch.save({"state_dict": q_net.state_dict(), "evaluations": logger.evaluations,
                "episode_lengths": logger.episode_lengths, "episode_returns": logger.episode_returns}, path)


def load_checkpoint(path, q_net):
    """Load the weights saved by save_checkpoint into q_net; returns a logger with the saved curves."""
    data = torch.load(path, map_location=DEVICE, weights_only=False)
    q_net.load_state_dict(data["state_dict"])
    logger = TrainingLogger(verbose=False)
    logger.evaluations = data["evaluations"]
    logger.episode_lengths = data["episode_lengths"]
    logger.episode_returns = data.get("episode_returns", [])
    return logger


def show_minatar_episode(q_net=None, game="Breakout", seed=0, max_frames=300, epsilon=0.01):
    """Animation of one episode of a MinAtar game played by the greedy policy of q_net
    (with epsilon = 0.01 of random actions), or by a uniformly random policy if q_net is None."""
    env = make_minatar_env(game)
    rng = np.random.default_rng(seed)
    if q_net is None:
        epsilon = 1.0
        q_fn = None
    else:
        q_fn = torch_q_function(q_net)
    obs, _ = env.reset(seed=seed)
    n_ch = obs.shape[-1]
    colors = np.vstack([[0, 0, 0], plt.get_cmap("tab10")(np.arange(n_ch))[:, :3]])
    to_rgb = lambda o: colors[np.max(o * (np.arange(n_ch) + 1), axis=-1)]
    frames, ret, done = [to_rgb(obs)], 0.0, False
    while not done and len(frames) < max_frames:
        a = int(rng.integers(env.action_space.n)) if rng.random() < epsilon else int(np.argmax(q_fn(obs[None])[0]))
        obs, r, terminated, truncated, _ = env.step(a)
        ret += r
        frames.append(to_rgb(obs))
        done = terminated or truncated
    print(f"return {ret} in {len(frames) - 1} steps" + ("" if done else " (stopped)"))
    return animate_frames(frames, interval=80)


def plot_minatar_curves(loggers, title="", window=50, band="ci"):
    """Compare MinAtar training runs. `loggers` is a dict {name: TrainingLogger}.
    Left: evaluation return vs environment steps, with a 95% confidence interval (band="ci")
    or the 25%-75% quantiles (band="quartiles"). Right: return of the training episodes
    (moving average over `window` episodes) vs environment steps."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, log in loggers.items():
        steps = [e["step"] for e in log.evaluations]
        if all("returns" in e for e in log.evaluations):
            line = _plot_evaluations(axes[0], None, steps, log.evaluations, band, name)
        else:  # old checkpoints: only the means were saved
            line, = axes[0].plot(steps, [e["mean_return"] for e in log.evaluations], "o-", ms=3, label=name)
        if len(log.episode_returns) >= window:
            plot_moving_average(axes[1], np.cumsum(log.episode_lengths), log.episode_returns, window,
                                color=line.get_color())
    axes[0].set_title("Evaluation return")
    axes[1].set_title("Training episode return (moving average)")
    axes[0].legend()
    for ax in axes:
        ax.set_xlabel("Environment steps")
    fig.suptitle(title)
    plt.show()


# --------------------------------------------------------------------------------------
# Bonus D2: Octax (CHIP-8 games in JAX). Needs: pip install octax "rejax==0.1.2" "gymnax~=0.0.9"
# --------------------------------------------------------------------------------------
def _octax_make_algo(game="pong", total_timesteps=5_000_000, num_envs=128, num_steps=32, n_evaluations=20,
                     **config):
    """PQN algorithm object (rejax) for an Octax game, with the hyperparameters of the TP."""
    from octax.agents import PQNOctax
    from octax.environments import create_environment
    from octax.wrappers import OctaxGymnaxWrapper

    class PQN(PQNOctax):
        @classmethod
        def create_agent(cls, config, env, env_params):  # rejax expects a dict {"agent": ...}
            return {"agent": PQNOctax.create_agent.__func__(cls, config, env, env_params)}

    env = OctaxGymnaxWrapper(create_environment(game)[0])
    params = dict(learning_rate=2.5e-4, num_minibatches=32, num_epochs=2, max_grad_norm=10.0,
                  eps_start=1.0, eps_end=0.01, exploration_fraction=0.1, td_lambda=0.65, gamma=0.99)
    params.update(config)
    return PQN.create(env=env, env_params=env.default_params, total_timesteps=total_timesteps,
                      num_envs=num_envs, num_steps=num_steps,
                      eval_freq=max(total_timesteps // n_evaluations, num_envs * num_steps), **params)


def octax_save(path, train_state, eval_steps, eval_returns):
    """Save the network of a trained Octax agent (`path`.msgpack) and its learning curve (`path`.npz)."""
    from flax import serialization

    with open(f"{path}.msgpack", "wb") as f:
        f.write(serialization.to_bytes(train_state.agent_ts.params))
    np.savez(f"{path}.npz", eval_steps=np.asarray(eval_steps), eval_returns=np.asarray(eval_returns))


def octax_load_pretrained(path, game="pong", **config):
    """Load an agent saved by octax_save. Returns (algo, train_state, eval_steps, eval_returns),
    like octax_train_pqn, so that octax_show_episode(algo, train_state) can play with it.
    Works on CPU (playing one episode is cheap; only training needs a GPU)."""
    import jax
    from flax import serialization

    algo = _octax_make_algo(game, **config)
    train_state = algo.init_state(jax.random.PRNGKey(0))
    with open(f"{path}.msgpack", "rb") as f:
        params = serialization.from_bytes(train_state.agent_ts.params, f.read())
    train_state = train_state.replace(agent_ts=train_state.agent_ts.replace(params=params))
    curve = np.load(f"{path}.npz")
    return algo, train_state, curve["eval_steps"], curve["eval_returns"]


def octax_train_pqn(game="pong", total_timesteps=5_000_000, num_envs=128, num_steps=32, n_evaluations=20,
                    seed=0, **config):
    """Train PQN (Gallici et al., 2024) on an Octax game with the implementation of the Octax
    authors (rejax). The whole training loop (environments + network) is compiled by JAX and runs
    on the GPU if there is one.

    Returns (algo, train_state, eval_steps, eval_returns): eval_returns[i] is the array of
    returns of the evaluation episodes after eval_steps[i] environment steps."""
    import jax

    algo = _octax_make_algo(game, total_timesteps, num_envs, num_steps, n_evaluations, **config)
    start = time.time()
    train_state, (lengths, returns) = jax.jit(algo.train)(jax.random.PRNGKey(seed))
    returns = np.asarray(jax.block_until_ready(returns))
    print(f"training time: {time.time() - start:.0f} s (including compilation)")
    eval_steps = np.linspace(0, total_timesteps, len(returns))
    return algo, train_state, eval_steps, returns


def octax_show_episode(algo, train_state, max_steps=1000, seed=0, every=2):
    """Animation of one episode played by a trained Octax agent (last frame of each observation)."""
    import jax

    env, params = algo.env, algo.env_params
    act = jax.jit(algo.make_act(train_state))
    step = jax.jit(env.step)
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset(key, params)
    frames, ret = [], 0.0
    for t in range(max_steps):
        key, k1, k2 = jax.random.split(key, 3)
        obs, state, reward, done, _ = step(k2, state, act(obs, k1), params)
        ret += float(reward)
        frame = display_frame(obs)  # no flicker, see display_frame
        frames.append(frame.T if frame.shape[0] > frame.shape[1] else frame)
        if bool(done):
            break
    print(f"return {ret} in {t + 1} steps")
    return animate_frames([np.stack([f] * 3, axis=-1) for f in frames[::every]], interval=40)


# --------------------------------------------------------------------------------------
# Bonus D2: two-player Pong (a trained agent against a copy of itself, or against a human)
# --------------------------------------------------------------------------------------
PONG_2P_ROM = str(Path(__file__).resolve().parent / "roms" / "pong_2players.ch8")
# Keys of the CHIP-8 keypad. The agent was trained on the left paddle with actions
# 0 = key 1 (up), 1 = key 4 (down), 2 = no-op; the right paddle uses C (up) and D (down).
_LEFT_KEYS, _RIGHT_KEYS = (1, 4), (12, 13)
# Screen layout of Pong (x in 0..63, y in 0..31): paddles in columns 2 (left) and 63 (right),
# score digits in rows 0..4, columns 20..23 (left player) and 41..44 (right player).
_SCORE_ROWS, _LEFT_DIGIT, _RIGHT_DIGIT = slice(0, 5), slice(20, 24), slice(41, 45)


def display_frame(obs):
    """Image to show for one Pong observation (frame, y, x), without flicker.

    CHIP-8 games draw by XOR: to move a sprite they erase it (draw it again) then draw it at its
    new place, so a single frame often catches the paddles or the ball erased, and showing the
    last frame only makes them flash; the union of the frames shows the ball twice. Instead, each
    region of the screen (left paddle, right paddle, playing field) is taken from the most recent
    of the 4 frames of the step in which something is drawn there; the score digits, which do not
    move, are the union of the frames. It only changes the display, not what the agent sees."""
    obs = np.asarray(obs, dtype=float)
    image = np.zeros(obs.shape[1:])
    regions = [(slice(None), slice(0, 5)), (slice(None), slice(59, 64)), (slice(5, None), slice(5, 59))]
    for rows, cols in regions:
        part = obs[:, rows, cols]
        drawn = np.nonzero(part.reshape(len(part), -1).any(axis=1))[0]
        if len(drawn):
            image[rows, cols] = part[drawn[-1]]
    image[0:5, 5:59] = obs[:, 0:5, 5:59].max(axis=0)  # score digits (and the ball when it is at the top)
    return image


def mirror_pong_observation(obs):
    """What the right player would see if it were the left one. `obs` has the axes
    (frame, y, x), like the observations of the trained agent. The frames are mirrored
    left-right with a shift (x -> 65 - x), so that the right paddle (column 63) lands in
    column 2 like the left paddle; then the two score digits are copied back unmirrored and
    swapped, so that the digits stay readable and each player sees its own score on the left.
    Finally the flicker of its paddle is corrected (see the comment in the code)."""
    import jax.numpy as jnp

    width = obs.shape[2]
    x = 65 - jnp.arange(width)
    mirrored = jnp.where((x < width)[None, None, :], obs[:, :, jnp.clip(x, 0, width - 1)], 0)
    # erase the mirrored digits (they land in columns 65 - x: 21..24 and 42..45), not the whole rows
    mirrored = mirrored.at[:, _SCORE_ROWS, 20:26].set(0).at[:, _SCORE_ROWS, 41:47].set(0)
    mirrored = mirrored.at[:, _SCORE_ROWS, _LEFT_DIGIT].set(obs[:, _SCORE_ROWS, _RIGHT_DIGIT])
    mirrored = mirrored.at[:, _SCORE_ROWS, _RIGHT_DIGIT].set(obs[:, _SCORE_ROWS, _LEFT_DIGIT])
    # The game redraws the right paddle at another moment than the left one (XOR drawing): it is
    # drawn in ~52% of the frames, against ~73% for the left paddle the agent was trained with.
    # Without correction the copy sees its own paddle less often than in training and plays much
    # worse (it lost 10 games out of 10 against the original). So in the frames where its paddle
    # is erased, we show it at its last drawn position (then each side wins about half of the games).
    band = mirrored[:, :, 0:5]
    for f in range(1, band.shape[0]):
        band = band.at[f].set(jnp.where(band[f].any(), band[f], band[f - 1]))
    mirrored = mirrored.at[:, :, 0:5].set(band)
    return mirrored.astype(obs.dtype)


def make_pong_2players():
    """The two-player Pong ROM as an OctaxEnv (same settings as Octax's one-player Pong).
    Returns (env, step) where step(state, left_action, right_action) presses one key per player
    (action 0 = up, 1 = down, 2 = nothing) and returns (state, obs, reward, done); obs has the
    axes (frame, y, x) like the observations of the trained agent, and the reward is from the
    left player's point of view."""
    import jax
    import jax.numpy as jnp
    from octax.env import OctaxEnv
    from octax.environments import pong

    env = OctaxEnv(rom_path=PONG_2P_ROM, score_fn=pong.score_fn, terminated_fn=pong.terminated_fn,
                   action_set=pong.action_set, disable_delay=getattr(pong, "disable_delay", True),
                   startup_instructions=getattr(pong, "startup_instructions", 0))
    left_keys, right_keys = jnp.array(_LEFT_KEYS), jnp.array(_RIGHT_KEYS)

    @jax.jit
    def step(state, left_action, right_action):
        keypad = jnp.zeros(16, dtype=jnp.bool_)
        keypad = jnp.where(left_action < 2, keypad.at[left_keys[jnp.minimum(left_action, 1)]].set(True), keypad)
        keypad = jnp.where(right_action < 2, keypad.at[right_keys[jnp.minimum(right_action, 1)]].set(True), keypad)
        state, obs, reward, terminated, truncated, _ = env.step(state.replace(keypad=keypad), env.num_actions - 1)
        state = state.replace(keypad=jnp.zeros(16, dtype=jnp.bool_))
        return state, obs.transpose(0, 2, 1), reward, terminated | truncated

    return env, step


def octax_self_play(algo, train_state, max_steps=2000, seed=0, every=2):
    """A game of two-player Pong between the trained agent (left paddle) and a copy of itself
    (right paddle, playing on the mirrored screen). Returns an HTML animation; prints the score."""
    import jax

    env, step = make_pong_2players()
    act = jax.jit(algo.make_act(train_state))
    key = jax.random.PRNGKey(seed)
    state, obs, _ = env.reset(key)
    obs = obs.transpose(0, 2, 1)
    frames, total = [], 0.0
    for t in range(max_steps):
        key, k1, k2 = jax.random.split(key, 3)
        a_left, a_right = act(obs, k1), act(mirror_pong_observation(obs), k2)
        state, obs, reward, done = step(state, a_left, a_right)
        total += float(reward)
        if t % every == 0:
            frames.append(np.stack([display_frame(obs)] * 3, axis=-1))
        if bool(done):
            break
    v = int(state.V[14])
    print(f"score left {v // 10} - right {v % 10} after {t + 1} steps")
    return animate_frames(frames, interval=40)


# --------------------------------------------------------------------------------------
# Bonus D2: comparing two Pong strategies
# --------------------------------------------------------------------------------------
def pong_follow_policy(obs, key=None):
    """Scripted strategy: move the paddle towards the height of the ball. Like every Pong
    strategy here, it plays the left paddle and takes an observation (frame, y, x)."""
    import jax.numpy as jnp

    frame = obs.max(axis=0)  # union of the 4 frames (the paddle flickers)
    ys = jnp.arange(frame.shape[0])
    paddle, ball = frame[:, 0:5].any(axis=1), frame[5:, 5:59].any(axis=1)
    paddle_y = (ys * paddle).sum() / jnp.maximum(paddle.sum(), 1)
    ball_y = (ys[5:] * ball).sum() / jnp.maximum(ball.sum(), 1)
    action = jnp.where(ball_y < paddle_y - 1, 0, jnp.where(ball_y > paddle_y + 1, 1, 2))
    return jnp.where(ball.any(), action, 2)


def pong_random_policy(obs, key):
    """Uniformly random actions."""
    import jax

    return jax.random.randint(key, (), 0, 3)


def pong_policy(spec):
    """A Pong strategy from its description: "follow" (pong_follow_policy), "random", or the
    path (without extension) of an agent saved by octax_save. Returns a function
    policy(obs, key) -> action (0 = up, 1 = down, 2 = nothing) for the left paddle, where obs has
    the axes (frame, y, x); the right paddle is played by giving it mirror_pong_observation(obs).
    Any function with this signature (written with jax.numpy) can be benchmarked."""
    if spec == "follow":
        return pong_follow_policy
    if spec == "random":
        return pong_random_policy
    algo, train_state, _, _ = octax_load_pretrained(spec, "pong")
    return algo.make_act(train_state)


def pong_match(left, right, n_games=32, max_steps=4000, seed=0):
    """Play n_games games of two-player Pong in parallel (jax.vmap) between the strategies
    `left` and `right` (functions of pong_policy; `right` sees the mirrored screen).
    Returns an array (n_games, 2) of final scores (left, right); a game still running after
    max_steps steps is stopped with its current score."""
    import jax

    env, step = make_pong_2players()
    keys = jax.random.split(jax.random.PRNGKey(seed), n_games + 1)
    key, states, obs = keys[0], *jax.vmap(env.reset)(keys[1:])[:2]
    obs = obs.transpose(0, 1, 3, 2)  # (game, frame, y, x)

    @jax.jit
    def play(states, obs, key):
        key, k1, k2 = jax.random.split(key, 3)
        a_left = jax.vmap(left)(obs, jax.random.split(k1, n_games))
        a_right = jax.vmap(lambda o, k: right(mirror_pong_observation(o), k))(obs, jax.random.split(k2, n_games))
        states, obs, _, done = jax.vmap(step)(states, a_left, a_right)
        return states, obs, done, key

    finished = np.zeros(n_games, dtype=bool)
    scores = np.zeros((n_games, 2), dtype=int)
    for t in range(max_steps):
        states, obs, done, key = play(states, obs, key)
        v = np.asarray(states.V[:, 14])
        live = ~finished
        scores[live] = np.stack([v // 10, v % 10], axis=1)[live]
        finished |= np.asarray(done)
        if finished.all():
            break
    if not finished.all():
        print(f"{(~finished).sum()} games stopped after {max_steps} steps (current score kept)")
    return scores


def pong_benchmark(a, b, n_games=64, max_steps=4000, seed=0, names=("A", "B")):
    """Compare two Pong strategies a and b (see pong_policy). Each plays half of the games on
    each side, since the two sides of the screen are not exactly symmetric. Prints and returns
    the win rate of a and the mean point difference (a minus b), with 95% confidence intervals."""
    half = n_games // 2
    s1 = pong_match(a, b, half, max_steps, seed)  # a on the left
    s2 = pong_match(b, a, half, max_steps, seed + 1)[:, ::-1]  # a on the right
    scores = np.concatenate([s1, s2])  # columns: (a, b)
    win = np.sign(scores[:, 0] - scores[:, 1])  # 1 win, 0 draw, -1 loss of a
    diff = scores[:, 0] - scores[:, 1]
    n = len(scores)
    rate = (win > 0).mean() + 0.5 * (win == 0).mean()  # draws count one half
    ci = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(n)
    out = {"win_rate": rate, "win_rate_ci": ci((win + 1) / 2), "point_diff": diff.mean(),
           "point_diff_ci": ci(diff), "scores": scores}
    a_name, b_name = names
    print(f"{n} games, {a_name} vs {b_name}: {a_name} wins {(win > 0).sum()}, {b_name} wins {(win < 0).sum()}, "
          f"draws {(win == 0).sum()}")
    print(f"  win rate of {a_name}: {rate:.2f} +- {out['win_rate_ci']:.2f}  "
          f"(as left: {(s1[:, 0] > s1[:, 1]).mean():.2f}, as right: {(s2[:, 0] > s2[:, 1]).mean():.2f})")
    print(f"  mean point difference {a_name} - {b_name}: {diff.mean():+.2f} +- {out['point_diff_ci']:.2f}")
    return out
