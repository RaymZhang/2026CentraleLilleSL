"""
Helper functions for TP2.1 (tabular Q-learning on Blackjack).

You do not need to modify this file. Each function is explained in the notebook
before it is used; `help(function)` prints its documentation.
"""

from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

STAND, HIT = 0, 1
# Card values of an infinite deck: ace = 1, 2..9, and 10 for 10/jack/queen/king.
DECK = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]
# Display order of the dealer's card (ace on the right, as in most blackjack charts).
DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
DEALER_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
PLAYER_SUMS = {0: range(4, 22), 1: range(12, 22)}  # possible values without / with usable ace

QSTAR_PATH = Path(__file__).resolve().parent / "data" / "blackjack_qstar.npz"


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
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "image.interpolation": "nearest",
    })


def draw_card(np_random):
    """Draw one card from an infinite deck with the random generator `np_random`.

    Returns an int in 1..10 (1 = ace, 10 = ten, jack, queen or king, with probability 4/13)."""
    return int(np_random.choice(DECK))


# --------------------------------------------------------------------------------------
# Optimal values (computed exactly by dynamic programming, see the notebook)
# --------------------------------------------------------------------------------------
def load_qstar(path=QSTAR_PATH):
    """Load the exact optimal action-value function of the Blackjack MDP.

    Returns a dict with
      "Q"      : array (32, 11, 2, 2), Q[player_sum, dealer_card, usable_ace, action],
                 NaN for impossible states,
      "V"      : array (32, 11, 2), V*(s) = max_a Q*(s, a),
      "policy" : array (32, 11, 2), optimal action (0 = stand, 1 = hit), -1 if impossible,
      "v0"     : float, expected reward of the optimal policy (before the cards are dealt).
    """
    d = np.load(path)
    return {"Q": d["Q"], "V": d["V"], "policy": d["policy"], "v0": float(d["v0"])}


def q_dict_to_array(q_values):
    """Convert a Q-table stored as a dict {obs: array([Q(obs, stand), Q(obs, hit)])}
    into an array of shape (32, 11, 2, 2) indexed like load_qstar()["Q"].
    States that are not in the dict get the value 0 (the initial value of the agent)."""
    Q = np.zeros((32, 11, 2, 2))
    for obs, values in q_values.items():
        Q[obs] = values
    return Q


def _reachable(Qstar):
    return ~np.isnan(Qstar[..., 0])


def compare_to_optimal(Q, qstar):
    """Distance between a Q-table `Q` (array (32, 11, 2, 2)) and the optimal one.

    Returns a dict with
      "mean_abs_error"  : average of |Q(s, a) - Q*(s, a)| over all possible (s, a),
      "n_mistakes"      : number of states where argmax_a Q(s, a) is not an optimal action,
      "max_regret"      : max over these states of Q*(s, pi*(s)) - Q*(s, greedy(s)),
                          i.e. how much expected reward is lost by the worst mistake.
    """
    Qs = qstar["Q"]
    mask = _reachable(Qs)
    greedy = np.argmax(Q, axis=-1)
    q_greedy = np.take_along_axis(np.nan_to_num(Qs), greedy[..., None], axis=-1)[..., 0]
    gap = np.nan_to_num(qstar["V"]) - q_greedy
    mistakes = mask & (gap > 1e-12)
    return {
        "mean_abs_error": float(np.abs(Q - Qs)[mask].mean()),
        "n_mistakes": int(mistakes.sum()),
        "max_regret": float(gap[mistakes].max()) if mistakes.any() else 0.0,
    }


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def _grid(values, usable):
    rows = list(PLAYER_SUMS[usable])[::-1]  # 21 on top
    return rows, np.array([[values[s, d, usable] for d in DEALER_CARDS] for s in rows], dtype=float)


def plot_value_and_policy(Q, title="", qstar=None):
    """Plot a Q-table (array (32, 11, 2, 2)): the value max_a Q(s, a) and the greedy policy,
    without and with a usable ace. Rows = player's sum, columns = dealer's visible card.

    If `qstar` (output of load_qstar) is given, the states where the greedy policy is not
    optimal are marked with a red cross."""
    V = np.max(Q, axis=-1)
    policy = np.argmax(Q, axis=-1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), gridspec_kw={"height_ratios": [18, 10]})
    for usable in (0, 1):
        rows, v = _grid(V, usable)
        _, p = _grid(policy, usable)
        ax = axes[usable, 0]
        im = ax.imshow(v, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(("Usable ace" if usable else "No usable ace") + r": $\max_a Q(s,a)$")
        fig.colorbar(im, ax=ax)
        ax = axes[usable, 1]
        ax.imshow(p, cmap=ListedColormap(["#4c9be8", "#f2b134"]), vmin=0, vmax=1, aspect="auto")
        for i in range(len(rows)):
            for j in range(10):
                ax.text(j, i, "H" if p[i, j] else "S", ha="center", va="center", fontsize=8)
        if qstar is not None:
            _, opt = _grid(qstar["policy"], usable)
            _, gap = _grid(np.nan_to_num(qstar["Q"][..., 1] - qstar["Q"][..., 0]), usable)
            bad = (p != opt) & (np.abs(gap) > 1e-12)
            ii, jj = np.nonzero(bad)
            ax.scatter(jj, ii, marker="x", s=200, c="red", linewidths=2)
        ax.set_title(("Usable ace" if usable else "No usable ace") + ": greedy policy (S = stand, H = hit)")
        for ax in axes[usable]:
            ax.set_xticks(range(10), DEALER_LABELS)
            ax.set_yticks(range(len(rows)), rows)
            ax.set_xlabel("Dealer's visible card")
            ax.set_ylabel("Player's sum")
    fig.suptitle(title)
    plt.show()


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


def moving_average(x, window):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_training(episode_returns, training_error, history=None, qstar=None, window=5000):
    """Learning curves of the Q-learning agent.

    - episode_returns : list of the returns (final rewards) of the training episodes,
    - training_error  : list of the TD errors of all updates,
    - history         : optional list of (episode, compare_to_optimal(...) dict) pairs,
    - qstar           : optional, to draw the optimal expected reward v0.
    Curves are smoothed with a moving average over `window` points, with a shaded 95%
    confidence interval of each window mean."""
    n = 3 if history else 2
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.5))
    plot_moving_average(axes[0], None, episode_returns, window, label="Q-learning (with exploration)")
    if qstar is not None:
        axes[0].axhline(qstar["v0"], color="k", ls="--", label=r"Optimal policy $\pi^\star$")
        axes[0].legend()
    axes[0].set_title("Episode return (moving average)")
    axes[0].set_xlabel("Episode")
    plot_moving_average(axes[1], None, np.abs(training_error), window)
    axes[1].set_title("Absolute TD error (moving average)")
    axes[1].set_xlabel("Update")
    if history:
        eps = [h[0] for h in history]
        ax = axes[2]
        ax.plot(eps, [h[1]["mean_abs_error"] for h in history], "b-", label=r"Mean $|Q - Q^\star|$")
        ax.set_xlabel("Episode")
        ax.set_ylabel(r"Mean $|Q - Q^\star|$", color="b")
        ax2 = ax.twinx()
        ax2.plot(eps, [h[1]["n_mistakes"] for h in history], "r-")
        ax2.set_ylabel("States with a non-optimal action", color="r")
        ax2.spines["right"].set_visible(True)
        ax.set_title(r"Distance to $Q^\star$")
    for ax in axes:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 3))
    plt.show()


# --------------------------------------------------------------------------------------
# Evaluation and tests
# --------------------------------------------------------------------------------------
def evaluate_policy(env, policy, n_episodes=100_000, seed=0):
    """Play `n_episodes` games with `policy` (a function obs -> action) on `env`.

    Returns (mean reward, half-width of a 95% confidence interval)."""
    rewards = np.zeros(n_episodes)
    obs, _ = env.reset(seed=seed)
    for i in range(n_episodes):
        if i > 0:
            obs, _ = env.reset()
        done = False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
        rewards[i] = reward
    return rewards.mean(), 1.96 * rewards.std() / np.sqrt(n_episodes)


def threshold_policy(t):
    """Threshold policy: hit if the player's sum is <= t, stand otherwise."""
    return lambda obs: HIT if obs[0] <= t else STAND


def test_blackjack_env(env_class, n_episodes=200_000):
    """Check an implementation of the Blackjack environment.

    1. reset/step return objects of the right type and inside the observation space;
    2. some hand-made situations give the expected rewards;
    3. the mean reward of the threshold policy t = 16 and of the optimal policy agree
       with gymnasium's Blackjack-v1 with sab=False, natural=False (same rules) up to the
       Monte Carlo error."""
    env = env_class()
    obs, info = env.reset(seed=0)
    assert isinstance(obs, tuple) and len(obs) == 3, f"reset must return a tuple of 3 ints, got {obs!r}"
    assert isinstance(info, dict), "reset must return (obs, info) with info a dict"
    assert env.observation_space.contains(tuple(int(x) for x in obs)), f"{obs} not in the observation space"
    out = env.step(HIT)
    assert len(out) == 5, "step must return (obs, reward, terminated, truncated, info)"
    print("1. types: OK")

    # 2. hand-made situations
    def situation(player, dealer, action, draws=()):
        env.reset(seed=0)
        env.player, env.dealer = list(player), list(dealer)
        cards = iter(draws)
        env.np_random = _FixedDraws(cards, env.np_random)
        return env.step(action)

    o, r, te, _, _ = situation([10, 5], [10, 7], HIT, draws=[10])
    assert te and r == -1, f"player 15 hits a 10 -> bust, expected reward -1 and terminated, got {r}, {te}"
    o, r, te, _, _ = situation([1, 5], [10, 7], HIT, draws=[10])
    assert not te and r == 0 and o == (16, 10, 0), f"A+5 hits a 10 -> hard 16, expected obs (16, 10, 0), got {o}"
    o, r, te, _, _ = situation([10, 8], [10, 7], STAND)
    assert te and r == 1, f"18 against dealer 17 -> expected +1, got {r}"
    o, r, te, _, _ = situation([10, 7], [10, 7], STAND)
    assert te and r == 0, f"17 against dealer 17 -> expected 0, got {r}"
    o, r, te, _, _ = situation([10, 6], [10, 7], STAND)
    assert te and r == -1, f"16 against dealer 17 -> expected -1, got {r}"
    o, r, te, _, _ = situation([10, 6], [10, 2], STAND, draws=[10])
    assert te and r == 1, f"dealer 12 draws a 10 -> busts, expected +1, got {r}"
    o, r, te, _, _ = situation([10, 6], [1, 5], STAND, draws=[1])
    assert te and r == -1, f"dealer A+5 (soft 16) draws an ace -> soft 17, stands, expected -1, got {r}"
    o, r, te, _, _ = situation([1, 10], [10, 5], STAND, draws=[6])
    assert te and r == 0, f"21 (ace + 10) against dealer 21 -> no special natural rule, expected 0, got {r}"
    print("2. hand-made situations: OK")

    # 3. statistical comparison with gymnasium's implementation
    qstar = load_qstar()
    optimal = lambda obs: int(qstar["policy"][obs])
    for name, policy in [("threshold t=16", threshold_policy(16)), ("optimal policy", optimal)]:
        m1, c1 = evaluate_policy(env_class(), policy, n_episodes, seed=1)
        m2, c2 = evaluate_policy(gym.make("Blackjack-v1", sab=False, natural=False), policy, n_episodes, seed=2)
        ok = abs(m1 - m2) <= 1.5 * np.hypot(c1, c2)
        print(f"   {name:15s}: your env {m1:+.4f} +- {c1:.4f} | Blackjack-v1 {m2:+.4f} +- {c2:.4f}"
              + ("" if ok else "   <-- too different!"))
        assert ok, "the mean rewards differ more than the Monte Carlo error: check your rules"
    print("3. comparison with gymnasium's Blackjack-v1: OK")


class _FixedDraws:
    """Random generator whose `choice` returns predefined cards first (used by the tests)."""

    def __init__(self, cards, rng):
        self.cards, self.rng = cards, rng

    def choice(self, deck, *args, **kwargs):
        try:
            return next(self.cards)
        except StopIteration:
            return self.rng.choice(deck, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.rng, name)
