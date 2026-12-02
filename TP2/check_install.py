"""
Check that everything needed for TP2.1 / TP2.2 is installed.

    python check_install.py          # base TP (TP2.1 and TP2.2 without the bonus)
    python check_install.py --bonus  # also the bonus of TP2.2

In a notebook:  from check_install import check; check()
"""

import importlib
import sys

BASE = ["numpy", "matplotlib", "sklearn", "torch", "tqdm", "gymnasium", "pygame"]
BONUS = ["minatar"]


def _version(name):
    module = importlib.import_module(name)
    return getattr(module, "__version__", "?")


def check(bonus=False, verbose=True):
    problems = []
    say = print if verbose else (lambda *a, **k: None)
    say(f"python {sys.version.split()[0]}")
    for name in BASE + (BONUS if bonus else []):
        try:
            say(f"  {name:12s} {_version(name)}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"cannot import {name} ({e.__class__.__name__}: {e})")

    if sys.version_info < (3, 10):
        problems.append("Python >= 3.10 is required")

    try:
        import gymnasium as gym

        if int(gym.__version__.split(".")[0]) < 1:
            problems.append(f"gymnasium >= 1.0 is required (found {gym.__version__})")
        env = gym.make("Blackjack-v1")
        env.reset(seed=0)
        env.step(0)
        env = gym.make("MountainCar-v0", render_mode="rgb_array")
        env.reset(seed=0)
        for _ in range(5):
            env.step(env.action_space.sample())
        frame = env.render()
        assert frame.shape[-1] == 3, "rendering did not return an RGB image"
        env.close()
        say("  gymnasium environments Blackjack-v1 and MountainCar-v0 (with rendering): OK")
    except Exception as e:  # noqa: BLE001
        problems.append(f"gymnasium environments do not work ({e.__class__.__name__}: {e})")

    try:
        import torch

        net = torch.nn.Linear(2, 3)
        loss = net(torch.randn(4, 2)).pow(2).mean()
        loss.backward()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        say(f"  torch forward/backward: OK (device available: {device}, {torch.get_num_threads()} CPU threads)")
    except Exception as e:  # noqa: BLE001
        problems.append(f"torch does not work ({e.__class__.__name__}: {e})")

    if bonus:
        try:
            import gymnasium as gym
            from minatar.gym import register_envs

            if "MinAtar/Breakout-v1" not in gym.registry:
                register_envs()
            env = gym.make("MinAtar/Breakout-v1")
            env.reset(seed=0)
            env.step(0)
            say("  MinAtar Breakout: OK")
        except Exception as e:  # noqa: BLE001
            problems.append(f"MinAtar does not work ({e.__class__.__name__}: {e})")

    if problems:
        say("\nPROBLEMS (see INSTALL.md):")
        for p in problems:
            say("  - " + p)
    else:
        say("\nEverything is OK.")
    return not problems


if __name__ == "__main__":
    sys.exit(0 if check(bonus="--bonus" in sys.argv) else 1)
