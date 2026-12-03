"""
Play two-player CHIP-8 Pong against the PQN agent trained with Octax (bonus D2 of TP2.2).

    python play_pong.py                       # you (right paddle) against the agent (left paddle)
    python play_pong.py --self-play           # watch the agent play against a copy of itself
    python play_pong.py --side left           # you play the left paddle
    python play_pong.py --self-play --loop    # games one after the other, until you quit

Controls: Up / Down arrows (or W / S). Esc or closing the window quits. First to 9 points wins.

Needs a local window (it does not work on Colab), pygame, and the Octax packages:
    pip install pygame "jax==0.10.0" octax opencv-python-headless "rejax==0.1.2" "gymnax~=0.0.9"
and the pretrained agent pretrained/octax_pong_pqn.msgpack / .npz (see the notebook).
"""

import argparse

import jax
import numpy as np
import pygame

from tp22_utils import display_frame, make_pong_2players, mirror_pong_observation, octax_load_pretrained

UP, DOWN, NOTHING = 0, 1, 2


def human_action(keys):
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        return UP
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        return DOWN
    return NOTHING


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="pretrained/octax_pong_pqn", help="pretrained agent (without extension)")
    parser.add_argument("--side", choices=["left", "right"], default="right", help="your paddle")
    parser.add_argument("--self-play", action="store_true", help="agent against a copy of itself")
    parser.add_argument("--fps", type=int, default=15, help="environment steps per second (15 = real CHIP-8 speed)")
    parser.add_argument("--scale", type=int, default=12, help="size of a CHIP-8 pixel on screen")
    parser.add_argument("--loop", action="store_true", help="start a new game when a game ends (until you quit)")
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = until the end)")
    args = parser.parse_args()

    algo, train_state, _, _ = octax_load_pretrained(args.agent, "pong")
    act = jax.jit(algo.make_act(train_state))
    env, step = make_pong_2players()

    pygame.init()
    screen = pygame.display.set_mode((64 * args.scale, 32 * args.scale))
    pygame.display.set_caption("CHIP-8 Pong — " + ("agent vs agent" if args.self_play else f"you ({args.side}) vs agent"))
    clock = pygame.time.Clock()

    key = jax.random.PRNGKey(0)

    def new_game(key):
        state, obs, _ = env.reset(key)
        return state, obs.transpose(0, 2, 1)  # (frame, y, x), like the observations of the agent

    state, obs = new_game(key)
    t, running, wins = 0, True, {"left": 0, "right": 0}
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
        key, k1, k2 = jax.random.split(key, 3)
        agent_left = int(act(obs, k1))  # the agent was trained on the left paddle
        agent_right = int(act(mirror_pong_observation(obs), k2))  # a copy sees the mirrored screen
        human = human_action(pygame.key.get_pressed())
        if args.self_play:
            left, right = agent_left, agent_right
        elif args.side == "right":
            left, right = agent_left, human
        else:
            left, right = human, agent_right
        state, obs, reward, done = step(state, left, right)

        frame = (display_frame(obs) * 255).astype(np.uint8)  # (32, 64), without flicker
        surface = pygame.surfarray.make_surface(np.repeat(frame.T[:, :, None], 3, axis=2))
        screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)

        t += 1
        if bool(done):
            v = int(state.V[14])
            wins["left" if v // 10 > v % 10 else "right"] += 1
            print(f"game over: left {v // 10} - right {v % 10}  |  games won: left {wins['left']}, right {wins['right']}")
            if args.loop:
                pygame.time.wait(1000)  # short pause, then a new game
                key, k = jax.random.split(key)
                state, obs = new_game(k)
            else:
                running = False
        if args.max_steps and t >= args.max_steps:
            running = False
    pygame.quit()


if __name__ == "__main__":
    main()
