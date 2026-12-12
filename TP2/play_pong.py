"""
Play two-player CHIP-8 Pong against the PQN agent trained with Octax (bonus D2 of TP2.2).

    python play_pong.py                       # you (right paddle) against the agent (left paddle)
    python play_pong.py --self-play           # watch the agent play against a copy of itself
    python play_pong.py --side left           # you play the left paddle
    python play_pong.py --self-play --loop    # games one after the other, until you quit

Any two players (an agent saved by octax_save, given by its path without extension,
"follow" = scripted paddle that follows the ball, "random", or "human"):
    python play_pong.py --left pretrained/octax_pong_pqn --right my_agent    # watch two networks
    python play_pong.py --left my_agent --right follow --benchmark 64        # no window: 64 games,
        # each player on each side for half of them, win rate and point difference with 95% CI

Colours: blue = left player, red = right player (paddle and score); --dark for white on black.
Controls: Up / Down arrows (or W / S). Space (or P) pauses / resumes, R starts a new game,
Esc or closing the window quits. First to 9 points wins; the game then waits for R (or, with
--loop, starts a new game by itself).

Needs a local window (it does not work on Colab), pygame, and the Octax packages:
    pip install pygame "jax==0.10.0" octax opencv-python-headless "rejax==0.1.2" "gymnax~=0.0.9"
and the pretrained agent pretrained/octax_pong_pqn.msgpack / .npz (see the notebook).
"""

import argparse

import jax
import numpy as np
import pygame

from tp22_utils import (
    display_frame,
    make_pong_2players,
    mirror_pong_observation,
    pong_benchmark,
    pong_policy,
)

UP, DOWN, NOTHING = 0, 1, 2

# Colours (RGB). A light background stays readable on a projector, where black looks grey.
# Each side has its own colour, used for its paddle and its score digit.
PROJECTOR = {
    "background": (255, 255, 255),
    "field": (25, 25, 25),
    "left": (0, 85, 230),
    "right": (225, 45, 20),
}
DARK = {
    "background": (0, 0, 0),
    "field": (255, 255, 255),
    "left": (255, 255, 255),
    "right": (255, 255, 255),
}


def colour_frame(frame, colours):
    """(32, 64) array of 0/1 -> (64, 32, 3) uint8 image for pygame (x first)."""
    on = frame > 0.5
    side = np.full(frame.shape, "field", dtype=object)
    side[:, 0:5] = side[0:5, 20:24] = "left"  # left paddle and left score digit
    side[:, 59:64] = side[0:5, 41:45] = "right"  # right paddle and right score digit
    image = np.empty(frame.shape + (3,), dtype=np.uint8)
    image[:] = colours["background"]
    for name in ("field", "left", "right"):
        image[on & (side == name)] = colours[name]
    return image.transpose(1, 0, 2)


def human_action(keys):
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        return UP
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        return DOWN
    return NOTHING


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--agent",
        default="pretrained/octax_pong_pqn",
        help="pretrained agent (without extension)",
    )
    parser.add_argument(
        "--side", choices=["left", "right"], default="right", help="your paddle"
    )
    parser.add_argument(
        "--self-play", action="store_true", help="agent against a copy of itself"
    )
    parser.add_argument(
        "--left", help='left player: agent path, "follow", "random" or "human" (overrides --side / --self-play)'
    )
    parser.add_argument("--right", help="right player (same choices as --left)")
    parser.add_argument(
        "--benchmark", type=int, default=0, metavar="N", help="no window: play N games between --left and --right"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="environment steps per second (15 = real CHIP-8 speed)",
    )
    parser.add_argument(
        "--scale", type=int, default=12, help="size of a CHIP-8 pixel on screen"
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="start a new game when a game ends (until you quit)",
    )
    parser.add_argument(
        "--dark", action="store_true", help="original white-on-black display"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="stop after this many steps (0 = until the end)",
    )
    args = parser.parse_args()

    # Who plays each paddle: --left / --right, otherwise from --side and --self-play
    left_spec = args.left or ("human" if args.side == "left" and not args.self_play else args.agent)
    right_spec = args.right or ("human" if args.side == "right" and not args.self_play else args.agent)
    if args.benchmark:
        if "human" in (left_spec, right_spec):
            raise SystemExit("--benchmark needs two non-human players (--left and --right)")
        pong_benchmark(pong_policy(left_spec), pong_policy(right_spec), args.benchmark,
                       names=(left_spec, right_spec))
        return
    loaded = {}  # load each agent once, even if it plays both sides

    def player(spec, mirrored):
        if spec == "human":
            return None
        if spec not in loaded:
            loaded[spec] = pong_policy(spec)
        policy = loaded[spec]
        if mirrored:  # the right player sees the mirrored screen, as if it were on the left
            return jax.jit(lambda obs, k: policy(mirror_pong_observation(obs), k))
        return jax.jit(policy)

    left_player, right_player = player(left_spec, False), player(right_spec, True)
    env, step = make_pong_2players()

    pygame.init()
    screen = pygame.display.set_mode((64 * args.scale, 32 * args.scale))
    pygame.display.set_caption(
        f"CHIP-8 Pong — left (blue): {left_spec}  vs  right (red): {right_spec}"
    )
    clock = pygame.time.Clock()

    key = jax.random.PRNGKey(0)

    def new_game(key):
        state, obs, _ = env.reset(key)
        return state, obs.transpose(
            0, 2, 1
        )  # (frame, y, x), like the observations of the agent

    font = pygame.font.Font(None, 4 * args.scale)
    colours = DARK if args.dark else PROJECTOR

    def show(obs, message=None):
        surface = pygame.surfarray.make_surface(
            colour_frame(display_frame(obs), colours)
        )  # no flicker
        screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
        if message:  # banner in the middle of the screen
            text = font.render(message, True, colours["background"])
            box = text.get_rect(center=screen.get_rect().center).inflate(
                2 * args.scale, args.scale
            )
            pygame.draw.rect(screen, colours["field"], box)
            screen.blit(text, text.get_rect(center=box.center))
        pygame.display.flip()

    state, obs = new_game(key)
    t, running, paused, game_over, wins = 0, True, False, False, {"left": 0, "right": 0}
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False
            elif (
                event.type == pygame.KEYDOWN
                and event.key in (pygame.K_SPACE, pygame.K_p)
                and not game_over
            ):
                paused = not paused
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:  # new game
                key, k = jax.random.split(key)
                state, obs = new_game(k)
                paused = game_over = False
        if paused or game_over:
            show(
                obs,
                "Paused - Space to resume, R to restart"
                if paused
                else "Game over - R: new game, Esc: quit",
            )
            clock.tick(args.fps)
            continue
        key, k1, k2 = jax.random.split(key, 3)
        human = human_action(pygame.key.get_pressed())
        left = int(left_player(obs, k1)) if left_player else human
        right = int(right_player(obs, k2)) if right_player else human
        state, obs, reward, done = step(state, left, right)

        show(obs)
        clock.tick(args.fps)

        t += 1
        if bool(done):
            v = int(state.V[14])
            wins["left" if v // 10 > v % 10 else "right"] += 1
            print(
                f"game over: left {v // 10} - right {v % 10}  |  games won: left {wins['left']}, right {wins['right']}"
            )
            if args.loop:
                pygame.time.wait(1000)  # short pause, then a new game
                key, k = jax.random.split(key)
                state, obs = new_game(k)
            else:
                game_over = True  # wait for R (new game) or Esc
        if args.max_steps and t >= args.max_steps:
            running = False
    pygame.quit()


if __name__ == "__main__":
    main()
