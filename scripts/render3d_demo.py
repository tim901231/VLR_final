"""Roll out GreedyHumanModel agents and render them with Renderer3D.

Usage: python scripts/render3d_demo.py --layout cramped_room --steps 200 --out ../renders
"""
import argparse, os, time

import imageio.v2 as imageio
import numpy as np

from overcooked_ai_py.agents.agent import AgentPair, GreedyHumanModel
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.planning.planners import NO_COUNTERS_PARAMS, MediumLevelActionManager
from overcooked_ai_py.visualization.renderer_3d import Renderer3D


def rollout(layout, steps):
    mdp = OvercookedGridworld.from_layout_name(layout)
    mlam = MediumLevelActionManager.from_pickle_or_compute(mdp, NO_COUNTERS_PARAMS, force_compute=False)
    env = OvercookedEnv.from_mdp(mdp, horizon=steps, info_level=0)
    traj = env.get_rollouts(AgentPair(GreedyHumanModel(mlam), GreedyHumanModel(mlam)), 1, info=False)
    states = list(traj["ep_states"][0])
    rews = np.cumsum([0] + list(np.asarray(traj["ep_rewards"][0]).ravel()))[: len(states)]
    return mdp, states, float(traj["ep_returns"][0]), rews


def bench(mdp, states, w, h, ss, n=300):
    r = Renderer3D(mdp, width=w, height=h, ss=ss)
    for i in range(10):
        r.render(states[i % len(states)])
    t0 = time.perf_counter()
    for i in range(n):
        s = states[1 + i % (len(states) - 1)]
        r.render(s, states[i % (len(states) - 1)], 0.5)
    return n / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="cramped_room")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--out", default="../renders")
    ap.add_argument("--camera", default="follow", choices=["fixed", "follow"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    mdp, states, ret, score = rollout(args.layout, args.steps)
    print(f"rollout: {len(states)} states, return {ret}")

    r = Renderer3D(mdp, width=1280, height=720, ss=2, camera=args.camera, follow_smooth=0.88)
    hud = lambda i: {"score": score[i], "time_left": len(states) - 1 - i}  # noqa: E731
    frames = [r.render(states[0], hud=hud(0))]
    for i, (prev, cur) in enumerate(zip(states[:-1], states[1:])):
        frames += r.render_transition(prev, cur, args.substeps, hud=hud(i + 1))
    vid = os.path.join(args.out, f"{args.layout}_3d_{args.camera}.mp4")
    imageio.mimsave(vid, frames, fps=8 * args.substeps, quality=8, macro_block_size=8)
    # a still with something cooking, if any
    best = max(range(len(states)), key=lambda i: len(states[i].objects) + sum(p.held_object is not None for p in states[i].players))
    r.reset_camera()
    imageio.imwrite(os.path.join(args.out, f"{args.layout}_3d_{args.camera}_still.png"), r.render(states[best], hud=hud(best)))
    small = Renderer3D(mdp, width=128, height=128, ss=2, camera=args.camera)
    imageio.imwrite(os.path.join(args.out, f"{args.layout}_3d_{args.camera}_128.png"), small.render(states[best]))
    print("wrote", vid)

    for (w, h, s) in [(96, 96, 1), (128, 128, 1), (128, 128, 2), (224, 224, 2), (1280, 720, 2)]:
        print(f"fps {w}x{h} ss={s}: {bench(mdp, states, w, h, s):.0f}")


if __name__ == "__main__":
    main()
