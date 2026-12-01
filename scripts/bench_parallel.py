"""Measure headless render throughput with N parallel worker processes.

Each worker owns its own EGL context + Renderer3D, steps an OvercookedEnv with
random joint actions and renders every state (like a vectorised RL env).

Usage: python bench_parallel.py --workers 1 4 8 16 --size 128 --seconds 10
Works without a display: DISPLAY= python bench_parallel.py ...
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np


def worker(layout, size, ss, camera, seconds, render, device, lp_threads, q):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if lp_threads:
        os.environ["LP_NUM_THREADS"] = str(lp_threads)  # llvmpipe threads per context
    from overcooked_ai_py.mdp.actions import Action
    from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.visualization.renderer_3d import Renderer3D

    mdp = OvercookedGridworld.from_layout_name(layout)
    env = OvercookedEnv.from_mdp(mdp, horizon=400, info_level=0)
    r = Renderer3D(mdp, width=size, height=size, ss=ss, camera=camera, device=device) if render else None
    rng = np.random.default_rng(os.getpid())
    acts = Action.ALL_ACTIONS
    env.reset()
    if r is not None:
        r.render(env.state)  # warm-up (shader compile, buffers)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        joint = (acts[rng.integers(len(acts))], acts[rng.integers(len(acts))])
        _, _, done, _ = env.step(joint)
        if r is not None:
            r.render(env.state)
        n += 1
        if done:
            env.reset()
    q.put(n / (time.perf_counter() - t0))


def run(nw, args, render=True):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(args.layout, args.size, args.ss, args.camera,
                                           args.seconds, render, args.device, args.lp_threads, q))
          for _ in range(nw)]
    for p in ps:
        p.start()
    rates = [q.get() for _ in ps]
    for p in ps:
        p.join()
    return sum(rates), min(rates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--layout", default="cramped_room")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--camera", default="follow", choices=["fixed", "follow"])
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--lp-threads", type=int, default=0, help="llvmpipe threads per worker (cpu device)")
    args = ap.parse_args()
    print(f"DISPLAY={os.environ.get('DISPLAY')!r} device={args.device} layout={args.layout} "
          f"{args.size}px ss={args.ss} camera={args.camera}")
    sim, _ = run(1, args, render=False)
    print(f"sim only, 1 worker: {sim:,.0f} steps/s")
    for nw in args.workers:
        total, slowest = run(nw, args)
        print(f"{nw:3d} workers: {total:8,.0f} frames/s total  ({total / nw:6,.0f}/worker, slowest {slowest:,.0f})")


if __name__ == "__main__":
    main()
