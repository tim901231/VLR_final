"""Score every snapshot a run saved with `--ckpt-every-steps`, to study how learning progresses.

Each `runs/<run>/ckpts/step_<N>.pt` is played for `--episodes` games from the standard start
(OmniReset off), once per kitchen for multi-kitchen runs. Results go to `runs/<run>/probe.csv`
(one row per snapshot and kitchen), sorted by step:

    step, layout, mean_return, std_return, mean_soups, train_return [, score, served, wasted, expired]

    python -m overcooked_rl.probe runs/stages_cramped_room --episodes 10 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import glob
import multiprocessing as mp
import os

import numpy as np


def _score(job):
    path, layout, episodes, deterministic, seed = job
    import torch

    from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv
    from overcooked_rl.evaluate import policy_from_checkpoint, run_episode

    torch.set_num_threads(1)
    np.random.seed(seed)
    policy, cfg = policy_from_checkpoint(path, deterministic, env_overrides={"layout": layout, "omni_prob": 0.0})
    env = OvercookedSelfPlayEnv(cfg)
    stats = [run_episode(env, policy)[0] for _ in range(episodes)]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    rets = np.array([s["sparse_return"] for s in stats])
    row = {"step": int(ck["global_step"]), "layout": layout, "mean_return": float(rets.mean()),
           "std_return": float(rets.std()), "mean_soups": float(np.mean([s["soups_delivered"] for s in stats])),
           "train_return": ck.get("train_sparse_return")}
    for k in ("score", "orders_served", "orders_wasted", "orders_expired"):
        if k in stats[0]:
            row[k] = float(np.mean([s[k] for s in stats]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--deterministic", action="store_true", help="argmax actions instead of sampling")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    import torch

    paths = sorted(glob.glob(os.path.join(a.run_dir, "ckpts", "step_*.pt")))
    assert paths, f"no snapshots in {a.run_dir}/ckpts (train with --ckpt-every-steps)"
    layouts = torch.load(paths[0], map_location="cpu", weights_only=False)["env_config"]["layout"].split(",")
    jobs = [(pth, L, a.episodes, a.deterministic, a.seed) for pth in paths for L in layouts]
    with mp.get_context("forkserver").Pool(a.workers) as pool:
        rows = []
        for r in pool.imap_unordered(_score, jobs):
            rows.append(r)
            print(f"step {r['step']:>10,} {r['layout']:<26} return {r['mean_return']:7.1f} +- {r['std_return']:.1f}",
                  flush=True)
    rows.sort(key=lambda r: (r["step"], r["layout"]))
    out = os.path.join(a.run_dir, "probe.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
