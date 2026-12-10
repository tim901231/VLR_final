"""Game return of policy checkpoints over more games than rl_ckpt_probe.py plays (for the curve's bottom panel).
Writes {ckpt: {"return", "return_std", "soups", "wrong", "n"}} to --out (separate file, so it never races the
probe watcher). Sampled actions (or --deterministic: argmax), seeds 0..n-1.

    python rl_ckpt_play.py --ckpts .../bc_step*.pt --episodes 10 --out /workspace/overcook/rl_soup_rush/play10.json
"""
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, "/workspace/overcook/VLR_final/src")
from overcooked_rl.evaluate import NNJointPolicy, run_episode  # noqa: E402
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--deterministic", action="store_true", help="take the most likely action instead of sampling")
    A = ap.parse_args()
    res = json.load(open(A.out)) if os.path.exists(A.out) else {}
    env = None
    for ck in A.ckpts:
        if ck in res and res[ck]["n"] >= A.episodes:
            continue
        policy, meta = NNJointPolicy.from_checkpoint(ck, deterministic=A.deterministic, device="cuda")
        if env is None:
            # always the standard start: a checkpoint trained with OmniReset stores its omni_prob
            env = OvercookedSelfPlayEnv(EnvConfig(**{**meta["env_config"], "omni_prob": 0.0}))
        st = []
        for k in range(A.episodes):
            np.random.seed(k); torch.manual_seed(k)
            s, _ = run_episode(env, policy); st.append(s)
        r = [s["sparse_return"] for s in st]
        res[ck] = {"return": float(np.mean(r)), "return_std": float(np.std(r)), "n": A.episodes,
                   "soups": float(np.mean([s["soups_delivered"] for s in st])),
                   "wrong": float(np.mean([s.get("wrong_deliveries", 0) for s in st])),
                   **{k: float(np.mean([s[k] for s in st])) for k in ("served", "in_order", "expired") if k in st[0]}}
        json.dump(res, open(A.out, "w"), indent=1)
        print(f"{os.path.basename(ck):16s} return {res[ck]['return']:6.1f} +- {res[ck]['return_std']:5.1f} "
              f"soups {res[ck]['soups']:.1f} wrong {res[ck]['wrong']:.2f}", flush=True)


if __name__ == "__main__":
    main()
