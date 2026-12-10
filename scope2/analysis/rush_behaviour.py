"""Rush-hour behaviour: what does each player serve? Counts onion / tomato orders served, expired, wrong soups and
average pay per served order, for policy checkpoints and the scripted experts, on seeds 0..n-1 (same orders for all).

    python rush_behaviour.py --ckpts .../bc.pt .../ppo_u0234.pt --episodes 20 --out /workspace/overcook/rl_soup_rush/rush_behaviour.json
"""
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, "/workspace/overcook/VLR_final/src")
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv  # noqa: E402
from overcooked_rl.evaluate import NNJointPolicy, run_episode  # noqa: E402
from overcooked_rl.scripted import ScriptedJointPolicy  # noqa: E402

RULES = dict(order_interval=15, order_patience=60, order_values="tomato=60", order_expire_penalty=10, order_tip_step=4)


def run(env, make_policy, n):
    rows = []
    for k in range(n):
        np.random.seed(k); torch.manual_seed(k)
        ev = []
        q = env.queue; step0 = q.step
        def rec(t, delivered=(), _s=step0):
            r, e = _s(t, delivered); ev.extend(e); return r, e
        q.step = rec
        s, _ = run_episode(env, make_policy())
        q.step = step0
        srv = [e for e in ev if e["type"] == "served"]
        rows.append({"return": s["sparse_return"],
                     "tomato": sum(e["recipe"][0] == "tomato" for e in srv), "onion": sum(e["recipe"][0] == "onion" for e in srv),
                     "expired": sum(e["type"] == "expired" for e in ev), "wrong": sum(e["type"] == "wasted" for e in ev),
                     "in_order": sum(bool(e["in_order"]) for e in srv)})
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["return_std"] = float(np.std([r["return"] for r in rows]))
    out["tomato_share"] = out["tomato"] / max(1e-9, out["tomato"] + out["onion"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--out", required=True)
    A = ap.parse_args(); res = json.load(open(A.out)) if os.path.exists(A.out) else {}
    feat = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="featurized", **RULES))
    for name, kw in (("expert_fifo", dict(follow_orders=True)), ("expert_value", dict(follow_orders=True, priority="value")),
                     ("expert_naive", dict()), ("expert_hold", dict(follow_orders=True, priority="hold"))):
        if name not in res:
            res[name] = run(feat, lambda: ScriptedJointPolicy(seed=0, **kw), A.episodes)
    env = None
    for ck in A.ckpts:
        policy, meta = NNJointPolicy.from_checkpoint(ck, device="cuda")
        env = env or OvercookedSelfPlayEnv(EnvConfig(**{**meta["env_config"], "omni_prob": 0.0}))  # standard start
        res[ck] = run(env, lambda: policy, A.episodes)
    json.dump(res, open(A.out, "w"), indent=1)
    for k, r in res.items():
        print(f"{os.path.basename(k):16s} return {r['return']:6.1f} +- {r['return_std']:5.1f} | tomato {r['tomato']:4.1f} onion {r['onion']:4.1f} "
              f"(tomato share {r['tomato_share']:.2f}) expired {r['expired']:4.1f} wrong {r['wrong']:.1f} in-order {r['in_order']:.1f}")


if __name__ == "__main__":
    main()
