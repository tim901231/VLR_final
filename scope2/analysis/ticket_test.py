"""Does the order policy ACT on the tickets? Play games where the game scores the real orders but the policy sees
  real   : the real tickets (normal play)
  hidden : no tickets drawn
  fake   : tickets of an independent random order queue (same timing rules, different recipes)
and compare return, wrong soups (soup matching no real order), orders served in order and expired.
Also scores the naive and order-aware scripted experts on the same seeds.

    python ticket_test.py --ckpts .../bc.pt .../ppo_u0157.pt --episodes 10 --out /workspace/overcook/rl_soup_rush/ticket_test.json
"""
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, "/workspace/overcook/VLR_final/src")
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv, make_queue  # noqa: E402
from overcooked_rl.evaluate import NNJointPolicy, run_episode  # noqa: E402
from overcooked_rl.scripted import ScriptedJointPolicy  # noqa: E402


class TicketEnv(OvercookedSelfPlayEnv):
    """Scores the real queue; the pixel observation shows real / no / fake tickets."""

    def __init__(self, cfg, mode):
        self.mode, self.fake = "real", None  # the base __init__ already renders one observation
        super().__init__(cfg); self.mode = mode; self.fake = make_queue(self.mdp, cfg)

    def reset(self):
        o = super().reset(); self.fake.reset(seed=int(np.random.randint(1 << 30)) + 1); return self.observe()

    def step(self, actions, observe=True):
        out = super().step(actions, observe=False)
        self.fake.step(self.state.timestep, [])  # fake orders arrive / expire on the same clock, never served
        return (self.observe() if observe else None, *out[1:])

    def observe(self, state=None, orders=None):
        if self.renderer is None or (state is not None and state is not self.state):
            return super().observe(state, orders)
        if self.mode == "real":
            return super().observe()
        hud = None if self.mode == "hidden" else {"orders": self.fake.view(self.state.timestep)}
        from overcooked_rl.envs import render_ego_pixels
        return render_ego_pixels(self.renderer, self.state, hud)


def run(env, policy, episodes):
    st = []
    for k in range(episodes):
        np.random.seed(k); torch.manual_seed(k)
        s, _ = run_episode(env, policy); st.append(s)
    f = lambda key: float(np.mean([s[key] for s in st]))
    return {"return": f("sparse_return"), "return_std": float(np.std([s["sparse_return"] for s in st])),
            "served": f("served"), "in_order": f("in_order"), "expired": f("expired"), "wrong": f("wrong_deliveries")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=10); ap.add_argument("--out", required=True)
    A = ap.parse_args(); res = {}
    cfg0 = None
    for ck in A.ckpts:
        policy, meta = NNJointPolicy.from_checkpoint(ck, device="cuda")
        cfg0 = EnvConfig(**meta["env_config"])
        for mode in ("real", "hidden", "fake"):
            r = run(TicketEnv(cfg0, mode), policy, A.episodes); res[f"{ck}|{mode}"] = r
            print(f"{os.path.basename(ck):14s} {mode:6s} return {r['return']:6.1f} +- {r['return_std']:5.1f} | served {r['served']:.1f} "
                  f"in-order {r['in_order']:.1f} expired {r['expired']:.1f} wrong {r['wrong']:.1f}", flush=True)
            json.dump(res, open(A.out, "w"), indent=1)
    feat = EnvConfig(**{**cfg0.to_dict(), "obs_type": "featurized"})
    for name, fo in (("expert_naive", False), ("expert_orders", True)):
        r = run(OvercookedSelfPlayEnv(feat), ScriptedJointPolicy(seed=0, follow_orders=fo), A.episodes); res[name] = r
        print(f"{name:21s} return {r['return']:6.1f} +- {r['return_std']:5.1f} | served {r['served']:.1f} in-order {r['in_order']:.1f} "
              f"expired {r['expired']:.1f} wrong {r['wrong']:.1f}", flush=True)
    json.dump(res, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
