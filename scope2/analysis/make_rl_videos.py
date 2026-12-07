"""Videos of soup_rush games: scripted expert vs BC policy vs PPO policy (same seed, full 400-step games).

  rl_videos/compare_expert_bc_ppo.mp4  three games side by side (follow camera, score + wrong soups)
  rl_videos/ppo_policy_view.mp4        PPO game: follow camera at viewing size + the exact 224 px frame the policy got
  rl_videos/{expert,bc,ppo}.mp4        each game alone, 640x480
"""
import os, sys
import numpy as np, torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/workspace/overcook/VLR_final/src")
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv, make_renderer, wrong_deliveries  # noqa: E402
from overcooked_rl.evaluate import NNJointPolicy, run_episode  # noqa: E402
from overcooked_rl.scripted import ScriptedJointPolicy  # noqa: E402
from overcooked_ai_py.mdp.actions import Action  # noqa: E402
from overcooked_ai_py.visualization.renderer_3d import Renderer3D  # noqa: E402

R = "/workspace/overcook/rl_soup_rush"
OUT = "/workspace/overcook/report/slides/rl_videos"
FB, FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SUB, FPS = 2, 12  # 2 interpolated frames per game step, 12 fps -> 6 game steps per second


def play(policy, seed=0):
    env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", obs_type="featurized"))
    np.random.seed(seed); torch.manual_seed(seed)
    st, ro = run_episode(env, policy)
    acts = [tuple(Action.INDEX_TO_ACTION[int(a)] for a in ja) for ja in ro["actions"]]
    wrong = np.cumsum([wrong_deliveries(env.mdp, s, a).sum() for s, a in zip(ro["states"][:-1], acts)])
    return env.mdp, ro["states"], np.cumsum(ro["rewards"]), wrong, st


class PixelPolicyOnStates:
    """Runs a pixel checkpoint inside a featurized env by rendering its observation from the state."""

    def __init__(self, ck):
        self.p, meta = NNJointPolicy.from_checkpoint(ck, device="cuda")
        self.cfg = EnvConfig(**meta["env_config"]); self.r = None
        self.seen = []  # chef 0's observation at every step: exactly what the network received

    def reset(self):
        pass

    def __call__(self, env):
        if self.r is None:
            self.r = OvercookedSelfPlayEnv(self.cfg)
        o = self.r.observe(env.state); self.seen.append(o[0].copy())
        obs = torch.as_tensor(o, device="cuda")
        with torch.no_grad():
            a, *_ = self.p.model.act(obs)
        return a.cpu().numpy()


CAMERA = "follow"  # the policies' camera (frames both chefs, no smoothing); "fixed" = whole-kitchen overview


def frames_for(mdp, states, score, wrong, size):
    r = Renderer3D(mdp, width=size[0], height=size[1], ss=2, camera=CAMERA, follow_smooth=0.0)
    out = [r.render(states[0], hud={"score": 0, "time_left": len(states) - 1})]
    for i, (a, b) in enumerate(zip(states[:-1], states[1:])):
        out += r.render_transition(a, b, SUB, hud={"score": int(score[i]), "time_left": len(states) - 2 - i})
    return out


def panel(img, title, sub, color, w, h, head=74):
    c = Image.new("RGB", (w, h + head), "white"); d = ImageDraw.Draw(c)
    d.text((12, 8), title, font=ImageFont.truetype(FB, 24), fill=color)
    d.text((12, 42), sub, font=ImageFont.truetype(FR, 17), fill=(80, 80, 80))
    c.paste(Image.fromarray(img).resize((w, h)), (0, head)); return c


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = [("Scripted expert", "expert", ScriptedJointPolicy(seed=0), (90, 90, 90)),
            ("BC policy (imitation only)", "bc", PixelPolicyOnStates(f"{R}/bc_cnn8_follow/bc.pt"), (244, 114, 48)),
            ("PPO policy (BC + RL)", "ppo", PixelPolicyOnStates(f"{R}/ppo_cnn8_follow/ppo_u0157.pt"), (37, 125, 224))]
    games = {}
    seen = None
    for title, tag, pol, col in runs:
        mdp, S, sc, wr, st = play(pol)
        if tag == "ppo":
            seen = pol.seen
        games[tag] = (title, col, mdp, S, sc, wr)
        print(f"{tag}: return {st['sparse_return']:.0f}, soups {st['soups_delivered']}, wrong {int(wr[-1])}", flush=True)
        imageio.mimsave(f"{OUT}/{tag}.mp4", frames_for(mdp, S, sc, wr, (640, 480)), fps=FPS, quality=7, macro_block_size=8)

    # side by side
    W, H = 480, 360; fr = {t: frames_for(g[2], g[3], g[4], g[5], (W, H)) for t, g in games.items()}
    n = min(len(v) for v in fr.values()); out = []
    for k in range(n):
        step = max(0, (k - 1) // SUB)
        canvas = Image.new("RGB", (3 * W + 40, H + 74 + 40), "white")
        for j, t in enumerate(("expert", "bc", "ppo")):
            title, col, mdp, S, sc, wr = games[t]
            soups = int(sum(1 for i in range(1, step + 1) if sc[i - 1] > (sc[i - 2] if i > 1 else 0)))
            sub = f"score {int(sc[step - 1]) if step else 0}  ·  wrong soups {int(wr[step - 1]) if step else 0}"
            canvas.paste(panel(fr[t][k], title, sub, col, W, H), (10 + j * (W + 10), 0))
        ImageDraw.Draw(canvas).text((10, H + 74 + 10), f"soup_rush · same start · step {step}/400 · "
                                    "follow camera (policies see it at 224 px)", font=ImageFont.truetype(FR, 17),
                                    fill=(120, 120, 120))
        out.append(np.asarray(canvas))
    imageio.mimsave(f"{OUT}/compare_expert_bc_ppo.mp4", out, fps=FPS, quality=7, macro_block_size=8)

    # PPO: overview + what the policy sees
    title, col, mdp, S, sc, wr = games["ppo"]
    ov = fr["ppo"]; out = []
    for k in range(len(ov)):
        step = max(0, (k - 1) // SUB)
        canvas = Image.new("RGB", (W + 360 + 30, H + 74 + 10), "white")
        canvas.paste(panel(ov[k], "follow camera, 480x360 (for viewing)",
                           f"score {int(sc[step - 1]) if step else 0}", col, W, H), (10, 0))
        canvas.paste(panel(seen[min(step, len(seen) - 1)], "policy input (chef 0)", "224 px follow camera, this step",
                           col, 360, 360), (W + 20, 0))
        out.append(np.asarray(canvas))
    imageio.mimsave(f"{OUT}/ppo_policy_view.mp4", out, fps=FPS, quality=7, macro_block_size=8)
    for f in sorted(os.listdir(OUT)):
        print(f"{OUT}/{f}  {os.path.getsize(os.path.join(OUT, f)) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
