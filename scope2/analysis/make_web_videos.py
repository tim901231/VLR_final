"""Videos for the project page (VLR_final/docs/), rush-hour setting.

  rush_compare.mp4     teacher (oldest order first) vs PPO from pixels vs best hand-written rule, same game (seed 0):
                       follow camera with the order tickets, running score.
  policy_attention.mp4 the PPO policy's own 224 px view, with occlusion maps for its action and its value.

    python make_web_videos.py compare attention   -> /workspace/overcook/report/web_videos/
"""
import os, sys
import numpy as np, torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.cm as cm

sys.path.insert(0, "/workspace/overcook/VLR_final/src")
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv  # noqa: E402
from overcooked_rl.evaluate import NNJointPolicy, run_episode  # noqa: E402
from overcooked_rl.scripted import ScriptedJointPolicy  # noqa: E402
from overcooked_ai_py.visualization.renderer_3d import Renderer3D  # noqa: E402

R = "/workspace/overcook/rl_soup_rush"; OUT = "/workspace/overcook/report/web_videos"; os.makedirs(OUT, exist_ok=True)
PPO = f"{R}/ppo_cnn8_value2/ppo_u0235.pt"
RULES = dict(order_interval=15, order_patience=60, order_values="tomato=60", order_expire_penalty=10, order_tip_step=4)
FB, FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SUB, FPS = 2, 12


def play(which, seed=0):
    if which == "ppo":
        pol, meta = NNJointPolicy.from_checkpoint(PPO, device="cuda"); env = OvercookedSelfPlayEnv(EnvConfig(**meta["env_config"]))
    else:
        env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="featurized", **RULES))
        pol = ScriptedJointPolicy(seed=0, follow_orders=True, **({"priority": "hold"} if which == "best" else {}))
    seen = []
    if which == "ppo":
        call = pol.__call__
        class P:
            reset = pol.reset
            @staticmethod
            def __call__(e):
                seen.append(e.observe()[0].copy()); return call(e)
        p = P()
    else:
        p = pol
    np.random.seed(seed); torch.manual_seed(seed)
    st, ro = run_episode(env, p)
    return env.mdp, ro["states"], np.cumsum(ro["rewards"]), ro["orders"], st["sparse_return"], seen


def frames(mdp, S, score, orders, size):
    r = Renderer3D(mdp, width=size[0], height=size[1], ss=2, camera="follow", follow_smooth=0.0)
    out = [r.render(S[0], hud={"score": 0, "time_left": len(S) - 1, "orders": orders[0]})]
    for i, (a, b) in enumerate(zip(S[:-1], S[1:])):
        out += r.render_transition(a, b, SUB, hud={"score": int(score[i]), "time_left": len(S) - 2 - i, "orders": orders[i + 1]})
    return out


def head(w, title, color, h=46):
    c = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(c)
    d.text((w // 2, h // 2), title, font=ImageFont.truetype(FB, 22), fill=color, anchor="mm"); return c


def compare():
    runs = [("teacher", "Teacher: oldest order first", (110, 110, 110)), ("ppo", "PPO from pixels (ours)", (37, 125, 224)),
            ("best", "Best hand-written rule", (110, 110, 110))]
    W, H = 480, 360; fr = {}
    for tag, title, col in runs:
        mdp, S, sc, od, ret, _ = play(tag); fr[tag] = frames(mdp, S, sc, od, (W, H)); print(tag, "return", ret, flush=True)
    n = min(len(v) for v in fr.values()); out = []
    heads = {t: head(W, title, col) for t, title, col in runs}
    for k in range(n):
        canvas = Image.new("RGB", (3 * W + 20, H + 46), "white")
        for j, (t, _, _) in enumerate(runs):
            canvas.paste(heads[t], (j * (W + 10), 0)); canvas.paste(Image.fromarray(fr[t][k]), (j * (W + 10), 46))
        out.append(np.asarray(canvas))
    imageio.mimsave(f"{OUT}/rush_compare.mp4", out, fps=FPS, quality=7, macro_block_size=8)


@torch.no_grad()
def occlusion(model, x, target, patch=32, stride=8):
    x = torch.as_tensor(x, device="cuda").float()[None]
    blur = torch.nn.functional.avg_pool2d(x.permute(0, 3, 1, 2), 31, 1, 15, count_include_pad=False).permute(0, 2, 3, 1)
    p0 = torch.softmax(model.logits(x), -1); v0 = model.value(x)
    pos = [(y, xx) for y in range(0, 224 - patch + 1, stride) for xx in range(0, 224 - patch + 1, stride)]
    heat = torch.zeros(224, 224, device="cuda"); cnt = torch.zeros(224, 224, device="cuda")
    for s in range(0, len(pos), 256):
        ch = pos[s:s + 256]; xb = x.repeat(len(ch), 1, 1, 1)
        for j, (y, xx) in enumerate(ch):
            xb[j, y:y + patch, xx:xx + patch] = blur[0, y:y + patch, xx:xx + patch]
        if target == "value":
            d = (model.value(xb) - v0).abs()
        else:
            p = torch.softmax(model.logits(xb), -1); d = (p0 * (p0.clamp_min(1e-8).log() - p.clamp_min(1e-8).log())).sum(-1)
        for j, (y, xx) in enumerate(ch):
            heat[y:y + patch, xx:xx + patch] += d[j]; cnt[y:y + patch, xx:xx + patch] += 1
    h = (heat / cnt.clamp_min(1)).cpu().numpy(); return h / (h.max() + 1e-9)


def overlay(img, h):
    rgb = (cm.magma(h)[..., :3] * 255).astype(np.float32)
    a = 0.65 * h[..., None]; dim = img.astype(np.float32) * 0.75
    return (dim * (1 - a) + rgb * a).clip(0, 255).astype(np.uint8)


def attention(steps=200):
    from overcooked_rl.models import ActorCritic
    _, _, _, _, ret, seen = play("ppo")
    model, _ = ActorCritic.from_checkpoint(PPO, map_location="cuda"); model = model.cuda().eval()
    S = 336; out = []
    heads = [head(S, "what the policy sees", (40, 40, 40)), head(S, "what moves its action", (37, 125, 224)),
             head(S, "what moves its value", (244, 114, 48))]
    for t in range(min(steps, len(seen))):
        x = seen[t]; ha, hv = occlusion(model, x, "action"), occlusion(model, x, "value")
        tiles = [x, overlay(x, ha), overlay(x, hv)]
        canvas = Image.new("RGB", (3 * S + 20, S + 46), "white")
        for j, im in enumerate(tiles):
            canvas.paste(heads[j], (j * (S + 10), 0))
            canvas.paste(Image.fromarray(im).resize((S, S), Image.BILINEAR), (j * (S + 10), 46))
        out.append(np.asarray(canvas))
    imageio.mimsave(f"{OUT}/policy_attention.mp4", out, fps=6, quality=7, macro_block_size=8)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        globals()[job]()
    for f in sorted(os.listdir(OUT)):
        print(f, f"{os.path.getsize(os.path.join(OUT, f)) / 1e6:.1f} MB")
