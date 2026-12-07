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


def play_ckpt(ck, seed=0, env=None):
    """One game with a pixel checkpoint; returns states, cumulative score, shown orders and both chefs' views."""
    pol, meta = NNJointPolicy.from_checkpoint(ck, device="cuda")
    env = env or OvercookedSelfPlayEnv(EnvConfig(**meta["env_config"]))
    np.random.seed(seed); torch.manual_seed(seed)
    env.reset(); pol.reset()
    S, score, shown, views, wrong = [env.state], [0.0], [], [], [0]
    while True:
        o = env.observe(); views.append(o.copy())
        shown.append(env.shown_orders() if hasattr(env, "shown_orders") else env.order_view())
        _, r, _, done, info = env.step(pol(env))
        S.append(env.state); score.append(score[-1] + r); wrong.append(env.queue.wasted)
        if done:
            shown.append(shown[-1]); return S, np.array(score), shown, views, np.array(wrong)


def frames_hud(mdp, S, score, shown, size, sub=SUB):
    r = Renderer3D(mdp, width=size[0], height=size[1], ss=2, camera="follow", follow_smooth=0.0)
    hud = lambda i: {"score": int(score[i]), "time_left": len(S) - 1 - i, **({"orders": shown[i]} if shown[i] is not None else {})}
    out = [r.render(S[0], hud=hud(0))]
    for i, (a, b) in enumerate(zip(S[:-1], S[1:])):
        out += r.render_transition(a, b, sub, hud=hud(i + 1))
    return out


def grid_video(panels, path, W=480, H=360, cols=2, foot=None):
    """panels: [(title, colour, frames)] -> mp4 grid with a title above each panel."""
    n = min(len(f) for _, _, f in panels); rows = (len(panels) + cols - 1) // cols
    heads = [head(W, t, c) for t, c, _ in panels]; out = []
    for k in range(n):
        canvas = Image.new("RGB", (cols * W + (cols - 1) * 10, rows * (H + 46) + (rows - 1) * 8), "white")
        for j, (_, _, f) in enumerate(panels):
            x, y = (j % cols) * (W + 10), (j // cols) * (H + 54)
            canvas.paste(heads[j], (x, y)); canvas.paste(Image.fromarray(f[k]).resize((W, H)), (x, y + 46))
        out.append(np.asarray(canvas))
    imageio.mimsave(path, out, fps=FPS, quality=7, macro_block_size=8)


def training():
    """Same rush-hour game played by the policy at four points of training."""
    stages = [("Start: imitation only (BC)", f"{R}/bc_cnn8_value/bc.pt"), ("PPO, 0.13M steps", f"{R}/ppo_cnn8_value/ppo_u0020.pt"),
              ("PPO, 0.26M steps", f"{R}/ppo_cnn8_value/ppo_u0040.pt"), ("PPO, 3M steps", PPO)]
    panels = []
    for i, (title, ck) in enumerate(stages):
        S, sc, shown, _, _ = play_ckpt(ck)
        env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="featurized", **RULES))
        panels.append((title, (37, 125, 224) if i == 3 else (90, 90, 90), frames_hud(env.mdp, S, sc, shown, (480, 360))))
        print(title, "return", sc[-1], flush=True)
    grid_video(panels, f"{OUT}/rush_training.mp4")


def tickets():
    """The order policy plays the same game while its screen shows the real tickets, fake tickets, or none."""
    from ticket_test import TicketEnv
    ck = f"{R}/ppo_cnn8_orders/ppo_u0157.pt"
    _, meta = NNJointPolicy.from_checkpoint(ck, device="cuda"); cfg = EnvConfig(**meta["env_config"])
    panels = []
    for mode, title in (("real", "Real tickets"), ("fake", "Fake tickets (another random queue)"), ("hidden", "No tickets")):
        env = TicketEnv(cfg, mode)
        env.shown_orders = (lambda e=env: e.order_view() if e.mode == "real" else (e.fake.view(e.state.timestep) if e.mode == "fake" else None))
        S, sc, shown, _, wrong = play_ckpt(ck, env=env)
        fr = frames_hud(env.mdp, S, sc, shown, (480, 360))
        # wrong-soup counter under each frame
        lab = []
        for k, f in enumerate(fr):
            i = max(0, (k - 1) // SUB); im = Image.fromarray(f); d = ImageDraw.Draw(im)
            d.rounded_rectangle((300, 318, 472, 352), 8, fill=(255, 255, 255))
            d.text((386, 335), f"wrong soups: {int(wrong[min(i, len(wrong) - 1)])}", font=ImageFont.truetype(FB, 15),
                   fill=(215, 48, 39) if wrong[min(i, len(wrong) - 1)] else (60, 60, 60), anchor="mm")
            lab.append(np.asarray(im))
        panels.append((title, (37, 125, 224) if mode == "real" else (90, 90, 90), lab))
        print(mode, "return", sc[-1], "wrong", wrong[-1], flush=True)
    grid_video(panels, f"{OUT}/tickets.mp4", cols=3)


def two_views(steps=400):
    """Overview next to the two first-person views that the one shared policy receives (rush hour, final PPO)."""
    S, sc, shown, views, _ = play_ckpt(PPO)
    env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="featurized", **RULES))
    ov = frames_hud(env.mdp, S, sc, shown, (480, 360), sub=1)
    W = 360; out = []
    hs = [head(480, "Kitchen", (40, 40, 40)), head(W, "Chef 1 sees (blue = me)", (37, 125, 224)),
          head(W, "Chef 2 sees (blue = me)", (37, 125, 224))]
    for t in range(min(steps, len(views))):
        c = Image.new("RGB", (480 + 2 * W + 20, 360 + 46), "white")
        c.paste(hs[0], (0, 0)); c.paste(Image.fromarray(ov[t]), (0, 46))
        for j in range(2):
            c.paste(hs[1 + j], (490 + j * (W + 10), 0))
            c.paste(Image.fromarray(views[t][j]).resize((W, W), Image.BILINEAR), (490 + j * (W + 10), 46))
        out.append(np.asarray(c))
    imageio.mimsave(f"{OUT}/two_views.mp4", out, fps=6, quality=7, macro_block_size=8)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        globals()[job]()
    for f in sorted(os.listdir(OUT)):
        print(f, f"{os.path.getsize(os.path.join(OUT, f)) / 1e6:.1f} MB")
