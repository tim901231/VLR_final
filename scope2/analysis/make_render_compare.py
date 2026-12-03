"""GIF: the original Overcooked-AI renderer vs our 3D renderer, same soup_rush game, frame-synchronised.

  left   original StateVisualizer: 2D sprites, top-down, chefs jump tile to tile
  middle ours, fixed camera: 3D kitchen, perspective, lighting + shadows, smooth walking, cooking progress bars
  right  ours, follow camera: the camera moves with the chefs, like a real game

Writes report/slides/render_compare.gif (light, for slides), render_compare.mp4 (full quality) and a still PNG.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("SDL_VIDEODRIVER", "dummy"); os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, "/workspace/overcook/VLR_final/src")
import pygame  # noqa: E402
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv  # noqa: E402
from overcooked_rl.evaluate import run_episode  # noqa: E402
from overcooked_rl.scripted import ScriptedJointPolicy  # noqa: E402
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer  # noqa: E402
from overcooked_ai_py.visualization.renderer_3d import Renderer3D  # noqa: E402

OUT = "/workspace/overcook/report/slides"
FB, FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H, HEAD, FOOT, GAP = 420, 315, 50, 10, 14
SUB = 3            # 3D frames per game step (in-between poses); the original renderer has no in-between
T0, STEPS = 40, 90  # game steps shown
GIF_SCALE, GIF_STEPS, GIF_SUB = 0.75, 60, 2  # lighter GIF: smaller, fewer steps, 2 in-between frames
INK, INK2, BLUE, GREY = (25, 25, 25), (102, 102, 102), (37, 125, 224), (120, 120, 120)


def original_frame(vis, state, grid):
    surf = vis.render_state(state, grid)
    a = pygame.surfarray.array3d(surf).transpose(1, 0, 2)
    im = Image.fromarray(a)
    s = min(W / im.width, H / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.NEAREST)  # keep the pixel-art look
    c = Image.new("RGB", (W, H), (235, 235, 235)); c.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return c


def panel(img, title, lines, col):
    c = Image.new("RGB", (W, H + HEAD), "white"); d = ImageDraw.Draw(c)
    d.text((W // 2, 26), title, font=ImageFont.truetype(FB, 28), fill=col, anchor="mm")
    for k, ln in enumerate(lines):
        d.text((4, 38 + 24 * k), ln, font=ImageFont.truetype(FR, 16), fill=INK2)
    c.paste(img if isinstance(img, Image.Image) else Image.fromarray(img), (0, HEAD))
    return c


def main():
    env = OvercookedSelfPlayEnv(EnvConfig("soup_rush"))
    np.random.seed(0)
    _, ro = run_episode(env, ScriptedJointPolicy(seed=0))
    S = ro["states"][T0:T0 + STEPS + 1]
    mdp = env.mdp; grid = [list(r) for r in mdp.terrain_mtx]
    vis = StateVisualizer()
    fixed = Renderer3D(mdp, width=W, height=H, ss=2, camera="fixed")
    follow = Renderer3D(mdp, width=W, height=H, ss=2, camera="follow", follow_smooth=0.0)
    frames = []
    for i in range(STEPS):
        org = original_frame(vis, S[i + 1], grid)  # one image per step: the chef teleports to the next tile
        fx = fixed.render_transition(S[i], S[i + 1], SUB); fo = follow.render_transition(S[i], S[i + 1], SUB)
        for k in range(SUB):
            c = Image.new("RGB", (3 * W + 4 * GAP, H + HEAD + FOOT), "white")
            c.paste(panel(org, "Original", [], GREY), (GAP, 0))
            c.paste(panel(fx[k], "Ours: 3D", [], BLUE), (2 * GAP + W, 0))
            c.paste(panel(fo[k], "Ours: follow camera", [], BLUE), (3 * GAP + 2 * W, 0))
            frames.append(c)
    still = frames[len(frames) // 2]; still.save(f"{OUT}/render_compare_still.png")
    import imageio.v2 as imageio
    imageio.mimsave(f"{OUT}/render_compare.mp4", [np.asarray(f) for f in frames], fps=6 * SUB, quality=8,
                    macro_block_size=4)
    keep = [f for j, f in enumerate(frames) if j < GIF_STEPS * SUB and (j % SUB) in ((0, SUB - 1) if GIF_SUB == 2 else range(SUB))]
    sz = (int(frames[0].width * GIF_SCALE), int(frames[0].height * GIF_SCALE))
    pal = [f.resize(sz, Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=255) for f in keep]
    pal[0].save(f"{OUT}/render_compare.gif", save_all=True, append_images=pal[1:], duration=1000 // (6 * GIF_SUB), loop=0,
                optimize=False, disposal=1)
    for f in ("render_compare.gif", "render_compare.mp4"):
        print(f"wrote {OUT}/{f} ({os.path.getsize(f'{OUT}/{f}') / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
