"""Faint animated background for the title slide: a mosaic of human games in 13 kitchens (3D renderer), washed out to
white with a clean centre for the title. Writes report/slides/title/{title_bg.gif, title_bg_plain.gif, title_bg_still.png, title_mockup.png}."""
import os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from probe import NpyRows

D = "/workspace/overcook/data/probe3d_224"; OUT = "/workspace/overcook/report/slides/title"
W, H, C, R, NF = 960, 540, 5, 3, 64
BLUE = (37, 125, 224)
m = pd.read_parquet(os.path.join(D, "meta.parquet")); X = NpyRows(os.path.join(D, "imgs_timer.npy"))
rng = np.random.default_rng(3)
lays = list(m.layout.unique()); rng.shuffle(lays)
cells = []
for k in range(C * R):
    g = m[m.layout == lays[k % len(lays)]]; tid = rng.choice(g.trial_id.unique())
    ix = g[g.trial_id == tid].index.values; s = rng.integers(0, max(1, len(ix) - NF)); cells.append(ix[s:s + NF])
cw, ch = W // C, -(-H // R)
yy, xx = np.mgrid[0:H, 0:W]
d = np.sqrt(((xx - W / 2) / (W * 0.52)) ** 2 + ((yy - H * 0.47) / (H * 0.50)) ** 2)
white = np.clip(0.93 - 0.20 * d, 0.70, 0.93)[..., None]          # 93% white in the centre, 70% at the edges

def frame(t, bars):
    can = Image.new("RGB", (W, H))
    for k, ix in enumerate(cells):
        im = Image.fromarray(X[ix[t % len(ix)]]).resize((cw, cw), Image.LANCZOS)
        can.paste(im.crop((0, (cw - ch) // 2, cw, (cw - ch) // 2 + ch)), ((k % C) * cw, (k // C) * ch))
    can = can.filter(ImageFilter.GaussianBlur(0.6))
    a = np.asarray(can).astype(np.float32); a = a * (1 - white) + 255 * white
    out = Image.fromarray(a.round().astype(np.uint8))
    if bars:
        dr = ImageDraw.Draw(out); dr.rectangle([0, 0, W, 4], fill=BLUE); dr.rectangle([0, H - 5, W, H], fill=BLUE)
    return out

for bars, name in ((True, "title_bg.gif"), (False, "title_bg_plain.gif")):
    fr = [frame(t, bars) for t in range(NF)]
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in fr]
    p = os.path.join(OUT, name); pal[0].save(p, save_all=True, append_images=pal[1:], duration=280, loop=0, optimize=True)
    print("wrote", p, f"{os.path.getsize(p) / 1e6:.1f} MB")
    if bars:
        fr[10].save(os.path.join(OUT, "title_bg_still.png"))

# mockup with placeholder text (where to type)
im = fr_still = Image.open(os.path.join(OUT, "title_bg_still.png")).resize((1920, 1080), Image.LANCZOS); dr = ImageDraw.Draw(im)
F = lambda s, b: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
dr.text((960, 330), "CMU 16-824 · VISUAL LEARNING AND RECOGNITION", font=F(26, True), fill=BLUE, anchor="mm")
dr.text((960, 450), "Your Title Here", font=F(84, True), fill=(25, 25, 25), anchor="mm")
dr.text((960, 545), "Subtitle: what we found in one line", font=F(36, False), fill=(102, 102, 102), anchor="mm")
dr.line([(860, 620), (1060, 620)], fill=BLUE, width=4)
dr.text((960, 690), "Member One  ·  Member Two  ·  Member Three", font=F(32, False), fill=(25, 25, 25), anchor="mm")
dr.text((960, 750), "Month DD, YYYY", font=F(24, False), fill=(120, 120, 120), anchor="mm")
im.save(os.path.join(OUT, "title_mockup.png")); print("wrote mockup")
