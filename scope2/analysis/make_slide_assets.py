"""Static assets + 16:9 layout mockups for the 2-slide summary (report/slides/). Run make_slide_gifs.py first."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

OUT = "/workspace/overcook/report/slides"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, HL = "#191919", "#666666", "#e6e6e6", "#eaf2fc"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#bbbbbb", "font.size": 13})


# ---------------------------------------------------------------- tables
def table(path, title, cols, rows, widths, bold_col=None, best=None, groups=None, note=None, w_in=11):
    """rows: list of lists of str; groups: {row_index: label} section headers inserted before that row."""
    groups = groups or {}; nrow = len(rows) + len(groups)
    h_in = 0.62 + 0.42 * (nrow + 1) + (0.4 if note else 0) + (0.5 if title else 0)
    fig = plt.figure(figsize=(w_in, h_in), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, w_in); ax.set_ylim(h_in, 0)
    y = 0.25
    if title:
        ax.text(0.15, y + 0.2, title, fontsize=17, weight="bold", va="center"); y += 0.55
    xs = [0.15]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    if bold_col is not None:  # highlight the key column
        ax.add_patch(plt.Rectangle((xs[bold_col] - 0.05, y - 0.05), widths[bold_col], 0.42 * (nrow + 1) + 0.25, color=HL, lw=0))
    for j, c in enumerate(cols):
        ax.text(xs[j] + (0 if j == 0 else widths[j] / 2 - 0.05), y + 0.22, c, fontsize=12.5, weight="bold", color=INK2,
                ha="left" if j == 0 else "center", va="center", linespacing=1.1)
    y += 0.5; ax.plot([0.1, sum(widths) + 0.1], [y, y], color=INK, lw=1.2)
    for i, r in enumerate(rows):
        if i in groups:
            y += 0.42; ax.text(xs[0], y - 0.17, groups[i], fontsize=12.5, style="italic", color=INK2, va="center")
            ax.plot([0.1, sum(widths) + 0.1], [y + 0.02, y + 0.02], color=GRID, lw=0.8)
        y += 0.42
        for j, v in enumerate(r):
            b = (best is not None and (i, j) in best)
            ax.text(xs[j] + (0 if j == 0 else widths[j] / 2 - 0.05), y - 0.17, v, fontsize=13.5,
                    weight="bold" if b or j == 0 else "normal", color=BLUE if b else INK, ha="left" if j == 0 else "center", va="center")
        ax.plot([0.1, sum(widths) + 0.1], [y + 0.02, y + 0.02], color=GRID, lw=0.8)
    if note:
        ax.text(xs[0], y + 0.33, note, fontsize=11, color=INK2, va="center")
    fig.savefig(path, facecolor="white"); plt.close(fig); print("wrote", path)


def s1_table():
    cols = ["Encoder", "2D renderer\nunseen kitchens", "3D, seen\nkitchens", "3D unseen,\n10 train kitchens",
            "3D unseen,\n400 procgen", "no tile boxes,\nfollow→fixed cam"]
    rows = [["CNN (trained from scratch)", "0.970", "0.973", "0.565", "0.971", "0.817"],
            ["Raw pixels (8×8 per tile)", "0.997", "0.971", "0.756", "0.904", "0.497"],
            ["DINOv3-B block 3 (frozen)", "0.992", "0.976", "0.656", "0.845", "0.626"],
            ["DINOv3-B final (frozen)", "0.917", "0.913", "0.555", "0.801", "–"],
            ["ResNet18 layer 3 (frozen)", "0.927", "0.890", "0.569", "0.712", "–"]]
    table(os.path.join(OUT, "slide1_table.png"), "State score (mean of 8 per-tile label metrics, 1.0 = perfect)", cols, rows,
          [3.0, 1.6, 1.3, 1.85, 1.55, 1.85], bold_col=4, best={(1, 1), (2, 2), (1, 3), (0, 4), (0, 5)},
          note="New kitchen soup_rush (teammate's map, zero-shot): CNN 0.969 with tile boxes; follow-camera box-free model 0.535.",
          w_in=11.4)


def s2_table():
    cols = ["Latent", "shuffled\nactions", "true\nactions", "real z(t+1)\n(ceiling)"]
    rows = [["True state", "0.354", "0.965", "–"],
            ["CNN", "0.258", "0.952", "0.980"],
            ["DINOv3", "0.229", "0.795", "0.982"],
            ["Raw pixels", "0.316", "0.710", "0.761"],
            ["True state", "0.404", "0.955", "–"],
            ["CNN", "0.244", "0.712", "0.920"],
            ["DINOv3", "0.237", "0.522", "0.740"],
            ["Raw pixels", "0.345", "0.438", "0.482"]]
    table(os.path.join(OUT, "slide2_table.png"), "Accuracy on changed tiles", cols, rows,
          [2.4, 1.6, 1.6, 1.8], bold_col=2, best={(1, 2), (5, 2)},
          groups={0: "Seen kitchens", 4: "Unseen kitchens"}, w_in=7.6)


# ---------------------------------------------------------------- charts
def bars(ax, cats, series, colors, ylim=(0, 1.05)):
    import numpy as np
    n = len(series); w = 0.8 / n; x = np.arange(len(cats))
    for k, (name, vals) in enumerate(series.items()):
        xs = x - 0.4 + w * (k + 0.5)
        ax.bar(xs, vals, w - 0.03, color=colors[k], label=name, zorder=3)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)


def s1_chart():
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    bars(ax, ["CNN\n(scratch)", "Raw\npixels", "DINOv3\nblock 3", "DINOv3\nfinal", "ResNet18\nlayer 3"],
         {"trained on 10 human kitchens": [0.565, 0.756, 0.656, 0.555, 0.569],
          "trained on 400 procedural kitchens": [0.971, 0.904, 0.845, 0.801, 0.712]}, [ORANGE, BLUE])
    ax.set_ylabel("state score, unseen 3D kitchens")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=12)
    fig.tight_layout(); p = os.path.join(OUT, "slide1_chart.png"); fig.savefig(p, facecolor="white"); plt.close(fig); print("wrote", p)


def s2_chart():
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
    bars(ax, ["far from\npartner", "near\npartner", "into\ncounter", "blocked by\npartner"],
         {"true state": [0.958, 0.739, 0.825, 0.518], "CNN latent": [0.882, 0.683, 0.884, 0.522],
          "real z(t+1)": [0.950, 0.939, 0.986, 0.966]}, [BLUE, ORANGE, AQUA])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title("soup_rush: chef moves at t+1", fontsize=15, weight="bold", pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=12)
    ax.tick_params(axis="x", labelsize=12.5)
    fig.tight_layout(); p = os.path.join(OUT, "slide2_chart.png"); fig.savefig(p, facecolor="white"); plt.close(fig); print("wrote", p)


def s2_pipeline():
    fig = plt.figure(figsize=(11, 2.45), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 2.45)

    def box(x, y, w, h, txt, fc, ec, bold=False, fs=12.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.25)

    def arr(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6, mutation_scale=16))
    box(0.1, 1.0, 1.25, 0.8, "frame t", "#f5f5f5", "#bbbbbb")
    box(1.75, 1.0, 1.45, 0.8, "encoder\n(frozen)", "#f5f5f5", "#bbbbbb", True)
    box(3.6, 1.0, 1.25, 0.8, "z(t)", "white", BLUE, True, 14)
    box(3.6, 0.05, 1.25, 0.65, "actions a(t)", "white", ORANGE)
    box(5.25, 1.0, 1.55, 0.8, "predictor P", "#eaf2fc", BLUE, True)
    box(7.2, 1.0, 1.25, 0.8, "ẑ(t+1)", "white", BLUE, True, 14)
    box(8.9, 1.6, 2.0, 0.75, "next state", "#f5f5f5", "#bbbbbb")
    box(8.9, 0.45, 2.0, 0.75, "next frame", "#f5f5f5", "#bbbbbb")
    arr(1.35, 1.4, 1.75, 1.4); arr(3.2, 1.4, 3.6, 1.4); arr(4.85, 1.4, 5.25, 1.4); arr(4.85, 0.38, 5.6, 1.0)
    arr(6.8, 1.4, 7.2, 1.4); arr(8.45, 1.5, 8.9, 1.95); arr(8.45, 1.3, 8.9, 0.85)
    p = os.path.join(OUT, "slide2_pipeline.png"); fig.savefig(p, facecolor="white"); plt.close(fig); print("wrote", p)


# ---------------------------------------------------------------- layout mockups (1920x1080)
FB, FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def paste_fit(canvas, path, box, tag=None):
    im = Image.open(path).convert("RGB"); x0, y0, x1, y1 = box; y1 -= 24 if tag else 0; s = min((x1 - x0) / im.width, (y1 - y0) / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    px, py = x0 + (x1 - x0 - im.width) // 2, y0 + (y1 - y0 - im.height) // 2
    canvas.paste(im, (px, py)); dr = ImageDraw.Draw(canvas)
    dr.rectangle([px - 1, py - 1, px + im.width, py + im.height], outline="#d0d0d0", width=1)
    if tag:
        dr.text((px + im.width, py + im.height + 4), "▲ " + tag, font=ImageFont.truetype(FR, 15), fill="#9a9a9a", anchor="ra")


def text_block(dr, xy, title, bullets, width_chars=48, size=23):
    import textwrap
    x, y = xy; dr.text((x, y), title, font=ImageFont.truetype(FB, 25), fill=BLUE); y += 44
    for b in bullets:
        lines = textwrap.wrap(b, width_chars)
        dr.ellipse([x + 2, y + 10, x + 11, y + 19], fill=INK)
        for ln in lines:
            dr.text((x + 24, y), ln, font=ImageFont.truetype(FR, size), fill=INK); y += size + 9
        y += 12


def layout(path, title, subtitle, items, bullets_title, bullets, bxy, wc):
    c = Image.new("RGB", (1920, 1080), "white"); dr = ImageDraw.Draw(c)
    dr.rectangle([0, 0, 1920, 8], fill=BLUE)
    dr.text((60, 36), title, font=ImageFont.truetype(FB, 46), fill=INK)
    dr.text((62, 100), subtitle, font=ImageFont.truetype(FR, 24), fill=INK2)
    for p, box, tag in items:
        paste_fit(c, os.path.join(OUT, p), box, tag)
    text_block(dr, bxy, bullets_title, bullets, wc)
    dr.text((60, 1046), "CMU 16-824 · Overcooked-AI · Scope 2: visual state prediction", font=ImageFont.truetype(FR, 17), fill="#999999")
    c.save(path); print("wrote", path)


def layouts():
    if os.path.exists(os.path.join(OUT, "slide1_state_readout_still.png")):  # v1 slide 1; v2 is make_slide1_camera.py
      layout(os.path.join(OUT, "slide1_layout.png"), "Can a vision model read the game state from 3D frames?",
           "Per-tile readout of 9 labels (chefs, facing, held items, counter items, pots, cooking progress) from one RGB frame",
           [("slide1_state_readout_still.png", (40, 150, 1000, 680), "GIF: slide1_state_readout.gif"),
            ("slide1_table.png", (40, 700, 1000, 1035), "slide1_table.png"),
            ("slide1_chart.png", (1040, 150, 1880, 600), "slide1_chart.png")],
           "Takeaways",
           ["Seen kitchens are easy (0.97–0.98 for the best encoders), but with only 10 training kitchens every model drops on unseen ones (≤0.76).",
            "Training on 400 procedural kitchens fixes generalisation: CNN 0.971 on unseen kitchens, 0.969 on the new soup_rush map.",
            "Frozen pretrained features (DINOv3, ResNet) fall behind a task-trained CNN on the 3D renderer.",
            "Without tile boxes a model learns its training camera; train with camera variation."], (1060, 630), 62)
    layout(os.path.join(OUT, "slide2_layout.png"), "Does the latent predict the next game state?",
           "Predict the next latent from the current latent and both chefs' actions",
           [("slide2_pipeline.png", (40, 145, 1000, 370), "slide2_pipeline.png"),
            ("slide2_next_latent_still.png", (40, 385, 1000, 720), "GIF: slide2_next_latent.gif"),
            ("slide2_table.png", (1040, 145, 1880, 615), "slide2_table.png"),
            ("slide2_chart.png", (1040, 630, 1880, 1040), "slide2_chart.png")],
           "Takeaways",
           ["Seen kitchens: CNN 0.95, close to the true state (0.97).",
            "Shuffled actions drop it to 0.26, so it uses the actions.",
            "Unseen kitchens: 0.71 vs 0.92 ceiling; the predictor is the bottleneck.",
            "Collisions are hard: 0.52 when one chef blocks the other."], (60, 750), 74)


if __name__ == "__main__":
    s1_table(); s2_table(); s1_chart(); s2_chart(); s2_pipeline(); layouts()
