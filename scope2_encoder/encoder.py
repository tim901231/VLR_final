"""Scope-2 visual encoder for the 3D renderer: a small CNN (1.25M params) trained from scratch to read the game state.

Checkpoint: cnn8_procgen3d_224.pt — trained on 24k frames from 400 procedurally generated kitchens (random valid
states), rendered by Renderer3D at 224x224 with the fixed camera. Scores 0.971 on 100 unseen random kitchens and 0.908
on the held-out human-data kitchens (never seen in training).

    import torch
    from scope2_encoder.encoder import load_encoder, to_input
    enc = load_encoder("scope2_encoder/cnn8_procgen3d_224.pt").eval()      # torch.nn.Module
    x = to_input(img)                    # img: (H, W, 3) or (B, H, W, 3) uint8 from Renderer3D.render(...)
    fmap = enc(x)                        # (B, 256, H/8, W/8) feature map -> use as the policy's visual input

Optional: decode the per-tile game state with the probe head (needs the renderer's camera, see decode_state).
Requires torch (+ torchvision for decode_state). No dependency on the rest of the scope-2 code.
"""
import numpy as np
import torch
import torch.nn as nn

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
LABELS = {
    "terrain": ["floor", "counter", "pot", "onion_disp", "dish_disp", "tomato_disp", "serve"],
    "player": ["none", "p0", "p1"],
    "orient": ["N", "S", "E", "W"],
    "held": ["none", "onion", "tomato", "dish", "soup"],
    "counter_obj": ["none", "onion", "tomato", "dish", "soup"],
    "pot_n": ["0", "1", "2", "3"],
    "pot_tomato": ["0", "1", "2", "3"],
    "pot_status": ["empty", "idle", "cooking", "ready"],
    "cook_prog": ["0-25%", "25-50%", "50-75%", "75-100%"],
}


class SmallCNN(nn.Module):
    """5 stages of (3x3 conv, BN, ReLU) x2; channels 32-64-64-128-256; total stride 8 (strides 2,2,2,1,1)."""

    def __init__(self, width=64, out_dim=256, strides=(2, 2, 2, 1, 1)):
        super().__init__()
        st = iter(strides)

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, next(st), 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        w = width
        self.net = nn.Sequential(blk(3, w // 2), blk(w // 2, w), blk(w, w), blk(w, 2 * w), blk(2 * w, out_dim))
        self.out_dim = out_dim

    def forward(self, x):
        """x: (B, 3, H, W) float, ImageNet-normalised (use to_input). Returns (B, 256, H/8, W/8)."""
        return self.net(x)


class StateHead(nn.Module):
    """Linear per-tile probe: BatchNorm (no affine) + 1x1 conv -> logits for the 9 label groups."""

    def __init__(self, in_dim=256):
        super().__init__()
        self.ncls = [len(v) for v in LABELS.values()]
        self.bn = nn.BatchNorm2d(in_dim, affine=False)
        self.f = nn.Conv2d(in_dim, sum(self.ncls), 1)

    def forward(self, tile_feats):  # (B, 256, gh, gw)
        return dict(zip(LABELS, torch.split(self.f(self.bn(tile_feats)), self.ncls, dim=1)))


def to_input(img, device=None):
    """uint8 (H,W,3) or (B,H,W,3) numpy/tensor -> normalised float (B,3,H,W)."""
    x = torch.as_tensor(np.asarray(img))
    if x.dim() == 3:
        x = x[None]
    x = x.permute(0, 3, 1, 2).float().div(255.0)
    m = torch.tensor(IMNET_MEAN).view(1, 3, 1, 1); s = torch.tensor(IMNET_STD).view(1, 3, 1, 1)
    x = (x - m) / s
    return x.to(device) if device is not None else x


def load_encoder(path, with_head=False, map_location="cpu"):
    ck = torch.load(path, map_location=map_location)
    enc = SmallCNN(**ck["config"]["encoder"]); enc.load_state_dict(ck["encoder"])
    if not with_head:
        return enc
    head = StateHead(enc.out_dim); head.load_state_dict(ck["head"])
    return enc, head


def tile_boxes(renderer, grid, pot_h=1.9, h=1.0):
    """Pixel box (x0, y0, x1, y1) of every tile, from the renderer's camera (call after renderer.render(...)).
    Each tile is the 3D box [x+-0.5] x [0, h] x [y+-0.5] (h=1.9 for pots to include the floating progress bar)."""
    W, H = renderer.width, renderer.height; vp = renderer.vp
    gh, gw = len(grid), len(grid[0]); out = np.zeros((gh, gw, 4), np.float32)
    for y in range(gh):
        for x in range(gw):
            top = pot_h if grid[y][x] == "P" else h
            c = np.array([[x + dx, hy, y + dz, 1.0] for dx in (-.5, .5) for dz in (-.5, .5) for hy in (0.0, top)])
            clip = c @ vp.T; ndc = clip[:, :3] / clip[:, 3:4]
            px = (ndc[:, 0] + 1) / 2 * W; py = (1 - ndc[:, 1]) / 2 * H
            out[y, x] = [np.clip(px.min(), 0, W), np.clip(py.min(), 0, H), np.clip(px.max(), 0, W), np.clip(py.max(), 0, H)]
    return out


@torch.no_grad()
def decode_state(enc, head, img, renderer, grid):
    """Per-tile game state predicted from one image: dict label -> (gh, gw) array of class names."""
    from torchvision.ops import roi_align
    gh, gw = len(grid), len(grid[0])
    fmap = enc(to_input(img))
    b = torch.from_numpy(tile_boxes(renderer, grid).reshape(-1, 4))
    rois = torch.cat([torch.zeros(len(b), 1), b], 1)
    f = roi_align(fmap, rois, output_size=1, spatial_scale=fmap.shape[-2] / img.shape[0], sampling_ratio=-1, aligned=True)
    f = f.view(1, gh * gw, -1).transpose(1, 2).reshape(1, -1, gh, gw)
    logits = head(f)
    return {k: np.array(LABELS[k])[v.argmax(1)[0].numpy()] for k, v in logits.items()}
