"""Vision encoders that map an RGB canvas (B,3,H_px,W_px) to a tile-aligned feature map (B,D,MAX_H,MAX_W).

All encoders see the same input: uint8 canvas rendered at TILE px/tile, converted to float and
normalized with ImageNet statistics. Feature maps are adaptive-avg-pooled to the tile grid, so
feature (y, x) summarizes exactly the pixels of tile (y, x) (encoder strides divide TILE).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

DINOV3_IDS = {
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}


def normalize(img_u8):
    """(B,H,W,3) uint8 tensor -> (B,3,H,W) float normalized."""
    x = img_u8.permute(0, 3, 1, 2).float() / 255.0
    return (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)


class Encoder(nn.Module):
    out_dim: int

    def __init__(self, grid_hw):
        super().__init__()
        self.grid_hw = grid_hw

    def to_grid(self, fmap):
        if fmap.shape[-2:] != tuple(self.grid_hw):
            fmap = F.adaptive_avg_pool2d(fmap, self.grid_hw)
        return fmap


class DINOv3(Encoder):
    def __init__(self, name, grid_hw, layer=-1, upsample=1):
        super().__init__(grid_hw)
        self.upsample = upsample  # >1: bilinearly upsample input -> (2*upsample)^2 patches per tile
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(DINOV3_IDS[name])
        self.layer = layer  # -1 = final (post-LayerNorm) output; k = k-th block output (1-indexed)
        if layer > 0:  # drop unused later blocks (identical outputs, much faster)
            self.m.model.layer = self.m.model.layer[:layer]
        self.n_prefix = 1 + self.m.config.num_register_tokens
        self.patch = self.m.config.patch_size
        self.out_dim = self.m.config.hidden_size

    def forward(self, x):
        if self.upsample > 1:
            x = F.interpolate(x, scale_factor=self.upsample, mode="bilinear", align_corners=False)
        B, _, H, W = x.shape
        o = self.m(pixel_values=x, output_hidden_states=self.layer != -1)
        tok = o.last_hidden_state if self.layer == -1 else o.hidden_states[self.layer]
        tok = tok[:, self.n_prefix :]
        fmap = tok.transpose(1, 2).reshape(B, -1, H // self.patch, W // self.patch)
        return self.to_grid(fmap)


class ResNet18(Encoder):
    """layer in {layer2 (s8,128), layer3 (s16,256), layer4 (s32,512)}; pretrained=False is the random-init control."""

    def __init__(self, grid_hw, layer="layer4", pretrained=True):
        super().__init__(grid_hw)
        import torchvision

        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        names = ["layer1", "layer2", "layer3", "layer4"]
        self.blocks = nn.Sequential(*[getattr(r, n) for n in names[: names.index(layer) + 1]])
        self.out_dim = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}[layer]

    def forward(self, x):
        return self.to_grid(self.blocks(self.stem(x)))


class SmallCNN(Encoder):
    """Task-specific CNN trained from scratch. 5 stride-2 stages -> stride 32 = one cell per 32px tile.
    Last stage uses 3x3 convs so each cell also sees its neighbours."""

    def __init__(self, grid_hw, width=64, out_dim=256, strides=(2, 2, 2, 2, 2)):
        super().__init__(grid_hw)
        st = iter(strides)

        def blk(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, next(st), 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            )

        w = width
        self.net = nn.Sequential(blk(3, w // 2), blk(w // 2, w), blk(w, w), blk(w, 2 * w), blk(2 * w, out_dim))
        self.out_dim = out_dim

    def forward(self, x):
        return self.to_grid(self.net(x))


class RawPixels(Encoder):
    """No vision encoder: each tile's own (normalized) RGB pixels, average-pooled to res x res and flattened
    -> 3*res^2 dims per tile. res=32 is every pixel of a 32px tile; res=1 is the tile's mean colour.
    roi_res tells ROI-based pooling (shift_eval / --aug) to sample a res x res grid per tile box instead of 1 value."""

    def __init__(self, grid_hw, res=8, tile=32):
        super().__init__(grid_hw)
        assert tile % res == 0
        self.res, self.tile, self.roi_res = res, tile, res
        self.out_dim = 3 * res * res

    def forward(self, x):
        k = self.tile // self.res
        f = F.avg_pool2d(x, k) if k > 1 else x
        return self.to_grid(F.pixel_unshuffle(f, self.res))  # channel order c*r*r + i*r + j (= roi_align flatten)


def build_encoder(name, grid_hw, layer=None, upsample=1):
    """name: dinov3_vits16 | dinov3_vitb16 | resnet18 | resnet18_rand | cnn | raw (layer = per-tile res)"""
    if name == "raw":
        return RawPixels(grid_hw, res=int(layer or 8))
    if name.startswith("dinov3"):
        return DINOv3(name, grid_hw, layer=int(layer) if layer is not None else -1, upsample=upsample)
    if name == "resnet18":
        return ResNet18(grid_hw, layer=layer or "layer4", pretrained=True)
    if name == "resnet18_rand":
        return ResNet18(grid_hw, layer=layer or "layer4", pretrained=False)
    if name == "cnn":
        return SmallCNN(grid_hw)
    if name == "cnn8":  # same CNN at stride 8 (for ROI pooling of small, non-grid-aligned tiles in 3D renders)
        return SmallCNN(grid_hw, strides=(2, 2, 2, 1, 1))
    raise ValueError(name)
