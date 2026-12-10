"""Actor-critic networks shared by PPO and behaviour cloning.

- MLP for the 96-d `featurized` observation
- CNN for the (W, H, C) `lossless` grid observation (also the template for pixel inputs)
Both carry a running observation normaliser so checkpoints are self-contained.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class RunningObsNorm(nn.Module):
    """Running mean/std normaliser (Welford, batched). Stored as buffers -> saved in state_dict."""

    def __init__(self, shape, clip=10.0, enabled=True):
        super().__init__()
        self.enabled, self.clip = enabled, clip
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if not self.enabled:
            return
        x = x.reshape(-1, *self.mean.shape).float()
        b_mean, b_var, b_count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_count
        self.mean += delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta.pow(2) * self.count * b_count / tot
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x):
        if not self.enabled:
            return x
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


class MLPEncoder(nn.Module):
    def __init__(self, obs_shape, hidden=256, layers=2):
        super().__init__()
        dims = [int(np.prod(obs_shape))] + [hidden] * layers
        mods = []
        for i in range(layers):
            mods += [layer_init(nn.Linear(dims[i], dims[i + 1])), nn.Tanh()]
        self.net = nn.Sequential(nn.Flatten(), *mods)
        self.out_dim = hidden

    def forward(self, x):
        return self.net(x)


class GridCNNEncoder(nn.Module):
    """Input (B, W, H, C) channels-last (as produced by lossless_state_encoding / images)."""

    def __init__(self, obs_shape, channels=32, hidden=256):
        super().__init__()
        w, h, c = obs_shape
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(c, channels, 5, padding=2)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(channels, channels, 3, padding=1)), nn.LeakyReLU(),
            layer_init(nn.Conv2d(channels, channels, 3, padding=1)), nn.LeakyReLU(),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(layer_init(nn.Linear(channels * w * h, hidden)), nn.LeakyReLU(),
                                layer_init(nn.Linear(hidden, hidden)), nn.LeakyReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.fc(self.conv(x.permute(0, 3, 1, 2)))


class PixelCNNEncoder(nn.Module):
    """Nature-DQN style CNN for (B, H, W, 3) uint8 RGB images (scaled to [0, 1] inside)."""

    def __init__(self, obs_shape, hidden=256):
        super().__init__()
        h, w, c = obs_shape
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, 8, stride=4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, c, h, w)).shape[1]
        self.fc = nn.Sequential(layer_init(nn.Linear(n, hidden)), nn.ReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.fc(self.conv(x.permute(0, 3, 1, 2).float() / 255.0))


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv0 = nn.Conv2d(c, c, 3, padding=1)
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.conv1(torch.relu(self.conv0(torch.relu(x))))


class ImpalaStage(nn.Module):
    """conv3x3 -> maxpool(3, stride 2) -> 2 residual blocks (halves the resolution)."""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.res0, self.res1 = ResidualBlock(out_c), ResidualBlock(out_c)

    def forward(self, x):
        return self.res1(self.res0(self.pool(self.conv(x))))


class ImpalaResNetEncoder(nn.Module):
    """IMPALA ResNet (Espeholt et al. 2018) for (B, H, W, 3) uint8 images: 3 stages of
    (16, 32, 32) channels, 64x64 -> 8x8x32 -> fc. Keeps fine detail that a stride-4 8x8 first
    layer blurs away (items are only 2-3 px at 64x64)."""

    def __init__(self, obs_shape, channels=(16, 32, 32), hidden=256):
        super().__init__()
        h, w, c = obs_shape
        stages = []
        for ch in channels:
            stages.append(ImpalaStage(c, ch))
            c = ch
        self.stack = nn.Sequential(*stages, nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.stack(torch.zeros(1, obs_shape[2], h, w)).shape[1]
        self.fc = nn.Sequential(layer_init(nn.Linear(n, hidden)), nn.ReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.fc(self.stack(x.permute(0, 3, 1, 2).float() / 255.0))


class Cnn8Encoder(nn.Module):
    """Scope-2 visual encoder (scope2_encoder.SmallCNN: 5 stages of (3x3 conv, BN, ReLU) x2, channels
    32-64-64-128-256, stride 8) on (B, H, W, 3) uint8 images, ImageNet-normalised inside. At 224 px the
    feature map is 256 x 28 x 28 (`features`, the latent the state probes read). Policy trunk on top:
    1x1 conv to 32 channels, 2x2 average pool, flatten, fc."""

    def __init__(self, obs_shape, hidden=256, width=64, out_dim=256, trunk_ch=32):
        super().__init__()
        h, w, c = obs_shape
        st = iter((2, 2, 2, 1, 1))

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, next(st), 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.net = nn.Sequential(blk(c, width // 2), blk(width // 2, width), blk(width, width),
                                 blk(width, 2 * width), blk(2 * width, out_dim))
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
        self.trunk = nn.Sequential(nn.Conv2d(out_dim, trunk_ch, 1), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten())
        with torch.no_grad():
            n = self.trunk(self.net(torch.zeros(1, c, h, w))).shape[1]
        self.fc = nn.Sequential(layer_init(nn.Linear(n, hidden)), nn.ReLU())
        self.out_dim = hidden

    def features(self, x):
        """(B, H, W, 3) uint8 -> (B, 256, H/8, W/8) feature map."""
        x = x.permute(0, 3, 1, 2).float() / 255.0
        return self.net((x - self.mean) / self.std)

    def forward(self, x):
        return self.fc(self.trunk(self.features(x)))


class DinoEncoder(nn.Module):
    """Frozen DINOv3 ViT-B/16 (HuggingFace facebook/dinov3-vitb16-pretrain-lvd1689m) on (B, H, W, 3) uint8 images.
    Only the small head on top is trained. kind:
      dino_patch   final-layer patch tokens (14 x 14 at 224 px) -> LayerNorm -> 1x1 conv to 32 -> 2x2 avg pool -> fc
      dino3_patch  same, but block-3 tokens (the best DINOv3 layer for per-tile state readout in scope 2)
      dino_cls     final-layer CLS token only (one global vector) -> LayerNorm -> fc
    The DINOv3 weights are not stored in checkpoints (reloaded from the HF cache)."""

    HF_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

    def __init__(self, obs_shape, kind="dino_patch", hidden=256, trunk_ch=32):
        super().__init__()
        from transformers import AutoModel

        h, w, _ = obs_shape
        self.kind = kind
        vit = AutoModel.from_pretrained(self.HF_ID)
        self.layer = 3 if kind == "dino3_patch" else -1
        if self.layer > 0:
            vit.model.layer = vit.model.layer[: self.layer]  # later blocks unused
        for prm in vit.parameters():
            prm.requires_grad_(False)
        object.__setattr__(self, "vit", vit.eval())  # not a registered submodule: excluded from state_dict / optimiser
        self.n_prefix = 1 + vit.config.num_register_tokens
        self.gh, self.gw = h // vit.config.patch_size, w // vit.config.patch_size
        d = vit.config.hidden_size
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
        self.norm = nn.LayerNorm(d)
        if kind == "dino_cls":
            self.trunk, n = nn.Identity(), d
        else:
            self.trunk = nn.Sequential(nn.Conv2d(d, trunk_ch, 1), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten())
            n = trunk_ch * (self.gh // 2) * (self.gw // 2)
        self.fc = nn.Sequential(layer_init(nn.Linear(n, hidden)), nn.ReLU())
        self.out_dim = hidden

    def _apply(self, fn, *a, **k):  # keep the unregistered ViT on the same device as the head
        super()._apply(fn, *a, **k)
        self.vit._apply(fn, *a, **k)
        return self

    @torch.no_grad()
    def tokens(self, x):
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            o = self.vit(pixel_values=x, output_hidden_states=self.layer > 0)
        t = o.last_hidden_state if self.layer < 0 else o.hidden_states[self.layer]
        return t.float()

    def features(self, x):
        """(B, H, W, 3) uint8 -> (B, 768, 14, 14) patch map (for probes)."""
        t = self.tokens(x)[:, self.n_prefix:]
        return t.transpose(1, 2).reshape(len(t), -1, self.gh, self.gw)

    def forward(self, x):
        t = self.tokens(x)
        if self.kind == "dino_cls":
            return self.fc(self.norm(t[:, 0]))
        p = self.norm(t[:, self.n_prefix:])
        return self.fc(self.trunk(p.transpose(1, 2).reshape(len(p), -1, self.gh, self.gw)))


def freeze_batchnorm(model: nn.Module):
    """Put BatchNorm layers in eval mode (running statistics fixed); used for PPO, whose rollout and
    update batches differ, so batch statistics would make the policy depend on the batch."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


PIXEL_ARCHS = ("pixel", "impala", "cnn8", "dino_patch", "dino3_patch", "dino_cls")


class ActorCritic(nn.Module):
    """Actor / critic encoders (separate by default, shared trunk with `share_encoder`) and a
    categorical policy head. arch: mlp (featurized), cnn (lossless grid), pixel (Nature CNN on RGB
    images), impala (IMPALA ResNet on RGB images) or cnn8 (the scope-2 CNN on RGB images).

    `critic_obs_shape` gives the critic its own input (MAPPO-style centralised critic, e.g. own +
    teammate observation concatenated on the last axis); the actor still sees only `obs_shape`.
    `mask` (bool, True = allowed) removes invalid actions from the policy distribution.
    `aux_classes` (list of class counts) adds `aux_head`: a linear layer on the actor's features predicting those
    labels (auxiliary state supervision; `act` keeps the features of its last call in `last_actor_feat`)."""

    def __init__(self, obs_shape, n_actions, arch="mlp", hidden=256, layers=2, obs_norm=True,
                 share_encoder=False, critic_obs_shape=None, aux_classes=None):
        super().__init__()
        if arch in PIXEL_ARCHS:
            obs_norm = False  # images are scaled to [0, 1] by the encoder
        self.central = critic_obs_shape is not None
        if self.central:
            share_encoder = False  # different inputs
        self.config = dict(obs_shape=tuple(obs_shape), n_actions=n_actions, arch=arch, hidden=hidden,
                           layers=layers, obs_norm=obs_norm, share_encoder=share_encoder,
                           critic_obs_shape=tuple(critic_obs_shape) if self.central else None,
                           aux_classes=list(aux_classes) if aux_classes else None)
        self.obs_norm = RunningObsNorm(obs_shape, enabled=obs_norm)
        if self.central:
            self.critic_obs_norm = RunningObsNorm(critic_obs_shape, enabled=obs_norm)

        def enc(shape):
            if arch == "mlp":
                return MLPEncoder(shape, hidden, layers)
            if arch == "cnn":
                return GridCNNEncoder(shape, hidden=hidden)
            if arch == "pixel":
                return PixelCNNEncoder(shape, hidden=hidden)
            if arch == "impala":
                return ImpalaResNetEncoder(shape, hidden=hidden)
            if arch == "cnn8":
                return Cnn8Encoder(shape, hidden=hidden)
            if arch.startswith("dino"):
                return DinoEncoder(shape, kind=arch, hidden=hidden)
            raise ValueError(arch)

        self.actor_enc = enc(obs_shape)
        self.critic_enc = self.actor_enc if share_encoder else enc(critic_obs_shape if self.central else obs_shape)
        self.actor_head = layer_init(nn.Linear(self.actor_enc.out_dim, n_actions), std=0.01)
        self.critic_head = layer_init(nn.Linear(self.critic_enc.out_dim, 1), std=1.0)
        self.aux_head = layer_init(nn.Linear(self.actor_enc.out_dim, sum(aux_classes)), std=0.01) if aux_classes else None
        self.last_actor_feat = None

    def logits(self, obs, mask=None):
        lg = self.actor_head(self.actor_enc(self.obs_norm(obs)))
        return lg if mask is None else lg.masked_fill(~mask, -1e8)

    def value(self, obs):
        """obs: the critic's input (the joint critic obs when `central`)."""
        norm = self.critic_obs_norm if self.central else self.obs_norm
        return self.critic_head(self.critic_enc(norm(obs))).squeeze(-1).float()  # fp32 also under bf16 autocast

    def act(self, obs, action=None, deterministic=False, mask=None, critic_obs=None):
        """Returns action, log-prob, entropy, value. With a central critic the value needs
        `critic_obs` (None is returned without it, e.g. at evaluation time)."""
        x = self.obs_norm(obs)
        a_feat = self.actor_enc(x)
        self.last_actor_feat = a_feat
        lg = self.actor_head(a_feat).float()  # log-probs / entropy in fp32 also under bf16 autocast
        if mask is not None:
            lg = lg.masked_fill(~mask, -1e8)
        dist = Categorical(logits=lg)
        if action is None:
            action = dist.probs.argmax(-1) if deterministic else dist.sample()
        if self.central:
            v = self.value(critic_obs) if critic_obs is not None else None
        else:
            c_feat = a_feat if self.critic_enc is self.actor_enc else self.critic_enc(x)
            v = self.critic_head(c_feat).squeeze(-1).float()
        return action, dist.log_prob(action), dist.entropy(), v

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**ckpt["model_config"])  # older checkpoints simply lack share_encoder
        model.load_state_dict(ckpt["model"])
        return model.eval(), ckpt
