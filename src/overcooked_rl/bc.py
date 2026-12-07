"""Behaviour cloning on collected trajectories (sanity check of the data + PPO warm start).

Each step gives two samples (one per chef, egocentric obs -> that chef's action). The
checkpoint has the same format as PPO's, so it can be evaluated with `evaluate` or used as
`ppo --init-from`.

    uv run python -m overcooked_rl.bc --data data/trajectories/cramped_room/claude_scripted \\
        --out runs/bc_cramped_room
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from overcooked_rl.envs import NUM_ACTIONS, EnvConfig
from overcooked_rl.models import PIXEL_ARCHS, ActorCritic
from overcooked_rl.trajectory import list_episodes, load_bc_dataset, load_episode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--obs-type", default="featurized", choices=["featurized", "lossless", "pixels"])
    p.add_argument("--pixel-size", type=int, default=64)
    p.add_argument("--camera", default="fixed", choices=["fixed", "follow"])
    p.add_argument("--arch", default="auto", help="auto | mlp | cnn | pixel | impala")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--min-return", type=float, default=None)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-steps", type=int, nargs="*", default=[],
                   help="also save bc_step<N>.pt after these optimiser steps (0 = the random init)")
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast (faster for the pixel CNNs)")
    p.add_argument("--init-encoder", default="", help="(cnn8) start the CNN from a scope-2 encoder checkpoint, "
                   "e.g. scope2_encoder/cnn8_procgen3d_224.pt (weights + BN statistics); it is then fine-tuned")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y, ep_ids = load_bc_dataset(a.data, a.obs_type, a.min_return, a.pixel_size, a.camera)
    meta = load_episode(list_episodes(a.data[0])[0])["meta"]
    from dataclasses import fields
    keep = {f.name for f in fields(EnvConfig)} - {"obs_type", "pixel_size", "camera"}
    env_cfg = EnvConfig(**{k: v for k, v in meta.items() if k in keep}, obs_type=a.obs_type, pixel_size=a.pixel_size,
                        camera=a.camera)  # carries e.g. the timed-order settings of the demos
    # split by episode so validation measures generalisation to unseen games
    eps = np.unique(ep_ids)
    val_eps = set(rng.choice(eps, max(1, int(len(eps) * a.val_frac)), replace=False).tolist())
    val = np.isin(ep_ids, list(val_eps))
    print(f"{len(X)} samples from {len(eps)} episodes ({val.sum()} val) | obs {X.shape[1:]} | "
          f"action freq {np.round(np.bincount(y, minlength=NUM_ACTIONS) / len(y), 3)}")

    arch = {"featurized": "mlp", "lossless": "cnn", "pixels": "pixel"}[a.obs_type] if a.arch == "auto" else a.arch
    model = ActorCritic(X.shape[1:], NUM_ACTIONS, arch, share_encoder=arch in PIXEL_ARCHS).to(device)
    if a.init_encoder:
        assert arch == "cnn8", "--init-encoder needs --arch cnn8"
        enc_sd = torch.load(a.init_encoder, map_location="cpu")["encoder"]
        model.actor_enc.net.load_state_dict({k[len("net."):]: v for k, v in enc_sd.items() if k.startswith("net.")})
        print(f"CNN initialised from {a.init_encoder} ({len(enc_sd)} tensors)")
    Xt, yt = torch.as_tensor(X, device=device), torch.as_tensor(y, device=device)
    if model.obs_norm.enabled:
        model.obs_norm.update(Xt[~torch.as_tensor(val, device=device)])
    tr_idx = np.where(~val)[0]
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    os.makedirs(a.out, exist_ok=True)
    save_steps, step, log = set(a.save_steps), 0, []
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and device.type == "cuda")

    @torch.no_grad()
    def validate():
        model.eval()
        vb = torch.as_tensor(np.where(val)[0], device=device)
        vl = torch.cat([model.logits(Xt[vb[k:k + 512]]).float() for k in range(0, len(vb), 512)])
        model.train()
        return F.cross_entropy(vl, yt[vb]).item(), (vl.argmax(-1) == yt[vb]).float().mean().item()

    def snapshot(tag):
        v = validate()
        torch.save({"model": model.state_dict(), "model_config": model.config, "env_config": env_cfg.to_dict(),
                    "args": vars(a), "step": step, "val_ce": v[0], "val_acc": v[1]}, os.path.join(a.out, f"bc_{tag}.pt"))
        log.append({"step": step, "tag": tag, "val_ce": v[0], "val_acc": v[1]})
        print(f"  saved bc_{tag}.pt (step {step}, val CE {v[0]:.3f} acc {v[1]:.3f})", flush=True)

    if 0 in save_steps:
        snapshot("step0")
    for epoch in range(1, a.epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        tot = 0.0
        for s in range(0, len(tr_idx), a.batch_size):
            b = torch.as_tensor(tr_idx[s:s + a.batch_size], device=device)
            with amp:
                loss = F.cross_entropy(model.logits(Xt[b]).float(), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            step += 1
            if step in save_steps:
                snapshot(f"step{step}")
        with amp:
            v_loss, v_acc = validate()
        print(f"epoch {epoch} (step {step}): train CE {tot / len(tr_idx):.3f} | val CE {v_loss:.3f} acc {v_acc:.3f}",
              flush=True)
    model.eval()
    with open(os.path.join(a.out, "snapshots.json"), "w") as f:
        json.dump(log, f, indent=1)
    ckpt = os.path.join(a.out, "bc.pt")
    torch.save({"model": model.state_dict(), "model_config": model.config, "env_config": env_cfg.to_dict(),
                "args": vars(a), "val_acc": v_acc}, ckpt)
    print(f"saved {ckpt}")

    if a.eval_episodes:
        from overcooked_rl.evaluate import evaluate_checkpoint

        res = {}
        for det in (False, True):
            print(f"-- rollout ({'argmax' if det else 'sampled'} actions)")
            res["argmax" if det else "sampled"] = evaluate_checkpoint(ckpt, a.eval_episodes, deterministic=det)
        with open(os.path.join(a.out, "eval.json"), "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
