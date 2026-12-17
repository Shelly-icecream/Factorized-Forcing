"""Clean-frame continuation. Train on clean LMDB or roll out from a dataset seed."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class DirectLatent(nn.Module):
    def __init__(self, width=192, state_dim=32, text_dim=4096, local_state=True):
        super().__init__()
        self.patch = nn.Conv2d(16, width, 2, stride=2)
        self.legacy_state = False
        self.local_state = local_state
        if local_state:
            # Independent recurrence at each patch; no spatial mixing until sampling.
            self.memory = nn.GRUCell(width, state_dim)
            self.memory_proj = nn.Linear(state_dim, width)
            self.condition_norm = nn.LayerNorm(width)
        self.pos = nn.Linear(4, width)
        self.text = nn.Linear(text_dim, width)
        self.prior = nn.Linear(2 * width, 2 * state_dim)
        self.posterior = nn.Linear(3 * width, 2 * state_dim)
        self.state = nn.Linear(state_dim, width)
        self.kv = nn.Linear(width, 2 * width)
        self.local = nn.Linear(width, width)
        self.text_attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.spatial = nn.TransformerEncoderLayer(width, 4, 4 * width,
                                                  dropout=0, batch_first=True, norm_first=True)
        self.head = nn.Linear(width, 64)

    @staticmethod
    def timing(index, total_frames):
        if not 0 <= index < total_frames:
            raise ValueError("Frame index outside the planned sequence")
        if total_frames == 1:
            return 0.0, 0.0
        return index / (total_frames - 1), 1 / (total_frames - 1)

    def positions(self, grid, index, total_frames):
        h, w = grid.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=grid.device),
                              torch.linspace(-1, 1, w, device=grid.device), indexing="ij")
        progress, step = self.timing(index, total_frames)
        coords = torch.stack((y, x, torch.full_like(x, progress), torch.full_like(x, step)), -1)
        return self.pos(coords.reshape(h * w, 4))

    def remember(self, history, frame, index, total_frames):
        grid = self.patch(frame)
        tokens = grid.flatten(2).transpose(1, 2) + self.positions(grid, index, total_frames)
        key, value = self.kv(tokens).chunk(2, -1)
        # The latest frame stays separate for local queries. Once it ages out,
        # retain the first frame in full and pool only intermediate frames.
        prefix = []
        if history is not None:
            old_key, old_value, prefix = history[:3]
            if prefix:
                old_key = old_key.mean(dim=1, keepdim=True)
                old_value = old_value.mean(dim=1, keepdim=True)
            prefix = prefix + [(old_key, old_value)]
        if not self.local_state:
            return key, value, prefix
        previous = None if history is None else history[3].flatten(0, 1)
        memory = self.memory(tokens.flatten(0, 1), previous)
        return key, value, prefix, memory.view(*tokens.shape[:2], -1)

    def local_context(self, memory, grid, index, total_frames, words, valid):
        h, w = grid.shape[-2:]
        spatial = memory.transpose(1, 2).reshape(memory.size(0), -1, h, w)
        neighbors = F.avg_pool2d(spatial, 3, 1, 1, count_include_pad=False)
        center = self.memory_proj(memory) + self.positions(grid, index, total_frames)
        nearby = self.memory_proj(neighbors.flatten(2).transpose(1, 2))
        if self.condition_norm is not None:
            # Each patch selects relevant prompt tokens before either distribution head.
            query = self.condition_norm(center + nearby)
            guidance, _ = self.text_attn(query, words, words, key_padding_mask=~valid,
                                         need_weights=False)
            center = center + guidance
        return torch.cat((center, nearby), dim=-1)

    def forward(self, history, text, index, hw, total_frames, target=None):
        key, value, prefix = history[:3]
        h, w = hw
        grid = value.transpose(1, 2).reshape(value.size(0), -1, h//2, w//2)
        valid = text.abs().sum(-1) > 0
        words = self.text(text)
        if self.local_state:
            context = self.local_context(history[3], grid, index, total_frames, words, valid)
        else:
            # Legacy checkpoints sampled a single text-conditioned frame state.
            pooled = (words * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
            timing = value.new_tensor(self.timing(index, total_frames))
            time_features = F.linear(timing, self.pos.weight[:, 2:])
            summary = value.mean(1)
            if not self.legacy_state:
                summary = summary + time_features
            context = torch.cat((summary, pooled), -1)
        mu, logstd = self.prior(context).chunk(2, -1)
        logstd = logstd.clamp(-6, 3)
        kl = mu.new_zeros(())
        if target is not None:
            observed = self.patch(target)
            if self.local_state:
                observed = observed.flatten(2).transpose(1, 2)
            else:
                observed = observed.mean((2, 3))
            qm, qs = self.posterior(torch.cat((context, observed), -1)).chunk(2, -1)
            qs = qs.clamp(-6, 3)
            kl = (logstd - qs + 0.5 * ((2*(qs-logstd)).exp() +
                  ((qm-mu)*(-logstd).exp()).square() - 1)).mean()
            mu, logstd = qm, qs
        state = mu + torch.randn_like(mu) * logstd.exp()
        if not self.local_state:
            state = state[:, None]
        near = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False)
        q = self.local((grid + near).flatten(2).transpose(1, 2))
        q = q + self.positions(grid, index, total_frames) + self.state(state)
        keys = torch.cat([k for k, _ in prefix] + [key], 1)
        values = torch.cat([v for _, v in prefix] + [value], 1)
        q = q + F.scaled_dot_product_attention(q[:, None], keys[:, None], values[:, None])[:, 0]
        q = q + self.text_attn(q, words, words, key_padding_mask=~valid, need_weights=False)[0]
        patches = self.head(self.spatial(q)).transpose(1, 2)
        return F.fold(patches, hw, 2, stride=2), kl


class WanDirectLatent(DirectLatent):
    """Single-block student with full-width Wan 1.3B projections."""
    def __init__(self, local_state=True):
        super().__init__(width=1536, local_state=local_state)
        self.text = nn.Sequential(nn.Linear(4096, 1536), nn.GELU(approximate="tanh"),
                                  nn.Linear(1536, 1536))
        self.text_attn = nn.MultiheadAttention(1536, 12, batch_first=True)
        self.spatial = nn.TransformerEncoderLayer(
            1536, 12, 8960, dropout=0, activation=nn.GELU(approximate="tanh"),
            batch_first=True, norm_first=True, layer_norm_eps=1e-6)

    @torch.no_grad()
    def initialize_wan(self, path):
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as weights:
            read = weights.get_tensor
            self.patch.weight.copy_(read("patch_embedding.weight").squeeze(2))
            self.patch.bias.copy_(read("patch_embedding.bias"))

            def copy_linear(layer, name):
                layer.weight.copy_(read(name + ".weight"))
                layer.bias.copy_(read(name + ".bias"))

            for i in (0, 2):
                copy_linear(self.text[i], f"text_embedding.{i}")
            copy_linear(self.spatial.linear1, "blocks.0.ffn.0")
            copy_linear(self.spatial.linear2, "blocks.0.ffn.2")
            for layer, kind in ((self.spatial.self_attn, "self_attn"),
                                (self.text_attn, "cross_attn")):
                prefix = f"blocks.0.{kind}."
                for field in ("weight", "bias"):
                    packed = torch.cat([read(prefix + name + "." + field) for name in "qkv"])
                    getattr(layer, "in_proj_" + field).copy_(packed)
                copy_linear(layer.out_proj, prefix + "o")


def main():
    from utils.dataset import LatentLMDBDataset
    from utils.wan_wrapper import WanTextEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "sample"])
    parser.add_argument("--data", default="dataset/clean_data")
    parser.add_argument("--checkpoint", default="checkpoints/direct_latent.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="continuation.pt")
    parser.add_argument("--wan-weights", default="wan_models/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if not (Path(args.data) / "data.mdb").is_file():
        parser.error(f"Missing clean LMDB: {args.data}/data.mdb")
    dataset = LatentLMDBDataset(args.data)
    encoder = WanTextEncoder().bfloat16().cuda().eval()
    checkpoint = Path(args.checkpoint)
    if args.mode == "sample":
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model_type = WanDirectLatent if "text.0.weight" in saved else DirectLatent
        model = model_type(local_state="memory.weight_ih" in saved)
        if model.local_state and "condition_norm.weight" not in saved:
            # Original local checkpoints only attended to text after sampling.
            model.condition_norm = None
        if saved["pos.weight"].shape[1] == 3:
            # Preserve the old checkpoint's time projection for this rollout length.
            weights = F.pad(saved["pos.weight"], (0, 1))
            weights[:, 2] *= (args.frames - 1) / 32
            saved["pos.weight"] = weights
            model.legacy_state = True
        model.load_state_dict(saved)
        del saved
        model.cuda()
        model.eval()
        with torch.no_grad():
            row = dataset[args.index]
            text = encoder([row["prompts"]])["prompt_embeds"].float()
            frames = [row["clean_latent"][:1].cuda()]
            history = None
            for t in range(1, args.frames):
                history = model.remember(history, frames[-1], t-1, args.frames)
                pred, _ = model(history, text, t, frames[-1].shape[-2:], args.frames)
                frames.append(pred)
            torch.save(torch.stack(frames, dim=1).cpu(), args.output)
        return
    model = WanDirectLatent()
    model.initialize_wan(args.wan_weights)
    print("Initialized patch/text projections, attention and FFN from Wan block 0", flush=True)
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
    for epoch in range(args.epochs):
        for step, batch in enumerate(loader):
            z = batch["clean_latent"].cuda()
            with torch.no_grad():
                text = encoder(batch["prompts"])["prompt_embeds"].float()
            t = torch.randint(1, z.size(1), ()).item()
            history = None
            for i in range(t):
                history = model.remember(history, z[:, i], i, z.size(1))
            pred, kl = model(history, text, t, z.shape[-2:], z.size(1), z[:, t])
            loss = F.mse_loss(pred, z[:, t]) + 0.01 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0:
                print(epoch, step, float(loss.detach()), flush=True)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)


if __name__ == "__main__":
    main()
