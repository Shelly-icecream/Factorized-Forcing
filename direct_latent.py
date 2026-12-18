"""Clean-frame continuation. Train on clean LMDB or roll out from a dataset seed."""
import argparse
import sys
import math
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as checkpoint_block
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
            self.direction_proj = nn.Linear(4 * state_dim, width)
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

    @staticmethod
    def cardinal_neighbors(spatial):
        # Fixed channel order: up, down, left, right. Off-grid neighbors are zero.
        padded = F.pad(spatial, (1, 1, 1, 1))
        return torch.cat((
            padded[:, :, :-2, 1:-1],
            padded[:, :, 2:, 1:-1],
            padded[:, :, 1:-1, :-2],
            padded[:, :, 1:-1, 2:],
        ), dim=1)

    def local_context(self, memory, grid, index, total_frames, words, valid):
        h, w = grid.shape[-2:]
        spatial = memory.transpose(1, 2).reshape(memory.size(0), -1, h, w)
        if self.direction_proj is None:
            # Preserve the original context for previously trained checkpoints.
            neighbors = F.avg_pool2d(spatial, 3, 1, 1, count_include_pad=False)
            projection = self.memory_proj
        else:
            neighbors = self.cardinal_neighbors(spatial)
            projection = self.direction_proj
        center = self.memory_proj(memory) + self.positions(grid, index, total_frames)
        nearby = projection(neighbors.flatten(2).transpose(1, 2))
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
        return self.generate(history, context, state, grid, words, valid, index, total_frames, hw, kl)

    def generate(self, history, context, state, grid, words, valid, index, total_frames, hw, kl):
        key, value, prefix = history[:3]
        near = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False)
        q = self.local((grid + near).flatten(2).transpose(1, 2))
        q = q + self.positions(grid, index, total_frames) + self.state(state)
        keys = torch.cat([k for k, _ in prefix] + [key], 1)
        values = torch.cat([v for _, v in prefix] + [value], 1)
        q = q + F.scaled_dot_product_attention(q[:, None], keys[:, None], values[:, None])[:, 0]
        features = self.refine(q, words, valid, hw)
        patches = self.head(features).transpose(1, 2)
        return F.fold(patches, hw, 2, stride=2), kl

    def refine(self, q, words, valid, hw):
        q = q + self.text_attn(q, words, words, key_padding_mask=~valid, need_weights=False)[0]
        return self.spatial(q)


class LocalResidual(DirectLatent):
    """Predict a clean patch locally, then correct it using spatial and text attention."""
    def __init__(self, width=384, depth=4, state_dim=32):
        super().__init__(width=width, state_dim=state_dim)
        self.local = nn.Sequential(
            nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, 64))
        self.spatial = nn.ModuleList([
            nn.TransformerDecoderLayer(width, 8, width * 4, dropout=0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.residual_norm = nn.LayerNorm(width)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def generate(self, history, context, state, grid, words, valid, index, total_frames, hw, kl):
        key, value, prefix = history[:3]
        local_input = torch.cat((context, value, self.state(state)), dim=-1)
        patches = self.local(local_input)
        coarse = F.fold(patches.transpose(1, 2), hw, 2, stride=2)

        # Only the clean draft enters the refiner, alongside history and text.
        q = self.patch(coarse).flatten(2).transpose(1, 2)
        q = q + self.positions(grid, index, total_frames)
        keys = torch.cat([k for k, _ in prefix] + [key], 1)
        values = torch.cat([v for _, v in prefix] + [value], 1)
        q = q + F.scaled_dot_product_attention(q[:, None], keys[:, None], values[:, None])[:, 0]
        for block in self.spatial:
            q = block(q, words, memory_key_padding_mask=~valid)
        delta = self.head(self.residual_norm(q))
        final = coarse + F.fold(delta.transpose(1, 2), hw, 2, stride=2)
        return final, kl, coarse


class WanDirectLatent(DirectLatent):
    """Wan spatial backbone with a shared external video history."""
    def __init__(self, local_state=True, depth=30, state_dim=32):
        super().__init__(width=1536, local_state=local_state, state_dim=state_dim)
        self.text = nn.Sequential(nn.Linear(4096, 1536), nn.GELU(approximate="tanh"),
                                  nn.Linear(1536, 1536))
        self.text_attn = nn.MultiheadAttention(1536, 12, batch_first=True)
        if depth:
            from wan.modules.model import WanAttentionBlock, rope_params

            del self.spatial
            self.blocks = nn.ModuleList([
                WanAttentionBlock("t2v_cross_attn", 1536, 8960, 12, cross_attn_norm=True)
                for _ in range(depth)
            ])
            self.blocks.requires_grad_(False)
            for block in self.blocks:
                block.modulation.requires_grad_(True)
            freqs = torch.cat([rope_params(1024, d) for d in (44, 42, 42)], dim=1)
            self.register_buffer("freqs", freqs, persistent=False)
            self.register_buffer("clean_condition", torch.zeros(1, 6, 1536))
            self.output_norm = nn.LayerNorm(1536)
            return
        # Old single-layer checkpoints use PyTorch's encoder layout.
        self.spatial = nn.TransformerEncoderLayer(
            1536, 12, 8960, dropout=0, activation=nn.GELU(approximate="tanh"),
            batch_first=True, norm_first=True, layer_norm_eps=1e-6)

    def refine(self, q, words, valid, hw):
        if not hasattr(self, "blocks"):
            return super().refine(q, words, valid, hw)
        grid = torch.tensor([[1, hw[0] // 2, hw[1] // 2]] * q.size(0))
        lengths = valid.sum(1, dtype=torch.int32)
        args = (self.clean_condition, None, grid, self.freqs, words, lengths)
        for block in self.blocks:
            if self.training:
                q = checkpoint_block(block, q, *args, use_reentrant=False)
            else:
                q = block(q, *args)
        return self.output_norm(q)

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
            from wan.modules.model import sinusoidal_embedding_1d

            # Fold Wan's clean endpoint into a constant. No noise schedule at runtime.
            condition = sinusoidal_embedding_1d(256, torch.zeros(1)).float()
            for name in ("time_embedding.0", "time_embedding.2", "time_projection.1"):
                if name != "time_embedding.0":
                    condition = F.silu(condition)
                condition = F.linear(condition, read(name + ".weight").float(),
                                    read(name + ".bias").float())
            self.clean_condition.copy_(condition.reshape(1, 6, 1536))
            for index, block in enumerate(self.blocks):
                block.load_state_dict({
                    name: read(f"blocks.{index}.{name}") for name in block.state_dict()
                })
            prefix = "blocks.0.cross_attn."
            for field in ("weight", "bias"):
                packed = torch.cat([read(prefix + name + "." + field) for name in "qkv"])
                getattr(self.text_attn, "in_proj_" + field).copy_(packed)
            copy_linear(self.text_attn.out_proj, prefix + "o")


class TrainingStep(nn.Module):
    """Include the recurrent history encoder in the distributed forward."""
    def __init__(self, model, kl_weight=0.01, coarse_weight=1.0):
        super().__init__()
        self.coarse_weight = coarse_weight
        self.kl_weight = kl_weight
        self.model = model

    def forward(self, z, text, t):
        history = None
        for i in range(t):
            history = self.model.remember(history, z[:, i], i, z.size(1))
        pred, kl, *draft = self.model(history, text, t, z.shape[-2:], z.size(1), z[:, t])
        mse = F.mse_loss(pred, z[:, t])
        weighted_kl = self.kl_weight * kl
        coarse_mse = F.mse_loss(draft[0], z[:, t]) if draft else mse.new_zeros(())
        loss = mse + weighted_kl + self.coarse_weight * coarse_mse
        return loss, torch.stack((loss, mse, kl, weighted_kl, coarse_mse)).detach()


def log_metrics(metrics, model, epoch, step, steps):
    if dist.is_initialized():
        dist.all_reduce(metrics)
        metrics /= dist.get_world_size()
        if dist.get_rank() != 0:
            return
    # DDP already synchronized gradients during backward.
    norms = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    grad_norm = torch.stack(norms).norm().item()
    loss, mse, kl, weighted_kl, coarse_mse = metrics.tolist()
    print(f"epoch={epoch} step={step}/{steps} loss={loss:.6f} mse={mse:.6f} "
          f"coarse_mse={coarse_mse:.6f} kl={kl:.6f} weighted_kl={weighted_kl:.6f} grad_norm={grad_norm:.6f}", flush=True)


@torch.inference_mode()
def export_mp4(latents, output, fps):
    from tempfile import NamedTemporaryFile
    from torchvision.io import write_video
    from utils.wan_wrapper import WanVAEWrapper

    if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[2] != 16:
        raise ValueError("Expected a single [1, T, 16, H, W] latent sequence")
    if not torch.isfinite(latents).all():
        raise ValueError("Latents contain NaN or infinity")
    print("Decoding latents with Wan VAE...", flush=True)
    vae = WanVAEWrapper().eval().to(device="cuda", dtype=torch.bfloat16)
    video = vae.decode_to_pixel(latents.to(device="cuda", dtype=torch.bfloat16))[0]
    if not torch.isfinite(video).all():
        raise ValueError("VAE output contains NaN or infinity")
    pixels = video.add_(1).mul_(127.5).round_().byte().permute(0, 2, 3, 1).contiguous().cpu()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        print(f"Encoding MP4: {output}", flush=True)
        write_video(str(temporary), pixels, fps=fps, video_codec="libx264")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {output} ({len(pixels)} frames at {fps} fps)")


def parse_options(argv):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    options, _ = config_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    parser.add_argument("mode", choices=["train", "sample", "decode"])
    parser.add_argument("--data", default="dataset/clean_data")
    parser.add_argument("--checkpoint", default="checkpoints/direct_latent.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--input", type=Path, help="Existing latent .pt for decode")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--output", type=Path, help="Sample as .pt or .mp4, or decode to .mp4")
    parser.add_argument("--wan-weights", default="wan_models/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")
    parser.add_argument("--architecture", choices=["residual", "wan"], default="residual")
    parser.add_argument("--depth", type=int, choices=range(1, 31))
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--coarse-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--kl-weight", type=float, default=0.01)
    parser.add_argument("--save-every", type=int, default=0,
                        help="Save numbered weights every N optimizer steps (0 disables)")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--neighborhood", choices=["cardinal", "mean"], default="cardinal")
    defaults = []
    if options.config:
        import yaml
        try:
            config = yaml.safe_load(options.config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        if not isinstance(config, dict):
            parser.error("Expected a YAML mapping")
        # Older Wan configs predate the architecture field.
        if "wan_weights" in config and "architecture" not in config:
            defaults.append("--architecture=wan")
        allowed = {name for action in parser._actions for name in action.option_strings}
        for key, value in config.items():
            flag = "--" + str(key).replace("_", "-")
            if flag not in allowed or flag in ("--config", "--help"):
                parser.error(f"Unknown config key: {key}")
            if value is not None:
                defaults.append(f"{flag}={value}")
    # Parsing twice-specified options in order keeps CLI overrides and type checks.
    args = parser.parse_args(defaults + argv)
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    if args.depth is None:
        args.depth = 4 if args.architecture == "residual" else 30
    if args.width <= 0 or args.width % 8 or not math.isfinite(args.coarse_weight) or args.coarse_weight < 0:
        parser.error("width must be a positive multiple of 8 and coarse_weight finite and nonnegative")
    if min(args.epochs, args.batch_size, args.log_every, args.state_dim) < 1 or args.index < 0:
        parser.error("Expected positive counts and a nonnegative index")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.kl_weight) or args.kl_weight < 0:
        parser.error("Expected finite lr > 0 and kl_weight >= 0")
    return parser, args


def save_weights(model, path, rank, distributed):
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        try:
            torch.save(model.state_dict(), temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Saved checkpoint {path}", flush=True)
    if distributed:
        dist.barrier()


def main():
    from utils.dataset import LatentLMDBDataset
    from utils.wan_wrapper import WanTextEncoder

    parser, args = parse_options(sys.argv[1:])
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.mode == "decode":
        if args.input is None or args.input.suffix.lower() != ".pt":
            parser.error("decode requires --input FILE.pt")
        output = args.output or args.input.with_suffix(".mp4")
        if output.suffix.lower() != ".mp4":
            parser.error("decode requires an MP4 output")
        export_mp4(torch.load(args.input, map_location="cpu", weights_only=True), output, args.fps)
        return
    if args.frames < 1:
        parser.error("--frames must be positive")
    if not (Path(args.data) / "data.mdb").is_file():
        parser.error(f"Missing clean LMDB: {args.data}/data.mdb")
    dataset = LatentLMDBDataset(args.data)
    distributed = args.mode == "train" and int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = 0
    if distributed:
        device = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        # Stagger the large CPU T5 loads on a single host.
        for worker in range(dist.get_world_size()):
            if rank == worker:
                encoder = WanTextEncoder().bfloat16().cuda().eval()
            dist.barrier(device_ids=[device])
    else:
        encoder = WanTextEncoder().bfloat16().cuda().eval()
    checkpoint = Path(args.checkpoint)
    if args.mode == "sample":
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state_dim = saved["state.weight"].size(1)
        local_state = "memory.weight_ih" in saved
        if "residual_norm.weight" in saved:
            depth = sum(k.startswith("spatial.") and k.endswith("linear1.weight") for k in saved)
            model = LocalResidual(saved["patch.weight"].size(0), depth, state_dim)
        elif "text.0.weight" in saved:
            depth = sum(name.endswith(".modulation") for name in saved)
            model = WanDirectLatent(local_state=local_state, depth=depth, state_dim=state_dim)
        else:
            model = DirectLatent(local_state=local_state, state_dim=state_dim)
        if model.local_state and "direction_proj.weight" not in saved:
            model.direction_proj = None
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
            from tqdm import tqdm

            # Frame zero comes from the dataset.
            for t in tqdm(range(1, args.frames), desc="Generating video",
                          unit="latent", dynamic_ncols=True, disable=args.frames == 1):
                history = model.remember(history, frames[-1], t-1, args.frames)
                pred, *_ = model(history, text, t, frames[-1].shape[-2:], args.frames)
                frames.append(pred)
            latents = torch.stack(frames, dim=1).cpu()
        output = args.output or Path("continuation.pt")
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".mp4":
            # Release the text encoder and backbone before loading the VAE.
            del model, encoder, frames, history, text
            torch.cuda.empty_cache()
            export_mp4(latents, output, args.fps)
        else:
            torch.save(latents, output)
        return
    if args.architecture == "residual":
        model = LocalResidual(args.width, args.depth, args.state_dim)
        print(f"Local draft + {args.depth} residual blocks, width={args.width}", flush=True)
    else:
        model = WanDirectLatent(depth=args.depth, state_dim=args.state_dim)
        model.initialize_wan(args.wan_weights)
    if args.neighborhood == "mean":
        model.direction_proj = None
    model.cuda()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    train_step = TrainingStep(model, args.kl_weight, args.coarse_weight)
    sampler = None
    if distributed:
        train_step = DistributedDataParallel(train_step, device_ids=[device], broadcast_buffers=False)
        sampler = DistributedSampler(dataset, shuffle=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None)
    for epoch in range(args.epochs):
        if distributed:
            sampler.set_epoch(epoch)
        for step, batch in enumerate(loader):
            z = batch["clean_latent"].cuda()
            with torch.no_grad():
                text = encoder(batch["prompts"])["prompt_embeds"].float()
            t = torch.randint(1, z.size(1), ()).item()
            opt.zero_grad(set_to_none=True)
            loss, metrics = train_step(z, text, t)
            loss.backward()
            if step % args.log_every == 0 or step + 1 == len(loader):
                log_metrics(metrics, model, epoch + 1, step + 1, len(loader))
            opt.step()
            global_step = epoch * len(loader) + step + 1
            if args.save_every and global_step % args.save_every == 0:
                numbered = checkpoint.with_name(
                    f"{checkpoint.stem}_step{global_step:06d}{checkpoint.suffix}"
                )
                save_weights(model, numbered, rank, distributed)
        save_weights(model, checkpoint, rank, distributed)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
