"""Clean-frame continuation. Train on clean LMDB or roll out from a dataset seed."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class DirectLatent(nn.Module):
    def __init__(self, width=192, state_dim=32, text_dim=4096):
        super().__init__()
        self.patch = nn.Conv2d(16, width, 2, stride=2)
        self.pos = nn.Linear(3, width)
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

    def positions(self, grid, index):
        h, w = grid.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=grid.device),
                              torch.linspace(-1, 1, w, device=grid.device), indexing="ij")
        return self.pos(torch.stack((y, x, torch.full_like(x, index / 32)), -1).reshape(h*w, 3))

    def remember(self, history, frame, index):
        grid = self.patch(frame)
        tokens = grid.flatten(2).transpose(1, 2) + self.positions(grid, index)
        key, value = self.kv(tokens).chunk(2, -1)
        # Full latest-frame detail and one summary per earlier frame.
        summaries = [] if history is None else history[2] + [
            (history[0].mean(1, keepdim=True), history[1].mean(1, keepdim=True))]
        return key, value, summaries

    def forward(self, history, text, index, hw, target=None):
        key, value, summaries = history
        valid = text.abs().sum(-1) > 0
        words = self.text(text)
        pooled = (words * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        context = torch.cat((value.mean(1), pooled), -1)
        mu, logstd = self.prior(context).chunk(2, -1)
        logstd = logstd.clamp(-6, 3)
        kl = mu.new_zeros(())
        if target is not None:
            observed = self.patch(target).mean((2, 3))
            qm, qs = self.posterior(torch.cat((context, observed), -1)).chunk(2, -1)
            qs = qs.clamp(-6, 3)
            kl = (logstd - qs + 0.5 * ((2*(qs-logstd)).exp() +
                  ((qm-mu)*(-logstd).exp()).square() - 1)).mean()
            mu, logstd = qm, qs
        state = mu + torch.randn_like(mu) * logstd.exp()
        h, w = hw
        grid = value.transpose(1, 2).reshape(value.size(0), -1, h//2, w//2)
        near = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False)
        q = self.local((grid + near).flatten(2).transpose(1, 2))
        q = q + self.positions(grid, index) + self.state(state)[:, None]
        keys = torch.cat([k for k, _ in summaries] + [key], 1)
        values = torch.cat([v for _, v in summaries] + [value], 1)
        q = q + F.scaled_dot_product_attention(q[:, None], keys[:, None], values[:, None])[:, 0]
        q = q + self.text_attn(q, words, words, key_padding_mask=~valid, need_weights=False)[0]
        patches = self.head(self.spatial(q)).transpose(1, 2)
        return F.fold(patches, hw, 2, stride=2), kl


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
    args = parser.parse_args()
    if not (Path(args.data) / "data.mdb").is_file():
        parser.error(f"Missing clean LMDB: {args.data}/data.mdb")
    dataset = LatentLMDBDataset(args.data)
    encoder = WanTextEncoder().cuda().eval()
    model = DirectLatent().cuda()
    checkpoint = Path(args.checkpoint)
    if args.mode == "sample":
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            row = dataset[args.index]
            text = encoder([row["prompts"]])["prompt_embeds"].float()
            frames = [row["clean_latent"][:1].cuda()]
            history = None
            for t in range(1, args.frames):
                history = model.remember(history, frames[-1], t-1)
                pred, _ = model(history, text, t, frames[-1].shape[-2:])
                frames.append(pred)
            torch.save(torch.stack(frames, dim=1).cpu(), args.output)
        return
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
                history = model.remember(history, z[:, i], i)
            pred, kl = model(history, text, t, z.shape[-2:], z[:, t])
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
