"""Compare action conditions on matched latent rollouts, without decoding video."""
import argparse
import json
import os
from pathlib import Path

# Preserve the original ten prompts so results remain paired across runs.
ACTION_EDITS = {
    151: ("is running away", "is crawling away"),
    314: ("looking intently", "gazing intently"),
    371: ("are walking around", "are running around"),
    762: ("holds a gentle night light", "supports a gentle night light"),
    1101: ("walks confidently", "runs confidently"),
    1252: ("holding a revolver, stands", "carrying a revolver, stands"),
    1318: ("occasionally smiling politely", "occasionally crying quietly"),
    1327: ("stands and smiles warmly", "stands and grins warmly"),
    2349: ("watching", "cheering"),
    2555: ("gently turning", "gently flipping"),
}
NAMES = ("PAB", "PB", "PA_prime_B")


def select_prompts(path):
    found = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if line_number not in ACTION_EDITS:
                continue
            row = json.loads(line)
            conditions = row["conditions"]
            expected, replacement = ACTION_EDITS[line_number]
            spans = [span for span in row["spans"] if span["field"] == "action"]
            caption = conditions["PAB"]
            if len(spans) != 1 or spans[0]["text"] != expected:
                raise ValueError(f"Training prompt {line_number} has changed")
            start, end = spans[0]["start"], spans[0]["end"]
            if caption[start:end] != expected:
                raise ValueError(f"Action offsets do not match prompt {line_number}")
            alternate = caption if replacement is None else caption[:start] + replacement + caption[end:]
            found.add(line_number)
            yield {"line": line_number, "action": expected, "alternate": replacement or expected,
                   "action_changed": True,
                   "edit_type": "near_synonym" if line_number in (314, 762, 1252, 1327, 2555) else "distinct_action",
                   "prompts": dict(zip(NAMES, (caption, conditions["PB"], alternate)))}
    if found != ACTION_EDITS.keys():
        raise ValueError(f"Missing training prompts: {sorted(ACTION_EDITS.keys() - found)}")


def rms(value):
    return value.float().square().mean().sqrt().item()


def cosine(left, right):
    left, right = left.float().flatten(), right.float().flatten()
    denom = left.norm().item() * right.norm().item()
    return (left.dot(right).item() / denom) if denom > 1e-12 else None


def plot(folder, rows, latent_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(9, 4))
    for pair in ("PB", "PA_prime_B"):
        items = [r for r in latent_rows if r["contrast"] == pair]
        ax.plot([r["sample"] for r in items], [r["relative_l2"] for r in items], "o-", label=pair)
    ax.set(xlabel="Training prompt", ylabel="Relative L2 to PAB latent")
    controls = [r for r in latent_rows if r["contrast"] == "PA_prime_B" and not r["action_changed"]]
    ax.scatter([r["sample"] for r in controls], [r["relative_l2"] for r in controls],
               marker="x", color="black", label="Unchanged action control", zorder=4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "generator_latent_distance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for col, source in enumerate(("teacher", "fake", "teacher_minus_fake")):
        for row, contrast in enumerate(("PB", "PA_prime_B")):
            ax = axes[row, col]
            items = [r for r in rows if r["source"] == source and r["contrast"] == contrast
                     and (contrast == "PB" or r["action_changed"])]
            levels = sorted({r["sigma"] for r in items})
            for key, label in (("same_rms", "Same latent"),
                               ("matched_rms", "Paired rollouts")):
                values = [[r[key] for r in items if r["sigma"] == level] for level in levels]
                ax.plot(levels, [np.mean(v) for v in values], "o-", label=label,
                        color="tab:blue" if key == "same_rms" else "tab:orange")
            ax.set(title=f"{source} | {contrast}", xlabel="Sigma", ylabel="Score difference RMS")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "score_response.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, contrast in zip(axes, ("PB", "PA_prime_B")):
        for source, key, label in (("teacher", "teacher_fake_cosine", "Teacher vs fake, same latent"),
                                    ("teacher", "teacher_fake_matched_cosine", "Teacher vs fake, paired"),
                                    ("teacher_minus_fake", "same_matched_cosine", "Residual: same vs paired")):
            items = [r for r in rows if r["source"] == source and r["contrast"] == contrast
                     and r[key] is not None and (contrast == "PB" or r["action_changed"])]
            levels = sorted({r["sigma"] for r in items})
            if levels:
                ax.plot(levels, [np.mean([r[key] for r in items if r["sigma"] == level])
                                 for level in levels], "o-", label=label)
        ax.set(title=contrast, xlabel="Sigma", ylabel="Cosine", ylim=(-1.05, 1.05))
        if ax.lines:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "score_direction.png", dpi=160)
    plt.close(fig)

    for source in ("teacher", "fake", "teacher_minus_fake"):
        items = [r for r in rows if r["source"] == source]
        for metric, label in (("rms", "Difference RMS"), ("cosine", "Score cosine")):
            for contrast in ("PB", "PA_prime_B"):
                subset = [r for r in items if r["contrast"] == contrast]
                levels = sorted({r["sigma"] for r in subset})
                fig, axes = plt.subplots(2, len(levels), figsize=(15, 6), squeeze=False,
                                         constrained_layout=True)
                maps = []
                for kind in ("text", "both"):
                    for level in levels:
                        samples = [np.asarray(r[f"{kind}_{metric}_map"], dtype=float)
                                   for r in subset if r["sigma"] == level]
                        total = np.nansum(samples, axis=0)
                        count = np.isfinite(samples).sum(axis=0)
                        maps.append(np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0))
                vmax = max((np.nanmax(m) for m in maps if np.isfinite(m).any()), default=0)
                for ax, data, kind, level in zip(axes.flat, maps,
                        ("Text change",) * len(levels) + ("Paired rollouts",) * len(levels), levels * 2):
                    cmap = plt.get_cmap("coolwarm" if metric == "cosine" else "magma").copy()
                    cmap.set_bad("lightgray")
                    im = ax.imshow(data.T, aspect="auto", origin="lower", cmap=cmap,
                                   vmin=-1 if metric == "cosine" else 0,
                                   vmax=1 if metric == "cosine" else max(vmax, 1e-12))
                    ax.set(title=f"{kind} | sigma={level:.2f}", xlabel="Latent frame",
                           ylabel="Latent channel")
                fig.colorbar(im, ax=axes, label=label, shrink=0.85)
                fig.savefig(folder / f"heatmap_{source}_{contrast}_{metric}.png", dpi=150)
                plt.close(fig)


def common_direction_maps(pab, pb, alternate):
    a, b = (value.float().flatten(2) for value in (pab, alternate))
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    cosine = (a * b).sum(-1) / (na * nb).clamp_min(1e-12)
    relative = (a - b).norm(dim=-1) / ((na + nb) / 2).clamp_min(1e-12)
    stable = (na > 1e-8) & (nb > 1e-8) & (cosine >= 0.95) & (relative <= 0.25)
    common = (a + b) / 2
    nc = common.norm(dim=-1)

    def masked(values, valid):
        return [[v if keep else None for v, keep in zip(row, mask)]
                for row, mask in zip(values.tolist(), valid.tolist())]

    score = pb.float().flatten(2)
    ns = score.norm(dim=-1)
    similarity = (common * score).sum(-1) / (nc * ns).clamp_min(1e-12)
    return {
        "stable": stable.tolist(),
        "paired_cosine": masked(similarity.clamp(-1, 1), stable & (ns > 1e-8)),
        "paired_norm_ratio": masked(ns / nc.clamp_min(1e-12), stable),
    }


def plot_common_direction(folder, rows):
    import matplotlib.pyplot as plt
    import numpy as np

    fields = (("stable", "Stable fraction", 0),
              ("paired_cosine", "PB on PB latent", -1))
    for source in ("teacher", "fake", "teacher_minus_fake"):
        items = [r for r in rows if r["source"] == source and "common_direction" in r]
        levels = sorted({r["sigma"] for r in items})
        if not levels:
            continue
        fig, axes = plt.subplots(len(fields), len(levels), figsize=(15, 6), squeeze=False, constrained_layout=True)
        for axis_row, (key, label, lo) in zip(axes, fields):
            cmap = plt.get_cmap("viridis" if key == "stable" else "coolwarm").copy()
            cmap.set_bad("lightgray")
            for ax, level in zip(axis_row, levels):
                samples = np.asarray([r["common_direction"][key] for r in items if r["sigma"] == level],
                                     dtype=float)
                count = np.isfinite(samples).sum(axis=0)
                total = np.nansum(samples, axis=0)
                avg = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
                im = ax.imshow(avg.T, aspect="auto", origin="lower", cmap=cmap, vmin=lo, vmax=1)
                ax.set(title=f"{label} | sigma={level:.2f}", xlabel="Latent frame", ylabel="Latent channel")
            fig.colorbar(im, ax=axis_row, shrink=0.85)
        fig.savefig(folder / f"common_direction_{source}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/A.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fake-checkpoint", type=Path, help="Merged trained fake critic weights")
    parser.add_argument("--common-only", action="store_true", help="Only compute and plot paired common directions")
    parser.add_argument("--prompts-only", action="store_true")
    args = parser.parse_args()

    from omegaconf import OmegaConf
    if args.fake_checkpoint is not None and not args.fake_checkpoint.is_file():
        parser.error(f"fake checkpoint not found: {args.fake_checkpoint}")

    cfg = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load(args.config))
    samples = list(select_prompts(Path(cfg.data_path)))
    if args.prompts_only:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "prompts.json").write_text(
            json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from model.condition_scores import make_wan_predictor
    from scripts.action_latent_pipeline import CausalInferencePipeline
    from utils.wan_wrapper import WanDiffusionWrapper

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if world_size > 1 else torch.device(args.device)
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=2))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "prompts.json").write_text(
            json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    local_samples = list(enumerate(samples, 1))[rank::world_size]
    dtype = torch.bfloat16
    OmegaConf.update(cfg, "model_kwargs.lora_rank", 0)
    pipeline = CausalInferencePipeline(cfg, device=device, vae=torch.nn.Identity()).eval()
    state = torch.load("checkpoints/framewise/causal_forcing.pt", map_location="cpu", weights_only=False)
    key = "generator_ema" if "generator_ema" in state else "generator"
    pipeline.generator.load_state_dict(
        {name.replace("_fsdp_wrapped_module.", ""): value for name, value in state[key].items()})
    del state
    pipeline.to(device=device, dtype=dtype)
    scheduler = pipeline.scheduler
    levels = [int((scheduler.sigmas - target).abs().argmin()) for target in (0.1, 0.3, 0.5, 0.7, 0.9)]
    latent_rows, score_rows = [], []
    metadata = {"generator": "checkpoints/framewise/causal_forcing.pt", "generator_key": key,
                "teacher": cfg.real_name, "fake": cfg.fake_name, "fake_source": str(args.fake_checkpoint) if args.fake_checkpoint else "training initialization",
                "seed": args.seed, "latent_frames": 12, "world_size": world_size}
    if rank == 0:
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with torch.no_grad():
        rollouts = []
        for index, sample in local_samples:
            videos = []
            for prompt in sample["prompts"].values():
                with torch.random.fork_rng(devices=[device]):
                    torch.manual_seed(args.seed + index)
                    noise = torch.randn((1, 12, 16, 60, 104), device=device, dtype=dtype)
                    videos.append(pipeline.inference(noise=noise, text_prompts=[prompt]).cpu())
            rollouts.append(videos)
            if args.common_only:
                print(f"[rank {rank}] Generated latent triplet {index}/10", flush=True)
                continue
            base = videos[0].float()
            for label, video in zip(NAMES[1:], videos[1:]):
                latent_rows.append({"sample": index, "contrast": label,
                                    "action_changed": sample["action_changed"],
                                    "relative_l2": rms(base - video.float()) / max(rms(base), 1e-12),
                                    "cosine": cosine(base, video)})
            print(f"[rank {rank}] Generated latent triplet {index}/10", flush=True)

        encoder = pipeline.text_encoder
        del pipeline
        torch.cuda.empty_cache()
        encoded_prompts = [[encoder(text_prompts=[prompt]) for prompt in sample["prompts"].values()]
                           for _, sample in local_samples]
        del encoder
        torch.cuda.empty_cache()

        def score_grid(predict, videos, encoded, sigma, timestep, noise):
            return torch.stack([torch.stack([
                predict(((1 - sigma) * video.to(device).float() + sigma * noise.float()).to(dtype),
                        timestep, condition, None)[0].cpu()
                for condition in encoded]) for video in videos])

        def paired_scores(predict, videos, encoded, sigma, timestep, noise):
            return tuple(predict(((1 - sigma) * video.to(device).float() + sigma * noise.float()).to(dtype),
                                 timestep, condition, None)[0].cpu()
                         for video, condition in zip(videos, encoded))

        teacher = WanDiffusionWrapper(model_name=cfg.real_name, is_causal=False).eval().to(device=device, dtype=dtype)
        if args.fake_checkpoint is None and cfg.fake_name == cfg.real_name:
            fake = teacher
        else:
            fake = WanDiffusionWrapper(model_name=cfg.fake_name, is_causal=False).eval()
            if args.fake_checkpoint is not None:
                state = torch.load(args.fake_checkpoint, map_location="cpu", weights_only=True)
                fake.load_state_dict(state["fake"], strict=True)
                del state
            fake.to(device=device, dtype=dtype)
        teacher_predict = make_wan_predictor(teacher, "score", scheduler)
        fake_predict = teacher_predict if fake is teacher else make_wan_predictor(fake, "score", scheduler)
        for (index, _), videos, encoded in zip(local_samples, rollouts, encoded_prompts):
            rng = torch.Generator(device=device).manual_seed(args.seed + 10000 + index)
            noise = torch.randn(videos[0].shape, device=device, dtype=dtype, generator=rng)
            for level in levels:
                sigma = scheduler.sigmas[level].item()
                timestep = scheduler.timesteps[level].to(device).reshape(1, 1).expand(1, videos[0].shape[1])
                if args.common_only:
                    real = paired_scores(teacher_predict, videos, encoded, sigma, timestep, noise)
                    generated = real if fake is teacher else paired_scores(
                        fake_predict, videos, encoded, sigma, timestep, noise)
                    residual = tuple(r - f for r, f in zip(real, generated))
                    for source, scores in (("teacher", real), ("fake", generated),
                                           ("teacher_minus_fake", residual)):
                        score_rows.append({"sample": index, "sigma": sigma, "contrast": "PB", "source": source,
                                           "common_direction": common_direction_maps(*scores)})
                    continue
                real = score_grid(teacher_predict, videos, encoded, sigma, timestep, noise)
                generated = real if fake is teacher else score_grid(fake_predict, videos, encoded, sigma, timestep, noise)
                for position, contrast in enumerate(NAMES[1:], 1):
                    between = cosine(real[0, 0] - real[0, position], generated[0, 0] - generated[0, position])
                    paired = cosine(real[0, 0] - real[position, position], generated[0, 0] - generated[position, position])
                    for source, grid in (("teacher", real), ("fake", generated),
                                         ("teacher_minus_fake", real - generated)):
                        same = grid[0, 0] - grid[0, position]
                        matched = grid[0, 0] - grid[position, position]
                        video_only = grid[0, position] - grid[position, position]
                        maps = {}
                        for kind, left, right in (
                            ("text", grid[0, 0], grid[0, position]),
                            ("both", grid[0, 0], grid[position, position]),
                        ):
                            left, right = left.float().flatten(2), right.float().flatten(2)
                            denom = left.norm(dim=-1) * right.norm(dim=-1)
                            similarity = (left * right).sum(dim=-1) / denom.clamp_min(1e-12)
                            maps[f"{kind}_rms_map"] = (left - right).square().mean(dim=-1).sqrt().tolist()
                            maps[f"{kind}_cosine_map"] = [
                                [float(value) if valid else None for value, valid in zip(frame, mask)]
                                for frame, mask in zip(similarity.clamp(-1, 1).tolist(), (denom > 1e-12).tolist())
                            ]
                        if contrast == "PB":
                            maps["common_direction"] = common_direction_maps(grid[0, 0], grid[1, 1], grid[2, 2])
                        score_rows.append({**maps, "sample": index, "sigma": sigma, "contrast": contrast, "source": source,
                                           "action_changed": samples[index - 1]["action_changed"],
                                           "grid_rms": [[rms(value) for value in row] for row in grid],
                                           "same_rms": rms(same), "matched_rms": rms(matched),
                                           "video_only_rms": rms(video_only),
                                           "matched_pre_z_rms": rms(matched) * sigma**2 / (1 - sigma),
                                           "same_matched_cosine": cosine(same, matched),
                                           "teacher_fake_cosine": between, "teacher_fake_matched_cosine": paired})
            print(f"[rank {rank}] Scored latent triplet {index}/10", flush=True)
    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object((latent_rows, score_rows), gathered, dst=0)
        dist.destroy_process_group()
        if rank != 0:
            return
        latent_rows = [row for latent_part, _ in gathered for row in latent_part]
        score_rows = [row for _, score_part in gathered for row in score_part]

    latent_rows.sort(key=lambda row: (row["sample"], NAMES.index(row["contrast"])))
    score_rows.sort(key=lambda row: (row["sample"], row["sigma"], NAMES.index(row["contrast"]), row["source"]))
    (args.output / "metrics.json").write_text(json.dumps({"latent": latent_rows, "score": score_rows}, indent=2),
                                             encoding="utf-8")
    if not args.common_only:
        plot(args.output, score_rows, latent_rows)
    plot_common_direction(args.output, score_rows)


if __name__ == "__main__":
    main()
