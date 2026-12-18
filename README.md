# Direct Latent Prediction for Autoregressive Video Generation

**Xueli Zhang · Ongoing research** · [Model and training code](direct_latent.py) · [Data loader](utils/dataset.py)

Given a first frame and a text prompt, can a video model predict each subsequent latent frame in one Transformer pass? How much visual history does it need to keep a moving subject recognizable when it leaves the scene and returns?

This branch explores those questions with a prototype built on [Causal Forcing](https://github.com/thu-ml/Causal-Forcing) and [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The model samples a local state for each patch, then predicts all patches of the next clean latent frame in parallel. Each prediction becomes part of the history for the next frame. There is no iterative denoising loop.

## Video demo

[![Sample 2, midpoint frame. Click to open the full video.](assets/sample_2.jpg)](https://raw.githubusercontent.com/Shelly-icecream/Factorized-Forcing/direct-latent-ar/assets/sample_2.mp4)

[Play or download Sample 2 (MP4)](https://raw.githubusercontent.com/Shelly-icecream/Factorized-Forcing/direct-latent-ar/assets/sample_2.mp4) · 832 × 480 · 81 frames · 16 fps · 5.06 seconds

### Inference speed

A separate run (Sample 1) reported **103.33 latent frames/s** on the generation progress bar for 20 predicted latents after the seed. This corresponds to about **9.68 ms per latent**. The timer excludes text encoding, VAE decoding and MP4 export. CUDA was not explicitly synchronized, so this is an approximate loop rate. Sample 2 has no recorded timing.

## Local prediction and residual refinement

The local generator produces a complete clean latent first. A four-layer Transformer then predicts a correction. Both outputs have shape `[16, 60, 104]`, so you can measure what the refiner adds by comparing the two reconstruction errors.

```mermaid
flowchart TD
    A[Previous frame] --> B[Per-patch GRU and four neighbors]
    B --> C[Local state distribution]
    T[Prompt and relative time] --> C
    C --> D[Sample 32 values per patch]
    D --> E[Draft latent]
    E --> F[History attention]
    H[First and latest frames plus summaries] --> F
    F --> G[Four spatial and text attention blocks]
    G --> R[Residual]
    E --> Z[Add draft and residual]
    R --> Z
    Z --> A
```

1. A 2 x 2 patch projection yields 1,560 positions. Each position keeps a recurrent state and reads its up, down, left and right neighbors in a fixed order. The query attends to the prompt before sampling. For frame index `t` and length `T > 1`, progress is `t / (T - 1)` and the step size is `1 / (T - 1)`.
2. The local head combines each sampled state with local context and the latest frame's value features. It predicts all 64 values per patch in parallel.
3. The refiner embeds the draft, reads the visual cache and applies spatial self-attention, text cross-attention and feed-forward layers at width 384. Its output projection starts at zero. The final frame enters the next prediction's history.

The residual generator trains from scratch and uses Wan's frozen text encoder and video VAE. The earlier Wan backbone remains available with `--architecture wan --depth 30`. Quality, long-horizon stability and speed relative to Causal Forcing remain open evaluation questions.

### What stays in memory?

| History | Stored representation | Purpose |
| --- | --- | --- |
| First frame | Full spatial keys and values | Keep an appearance reference |
| Latest frame | Full spatial keys and values | Preserve recent detail |
| Each intermediate frame | One spatially averaged key and value | Summarize earlier context |
| Each patch position | One recurrent state | Accumulate local changes |

The generator reads one shared visual cache before the refinement blocks. With one observed frame, the cache holds 1,560 positions. With `H >= 2` observed frames, it holds `2 x 1,560 + H - 2` positions. For example, predicting frame 12 uses 3,129 cached positions. Each additional intermediate frame adds one position. This count describes the visual cache alone, excluding model weights, activations, and output frames.

## Training objective

For each video, training selects one random target after the first frame and builds the history from ground-truth latents. A training-only posterior also sees the target patch. The generator learns to reconstruct the next frame from posterior samples, while a KL term trains the prior to approximate that posterior.

```text
loss = mse + coarse_weight * coarse_mse + kl_weight * kl
```

Here `mse` measures the final prediction, `coarse_mse` measures the draft and `kl` averages KL(posterior || prior) across patches, state dimensions and batch. Logs include the weighted KL term and the synchronized gradient norm. Inference samples from the prior and feeds generated frames back into memory. Evaluate these rollouts separately from training reconstruction.

## Run the prototype

Run the commands from the repository root on a CUDA machine with a compatible PyTorch and FlashAttention installation.

```bash
git clone --branch direct-latent-ar https://github.com/Shelly-icecream/Factorized-Forcing.git
cd Factorized-Forcing
conda create -n direct-latent python=3.10 -y
conda activate direct-latent
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/openai/CLIP.git
python -m pip install flash-attn --no-build-isolation
python -m pip install -e .
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
```

### Prepare clean latents

If you already have `dataset/clean_data/data.mdb`, skip this step. The [LMDB reader](utils/dataset.py) returns a prompt and a clean sequence shaped `[T, 16, 60, 104]`. The example dataset used for development contains 6,505 sequences of 21 latent frames each.

**Data preparation deletes source shards.** The [upstream merge script](utils/merge_and_get_clean.py) extracts clean latents from chunk-wise shards and removes both processed chunk-wise shards and matching frame-wise shard directories. Use a fresh dataset directory and keep any shards you need elsewhere.

```bash
hf download zhuhz22/Causal-Forcing-data --local-dir dataset
python utils/merge_and_get_clean.py
```

### Train

The [experiment configuration](configs/direct_latent_ar.yaml) selects four-direction features, 32-dimensional states, four refinement layers, AdamW at 0.0001 and a KL weight of 0.1. CLI options override YAML. Both examples use a fresh output path because `--checkpoint` is a training destination. Training starts from initialization on every launch.

Choose one command. For a single GPU:

```bash
python direct_latent.py train --config configs/direct_latent_ar.yaml --checkpoint checkpoints/residual.pt
```

For five GPUs with one video per GPU per step:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 OMP_NUM_THREADS=4 \
python -m torch.distributed.run --standalone --nproc_per_node=5 \
    direct_latent.py train --config configs/direct_latent_ar.yaml --checkpoint checkpoints/residual.pt
```

Rank zero updates `residual.pt` after each epoch and saves numbered weights every 500 optimizer steps, starting with `residual_step000500.pt`. Set `save_every: 0` to disable numbered saves.

### Continue a video

```bash
python direct_latent.py sample --config configs/direct_latent_ar.yaml \
    --checkpoint checkpoints/residual.pt --index 0 --frames 21 --fps 16 \
    --output outputs/local_residual/sample_0.mp4
```

The sampler infers the architecture from the checkpoint. It takes the seed and prompt from dataset row 0 and generates 20 more latent frames. The Wan VAE decodes the 21 latents to 81 RGB frames. MP4 export writes H.264 directly without saving an intermediate tensor.

For latent-only output, use `--output continuation.pt`. To decode a saved sequence:

```bash
python direct_latent.py decode --input continuation.pt --output continuation.mp4 --fps 16
```

## Evaluation questions

- **Motion:** Does the model outperform copying the previous frame, especially in moving regions?
- **Memory:** When a subject reappears, how much detail survives with the recurrent state and pooled history? Compare against a recent-frame window at a matched cache budget.
- **Efficiency:** Under matched seed frames, prompts, precision, and hardware, how do end-to-end latency, peak memory, and temporal consistency compare with Causal Forcing?

## Acknowledgments

This research branch adapts the [Causal Forcing codebase](https://github.com/thu-ml/Causal-Forcing) and uses [Wan 2.1](https://github.com/Wan-Video/Wan2.1) weights and components. See the [original branch documentation](https://github.com/Shelly-icecream/Factorized-Forcing/blob/1ebf165b588f73527de330656905056182c71627/README.md) for the upstream training pipelines, references, and credits. See also the [repository license](LICENSE).
