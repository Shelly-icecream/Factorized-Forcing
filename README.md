# Direct Latent Prediction for Autoregressive Video Generation

**Xueli Zhang · Ongoing research** · [Model and training code](direct_latent.py) · [Data loader](utils/dataset.py)

Given a first frame and a text prompt, can a video model predict each subsequent latent frame in one Transformer pass? How much visual history does it need to keep a moving subject recognizable when it leaves the scene and returns?

This branch explores those questions with a prototype built on [Causal Forcing](https://github.com/thu-ml/Causal-Forcing) and [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The model samples a local state for each patch, then predicts all patches of the next clean latent frame in parallel. Each prediction becomes part of the history for the next frame. There is no iterative denoising loop.

**Experimental status.** The implementation supports teacher-forced training and autoregressive continuation. Small-input CPU tests exercised the 30-block forward and backward passes with a substitute attention kernel. Five-process CPU tests checked gradient synchronization. GPU throughput, peak memory, video quality, and long-horizon stability remain unverified.

## How a frame is generated

A latent frame has shape `[16, 60, 104]`. A 2 x 2 patch projection produces a 30 x 52 grid of **1,560 positions**. The diagram follows one prediction step.

```mermaid
flowchart TD
    A[Previous clean latent] --> B[Patch features]
    B --> C[Per-position GRU]
    C --> D[Local context and 3 x 3 neighborhood]
    P[Relative progress and step size] --> D
    T[Prompt embeddings] --> E[Text attention]
    D --> E
    E --> F[Sample a 32-dimensional state per patch]
    B --> G[Shared history KV cache]
    B --> H[Next-frame queries]
    F --> H
    G --> I[History attention]
    H --> I
    I --> J[Wan Transformer blocks]
    T --> J
    J --> K[Predict all clean latent patches in parallel]
    K --> L[Next latent frame]
```

1. **Remember local changes.** A GRU updates one 32-dimensional hidden state at each fixed grid position. Each query combines that position's memory with a 3 x 3 neighborhood average and attends to the text prompt. For zero-based frame index `t` and planned length `T > 1`, the time inputs are `t / (T - 1)` and `1 / (T - 1)`.
2. **Sample local uncertainty.** A conditional Gaussian prior predicts a mean and log standard deviation for every patch. Samples are drawn in parallel. The recurrent state summarizes past observations, while the sampled state represents a possible next change.
3. **Coordinate the frame.** Queries attend to cached visual history. The Wan blocks then mix spatial features and read the prompt. A new output head predicts 64 continuous values per patch, which fold back into a clean latent frame.

### What stays in memory?

| History | Stored representation | Purpose |
| --- | --- | --- |
| First frame | Full spatial keys and values | Keep an appearance reference |
| Latest frame | Full spatial keys and values | Preserve recent detail |
| Each intermediate frame | One spatially averaged key and value | Summarize earlier context |
| Each patch position | One recurrent state | Accumulate local changes |

The generator reads one shared visual cache before the Wan stack. With one observed frame, the cache holds 1,560 positions. With `H >= 2` observed frames, it holds `2 x 1,560 + H - 2` positions. For example, predicting frame 12 uses 3,129 cached positions. Each additional intermediate frame adds one position. This count describes the visual cache alone, excluding model weights, activations, and output frames.

## Training objective

For each video, training selects one random target after the first frame and builds the history from ground-truth latents. A training-only posterior also sees the target patch. The generator learns to reconstruct the next frame from posterior samples, while a KL term trains the prior to approximate that posterior.

```text
loss = mean squared error(predicted latent, target latent)
     + 0.01 x mean KL(posterior || prior)
```

At inference, only the seed frame and prompt come from the dataset. The model samples from the prior and feeds its own predictions back into memory. Measuring how quickly errors accumulate under this change of inputs is a central evaluation goal.

The default student loads all 30 pretrained Wan blocks. Their main weights are frozen. Block modulation parameters, the memory and probability modules, the output head, and other trainable projections are optimized with AdamW at `2e-4`. The text encoder is frozen. The Wan time-conditioning network is evaluated at the clean endpoint during initialization.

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

Choose one launch command. Each process handles one video per step. Rank zero saves the model state at the end of each epoch, replacing the previous checkpoint at the specified path.

**Single GPU**

```bash
CUDA_VISIBLE_DEVICES=0 python -u direct_latent.py train \
    --data dataset/clean_data --depth 30 --epochs 1 \
    --checkpoint checkpoints/direct_stage1_30layers.pt
```

**Five GPUs with distributed data parallelism**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 OMP_NUM_THREADS=4 \
python -m torch.distributed.run --standalone --nproc_per_node=5 \
    direct_latent.py train --data dataset/clean_data --depth 30 --epochs 1 \
    --checkpoint checkpoints/direct_stage1_30layers.pt
```

Each GPU needs room for a model replica and the text encoder. For a smaller experiment, set `--depth` to a value from 1 to 30 and use a distinct checkpoint path.

### Continue a video

```bash
python direct_latent.py sample --data dataset/clean_data \
    --checkpoint checkpoints/direct_stage1_30layers.pt \
    --index 0 --frames 12 --output continuation.pt
```

The sample command loads the first latent frame and prompt from dataset row 0. The resulting `continuation.pt` contains a CPU tensor shaped `[1, 12, 16, 60, 104]`, including the seed and 11 predicted frames. To render video, decode the tensor with the [Wan VAE wrapper](utils/wan_wrapper.py).

## Evaluation questions

- **Motion:** Does the model outperform copying the previous frame, especially in moving regions?
- **Memory:** When a subject reappears, how much detail survives with the recurrent state and pooled history? Compare against a recent-frame window at a matched cache budget.
- **Efficiency:** Under matched seed frames, prompts, precision, and hardware, how do end-to-end latency, peak memory, and temporal consistency compare with Causal Forcing?

## Acknowledgments

This research branch adapts the [Causal Forcing codebase](https://github.com/thu-ml/Causal-Forcing) and uses [Wan 2.1](https://github.com/Wan-Video/Wan2.1) weights and components. See the [original branch documentation](https://github.com/Shelly-icecream/Factorized-Forcing/blob/1ebf165b588f73527de330656905056182c71627/README.md) for the upstream training pipelines, references, and credits. See also the [repository license](LICENSE).
