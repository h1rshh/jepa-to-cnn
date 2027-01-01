# robot-rewind

**Play a robot video backwards. Which frozen vision models notice, and what does it cost to serve them?**

![benchmark](results/benchmark.png)

Same frames, opposite meaning: a pick-up played in reverse looks like a put-down. I froze three pretrained models,
trained only a small linear classifier on their embeddings, and asked it: forward or reversed?

## Results

98 DROID-100 episodes, 2-second windows (16 frames), 5-fold cross-validation with no episode in both train and test.
Brackets are 95% bootstrap intervals over episodes. 50% is guessing.

| Model | Embedding | Accuracy | Time per new live frame | Time per 16-frame window | Peak GPU memory | Parameters |
|---|---|---|---|---|---|---|
| Raw pixels (16x16) | order kept | 50% (45-55) | | | | |
| ResNet-50 | frames averaged | 50%, by construction | 12 ms | 120 ms | 1.2 GB | 24M |
| ResNet-50 | order kept | 46% (41-51) | 12 ms | 120 ms | 1.2 GB | 24M |
| DINOv2 ViT-L | order kept | 59% (54-65) | 115 ms | 1,514 ms | 1.9 GB | 304M |
| V-JEPA 2 ViT-L | averaged | 61% (57-65) | 1,080 ms | 1,080 ms | 1.8 GB | 304M |

Measured on an Apple M1 with 16 GB, PyTorch MPS, float16, batch size 1, median of 25 runs after 5 warm-ups.

**What I take from it**

1. **V-JEPA 2 beats ResNet-50** by 14.5 points (8.0 to 20.9). ResNet never beats guessing.
2. **V-JEPA 2 does not clearly beat DINOv2**, an image model of the same size: +1.2 points (-5.0 to 7.3). Comparing only
   ResNet and V-JEPA 2 would have suggested that video training was the reason. This experiment does not support that.
3. **Streaming favours image models.** They encode only the newest frame and reuse 15 cached vectors. V-JEPA 2 mixes
   frames inside the network, so it redoes the window: 93x slower than ResNet and 9x slower than DINOv2 per new frame.
   Without that caching, V-JEPA 2 is *faster* than DINOv2 on a full window.
4. **61% is modest.** None of these models reliably knows which way time runs in these clips.

Hint in V-JEPA 2's favour: with order kept on 4-second windows it scores 67% against DINOv2's 60%, +7.1 points
(1.6 to 12.7). That is one of several secondary comparisons, not corrected for multiple testing.

### Goal distance and corruption (30 episodes)

| | Raw pixels | ResNet-50 | DINOv2-L | V-JEPA 2-L |
|---|---|---|---|---|
| Monotonic progress to goal (Spearman, 1 = perfect) | 0.47 (0.23-0.73) | 0.60 (0.47-0.78) | 0.52 (0.43-0.78) | 0.68 (0.39-0.78) |
| Roughness (1 = smooth) | 2.9 | 2.1 | 2.2 | 2.1 |
| Drift: lighting | 1.79 | 0.75 | **0.22** | 1.09 |
| Drift: noise | **0.01** | 3.37 | 1.07 | 5.78 |
| Drift: blur | **0.01** | 2.15 | 0.71 | 11.06 |
| Drift: 25% blocked | 2.92 | 1.24 | **0.95** | 1.69 |
| Drift: 50% blocked | 6.65 | 2.75 | **2.25** | 5.27 |
| Drift: camera shake | 0.17 | 0.15 | **0.07** | 4.43 |
| Effective rank of embeddings | 19.9 | 41.7 | 37.6 | 26.2 |

- **Goal distance does not separate the models.** The intervals overlap, including raw pixels.
- **V-JEPA 2 has the highest median drift of the three networks under every corruption.** Drift is divided by each model's own
  start-to-goal distance. Shake is applied independently per frame, so it is real motion to a video model: reacting to
  it is not simply a flaw.
- Pixels shrug off noise and blur only because they are shrunk to 16x16 first.
- **No collapse:** every model's embeddings keep an effective rank of about 20 or more.

## A bug that favoured the exciting model

My first version padded the start of each clip by repeating its first frame. To V-JEPA 2 that is a frozen video, far from
everything else, which inflated its start-to-goal distance. Its curve looked the smoothest, and its drift looked about
five times smaller than it is, making it seem the steadiest model when part of the frame was blocked. `test_extract.py` failed on the old code and now guards against it.
The reversal and latency results never used padding.

## Limits

- One dataset, one camera, 320x180 video, two windows per episode. Some episodes may share scenes across folds.
- 16 frames per window; V-JEPA 2's checkpoint is named for 64. Longer clips may suit it better.
- Linear classifier only. A trained attentive probe could extract more from any of these models.
- DINOv2 uses its CLS token, ResNet and V-JEPA 2 use mean pooling.
- The analysis was fixed before seeing learned-model results, except the "motion" feature (second half minus first half),
  added afterwards to give the image models a stronger chance. It gave ResNet 49% and DINOv2 62%.
- Latency is for one laptop chip. MPS has no peak-memory counter, so memory is sampled every 2 ms from Metal's allocation,
  which includes its cache.
- The video plots the forward/reversed gap per 2-second slice. Averaged over that whole clip, V-JEPA 2's gap falls to 0.01.
- Time-direction sensitivity in V-JEPA models was already reported in [arXiv 2605.15618](https://arxiv.org/abs/2605.15618).

## Run it

Needs [uv](https://docs.astral.sh/uv/), about 3 GB of downloads, and roughly 2 hours on an M1.

```bash
uv sync && uv run python download.py
uv run pytest -q
uv run python extract.py pixels,resnet50,dinov2,vjepa2
for m in resnet50 dinov2 vjepa2; do uv run python bench.py $m; done   # nothing else on the GPU
for s in 2 4; do for m in pixels resnet50 dinov2 vjepa2; do uv run python analyze.py $s $m; done; uv run python analyze.py $s merge; done
uv run python analyze.py goal && uv run python hero.py
uv run python figures.py && uv run python video.py   # fonts are macOS paths
```

## Credits

Clips: [DROID](https://droid-dataset.github.io/) (Khazatsky et al., 2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
per [the paper](https://arxiv.org/abs/2403.12945), via [lerobot/droid_100](https://huggingface.co/datasets/lerobot/droid_100).
Changes: cropped, sped up, reversed and overlaid with charts.
Models: [ResNet-50](https://huggingface.co/microsoft/resnet-50), [DINOv2](https://huggingface.co/facebook/dinov2-large),
[V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256).
