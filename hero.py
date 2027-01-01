"""Curves for the video. Episode 1 is played forward and reversed; each model keeps a running average
of its window embeddings. Once both players finish, both have seen exactly the same frames."""
import json
import os
from common import *

EP, HOP, STRIDE = 1, 4, 2
SPAN = STRIDE * (WIN - 1) + 1
x = load_episode(EP)
L = (len(x) - SPAN) // HOP * HOP + SPAN  # so the reversed clip has exactly the mirrored windows
x = x[:L]
starts = range(0, L - SPAN + 1, HOP)
out = dict(episode=EP, frames=L, end_frame=[s + SPAN - 1 for s in starts])
for name in ["resnet50", "dinov2", "vjepa2"]:
    enc = Encoder(name, torch.float16)
    if name == "vjepa2":
        f, r = (np.stack([enc.window(v[s:s + SPAN:STRIDE]).mean(0) for s in starts]) for v in (x, x[::-1]))
    else:
        fr = np.concatenate([enc.window(x[i:i + 16]) for i in range(0, L, 16)])
        f, r = (np.stack([v[s:s + SPAN:STRIDE].mean(0) for s in starts]) for v in (fr, fr[::-1]))
    f, r = f.astype(np.float64), r.astype(np.float64)
    n = np.arange(1, len(f) + 1)[:, None]
    gap = cosd(f.cumsum(0) / n, r.cumsum(0) / n)
    scale = cosd(f[0], f[-1])  # this model's own start-to-goal distance
    out[name] = dict(gap=(gap / scale).tolist(), scale=float(scale), same_window_gap=(cosd(f, r[::-1]) / scale).tolist())
    print(name, "scale", scale, "gap", np.round(gap / scale, 3)[::6], "final", gap[-1] / scale,
          "same-window", np.mean(out[name]["same_window_gap"]), flush=True)
    del enc
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/hero.json", "w"), indent=1)
