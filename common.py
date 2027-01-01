"""Data loading, perturbations, frozen encoders and metrics shared by every experiment."""
import functools
import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = "data/droid_100"
CAM = "observation.images.exterior_image_1_left"
FPS, WIN = 15, 16  # dataset frame rate; frames per window for every model
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = {  # hub id, native input resolution
    "resnet50": ("microsoft/resnet-50", 224),
    "dinov2": ("facebook/dinov2-large", 224),
    "vjepa2": ("facebook/vjepa2-vitl-fpc64-256", 256),
}


# ---------- data ----------
@functools.cache
def episodes():
    return pd.read_parquet(f"{ROOT}/meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")


def load_episode(ep):
    """uint8 array (T, 180, 320, 3). Episodes are concatenated in one mp4, so seek by timestamp."""
    row = episodes().loc[ep]
    k = f"videos/{CAM}/"
    f = f"{ROOT}/videos/{CAM}/chunk-{row[k+'chunk_index']:03d}/file-{row[k+'file_index']:03d}.mp4"
    start, n, out = round(row[k + "from_timestamp"] * FPS), int(row["length"]), []
    with av.open(f) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(start / FPS / s.time_base), stream=s)
        for fr in c.decode(s):
            i = round(float(fr.pts * s.time_base) * FPS)
            if i >= start:
                out.append(fr.to_ndarray(format="rgb24"))
            if len(out) == n:
                break
    assert len(out) == n, (ep, len(out), n)
    return np.stack(out)


# ---------- windows ----------
def trailing_idx(t, stride):
    """16 frame indices ending at t; before the clip starts, the first frame is repeated."""
    return np.maximum(t - stride * np.arange(WIN)[::-1], 0)


# ---------- perturbations (applied to raw uint8 frames, same seed for every model) ----------
def perturb(x, kind, seed=0):
    r = np.random.default_rng(seed)
    f = x.astype(np.float32)
    T, H, W, _ = x.shape
    if kind == "lighting":  # darker exposure plus a warm cast
        f = 255 * (f / 255) ** 1.5 * np.array([1.0, 0.9, 0.75], np.float32)
    elif kind == "noise":
        f = f + r.normal(0, 25, f.shape)
    elif kind == "blur":
        t = torch.from_numpy(f).permute(0, 3, 1, 2)
        k = torch.exp(-torch.arange(-4, 5).float() ** 2 / (2 * 1.5**2))
        k = (k / k.sum()).repeat(3, 1, 1, 1)
        t = F.conv2d(F.pad(t, (4, 4, 0, 0), mode="replicate"), k, groups=3)
        t = F.conv2d(F.pad(t, (0, 0, 4, 4), mode="replicate"), k.transpose(2, 3), groups=3)
        f = t.permute(0, 2, 3, 1).numpy()
    elif kind in ("occlude25", "occlude50"):  # one static grey square, sized relative to the model's crop
        side = H * 0.875
        a = int(round(side * (int(kind[-2:]) / 100) ** 0.5))
        y = int((H - side) / 2 + r.uniform(0, side - a))
        z = int((W - side) / 2 + r.uniform(0, side - a))
        f[:, y:y + a, z:z + a] = 127
    elif kind == "jitter":  # independent camera shake of up to 6 px per frame
        for i in range(T):
            dy, dx = r.integers(-6, 7, 2)
            p = np.pad(f[i], ((6, 6), (6, 6), (0, 0)), mode="edge")
            f[i] = p[6 + dy:6 + dy + H, 6 + dx:6 + dx + W]
    else:
        raise ValueError(kind)
    return f.clip(0, 255).astype(np.uint8)


PERTURBATIONS = ["lighting", "noise", "blur", "occlude25", "occlude50", "jitter"]


# ---------- encoders ----------
def preprocess(x, res):
    """Central square covering 87.5% of the height -> res x res, ImageNet-normalised.
    All three official processors use this same 0.875 crop ratio, so fields of view match."""
    H, W = x.shape[1:3]
    s = round(H * 0.875)
    y, z = (H - s) // 2, (W - s) // 2
    t = torch.from_numpy(x[:, y:y + s, z:z + s].copy()).to(DEV).permute(0, 3, 1, 2).float() / 255
    t = F.interpolate(t, size=(res, res), mode="bicubic", antialias=False).clamp(0, 1)
    m = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(3, 1, 1)
    return (t - m) / sd


class Encoder:
    """window(frames) -> (16, D) per-frame vectors, or (8, D) per-tubelet vectors for V-JEPA 2."""

    def __init__(self, name, dtype=torch.float32):
        self.name, self.dtype = name, dtype
        if name == "pixels":
            return
        from transformers import AutoModel
        hub, self.res = MODELS[name]
        self.model = AutoModel.from_pretrained(hub, dtype=dtype).eval().to(DEV)

    @torch.inference_mode()
    def window(self, x):
        if self.name == "pixels":  # 16x16 RGB thumbnail, centred so cosine is meaningful
            return preprocess_pixels(x)
        t = preprocess(x, self.res).to(self.dtype)
        if self.name == "vjepa2":
            h = self.model.get_vision_features(t[None])[0]  # (8*16*16, D)
            h = h.reshape(len(x) // 2, -1, h.shape[-1]).mean(1)
        elif self.name == "dinov2":
            h = self.model(pixel_values=t).last_hidden_state[:, 0]  # CLS
        else:
            h = self.model(pixel_values=t).last_hidden_state.mean((2, 3))
        return h.float().cpu().numpy()


def preprocess_pixels(x):
    t = F.adaptive_avg_pool2d(preprocess(x, 224), 16).flatten(1)
    return t.cpu().numpy()


# ---------- metrics ----------
def cosd(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def effective_rank(x):
    """exp(entropy of normalised covariance eigenvalues); 1 = collapsed onto a line."""
    s = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def monotonicity(d):
    """Spearman correlation of closeness-to-goal with time; +1 = steadily approaches the goal."""
    from scipy.stats import spearmanr
    return float(-spearmanr(np.arange(len(d)), d).statistic)


def roughness(d):
    """Total variation divided by net change; 1 = perfectly smooth descent."""
    return float(np.abs(np.diff(d)).sum() / abs(d[0] - d[-1]))
