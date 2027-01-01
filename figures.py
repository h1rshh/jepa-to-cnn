"""results/*.json -> results/benchmark.png"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = lambda f: json.load(open(f"results/{f}.json"))
rev, goal = R("reversal_s2"), R("goal")
bench = {m: R(f"bench_{m}") for m in ("resnet50", "dinov2", "vjepa2")}
BG, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#383838"
COL = {"resnet50": "#e76624", "dinov2": "#00a888", "vjepa2": "#338ced", "pixels": "#9c9c9c"}
NAME = {"resnet50": "ResNet-50", "dinov2": "DINOv2-L", "vjepa2": "V-JEPA 2-L", "pixels": "Raw pixels"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(13.5, 15))
gs = fig.add_gridspec(3, 6, hspace=.5, wspace=2.1, left=.17, right=.93, top=.89, bottom=.06)
title = lambda ax, t, s: (ax.text(0, 1.13, t, transform=ax.transAxes, fontsize=17, weight="bold"),
                          ax.text(0, 1.04, s, transform=ax.transAxes, fontsize=12, color=MUTED))

# 1. reversal accuracy
ax = fig.add_subplot(gs[0, :3])
rows = [("pixels", "ordered"), ("resnet50", "avg"), ("resnet50", "ordered"), ("resnet50", "delta"),
        ("dinov2", "ordered"), ("dinov2", "delta"), ("vjepa2", "avg")]
LAB = {"avg": "average", "ordered": "order kept", "delta": "motion"}
for i, (m, p) in enumerate(rows):
    v, lo, hi = np.array(rev[f"{m}/{p}"]["single"]) * 100
    ax.plot([lo, hi], [i, i], color=COL[m], lw=2, solid_capstyle="round")
    ax.plot(v, i, "o", ms=10, color=COL[m], mec=BG, mew=2)
    ax.text(hi + 1.2, i, f"{v:.0f}%", va="center")
ax.axvline(50, color=MUTED, lw=1.5, ls=(0, (6, 4)))
ax.set_yticks(range(len(rows)), [f"{NAME[m]}, {LAB[p]}" for m, p in rows])
ax.invert_yaxis(); ax.set_xlim(35, 80); ax.set_xticks([40, 50, 60, 70], ["40%", "50% = guessing", "60%", "70%"])
title(ax, "Forward or reversed?", "Accuracy on unseen episodes, 95% interval, 98 episodes")

# 2. goal distance
ax = fig.add_subplot(gs[0, 3:])
for m in ("pixels", "resnet50", "dinov2", "vjepa2"):
    ax.plot(np.linspace(0, 100, 10), goal[m]["curve"], color=COL[m], lw=2.5, label=NAME[m])
ax.set_xlabel("% of episode played"); ax.set_ylim(0); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(axis="y", colors=MUTED)
ax.legend(frameon=False, loc="lower left", fontsize=12)
title(ax, "Distance to goal", "Median of 30 episodes, start = 1. Ends at 0 by definition")

# 3. perturbation drift
ax = fig.add_subplot(gs[1, :])
K = list(goal["resnet50"]["drift"])
KL = dict(lighting="Lighting", noise="Noise", blur="Blur", occlude25="25% blocked", occlude50="50% blocked", jitter="Camera shake")
for j, m in enumerate(("resnet50", "dinov2", "vjepa2")):
    d = np.array([goal[m]["drift"][k] for k in K])
    xs = np.arange(len(K)) + (j - 1) * .24
    ax.bar(xs, d[:, 0], .22, color=COL[m], label=NAME[m])
    ax.vlines(xs, d[:, 1], d[:, 2], color=INK, lw=1)
ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)))
ax.text(3.0, 9.2, "Dashed line, 1.0: the corruption moves the embedding\nas far as the whole task does", color=MUTED, va="center", fontsize=12)
ax.set_xticks(range(len(K)), [KL[k] for k in K]); ax.tick_params(axis="y", colors=MUTED)
ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, ncol=3, loc="upper right")
title(ax, "How far does a corrupted video move the embedding?", "Drift / that model's own start-to-goal distance. Lower is steadier. Median and 95% interval, 30 episodes")

# 4. cost
for i, (t, s, f, fmt) in enumerate([
    ("Cost per new live frame", "Median ms, batch 1", lambda b: b["per_new_frame"]["p50_ms"], "{:,.0f} ms"),
    ("Peak GPU memory", "MB allocated by Metal", lambda b: b["peak_mps_mb"], "{:,.0f} MB"),
    ("Parameters used", "Millions", lambda b: b["params_m"], "{:,.0f}M")]):
    ax = fig.add_subplot(gs[2, 2 * i:2 * i + 2])
    v = [f(bench[m]) for m in bench]
    ax.barh(range(3), v, .3, color=[COL[m] for m in bench])
    for y, q in enumerate(v):
        ax.text(q + max(v) * .03, y, fmt.format(q), va="center")
    ax.set_yticks(range(3), [NAME[m] for m in bench]); ax.invert_yaxis(); ax.set_xlim(0, max(v) * 1.4); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); title(ax, t, s)
fig.text(.04, .965, "Same robot video, played backwards: who notices, and at what cost?", fontsize=24, weight="bold")
fig.text(.04, .943, "Frozen models on DROID-100 robot clips. Apple M1, 16 GB, half precision.", fontsize=14, color=MUTED)
fig.savefig("results/benchmark.png", dpi=150)
