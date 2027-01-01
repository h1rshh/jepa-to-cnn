"""results/*.json + the clip -> results/linkedin.mp4 (1080x1350). Every number drawn is read from results/."""
import json
import os
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import load_episode, FPS

R = lambda f: json.load(open(f"results/{f}.json"))
hero = R("hero")
W, H, OUT_FPS, SPEED = 1080, 1350, 30, 1.75
BG, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#383838"
COL = {"resnet50": "#e76624", "vjepa2": "#338ced"}
NAME = {"resnet50": "ResNet-50 (frames averaged)", "vjepa2": "V-JEPA 2"}


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)


x = load_episode(hero["episode"])[:hero["frames"]]
L, ends = len(x), np.array(hero["end_frame"])
PLAY = L / FPS / SPEED
HOLD = 5.0
PX, PY, PW, PH = 90, 840, 900, 330  # plot box
ymax = max(max(hero[m]["same_window_gap"]) for m in COL) * 1.08


def panel(d, im, frame, x0, label, sub):
    im.paste(Image.fromarray(frame[:, 88:274]).resize((510, 494), Image.LANCZOS), (x0, 212))
    d.rounded_rectangle((x0 + 16, 228, x0 + 16 + d.textlength(label, font(34, True)) + 32, 282), 10, fill=BG)
    d.text((x0 + 32, 255), label, INK, font(34, True), anchor="lm")
    if sub:
        d.text((x0 + 255, 736), sub, INK, font(30, True), anchor="mm")


def plot(d, t):
    d.text((60, 776), "Same 2 seconds, forward vs backward: how different to each AI?", INK, font(30, True), anchor="lm")
    for k in (0, .5, 1):
        v = k
        y = PY + PH - v / ymax * PH
        d.line((PX, y, PX + PW, y), GRID, 1)
        d.text((PX - 10, y), f"{v:g}", MUTED, font(22), anchor="rm")
    for m, c in COL.items():
        g = np.array(hero[m]["same_window_gap"])
        n = int((ends <= t).sum())
        if not n:
            continue
        pts = [(PX + e / (L - 1) * PW, PY + PH - v / ymax * PH) for e, v in zip(ends[:n], g[:n])]
        if n > 1:
            d.line(pts, c, 6, joint="curve")
        a, b = pts[-1]
        d.ellipse((a - 11, b - 11, a + 11, b + 11), c, BG, 3)
    lx = 90
    for m, c in COL.items():
        d.rounded_rectangle((lx, 1196, lx + 34, 1204), 4, c)
        d.text((lx + 46, 1200), NAME[m], INK, font(26), anchor="lm")
        lx += 46 + d.textlength(NAME[m], font(26)) + 50
    d.text((90, 1246), "Embedding gap for each 2-second slice. 1.0 = that model's own start-to-end distance.",
           MUTED, font(22), anchor="lm")


def scoreboard(d):
    rev = R("reversal_s2")
    cols = {"resnet50": (540, "ResNet-50", "image, 2015", "ordered"), "dinov2": (735, "DINOv2", "image, 2023", "ordered"),
            "vjepa2": (930, "V-JEPA 2", "video, 2025", "avg")}
    b = {m: R(f"bench_{m}") for m in cols}
    for m, (cx, name, kind, _) in cols.items():
        d.rounded_rectangle((cx - 80, 800, cx + 80, 806), 3, {**COL, "dinov2": "#00a888"}[m])
        d.text((cx, 834), name, INK, font(32, True), anchor="mm")
        d.text((cx, 868), kind, MUTED, font(22), anchor="mm")
    rows = [("Spots the reversed clip", "98 episodes, 50% = guessing",
             lambda m: f"{rev[m + '/' + cols[m][3]]['single'][0] * 100:.0f}%"),
            ("Time per new frame", "milliseconds, Apple M1", lambda m: f"{b[m]['per_new_frame']['p50_ms']:,.0f}"),
            ("Peak GPU memory", "GB, half precision", lambda m: f"{b[m]['peak_mps_mb'] / 1000:.1f}")]
    for k, (t, sub, f) in enumerate(rows):
        y = 950 + k * 115
        d.line((60, y - 54, 1020, y - 54), GRID, 1)
        d.text((60, y - 14), t, INK, font(30, True), anchor="lm")
        d.text((60, y + 22), sub, MUTED, font(23), anchor="lm")
        for m, c in cols.items():
            d.text((c[0], y), f(m), INK, font(52, True), anchor="mm")
    d.text((60, 1262), "Image models here keep their frames in order. Averaged, they are stuck at exactly 50%.",
           MUTED, font(22), anchor="lm")


def draw(sec):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    done = sec >= PLAY
    i = min(int(sec * SPEED * FPS), L - 1)
    d.text((W / 2, 70), "One of these robots is playing in reverse.", INK, font(48, True), anchor="mm")
    d.text((W / 2, 140), "A is real. B is reversed. Same frames." if done else "Which one? And can AI tell?",
           MUTED, font(38), anchor="mm")
    panel(d, im, x[i], 20, "A", "Forward" if done else "")
    panel(d, im, x[L - 1 - i], 550, "B", "Reversed" if done else "")
    scoreboard(d) if done else plot(d, i)
    d.text((W / 2, 1312), f"Clip: DROID dataset, episode {hero['episode']}, {SPEED}x speed. Frozen models, no fine-tuning.",
           MUTED, font(22), anchor="mm")
    return im


if __name__ == "__main__":
    total = int((PLAY + HOLD) * OUT_FPS)
    with av.open("results/linkedin.mp4", "w", options={"movflags": "+faststart"}) as c:
        s = c.add_stream("libx264", rate=OUT_FPS, options={"crf": "17", "preset": "medium"})
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = W, H, "yuv420p"
        for k in range(total):
            for p in s.encode(av.VideoFrame.from_image(draw(k / OUT_FPS))):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    draw(0).save("results/cover.png")
    print("seconds", total / OUT_FPS, "MB", os.path.getsize("results/linkedin.mp4") / 1e6)
