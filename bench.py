"""Serving cost of one model, in its own process: python bench.py <model>. Run with nothing else on the GPU."""
import json
import os
import sys
import threading
import time
from common import *

name, N, WARM = sys.argv[1], 25, 5
enc = Encoder(name, torch.float16)
x = load_episode(1)[:31:2]
peak, stop = [0], threading.Event()


def poll():  # MPS exposes no peak counter, so sample what Metal has allocated to this process
    while not stop.is_set():
        peak[0] = max(peak[0], torch.mps.driver_allocated_memory())
        time.sleep(0.002)


def timed(frames):
    t = []
    for i in range(N + WARM):
        a = time.perf_counter()
        enc.window(frames)  # preprocessing + forward + copy to CPU, which forces the GPU to finish
        t.append((time.perf_counter() - a) * 1000)
    t = np.array(t[WARM:])
    return dict(p50_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)))


threading.Thread(target=poll, daemon=True).start()
r = dict(window=timed(x))
r["window"]["fps"] = WIN * 1000 / r["window"]["p50_ms"]
# Live stream, one new frame arrives: image models encode just that frame and reuse 15 cached vectors.
# V-JEPA 2 mixes frames inside the network, so the whole window must be re-encoded.
r["per_new_frame"] = r["window"] if name == "vjepa2" else timed(x[:1])
stop.set()
used = enc.model.encoder if name == "vjepa2" else enc.model
hub = MODELS[name][0]
from huggingface_hub import hf_hub_download
r.update(peak_mps_mb=peak[0] / 1e6, params_m=sum(p.numel() for p in used.parameters()) / 1e6,
         params_loaded_m=sum(p.numel() for p in enc.model.parameters()) / 1e6,
         checkpoint_mb=os.path.getsize(hf_hub_download(hub, "model.safetensors")) / 1e6,
         dtype="float16", device=DEV, n=N)
os.makedirs("results", exist_ok=True)
json.dump(r, open(f"results/bench_{name}.json", "w"), indent=1)
print(name, json.dumps(r))
