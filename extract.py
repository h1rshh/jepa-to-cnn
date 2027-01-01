"""Extract frozen embeddings. Resumable: one .npz per (experiment, model, episode).

reversal_s2 / reversal_s4 : two mid-episode windows per episode, played forward and reversed
goal                      : 10 trailing windows per episode, stride 2
perturb                   : 2 of those windows under each perturbation
"""
import os
import sys
import time
from common import *

OUT = "data/emb"
LENGTHS = episodes()["length"]
REV_EPS = [int(e) for e in LENGTHS.index if LENGTHS[e] >= 80]  # long enough for a stride-4 window
GOAL_EPS = REV_EPS[:30]
GOAL_POINTS, PERTURB_POINTS = 10, (3, 6)


def reversal(enc, ep, stride):
    x, n, span = load_episode(ep), LENGTHS[ep], stride * (WIN - 1) + 1
    fwd, rev = [], []
    for frac in (1 / 3, 2 / 3):  # centred at 1/3 and 2/3, so idle starts and ends are mostly avoided
        s = int(np.clip(round(n * frac - span / 2), 0, n - span))
        w = x[s:s + span:stride]
        f = enc.window(w)
        fwd.append(f)
        # per-frame encoders are order-blind by construction, so reversing = reordering their outputs
        rev.append(enc.window(w[::-1]) if enc.name == "vjepa2" else f[::-1])
    return dict(fwd=np.stack(fwd), rev=np.stack(rev))


def goal_times(n):
    # start at the first full window: padding would feed the video model a frozen clip
    return np.linspace(2 * (WIN - 1), n - 1, GOAL_POINTS).round().astype(int)


def goal(enc, ep):
    x = load_episode(ep)
    ts = goal_times(len(x))
    return dict(t=ts, emb=np.stack([enc.window(x[trailing_idx(t, 2)]) for t in ts]))


def perturbed(enc, ep):
    x = load_episode(ep)
    ts = goal_times(len(x))
    return {k: np.stack([enc.window(perturb(x[trailing_idx(ts[i], 2)], k, seed=1000 * ep + i))
                         for i in PERTURB_POINTS]) for k in PERTURBATIONS}


JOBS = {
    "reversal_s2": (REV_EPS, lambda e, ep: reversal(e, ep, 2)),
    "reversal_s4": (REV_EPS, lambda e, ep: reversal(e, ep, 4)),
    "goal": (GOAL_EPS, goal),
    "perturb": (GOAL_EPS, perturbed),
}

if __name__ == "__main__":
    for name in sys.argv[1].split(","):
        enc = Encoder(name, torch.float16)
        for job, (eps, fn) in JOBS.items():
            os.makedirs(f"{OUT}/{job}/{name}", exist_ok=True)
            t0 = time.time()
            for ep in eps:
                f = f"{OUT}/{job}/{name}/{ep:03d}.npz"
                if not os.path.exists(f):
                    np.savez(f + ".tmp.npz", **fn(enc, ep))
                    os.replace(f + ".tmp.npz", f)
            print(name, job, len(eps), "episodes", round(time.time() - t0), "s", flush=True)
        del enc
