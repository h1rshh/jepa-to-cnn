"""Embeddings -> results/*.json. Design fixed before any learned-model result was inspected:
primary metric = single-clip forward/reversed accuracy at stride 2; stride 4 is a sensitivity check.
Added AFTER seeing the first stride-2 numbers: the "delta" feature (second half minus first half), to give the
per-frame models a compact motion feature in case "ordered" failed only because it is so wide."""
import json
import os
import sys
import tempfile
from common import *
from extract import GOAL_EPS, OUT, PERTURB_POINTS, REV_EPS
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ["pixels", "resnet50", "dinov2", "vjepa2"]
REPEATS = 3


def boot(v, stat=np.mean, n=5000):
    """Point estimate and 95% bootstrap interval; v has one entry per episode."""
    v = np.asarray(v)
    i = np.random.default_rng(0).integers(0, len(v), (n, len(v)))
    return [float(stat(v)), *np.percentile(stat(v[i], axis=1), [2.5, 97.5]).tolist()]


def load(job, name, ep):
    return np.load(f"{OUT}/{job}/{name}/{ep:03d}.npz")


def probe(fwd, rev, groups):
    """Linear probe, episodes never shared between train and test. Returns per-episode
    single-clip accuracy and paired accuracy ("which of these two is the real one?")."""
    X = np.concatenate([fwd, rev]).astype(np.float64)
    y = np.r_[np.ones(len(fwd)), np.zeros(len(rev))]
    g = np.r_[groups, groups]
    score = np.zeros((REPEATS, len(y)))
    for r in range(REPEATS):
        for tr, te in GroupKFold(5, shuffle=True, random_state=r).split(X, y, g):
            # PCA keeps every training direction: it only makes wide features cheap to fit
            pipe = make_pipeline(StandardScaler(), PCA(svd_solver="full"), LogisticRegression(max_iter=2000))
            cv = list(GroupKFold(4, shuffle=True, random_state=r).split(X[tr], y[tr], g[tr]))
            with tempfile.TemporaryDirectory() as tmp:  # reuse each PCA across the three alphas
                pipe.set_params(memory=tmp)
                m = GridSearchCV(pipe, {"logisticregression__alpha": [1e4, 1e2, 1]}, cv=cv).fit(X[tr], y[tr])
            score[r, te] = m.decision_function(X[te])
    sf, sr = score[:, :len(fwd)], score[:, len(fwd):]
    gap = np.where(np.abs(sf - sr) < 1e-6, 0, sf - sr)
    single = ((sf > 0).astype(float) + (sr <= 0)).mean(0) / 2
    paired = ((np.sign(gap) + 1) / 2).mean(0)
    eps = np.unique(groups)
    return [np.array([v[groups == e].mean() for e in eps]) for v in (single, paired)]


def reversal(stride, n):
    """Per-episode accuracies for one model (models are independent, so run them in parallel)."""
    d = [load(f"reversal_s{stride}", n, e) for e in REV_EPS]
    f, r = (np.concatenate([x[k] for x in d]).astype(np.float64) for k in ("fwd", "rev"))
    out = {}
    for pool, fn in (("avg", lambda a: a.mean(1)), ("ordered", lambda a: a.reshape(len(a), -1)),
                     ("delta", lambda a: a[:, a.shape[1] // 2:].mean(1) - a[:, :a.shape[1] // 2].mean(1))):
        s, p = probe(fn(f), fn(r), np.repeat(REV_EPS, 2))
        out[f"{n}/{pool}"] = dict(single=s.tolist(), paired=p.tolist())
        print(stride, n, pool, "single", boot(s), "paired", boot(p), flush=True)
    return out


def merge(stride):
    per = {}
    for n in NAMES:
        per.update(json.load(open(f"results/per_episode/reversal_s{stride}_{n}.json")))
    out = {k: {m: boot(v[m]) for m in v} for k, v in per.items()}
    out["diff"] = {f"{a} - {b}": boot(np.subtract(per[a]["single"], per[b]["single"])) for a, b in [
        ("vjepa2/avg", "resnet50/ordered"), ("vjepa2/avg", "dinov2/ordered"), ("vjepa2/avg", "pixels/ordered"),
        ("vjepa2/avg", "resnet50/delta"), ("vjepa2/avg", "dinov2/delta"), ("vjepa2/ordered", "resnet50/ordered"), ("vjepa2/ordered", "dinov2/ordered")]}
    return out


def goal_and_drift():
    out = {}
    for n in NAMES:
        curves, mono, rough, drift, ident, every = [], [], [], {k: [] for k in PERTURBATIONS}, {k: [] for k in PERTURBATIONS}, []
        for e in GOAL_EPS:
            z = load("goal", n, e)["emb"].mean(1)
            every.append(z)
            d = cosd(z, z[-1])
            curves.append(d / d[0])
            mono.append(monotonicity(d[:-1]))  # the last point is zero by definition, so it earns no credit
            rough.append(roughness(d))
            p = load("perturb", n, e)
            for k in PERTURBATIONS:
                q = p[k].mean(1)
                drift[k].append(np.mean([cosd(a, z[i]) for a, i in zip(q, PERTURB_POINTS)]) / d[0])
                # can the corrupted window still be matched to its own moment among the 10 clean ones?
                ident[k].append(np.mean([np.argmin(cosd(z, a)) == i for a, i in zip(q, PERTURB_POINTS)]))
        every = np.concatenate(every)
        unit = every / np.linalg.norm(every, axis=1, keepdims=True)
        iu = np.triu_indices(len(unit), 1)
        out[n] = dict(
            curve=np.median(curves, 0).tolist(), curve_q=np.percentile(curves, [25, 75], axis=0).tolist(),
            monotonicity=boot(mono, np.median), roughness=boot(rough, np.median),
            drift={k: boot(v, np.median) for k, v in drift.items()}, match={k: boot(v) for k, v in ident.items()},
            collapse=dict(effective_rank=effective_rank(every), dim=every.shape[1], n=len(every),
                          mean_pairwise_cosine=float((unit @ unit.T)[iu].mean()),
                          dead_dims=int((every.std(0) < 1e-6).sum())))
        print(n, json.dumps(out[n], indent=1), flush=True)
    return out


if __name__ == "__main__":  # analyze.py goal | analyze.py <stride> <model> | analyze.py <stride> merge
    os.makedirs("results/per_episode", exist_ok=True)
    job = sys.argv[1]
    if job == "goal":
        res, f = goal_and_drift(), "goal"
    elif sys.argv[2] == "merge":
        res, f = merge(job), f"reversal_s{job}"
    else:
        res, f = reversal(job, sys.argv[2]), f"per_episode/reversal_s{job}_{sys.argv[2]}"
    json.dump(res, open(f"results/{f}.json", "w"), indent=1)
