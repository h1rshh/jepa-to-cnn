import numpy as np
import pytest
from common import *

X = np.random.default_rng(0).integers(0, 256, (16, 180, 320, 3), np.uint8)

def test_trailing_idx():
    assert trailing_idx(40, 2).tolist() == list(range(10, 41, 2))
    assert trailing_idx(4, 2).tolist() == [0] * 13 + [0, 2, 4]

def test_cosd():
    assert cosd([1, 0], [2, 0]) == pytest.approx(0)
    assert cosd([1, 0], [0, 3]) == pytest.approx(1)

def test_rank():
    r = np.random.default_rng(0)
    assert effective_rank(np.outer(r.normal(size=50), r.normal(size=8))) == pytest.approx(1, abs=1e-3)
    assert effective_rank(r.normal(size=(5000, 8))) == pytest.approx(8, abs=.1)

def test_curves():
    assert monotonicity([3, 2, 1, 0]) == pytest.approx(1)
    assert monotonicity([0, 1, 2]) == pytest.approx(-1)
    assert roughness([3, 2, 1, 0]) == pytest.approx(1)
    assert roughness([3, 1, 2, 0]) == pytest.approx(5 / 3)

@pytest.mark.parametrize("k", PERTURBATIONS)
def test_perturb(k):
    y = perturb(X, k, 1)
    assert y.shape == X.shape and y.dtype == np.uint8 and (y != X).any()
    assert (perturb(X, k, 1) == y).all()

@pytest.mark.parametrize("k,a", [("occlude25", .25), ("occlude50", .5)])
def test_occlusion_area_inside_model_crop(k, a):
    for seed in range(20):
        y = perturb(np.zeros_like(X), k, seed)[0, 11:169, 81:239, 0]
        assert (y == 127).mean() == pytest.approx(a, abs=.02)

def test_average_pooling_cannot_see_reversal():
    f = Encoder("pixels").window(X).astype(np.float64)
    g = Encoder("pixels").window(X[::-1]).astype(np.float64)
    assert cosd(f.mean(0), g.mean(0)) == pytest.approx(0, abs=1e-9)
    assert cosd(f.ravel(), g.ravel()) > .01
