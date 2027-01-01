from analyze import *

def test_probe_finds_signal_and_reports_chance_without_it():
    r, g = np.random.default_rng(0), np.repeat(np.arange(40), 2)
    a, b = r.normal(size=(80, 20)), r.normal(size=(80, 20))
    assert abs(probe(a, b, g)[0].mean() - .5) < .12
    a[:, 0] += 4
    assert probe(a, b, g)[0].mean() > .9

def test_probe_is_exactly_chance_on_identical_features():
    a, g = np.random.default_rng(0).normal(size=(80, 20)), np.repeat(np.arange(40), 2)
    s, p = probe(a, a.copy(), g)
    assert s.mean() == .5 and p.mean() == .5
