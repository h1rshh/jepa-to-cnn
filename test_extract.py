from extract import *

def test_goal_windows_never_contain_padding():
    """A padded window is a frozen clip, which inflates V-JEPA 2's start distance."""
    for ep in GOAL_EPS:
        for t in goal_times(LENGTHS[ep]):
            assert len(set(trailing_idx(t, 2))) == WIN, (ep, t)
