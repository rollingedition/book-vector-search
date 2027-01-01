"""Tests for the cluster index: the probing search against a brute-force check, and the inverted file it reads.

Run from examples/: `python -m pytest lib/tests`. Small data only, so the tests run in seconds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
from lib import ivf  # noqa: E402


def test_inverted_lists_hold_each_row_once_in_row_order():
    assigned = np.array([2, 0, 2, 1, 0, 2])
    lists = ivf.inverted_lists(assigned, 4)
    assert [l.tolist() for l in lists] == [[1, 4], [3], [0, 2, 5], []]   # an empty centre has an empty list


def test_ivf_search_matches_brute_force_over_the_probed_lists():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 9, size=(400, 6)).astype(np.float32)
    C = rng.integers(0, 9, size=(12, 6)).astype(np.float32)
    Q = rng.integers(0, 9, size=(30, 6)).astype(np.float32)
    assigned = ivf.assign(X, C)
    lists = ivf.inverted_lists(assigned, len(C))
    rows, scores, work = ivf.ivf_search(Q, X, C, lists, nprobe=3)
    sizes = np.bincount(assigned, minlength=len(C))
    assert work.tolist() == ivf.probe_work(Q, C, sizes, 3).tolist()
    for q in range(len(Q)):
        probed = np.argsort(-(C @ Q[q]), kind="stable")[:3]          # the three nearest centres, ties to the first
        cand = np.flatnonzero(np.isin(assigned, probed))
        full = X[cand] @ Q[q]
        best = np.lexsort((cand, -full))[:10]
        assert rows[q].tolist() == cand[best].tolist()
        assert scores[q].tolist() == full[best].tolist()


def test_ivf_search_leaves_a_short_list_gaps_when_its_lists_are_small():
    X = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    C = np.array([[1, 0], [0, 1]], dtype=np.float32)
    lists = ivf.inverted_lists(ivf.assign(X, C), 2)      # lists: [0, 2] and [1]
    rows, scores, work = ivf.ivf_search(np.array([[1, 0]], dtype=np.float32), X, C, lists, nprobe=1)
    assert rows[0, :2].tolist() == [0, 2]                # rows 0 and 2 tie at score 1, so the lower row comes first
    assert rows[0, 2:].tolist() == [-1] * 8
    assert np.isneginf(scores[0, 2:]).all()
    assert work[0] == 2 + 2                              # both centres, then the two papers in list 0
