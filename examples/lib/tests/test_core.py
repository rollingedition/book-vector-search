"""Tests for the shared modules: exact search with ties, tie-aware recall, k-means' tie rule and probe_work.

Run from examples/: `python -m pytest lib/tests`. Small data only, so the tests run in seconds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
from lib import exact, ivf  # noqa: E402


def full_recount_kmeans(X, k, rounds=15):
    """The convention written the slow way, as a check: every round recounts every paper's sum."""
    rng = np.random.default_rng(0)
    C = np.rint(X[rng.choice(len(X), k, replace=False)]).astype(np.float32)
    for _ in range(rounds):
        a = (X @ C.T).argmax(1)
        for c in np.flatnonzero(np.bincount(a, minlength=k)):
            members = X[a == c].astype(np.float64)
            m = members.sum(0) / len(members)      # the same division the book uses, so the same bits
            m = m / np.linalg.norm(m) * 2000
            C[c] = np.rint(m)
    return C


def test_exact_top_orders_ties_by_row():
    X = np.array([[1, 0], [1, 0], [0, 1], [1, 0]], dtype=np.float32)   # rows 0, 1 and 3 tie at score 1
    Q = np.array([[1, 0]], dtype=np.float32)
    rows, scores = exact.exact_top(Q, X, k=2)
    assert rows.tolist() == [[0, 1]]                 # the lower rows win the tie
    rows, scores = exact.exact_top(Q, X, k=3)
    assert rows.tolist() == [[0, 1, 3]]
    assert scores.tolist() == [[1.0, 1.0, 1.0]]


def test_exact_top_respects_a_filter_and_pads_short_lists():
    X = np.array([[1, 0], [1, 0], [0, 1], [1, 0]], dtype=np.float32)
    Q = np.array([[1, 0]], dtype=np.float32)
    rows, scores = exact.exact_top(Q, X, k=10, allowed=np.array([2, 3]))
    assert rows[0, :2].tolist() == [3, 2]            # only rows 2 and 3 are let through, best first
    assert rows[0, 2:].tolist() == [-1] * 8          # the rest of the list is a short list's gap
    assert np.isneginf(scores[0, 2:]).all()


def test_score_recall_counts_a_tie_at_the_tenth_as_a_hit():
    tenth = np.array([1.0], dtype=np.float32)
    returned = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)   # three papers at the tenth score
    assert exact.score_recall(returned, tenth, 10)[0] == 0.3
    full = np.array([[1] * 10], dtype=np.float32)
    assert exact.score_recall(full, tenth, 10)[0] == 1.0


def test_score_recall_uses_the_denominator_given_for_short_truth():
    tenth = np.array([1.0], dtype=np.float32)
    returned = np.array([[1, 1, 1, -np.inf]], dtype=np.float32)
    assert exact.score_recall(returned, tenth, 3)[0] == 1.0    # 3 papers pass the filter, so 3 is the denominator


def test_titles_found_is_per_query():
    rows = np.array([[4, 9, 2], [7, 1, 3]])
    own = np.array([9, 5])
    assert exact.titles_found(rows, own).tolist() == [True, False]


def test_kmeans_matches_full_recount_and_keeps_its_values_for_empty_centres():
    X = np.random.default_rng(1).integers(0, 20, size=(300, 8)).astype(np.float32)
    fast = ivf.kmeans(X, 5, rounds=15)
    slow = full_recount_kmeans(X, 5, rounds=15)
    assert np.array_equal(fast, slow)


def test_assign_ties_go_to_the_first_centre():
    C = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)    # centres 0 and 1 are the same
    X = np.array([[3, 0], [0, 3]], dtype=np.float32)
    assert ivf.assign(X, C).tolist() == [0, 2]


def test_probe_work_counts_centres_plus_probed_lists_and_breaks_ties_by_centre():
    C = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)    # centres 0 and 2 tie for the query below
    sizes = np.array([5, 7, 3])
    Q = np.array([[1, 0]], dtype=np.float32)
    assert ivf.probe_work(Q, C, sizes, 1).tolist() == [3 + 5]       # probes centre 0, the first of the tie
    assert ivf.probe_work(Q, C, sizes, 2).tolist() == [3 + 5 + 3]   # then centre 2


def test_recall_counts_no_gap_as_a_hit_when_a_filter_lets_few_through():
    X = np.array([[3.0], [2.0], [1.0]], dtype=np.float32)
    Q = np.array([[1.0]], dtype=np.float32)
    _, truth = exact.exact_top(Q, X, k=10, allowed=np.array([0, 2]))
    found = np.full((1, 10), -np.inf, dtype=np.float32)
    found[0, 0] = 3.0                         # one of the two papers the filter lets through
    assert exact.score_recall(truth, truth[:, -1], 2)[0] == 1.0
    assert exact.score_recall(found, truth[:, -1], 2)[0] == 0.5
