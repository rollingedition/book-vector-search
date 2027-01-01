"""Tests for the gate's rules: the tuning rule, the paired interval, the verdict at its bound, the titles lost and gained,
and the filtered code search and graph walk on small data. Small data only, so the tests run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import faiss  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from lib import codes, gate  # noqa: E402


def test_smallest_setting_needs_both_sets():
    ok = np.full(4, 0.98)
    low = np.array([0.98, 0.98, 0.5, 0.5])
    sweep = [(8, ok, low), (16, ok, ok), (32, ok, ok)]
    assert gate.smallest_setting(sweep) == 16                 # 8 fails on abstracts, so 16 is the smallest
    assert gate.smallest_setting([(8, low, ok)]) is None      # nothing reaches the target on both


def test_smallest_setting_accepts_a_mean_at_the_target():
    at = np.array([0.97] * 100)
    assert gate.smallest_setting([(1, at, at)]) == 1          # 0.97 exactly reaches it, whatever float rounding says


def test_paired_interval_of_a_shift_is_the_shift():
    old = np.random.default_rng(1).random(50)
    mean, low, high = gate.paired_interval(old, old + 0.25, resamples=200)
    assert mean == pytest.approx(0.25) and low == pytest.approx(0.25) and high == pytest.approx(0.25)


def test_paired_interval_of_no_change_is_zero():
    old = np.random.default_rng(2).random(40)
    assert gate.paired_interval(old, old) == (0.0, 0.0, 0.0)


def test_verdict_fails_exactly_at_the_margin():
    margins = {"recall_titles": 0.005, "titles_found": 0.01, "recall_abstracts": 0.005}
    clear = {"recall_titles": (0.01, -0.004, 0.02), "titles_found": (0.0, -0.009, 0.01), "recall_abstracts": (0, -0.0047, 0)}
    assert gate.verdict(clear, margins) == (True, [])
    on_bound = dict(clear, recall_titles=(0.0, -0.005, 0.01))       # a bound equal to minus the margin does not clear it
    assert gate.verdict(on_bound, margins) == (False, ["recall_titles"])


def test_titles_lost_and_gained_are_counts_of_each_direction():
    old = np.array([True, True, False, True])
    new = np.array([True, False, True, True])
    assert gate.found_changes(old, new) == (1, 1)


def test_search_under_a_mask_only_returns_allowed_rows():
    rng = np.random.default_rng(3)
    vectors = np.rint(rng.normal(size=(3000, 384)) * 100).astype(np.float32)
    queries = np.rint(rng.normal(size=(20, 384)) * 100).astype(np.float32)
    mask = rng.random(3000) < 0.3
    lo, span = codes.sq8_range(vectors)
    one_byte = codes.sq8_encode(vectors, lo, span)
    found = gate.sq8_under(queries, one_byte, lo, span, 10, mask)
    assert mask[found].all()
    assert found.shape == (20, 10)


def test_graph_no_way_in_matches_a_plain_walk():
    rng = np.random.default_rng(4)
    vectors = np.rint(rng.normal(size=(400, 16)) * 50).astype(np.float32)
    index = faiss.IndexHNSWFlat(16, 4, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 16
    index.add(vectors)
    hnsw = index.hnsw
    neighbours = faiss.vector_to_array(hnsw.neighbors)
    offsets = faiss.vector_to_array(hnsw.offsets)
    width = faiss.vector_to_array(hnsw.cum_nneighbor_per_level)[1]
    seen, stack = {hnsw.entry_point}, [hnsw.entry_point]
    while stack:
        node = stack.pop()
        start = int(offsets[node])
        for other in neighbours[start:start + width]:
            if other >= 0 and other not in seen:
                seen.add(other)
                stack.append(other)
    assert gate.papers_no_way_in(index) == len(vectors) - len(seen)


def test_digest_is_the_same_for_the_same_index_and_differs_otherwise():
    rng = np.random.default_rng(5)
    vectors = np.rint(rng.normal(size=(300, 16)) * 50).astype(np.float32)
    first = faiss.IndexFlatIP(16)
    first.add(vectors)
    second = faiss.IndexFlatIP(16)
    second.add(vectors[::-1].copy())
    assert gate.digest(first) == gate.digest(first)
    assert gate.digest(first) != gate.digest(second)


def small_collection():
    """4,000 random vectors and 20 queries of whole numbers, and every code design built on them."""
    rng = np.random.default_rng(6)
    vectors = np.rint(rng.normal(size=(4000, 384)) * 100).astype(np.float32)
    queries = np.rint(rng.normal(size=(20, 384)) * 100).astype(np.float32)
    built = gate.build_designs(vectors, ("sq8", "rabitq", "graph", "clusters_316", "sq8_in_lists"))
    return vectors, queries, built


def test_every_design_returns_ten_rows_at_a_setting_above_ten():
    vectors, queries, built = small_collection()
    for name, index in built.items():
        rows = gate.search(name, index, queries, vectors, setting=None if name == "exact" else 40)
        assert rows.shape == (20, 10), name                   # a longer answer would count papers past the page


def test_a_depth_of_ten_keeps_the_same_ten_papers():
    vectors, queries, built = small_collection()
    lo, span, one_byte = built["sq8"]
    alone = codes.sq8_candidates(queries, one_byte, lo, span, 10)
    rescored = gate.search("sq8", built["sq8"], queries, vectors, setting=10)
    assert (np.sort(alone, 1) == np.sort(rescored, 1)).all()


def test_codes_in_lists_leave_missing_slots_last():
    vectors, queries, built = small_collection()
    mask = np.zeros(len(vectors), dtype=bool)
    mask[:30] = True                                          # so few that a few lists can't fill the page
    rows = gate.search("sq8_in_lists", built["sq8_in_lists"], queries, vectors, mask=mask, setting=4)
    assert (rows == -1).any() and mask[rows[rows >= 0]].all()
    assert ((rows[:, :-1] >= 0) | (rows[:, 1:] < 0)).all()    # once a slot is missing, so is every one after it
