"""Tests for the filter helpers: the bit order a faiss bitmap reads, the short-list denominator, the choice of a
route, and the selectors' answers on a small set. Small data only, so the tests run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import faiss  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lib import filters  # noqa: E402
from lib.exact import exact_top  # noqa: E402
from lib.graph import faiss_hnsw  # noqa: E402


def test_bitmap_reads_least_significant_bit_first():
    mask = np.zeros(20, dtype=bool)
    mask[[0, 9, 19]] = True
    selector = filters.selector_bitmap(mask)
    kept = [i for i in range(20) if selector.is_member(i)]
    assert kept == [0, 9, 19]


def test_batch_selector_keeps_only_its_rows():
    selector = filters.selector_batch(np.array([7, 2, 5]))
    assert [i for i in range(10) if selector.is_member(i)] == [2, 5, 7]


def test_batch_selector_copies_its_rows_and_a_bitmap_does_not():
    rows, bits = np.array([2, 5], dtype=np.int64), np.packbits(np.eye(8, dtype=bool)[2], bitorder="little")
    batch, bitmap = faiss.IDSelectorBatch(2, faiss.swig_ptr(rows)), faiss.IDSelectorBitmap(8, faiss.swig_ptr(bits))
    rows[:], bits[:] = 7, 0
    assert batch.is_member(2) and not bitmap.is_member(2)


def test_recall_denominator_is_what_the_filter_lets_through():
    # Three papers pass, so a full list of those three is a perfect search, and a list of two is two of three.
    vectors = np.array([[3, 0], [0, 2], [1, 1], [9, 9], [0, 1]], dtype=np.float32)
    queries = np.array([[1, 0]], dtype=np.float32)
    allowed = np.array([0, 2, 4])
    truth_rows, truth_scores = exact_top(queries, vectors, allowed=allowed)
    assert truth_rows[0, :3].tolist() == [0, 2, 4]
    full, short = filters.recall_at_ten(vectors, queries, truth_rows, truth_scores, len(allowed))
    assert full[0] == 1.0 and short == 0
    partial = np.array([[0, 2, -1] + [-1] * 7])
    recall, short = filters.recall_at_ten(vectors, queries, partial, truth_scores, len(allowed))
    assert np.isclose(recall[0], 2 / 3) and short == 1


def small_graph_and_vectors():
    """600 small whole-number vectors and the book's kind of graph over them."""
    vectors = np.random.default_rng(0).integers(-20, 21, size=(600, 16)).astype(np.float32)
    return faiss_hnsw(vectors, 4, 20), vectors


def test_narrowest_width_holds_every_kind_to_the_bar(monkeypatch):
    # Recall by width for two kinds of question. The average passes at 64, but the second kind only at 256.
    by_width = {32: (0.8, 0.2), 64: (1.0, 0.8), 128: (1.0, 0.89), 256: (1.0, 0.9)}
    monkeypatch.setattr(filters, "graph_recall",
                        lambda graph, vectors, queries, allowed, width: (np.array(by_width[width]), 0, 10 * width))
    first, second = np.array([True, False]), np.array([False, True])
    many, few = np.arange(5000), np.arange(1280)
    assert filters.narrowest_width(None, None, None, many, [first | second], 0.9) == 64
    assert filters.narrowest_width(None, None, None, many, [first, second], 0.9) == 256
    # At width 128 the graph compares 1,280 vectors, as many as pass, so the scan is taken instead.
    assert filters.narrowest_width(None, None, None, few, [first, second], 0.9) is None


def test_run_route_scans_without_a_width_and_walks_with_one():
    graph, vectors = small_graph_and_vectors()
    flat, allowed = filters.flat_index(vectors), np.arange(0, 600, 3)
    recall, work = filters.run_route(None, graph, flat, vectors, vectors[:20], allowed)
    assert recall.min() == 1.0 and work == 200
    recall, work = filters.run_route(16, graph, flat, vectors, vectors[:20], allowed)
    assert recall.shape == (20,) and 0 < work < 600


def test_a_filter_inside_the_graph_leaves_its_work_unchanged():
    graph, vectors = small_graph_and_vectors()
    _, open_work = filters.graph_search(graph, vectors[:20], 16)
    rows, work = filters.graph_search(graph, vectors[:20], 16, filters.selector_batch(np.arange(10)))
    assert work == open_work and rows.max() < 10


def test_random_filter_lets_through_the_share_exactly():
    mask = filters.random_filter(0.03, np.random.default_rng(0))
    assert mask.shape == (100_000,) and mask.sum() == 3000


def test_submitted_between_includes_both_ends():
    papers = SimpleNamespace()
    papers.submitted = pd.Series(pd.to_datetime(["2026-10-04", "2026-10-05", "2026-10-06", "2026-10-12", "2026-10-13"]))
    rule = filters.submitted_between("2026-10-05", "2026-10-12")
    assert rule(papers).tolist() == [False, True, True, True, False]


def test_flat_index_selector_matches_numpy_scan():
    rng = np.random.default_rng(0)
    vectors = rng.integers(-5, 6, size=(300, 8)).astype(np.float32)
    queries = rng.integers(-5, 6, size=(20, 8)).astype(np.float32)
    allowed = np.sort(rng.choice(300, size=40, replace=False))
    recall, work = filters.scan_under_filter(filters.flat_index(vectors), vectors, queries, allowed)
    assert recall.min() == 1.0 and work == 40
