"""Tests for the lifecycle helpers: a deleted paper is never returned, an arriving one is found, a batch and a single query
give the same rows, and the cluster rows are mapped back through the kept rows. Small data only, so they run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
from lib import lifecycle  # noqa: E402
from lib.exact import exact_top  # noqa: E402
from lib.ivf import assign, faiss_ivf, kmeans  # noqa: E402


def small_vectors(n=600, dim=16, seed=1):
    return np.random.default_rng(seed).integers(0, 9, size=(n, dim)).astype(np.float32)


def test_a_deleted_paper_is_never_returned_and_its_node_stays_in_the_graph():
    vectors = small_vectors()
    index = lifecycle.usearch_build(vectors, np.arange(600))
    gone = np.arange(0, 600, 3)
    index.remove(gone.astype(np.uint64))
    rows, work = lifecycle.usearch_search(index, vectors[:50], 32)
    assert not np.isin(rows, gone).any()
    assert len(index) == 600 - len(gone)
    assert work > 0


def test_a_turnover_keeps_the_window_findable_under_the_papers_own_rows():
    vectors = small_vectors()
    index = lifecycle.usearch_build(vectors, np.arange(300))
    leaving, arriving = np.arange(0, 100), np.arange(300, 400)
    lifecycle.turnover(index, vectors, leaving, arriving)
    window = np.arange(100, 400)
    queries = vectors[300:350]
    rows, _ = lifecycle.usearch_search(index, queries, 64)
    truth = exact_top(queries, vectors, allowed=window)[0]
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(rows, truth)])
    assert not np.isin(rows, leaving).any()
    assert len(index) == 300
    assert overlap >= 0.9, overlap


def test_a_single_query_gives_the_same_rows_as_its_batch():
    vectors = small_vectors()
    index = lifecycle.usearch_build(vectors, np.arange(600))
    batch, _ = lifecycle.usearch_search(index, vectors[:5], 32)
    single, _ = lifecycle.usearch_search(index, vectors[:1], 32)
    assert single.shape == (1, 10)
    assert (single[0] == batch[0]).all()


def test_nearest_point_takes_the_setting_with_the_nearest_recall():
    points = {8: (0.936, 21790.0), 16: (0.974, 28787.0), 32: (0.991, 37489.0)}
    assert lifecycle.nearest_point(points, 0.928) == (8, 0.936, 21790.0)
    assert lifecycle.nearest_point(points, 0.980) == (16, 0.974, 28787.0)


def test_cluster_rows_are_mapped_back_through_the_kept_rows():
    vectors = small_vectors(n=400)
    kept = np.arange(1, 400, 2)                      # a subset: its index numbers 0 to 199, which mean kept[i]
    centres = kmeans(vectors[kept], 8, rounds=5)
    assigned = assign(vectors[kept], centres)
    ivf = faiss_ivf(vectors[kept], centres, assigned)
    sizes = np.bincount(assigned, minlength=8)
    rows, work = lifecycle.ivf_rows(ivf, vectors[:20], centres, sizes, 4, kept)
    assert np.isin(rows[rows >= 0], kept).all()
    assert work >= 8                                  # at least the centres are counted


def test_sweep_counts_every_returned_slot_that_is_in_the_gone_set():
    vectors = small_vectors()
    queries = vectors[:20]
    tenth = exact_top(queries, vectors)[1][:, 9]
    index = lifecycle.usearch_build(vectors, np.arange(600))
    points, returned = lifecycle.sweep(lambda w: lifecycle.usearch_search(index, queries, w), [32], queries,
                                       vectors, tenth, np.arange(600))
    assert returned == 20 * 10                        # all 600 papers are named as gone, so every slot counts
    assert 0.0 <= points[32][0] <= 1.0
