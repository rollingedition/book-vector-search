"""Tests for the hand graph: the walk, the neighbour rule, the build's link caps and the search. Small data only, so the
tests run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
from lib import graph  # noqa: E402
from lib.exact import exact_top  # noqa: E402


def line_of_papers(count):
    """Papers on a line: paper i scores i against the query [1, 0], so the best paper is the last one."""
    return np.array([[i, 1] for i in range(count)], dtype=np.float32)


def test_walk_on_a_chain_finds_the_best_and_counts_each_score_once():
    vectors = line_of_papers(5)
    chain = {p: [q for q in (p - 1, p + 1) if 0 <= q < 5] for p in range(5)}   # each paper links to its neighbours
    kept, compared = graph.search_layer(vectors, np.array([1, 0], np.float32), [0], 2, chain)
    assert [p for _, p in kept] == [4, 3]                # the two best, best first
    assert compared == 5                                 # the entry, then each other paper once


def test_walk_stops_when_nothing_to_open_is_nearer_than_the_worst_kept():
    vectors = line_of_papers(5)
    chain = {p: [q for q in (p - 1, p + 1) if 0 <= q < 5] for p in range(5)}
    # Entries 4 and 0 with width 2. Once papers 4 and 3 are kept, the worst kept scores 3, and paper 0 (score 0) is
    # still waiting to be opened. The walk stops there, so paper 1, paper 0's link, is never scored.
    kept, compared = graph.search_layer(vectors, np.array([1, 0], np.float32), [4, 0], 2, chain)
    assert [p for _, p in kept] == [4, 3]
    assert compared == 4                                 # entries 4 and 0, then paper 3, then paper 2


def test_neighbour_rule_drops_a_candidate_that_points_the_same_way_as_a_kept_one():
    vectors = np.array([[1, 0], [3, 0], [2, 2]], dtype=np.float32)   # base, then two candidates
    scored = [(3.0, 1), (2.0, 2)]                        # each candidate's score with the base
    # Paper 2 scores 6 with paper 1, more than its 2 with the base, so the rule leaves it out.
    assert graph.select(vectors, scored, 2, rule=True) == [1]
    assert graph.select(vectors, scored, 2, rule=False) == [1, 2]


def test_neighbour_rule_keeps_a_candidate_that_points_another_way():
    vectors = np.array([[1, 0], [3, 0], [-1, 2]], dtype=np.float32)
    scored = [(3.0, 1), (-1.0, 2)]                       # paper 2 scores -1 with the base
    # Paper 2 scores -3 with paper 1, which is below -1, so it is nearer the base than paper 1: it is kept.
    assert graph.select(vectors, scored, 2, rule=True) == [1, 2]


def test_build_caps_links_and_stays_on_its_layer():
    rng = np.random.default_rng(1)
    vectors = rng.integers(-40, 41, size=(300, 16)).astype(np.float32)
    layers, entry = graph.build_hnsw(vectors, M=8, efc=40, seed=0)
    assert max(len(v) for v in layers[0].values()) <= 16     # 2M on the bottom layer
    for links in layers[1:]:
        assert max(len(v) for v in links.values()) <= 8      # M above it
    for links in layers:
        assert all(p in links for ns in links.values() for p in ns)   # links only reach papers on the same layer
    assert len(layers[0]) == len(vectors)                  # every paper is on the bottom layer
    assert entry in layers[-1]                             # the entry is on the top layer


def test_build_is_the_same_for_the_same_seed():
    rng = np.random.default_rng(2)
    vectors = rng.integers(-40, 41, size=(200, 16)).astype(np.float32)
    first, entry_a = graph.build_hnsw(vectors, M=8, efc=40, seed=0)
    second, entry_b = graph.build_hnsw(vectors, M=8, efc=40, seed=0)
    assert entry_a == entry_b
    assert [dict(layer) for layer in first] == [dict(layer) for layer in second]


def test_search_finds_the_true_ten_on_small_data():
    rng = np.random.default_rng(3)
    vectors = rng.integers(-40, 41, size=(400, 16)).astype(np.float32)
    queries = rng.integers(-40, 41, size=(50, 16)).astype(np.float32)
    truth, _ = exact_top(queries, vectors, k=10)
    layers, entry = graph.build_hnsw(vectors, M=8, efc=60, seed=0)
    hits = 0
    for i, query in enumerate(queries):
        papers, compared = graph.search_hnsw(vectors, layers, entry, query, ef=64, k=10)
        assert len(papers) == 10 and compared > 0
        hits += len(set(papers) & set(truth[i].tolist()))
    assert hits / (10 * len(queries)) >= 0.95            # a wide walk on 400 papers should find nearly all
