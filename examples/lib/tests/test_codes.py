"""Tests for the shrunken-vector code: the one-byte and product codes, their candidate searches against brute force, the
rescoring order, and the page arithmetic. Small data only, so the tests run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
from lib import codes  # noqa: E402


def test_one_byte_codes_map_the_range_ends_to_the_first_and_last_cell():
    lowest, span = np.zeros(2, np.float32), np.full(2, 255, np.float32)
    vectors = np.array([[0, 0], [255, 255], [1, 128], [400, -5]], np.float32)
    assert codes.sq8_encode(vectors, lowest, span).tolist() == [[0, 0], [255, 255], [1, 128], [255, 0]]   # clipped


def test_one_byte_decode_is_the_middle_of_the_cell():
    lowest, span = np.array([10.0], np.float32), np.array([255.0], np.float32)
    decoded = codes.sq8_decode(np.array([[0], [255]], np.uint8), lowest, span)
    assert np.allclose(decoded.ravel(), [10.0 + 0.5, 10.0 + 255.5])   # (code + 0.5) / 255 of the span, as faiss decodes


def test_best_rows_breaks_ties_by_the_lower_row():
    scores = np.array([[3.0, 5.0, 5.0, 1.0, 5.0]], np.float32)
    assert codes.best_rows(scores, 3).tolist() == [[1, 2, 4]]


def test_sq8_candidates_match_a_brute_force_sort():
    rng = np.random.default_rng(1)
    vectors = rng.integers(0, 256, size=(300, 12)).astype(np.float32)
    queries = rng.integers(0, 256, size=(40, 12)).astype(np.float32)
    lowest, span = codes.sq8_range(vectors)
    byte_codes = codes.sq8_encode(vectors, lowest, span)
    rows = codes.sq8_candidates(queries, byte_codes, lowest, span, 7)
    decoded = codes.sq8_decode(byte_codes, lowest, span)
    for query in range(len(queries)):
        scores = decoded @ queries[query]
        expected = np.lexsort((np.arange(300), -scores))[:7]
        assert rows[query].tolist() == expected.tolist()


def test_product_codes_pick_the_best_centre_of_each_part():
    rng = np.random.default_rng(2)
    books = rng.standard_normal((4, 256, 3)).astype(np.float32)   # 4 parts of 3 numbers
    vectors = rng.standard_normal((50, 12)).astype(np.float32)
    product = codes.pq_encode(vectors, books)
    for part in range(4):
        piece = vectors[:, part * 3:(part + 1) * 3].astype(np.float64)
        centres = books[part].astype(np.float64)
        nearness = 2 * (piece @ centres.T) - (centres * centres).sum(axis=1)   # largest = smallest squared distance
        assert product[:, part].tolist() == nearness.argmax(axis=1).tolist()


def test_product_scores_add_up_the_table_entries_named_by_the_codes():
    rng = np.random.default_rng(3)
    books = rng.standard_normal((4, 256, 3)).astype(np.float32)
    vectors = rng.standard_normal((60, 12)).astype(np.float32)
    queries = rng.standard_normal((5, 12)).astype(np.float32)
    product = codes.pq_encode(vectors, books)
    table = codes.pq_table(queries, books)
    scores = codes.pq_scores(table, np.ascontiguousarray(product.T))
    for query in range(5):
        for paper in range(60):
            expected = sum(table[query, part, product[paper, part]] for part in range(4))
            assert np.isclose(scores[query, paper], expected, atol=1e-5)


def test_product_candidates_match_a_brute_force_sort():
    rng = np.random.default_rng(4)
    books = rng.standard_normal((4, 256, 3)).astype(np.float32)
    vectors = rng.standard_normal((400, 12)).astype(np.float32)
    queries = rng.standard_normal((30, 12)).astype(np.float32)
    product = codes.pq_encode(vectors, books)
    rows = codes.pq_candidates(queries, books, product, 9)
    table = codes.pq_table(queries, books)
    scores = codes.pq_scores(table, np.ascontiguousarray(product.T))
    for query in range(30):
        assert rows[query].tolist() == np.lexsort((np.arange(400), -scores[query]))[:9].tolist()


def test_rerank_orders_candidates_by_the_full_dot_product_then_row():
    vectors = np.array([[1, 0], [2, 0], [2, 0], [0, 1]], np.float32)
    queries = np.array([[1, 0]], np.float32)
    rows, scores = codes.rerank(queries, vectors, np.array([[3, 0, 2, 1]]))
    assert rows.tolist() == [[1, 2, 0, 3]]               # the two score-2 papers tie: row 1 before row 2
    assert scores.tolist() == [[2.0, 2.0, 1.0, 0.0]]


def test_rescore_depths_equal_rerank_on_each_prefix():
    rng = np.random.default_rng(6)
    vectors = rng.integers(0, 5, size=(300, 6)).astype(np.float32)
    queries = rng.integers(0, 5, size=(20, 6)).astype(np.float32)
    candidates = rng.permutation(300)[:60][None].repeat(20, axis=0)   # 20 queries, the same 60 candidates in code order
    rescored = codes.rescore_depths(queries, vectors, candidates, (10, 20, 60))
    for depth in (10, 20, 60):
        rows, scores = codes.rerank(queries, vectors, candidates[:, :depth])
        assert np.array_equal(rescored[depth][0], rows) and np.array_equal(rescored[depth][1], scores)


def test_pages_touched_counts_the_boundary_crossings():
    assert codes.pages_touched(1, 1000) == 1.0           # one byte touches one page, wherever it starts
    # 1,536-byte vectors packed from byte 0 start at 0, 1536, 3072, 512, 2048, 3584, 1024, 2560 (mod 4,096): vectors 2 and 5
    # cross a boundary, so 10 pages for 8 vectors
    assert codes.pages_touched(1536, 8) == 1.25
    assert codes.pages_touched(1536, 100_000) == 1.25    # 100,000 is a multiple of 8: the same eight starts, 12,500 times
    assert codes.pages_touched(4096, 50) == 1.0          # a page-sized vector starts on a page boundary every time


def test_product_codes_pick_the_nearest_centre_by_squared_distance_not_the_largest_dot_product():
    rng = np.random.default_rng(7)
    books = rng.standard_normal((4, 256, 3)).astype(np.float32)
    books[:, :, 0] *= 10                                 # long centres: the largest dot product is not the nearest one
    vectors = rng.standard_normal((50, 12)).astype(np.float32)
    product = codes.pq_encode(vectors, books)
    disagreements = 0
    for part in range(4):
        piece = vectors[:, part * 3:(part + 1) * 3].astype(np.float64)
        centres = books[part].astype(np.float64)
        squared = ((piece[:, None, :] - centres[None]) ** 2).sum(axis=2)
        assert product[:, part].tolist() == squared.argmin(axis=1).tolist()
        disagreements += int(((piece @ centres.T).argmax(axis=1) != product[:, part]).sum())
    assert disagreements > 0                             # the test only means something if the two rules disagree


def test_pq_training_lowers_the_squared_error_of_the_centres():
    rng = np.random.default_rng(8)
    sample = rng.standard_normal((2000, 6)).astype(np.float32)
    piece = sample[:, :3].astype(np.float64)             # part 0 of 2

    def error(books):                                    # each part's squared distance to its nearest centre, summed
        centres = books[0].astype(np.float64)
        return ((piece[:, None, :] - centres[None]) ** 2).sum(axis=2).min(axis=1).sum()

    assert error(codes.pq_train(sample, 2, rounds=10)) < error(codes.pq_train(sample, 2, rounds=0))


def test_pq_training_is_deterministic_and_has_the_codebook_shape():
    rng = np.random.default_rng(5)
    sample = rng.integers(0, 9, size=(300, 12)).astype(np.float32)   # at least 256 papers a part, one per centre
    first = codes.pq_train(sample, 4, rounds=3)
    second = codes.pq_train(sample, 4, rounds=3)
    assert first.shape == (4, 256, 3)
    assert np.array_equal(first, second)


def test_product_estimates_are_the_scores_at_the_rows_asked_for():
    rng = np.random.default_rng(3)
    vectors = rng.integers(-50, 50, size=(400, 16)).astype(np.float32)
    queries = rng.integers(-50, 50, size=(5, 16)).astype(np.float32)
    books = codes.pq_train(vectors, 4, rounds=3)
    stored = codes.pq_encode(vectors, books)
    rows = rng.integers(0, 400, size=(5, 7))
    every = codes.pq_scores(codes.pq_table(queries, books), np.ascontiguousarray(stored.T))
    np.testing.assert_allclose(codes.pq_estimates(queries, books, stored, rows), np.take_along_axis(every, rows, 1), rtol=1e-4)


def test_fingerprint_tells_two_trainings_apart():
    vectors = np.random.default_rng(4).integers(-50, 50, size=(600, 16)).astype(np.float32)
    first, second = codes.pq_train(vectors, 4, rounds=2), codes.pq_train(vectors, 4, rounds=2, seed=1)
    assert codes.fingerprint(first) == codes.fingerprint(first.copy())
    assert codes.fingerprint(first) != codes.fingerprint(second)


def test_a_learned_rotation_keeps_dot_products_and_fills_every_part():
    rng = np.random.default_rng(5)
    sample = np.rint(rng.normal(size=(500, 384)) * np.linspace(200, 20, 384)).astype(np.float32)
    rotation = codes.learn_rotation(sample, 64)
    assert np.allclose(rotation.T @ rotation, np.eye(384))                 # a rotation: lengths and angles are kept
    turned = codes.rotate(sample, rotation)
    plain_parts, turned_parts = (v.reshape(500, 64, 6).var(axis=0).prod(axis=1) for v in (sample, turned))
    assert turned_parts.max() / turned_parts.min() < plain_parts.max() / plain_parts.min()    # the parts are more alike


def test_product_code_scores_do_not_depend_on_the_batch_of_papers(monkeypatch):
    rng = np.random.default_rng(6)
    table, named = rng.normal(size=(3, 4, 256)).astype(np.float32), rng.integers(0, 256, (4, 50)).astype(np.uint8)
    whole = codes.pq_scores(table, named)
    monkeypatch.setattr(codes, "PAPER_BATCH", 7)
    assert (codes.pq_scores(table, named) == whole).all()
