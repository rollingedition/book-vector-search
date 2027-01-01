"""Tests for the one-bit codes: the sign packing, the Hamming ranking against a bit-by-bit count, the tie order, centring, the
RaBitQ estimate where its corrections are exact, and faiss's code sizes. Small data only, so the tests run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
from lib import binary  # noqa: E402


def test_sign_bits_pack_eight_numbers_a_byte_and_zero_is_not_above_zero():
    vectors = np.zeros((1, 384), np.float32)
    vectors[0, 0] = 1.0        # the first number is above zero: the top bit of byte 0
    vectors[0, 7] = 2.0        # the eighth: the lowest bit of byte 0
    vectors[0, 8] = -3.0       # below zero: 0
    packed = binary.sign_bits(vectors)
    assert packed.shape == (1, 48)
    assert packed[0, 0] == 0b10000001 and packed[0, 1] == 0


def test_centring_changes_which_numbers_are_above_zero():
    vectors = np.zeros((2, 384), np.float32)
    vectors[0], vectors[1] = 5.0, 7.0                       # two papers; the centre is their mean, 6 in every number
    centre = binary.centre_of(vectors)
    assert np.allclose(centre, 6.0)
    assert (binary.sign_bits(vectors)[:, 0] == 255).all()   # both above zero uncentred: all eight bits set
    bits = np.unpackbits(binary.sign_bits(vectors, centre), axis=1)
    assert bits[0].sum() == 0 and bits[1].sum() == 384      # centred, the first is below the centre and the second above


def test_hamming_rank_matches_a_bit_by_bit_count_and_breaks_ties_by_row():
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(200, 384)).astype(np.float32)
    queries = rng.normal(size=(30, 384)).astype(np.float32)
    bits, query_bits = binary.sign_bits(vectors), binary.sign_bits(queries)
    rows = binary.hamming_rank(query_bits, bits, 7)
    for query in range(len(queries)):
        distance = np.unpackbits(bits ^ query_bits[query], axis=1).sum(1)     # the bits that differ, one paper at a time
        expected = np.lexsort((np.arange(len(bits)), distance))[:7]
        assert rows[query].tolist() == expected.tolist()


def test_hamming_rank_gives_the_lower_row_on_a_tie():
    bits = np.zeros((4, 48), np.uint8)
    bits[2, 0] = 0xFF                                      # paper 2 is far from the all-zero query
    rows = binary.hamming_rank(np.zeros((1, 48), np.uint8), bits, 3)
    assert rows[0].tolist() == [0, 1, 3]                   # 0, 1 and 3 all differ in no bit: the lower rows first


def test_the_scale_correction_is_exact_when_every_centred_number_has_the_same_size():
    rng = np.random.default_rng(2)
    centre = np.zeros(384, np.float32)
    signs = rng.choice([-2.0, 2.0], size=(50, 384)).astype(np.float32)    # each centred number is +2 or -2
    queries = rng.normal(size=(10, 384)).astype(np.float32)
    bits, scale, own = binary.rabitq_parts(signs, centre)
    assert np.allclose(scale, 2.0) and np.allclose(own, 0.0)
    est = (queries.astype(np.float64) @ binary.signs(bits).astype(np.float64).T) * scale
    assert np.allclose(est, queries.astype(np.float64) @ signs.astype(np.float64).T)    # the centred dot product, exactly


def test_both_corrections_rank_like_the_dot_product_when_every_centred_number_has_the_same_size():
    rng = np.random.default_rng(3)
    centre = rng.uniform(-1, 1, size=384).astype(np.float32)
    steps = rng.choice([-1.0, 1.0], size=(400, 384)).astype(np.float32)
    vectors = (centre + 0.5 * steps).astype(np.float32)                # every centred number is +0.5 or -0.5
    queries = rng.normal(size=(20, 384)).astype(np.float32)
    truth = np.argsort(-(queries @ vectors.T), axis=1, kind="stable")[:, :10]
    hand = binary.rabitq_hand(queries, vectors, centre, corrections=2, depth=10)
    for query in range(len(queries)):
        assert set(hand[query]) == set(truth[query]), query


def test_faiss_codes_have_the_sizes_the_chapter_gives():
    rng = np.random.default_rng(4)
    vectors = rng.integers(0, 5, size=(300, 384)).astype(np.float32)
    sizes = [binary.faiss_rabitq(vectors, nb_bits=bits, qb=0).sa_code_size() for bits in (1, 2, 4)]
    assert sizes == [56, 116, 212]


def test_estimates_for_given_rows_rank_as_the_hand_search_does():
    rng = np.random.default_rng(7)
    vectors, queries = (rng.normal(size=(n, 384)).astype(np.float32) for n in (100, 5))
    centre = binary.centre_of(vectors)
    every_row = np.tile(np.arange(100), (5, 1))
    estimates = binary.rabitq_estimates(queries, vectors, centre, every_row)
    hand = binary.rabitq_hand(queries, vectors, centre, corrections=2, depth=10)
    assert (np.argsort(-estimates, axis=1)[:, :10] == hand).all()
