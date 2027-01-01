"""One-bit codes: sign codes, their Hamming ranking, centring, and RaBitQ's estimate with its two corrections, by hand and as
faiss's index computes them. A sign code keeps one bit for each number, and a search ranks papers by how many bits they share
with the query. RaBitQ keeps the same bits and two numbers a paper, which correct the estimate. Nothing here rescores: callers
rescore the candidates with codes.rescore_depths, as they do for product codes.

The codes score by the dot product, as exact.py does. Every faiss constructor here names the inner product metric.
"""
import faiss
import numpy as np

from lib import codes

DIMS = 384
BATCH = 250          # queries per block, as in exact.py: one block of scores is 250 x 100,000 numbers


def centre_of(vectors):
    """The mean of the vectors, float32, shape (384,): the centre that centring subtracts. RaBitQ's centre is this same
    mean, since faiss's index takes it from the vectors it trains on. The sum is in float64, so it does not depend on the
    order of the rows."""
    return vectors.mean(axis=0, dtype=np.float64).astype(np.float32)


def sign_bits(vectors, centre=0.0):
    """One bit a number, packed eight to a byte: 1 where the number, less the centre, is above zero, else 0. uint8 (n, 48),
    so one paper is 48 bytes. A zero is not above zero, so it gives 0."""
    return np.packbits(np.asarray(vectors - centre) > 0, axis=1)


def signs(bits):
    """The packed bits as +1 or -1 for each number, float32 (n, 384). The dot product of two of these rows is 384 minus
    twice the number of bits that differ, so it is exact in float32."""
    return np.unpackbits(bits, axis=1).astype(np.float32) * 2 - 1


def hamming_rank(query_bits, bits, depth):
    """The depth papers nearest each query in Hamming distance, the count of bits that differ; ties go to the lower row.
    int64 (m, depth).

    The count is computed as a matrix product: 384 minus twice the dot product of the +1/-1 signs, then halved. Every sum is
    an integer under 385, so the product is exact and the order is the same as counting the bits one query at a time."""
    paper_signs = signs(bits).T                          # (384, n), so each block is one product
    out = []
    for start in range(0, len(query_bits), BATCH):
        block = signs(query_bits[start:start + BATCH]) @ paper_signs   # 384 minus twice the Hamming distance
        out.append(codes.best_rows(block, depth))                     # the most shared bits first
    return np.concatenate(out)


def rabitq_parts(vectors, centre):
    """What RaBitQ needs from each paper: the packed sign bits of its centred vector, its scale and its own product with
    the centre. The scale is the squared length of the centred vector over the sum of its absolute values: the first
    correction, which puts the estimate from the bits on the scale of the centred dot product. The own product is the
    second correction: the part of the dot product that depends on the paper and not on the query. Both are float64 here.
    faiss stores two equivalent float32 values, 8 bytes a paper together: the scale times the square root of 384, and a
    difference of squared lengths that carries the own product. They give the same ranking."""
    centred = vectors - centre
    bits = sign_bits(vectors, centre)
    scale = np.sum(centred * centred, axis=1, dtype=np.float64) / np.sum(np.abs(centred), axis=1, dtype=np.float64)
    own = np.sum(vectors * centre, axis=1, dtype=np.float64)
    return bits, scale, own


def rabitq_hand(queries, vectors, centre, corrections, depth=10):
    """The depth papers with the highest RaBitQ estimate of the dot product, by hand, with full-precision queries (faiss's
    qb = 0). corrections is 0 for the bits alone, 1 for the scale correction, 2 for both. Ties go to the lower row; int64
    (m, depth).

    The score is (q - c) . (o - c) + o . c, plus a term per query that is the same for every paper so it's left out. The
    first part is estimated as the bits dotted with the centred query, times the scale. The estimate is float64."""
    bits, scale, own = rabitq_parts(vectors, centre)
    paper_signs = signs(bits).astype(np.float64).T        # (384, n), +1 or -1
    centre64 = centre.astype(np.float64)
    out = []
    for start in range(0, len(queries), BATCH):
        centred = queries[start:start + BATCH].astype(np.float64) - centre64
        est = centred @ paper_signs                        # the bits dotted with the centred query
        if corrections >= 1:
            est = est * scale                              # the first correction
        if corrections >= 2:
            est = est + own                                # the second correction
        out.append(codes.best_rows(est, depth))
    return np.concatenate(out)


def rabitq_estimates(queries, vectors, centre, rows):
    """The estimate with both corrections, query kept whole, of each query's dot product with each of its given rows:
    float64, the shape of rows (m, k). It leaves out a term that is the same for every paper of a query, so compare it
    with the true scores within a query only: the spread of the differences is the code's error."""
    bits, scale, own = rabitq_parts(vectors, centre)
    centred = queries.astype(np.float64) - centre.astype(np.float64)
    from_bits = np.stack([signs(bits[named]).astype(np.float64) @ query for query, named in zip(centred, rows)])
    return from_bits * scale[rows] + own[rows]


def faiss_rabitq(vectors, nb_bits=1, qb=4):
    """faiss's RaBitQ index over the vectors: 384 bits times nb_bits for each paper, plus its stored numbers, 8 bytes at one
    bit and 20 above. Its centre is the mean of the vectors it trains on. qb is the number of bits that the query is cut
    to: 4 is faiss's default, and 0 keeps the query whole, as the hand version does. The metric is the inner product."""
    index = faiss.IndexRaBitQ(DIMS, faiss.METRIC_INNER_PRODUCT, nb_bits)
    index.qb = qb
    index.train(vectors)
    index.add(vectors)
    return index


def bytes_figure(recalls):
    """Recall at ten against the bytes a paper takes, in two panels: the codes alone, and after rescoring the first 100
    candidates. recalls maps a code family's name to a list of (bytes, alone, rescored) tuples, one per code, in order of
    bytes. Returns the figure, for the example to save."""
    from lib import figures

    fig, (alone, rescored) = figures.new_figure(columns=2)
    ticks = sorted({size for points in recalls.values() for size, _, _ in points})
    for axis, title, column in ((alone, "alone", 1), (rescored, "after rescoring 100", 2)):
        for (name, points), colour in zip(recalls.items(), figures.SERIES):
            sizes = [size for size, _, _ in points]
            values = [point[column] for point in points]
            axis.plot(sizes, values, marker="o", color=colour, label=name)
        axis.set_title(title)
        axis.set_xlabel("bytes a paper")
        axis.set_xticks(ticks)
        axis.set_xticklabels(["" if size == 56 else str(size) for size in ticks], rotation=90)  # 56 has no room
        axis.set_ylim(0.4, 1.02)
        axis.grid(axis="y", color=figures.RULE)
    alone.set_ylabel("recall at ten, titles")
    alone.legend(loc="lower right")
    return fig
