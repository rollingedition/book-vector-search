"""Shrunken vectors: one-byte scalar codes and product codes, the estimated scores they give, and the rescoring that
follows. A code is a shortened copy of a vector. A search with codes ranks the papers by an estimated dot product, then
may rescore its best few with the full vectors.

Everything scores by the dot product, as exact.py does. Product codes are trained and assigned by squared distance, as
standard product quantization does; the dot product is only what a search scores with. The number of product code parts
is an argument, so the same functions serve 48 parts and 64.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import lib
from lib import exact

BATCH = 250          # queries per block when rescoring, as in exact.py
CODE_BATCH = 64      # queries per block when scoring codes: see _candidates
PAPER_BATCH = 1024    # papers per step of the table lookups: the sums of 1,024 papers for 64 queries take 256 KB
CELLS = 256          # the values one byte can hold: a product code part has this many centres
PAGE_BYTES = 4096    # the unit a disk reads in


def sq8_range(vectors):
    """The lowest value of each dimension over all the vectors, and its span (highest minus lowest): two float32 arrays
    of 384 numbers. The one-byte codes cut each span into 255 equal cells."""
    lo = vectors.min(axis=0)
    return lo, vectors.max(axis=0) - lo


def sq8_encode(vectors, lo, span):
    """One-byte codes: each number becomes its cell number, floor((x - lo) / span * 255), clipped to 0 to 255. uint8,
    shape (n, 384): one byte a number. Cells 0 to 254 cover the range, and 255 is kept for the highest value. The formula and float32 arithmetic match faiss's QT_8bit exactly."""
    codes = np.floor((vectors - lo) / span * 255)
    return np.clip(codes, 0, 255).astype(np.uint8)


def sq8_decode(codes, lo, span):
    """What each one-byte code stands for: the middle of its cell, float32 of the same shape as the codes. A dot product
    with it is the estimated score. A number inside the range comes back at most half a cell, span / 510, from where it
    started. The middle is faiss's choice, and the result differs from faiss's own only by float32 rounding."""
    return (lo + (codes.astype(np.float32) + 0.5) / 255 * span).astype(np.float32)


def sq8_candidates(queries, codes, lo, span, depth):
    """The depth best papers for each query by one-byte estimated score: int64 (m, depth), best first, ties by row."""
    decoded = sq8_decode(codes, lo, span)
    return _candidates(queries, lambda block: block @ decoded.T, depth)


def pq_train(sample, parts, rounds=10, seed=0):
    """Codebooks for product codes: float32 (parts, 256, width), where width is the number of dimensions per part.

    Each part of the sample gets 256 centres, started at random sample rows (seed 0). Each round files every sample part
    under its nearest centre by squared distance, ties to the first centre, then moves each centre to the mean of its
    parts. That is k-means on each part, so a centre ends up close to the parts filed under it: the score of a stored
    paper, its dot product with the centre, is then close to its real dot product with the query. The search scores with
    the dot product; the training measures distance, because a centre far from its parts (a long one, say) would score
    every paper filed under it too high.
    """
    width = sample.shape[1] // parts
    assert width * parts == sample.shape[1], "the dimensions must divide into the parts"
    rng = np.random.default_rng(seed)
    books = np.empty((parts, CELLS, width), dtype=np.float32)
    for part in range(parts):
        piece = sample[:, part * width:(part + 1) * width]
        centres = piece[rng.choice(len(piece), CELLS, replace=False)].astype(np.float32)
        for _ in range(rounds):
            assigned = _nearest(piece, centres)                  # the nearest centre; ties go to the first
            counts = np.bincount(assigned, minlength=CELLS)
            sums = np.stack([np.bincount(assigned, weights=column, minlength=CELLS) for column in piece.T], axis=1)
            # bincount adds in float64, where sums of whole numbers are exact, so the means don't depend on the order
            moved = counts > 0                                   # an empty centre keeps its value
            centres[moved] = sums[moved] / counts[moved, None]   # the mean minimises the squared distances: a k-means round
        books[part] = centres
    return books


def learn_rotation(sample, parts):
    """A rotation for product codes, learned from the sample: float64 (384, 384). Multiply vectors by it, and their dot
    products stay the same while the parts become alike. It is the one-step method of the optimized product quantization
    paper: take the directions in which the sample varies, widest first, and give each to the part whose variances so far
    have the smallest product, so that no part is left with most of the variation."""
    variances, directions = np.linalg.eigh(np.cov(sample.T.astype(np.float64)))
    width = sample.shape[1] // parts
    chosen, log_product = [[] for _ in range(parts)], np.zeros(parts)
    for column in np.argsort(-variances, kind="stable"):
        open_parts = [part for part in range(parts) if len(chosen[part]) < width]
        part = min(open_parts, key=lambda part: log_product[part])
        chosen[part].append(column)
        log_product[part] += np.log(variances[column])
    return directions[:, np.concatenate(chosen)]


def rotate(vectors, rotation):
    """The vectors after the rotation, rounded to whole numbers as the shipped vectors are, float32. The rounding hides the
    last-bit differences between processors, and it moves a dot product by far less than a product code does."""
    return np.rint(vectors.astype(np.float64) @ rotation).astype(np.float32)


def pq_encode(vectors, books):
    """Product codes: for each part of each vector, the number of its nearest centre in that part's codebook, by squared
    distance, ties to the first. uint8 (n, parts): one byte a part, so 48 bytes a vector with 48 parts."""
    parts, _, width = books.shape
    codes = np.empty((len(vectors), parts), dtype=np.uint8)
    for part in range(parts):
        codes[:, part] = _nearest(vectors[:, part * width:(part + 1) * width], books[part])
    return codes


def pq_table(queries, books):
    """The score table: float32 (m, parts, 256). Entry [q, p, c] is the dot product of query q's part p with centre c of
    part p. A paper's estimated score is then the sum, over the parts, of the entry its code names."""
    parts, _, width = books.shape
    pieces = np.asarray(queries, dtype=np.float32).reshape(len(queries), parts, width)
    return np.einsum("qpw,pcw->qpc", pieces, books).astype(np.float32)


def pq_scores(table, codes_t):
    """The estimated score of every paper for every query in a block, float32 (m, n). codes_t is the codes transposed,
    (parts, n). For part p, each paper takes the table row its code names, so a paper's running sum adds one whole row
    of query scores at a time: contiguous copies, which is far faster than gathering column by column. The papers go in
    batches, so that each batch's sums stay in cache; a paper's own sum is added in the same order whatever the batch."""
    rows_by_part = np.ascontiguousarray(table.transpose(1, 2, 0))       # (parts, 256 centres, m queries)
    total = np.zeros((codes_t.shape[1], table.shape[0]), dtype=np.float32)
    scratch = np.empty((PAPER_BATCH, table.shape[0]), dtype=np.float32)   # one buffer, reused for every part
    for start in range(0, len(total), PAPER_BATCH):                       # few enough papers that their sums stay in cache
        running = total[start:start + PAPER_BATCH]
        for part in range(codes_t.shape[0]):
            named = codes_t[part, start:start + PAPER_BATCH]
            running += np.take(rows_by_part[part], named, axis=0, out=scratch[:len(running)], mode="clip")   # always valid
    return np.ascontiguousarray(total.T)


def pq_candidates(queries, books, codes, depth):
    """The depth best papers for each query by product-code estimated score: int64 (m, depth), best first, ties by row."""
    codes_t = np.ascontiguousarray(codes.T)
    return _candidates(queries, lambda block: pq_scores(pq_table(block, books), codes_t), depth)


def pq_estimates(queries, books, codes, rows):
    """The product codes' estimated score of each query with each of its given rows: float32, the shape of rows (m, k).
    Subtract the true scores to see the error that the codes make on those papers."""
    table = pq_table(queries, books)
    named = codes[rows]                                      # (m, k, parts): the centre each paper names, part by part
    every_query = np.arange(len(rows))[:, None, None]
    return table[every_query, np.arange(codes.shape[1]), named].sum(axis=2)


def fingerprint(books):
    """The first 10 hex digits of the codebooks' SHA-256. Keep it beside the codes made with them: codes read with any
    other codebooks give meaningless scores and raise no error."""
    return hashlib.sha256(books.tobytes()).hexdigest()[:10]


def best_rows(scores, depth):
    """The depth best entries of each row of scores, best first. A tie goes to the lower row, as in exact.py, so the
    order is the same whatever the scores' storage. int64 (m, depth)."""
    out = np.empty((scores.shape[0], depth), dtype=np.int64)
    n = scores.shape[1]
    for row in range(scores.shape[0]):
        cut = np.partition(scores[row], n - depth)[n - depth]    # the depth-th best score; ties at the cut are all kept
        cand = np.flatnonzero(scores[row] >= cut)
        out[row] = cand[np.lexsort((cand, -scores[row, cand]))[:depth]]
    return out


def rerank(queries, vectors, rows):
    """Rescore candidates with the full vectors. rows is (m, depth) of candidate rows; returns (rows, scores), each
    (m, depth), sorted by the exact dot product, best first, ties by row. Keep the first ten for a search's answer.
    Rescoring only reorders the candidates: a paper a code left out is never brought back.

    `vectors` may be a memory-mapped file: only the candidates' rows are read."""
    return _sorted_by_exact(rows, _exact_scores(queries, vectors, rows))


def rescore_depths(queries, vectors, candidates, depths):
    """rerank for several depths at once. The candidates are in code order, so depth d is the first d of them: their
    exact scores are computed one time, and each depth sorts its own prefix. Returns {depth: (rows, scores)}, each as
    rerank returns them. A depth's answer is the first ten of its rows."""
    scores = _exact_scores(queries, vectors, candidates)
    return {depth: _sorted_by_exact(candidates[:, :depth], scores[:, :depth]) for depth in depths}


def pages_touched(vector_bytes, count, page_bytes=PAGE_BYTES):
    """The average number of disk pages that the count vectors of vector_bytes each touch, in a file where they are packed
    one after another from the first byte: vector i starts at byte i * vector_bytes. A vector that crosses a page boundary
    touches two pages. With 1,536-byte vectors and 4,096-byte pages the starts repeat every 8 vectors, and 2 of the 8 cross
    a boundary, so the average is 1.25."""
    starts = np.arange(count, dtype=np.int64) * vector_bytes
    last = starts + vector_bytes - 1
    return float(np.mean(last // page_bytes - starts // page_bytes + 1))


def _nearest(pieces, centres, block=1024):
    """The number of each piece's nearest centre by squared distance, ties to the first centre: the largest
    2 * (x @ c) - (c @ c), since |x| is the same for every centre. Computed in float64, in blocks of rows: a product of
    two float32 numbers is exact there, so the sums round only in their last bits, far below the gaps between centres
    that matter. The codes are checked to be the same at 1, 2 and 4 threads. int64 (len(pieces),)."""
    c64 = centres.astype(np.float64)
    half_norms = (c64 * c64).sum(axis=1)
    out = np.empty(len(pieces), dtype=np.int64)
    for start in range(0, len(pieces), block):
        part = pieces[start:start + block].astype(np.float64)
        out[start:start + block] = np.argmax(2 * (part @ c64.T) - half_norms, axis=1)
    return out


def _exact_scores(queries, vectors, rows):
    """The dot product of each query with each of its candidate rows, float32, shape (m, depth), in batches of queries."""
    out = np.empty(rows.shape, dtype=np.float32)
    for start in range(0, len(rows), BATCH):
        block = slice(start, start + BATCH)
        out[block] = exact.returned_scores(queries[block], vectors, rows[block])
    return out


def _sorted_by_exact(rows, scores):
    """The candidates in order: highest exact score first, a tie to the lower row. Returns (rows, scores)."""
    order = np.lexsort((rows, -scores), axis=1)
    return np.take_along_axis(rows, order, 1), np.take_along_axis(scores, order, 1)


def _candidates(queries, block_scores, depth):
    """Run block_scores on each block of queries and keep each block's depth best rows. Blocks of 64 queries, not 250, keep
    the running sums of the table lookups small. Each query is scored on its own, so neither the block size nor the
    number of threads changes a result, only the speed."""
    blocks = [queries[start:start + CODE_BATCH] for start in range(0, len(queries), CODE_BATCH)]
    with ThreadPoolExecutor(lib.THREADS) as pool:          # NumPy lets go of Python's lock, and the blocks share nothing
        found = list(pool.map(lambda block: best_rows(block_scores(block), depth), blocks))    # in the blocks' order
    return np.concatenate(found)
