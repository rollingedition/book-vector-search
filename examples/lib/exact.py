"""Exact search, the ground truth every index is measured against: the top ten papers by dot product, ties by row.

Exact is the reference, so it's computed in plain NumPy and each rule is stated where it's used.
"""
import numpy as np

BATCH = 250   # queries per block: 250 x 100,000 float32 scores is 100 MB, where all 2,000 would be 800 MB


def exact_top(queries, vectors, k=10, allowed=None):
    """The k best papers for each query, best first: (rows, scores), rows int64 and scores float32, shape (m, k).

    Score is the dot product. The order is fixed: higher score first, then the lower row on a tie. `allowed`
    is a sorted array of the rows a filter lets through, or None for all. A query with fewer than k papers through
    gets row -1 and score -inf in the slots it can't fill: that list is short, and its missing slots are misses."""
    ids = np.arange(len(vectors), dtype=np.int64) if allowed is None else np.asarray(allowed, dtype=np.int64)
    sub = vectors if allowed is None else vectors[ids]
    m = len(queries)
    rows = np.full((m, k), -1, dtype=np.int64)
    scores = np.full((m, k), -np.inf, dtype=np.float32)
    for start in range(0, m, BATCH):
        S = queries[start:start + BATCH] @ sub.T     # exact in float32: whole numbers, each partial sum under 2^24
        for i in range(S.shape[0]):
            row_scores = S[i]
            n = row_scores.shape[0]
            if n == 0:
                continue
            kk = min(k, n)
            # The k-th best score is the cut. Every paper at or above it is a candidate, ties included, so the
            # tie order below is decided over all of them and not by whichever tied paper argpartition kept.
            cut = np.partition(row_scores, n - kk)[n - kk]
            cand = np.flatnonzero(row_scores >= cut)
            order = np.lexsort((ids[cand], -row_scores[cand]))[:kk]
            pick = cand[order]
            rows[start + i, :kk] = ids[pick]
            scores[start + i, :kk] = row_scores[pick]
    return rows, scores


def score_recall(scores, tenth, denominator):
    """Recall per query: how many of the returned papers score at least the exact tenth score, over the denominator.

    A tie at the tenth place is a hit, so an index is never charged for a tie it couldn't break. The
    denominator is min(10, the papers the filter lets through): one number, or one per query. A -inf slot is a
    short list's gap, and always a miss: it's tested by itself, because `tenth` is -inf too when a filter lets fewer
    than ten papers through."""
    scores = np.asarray(scores)
    hits = ((scores >= np.asarray(tenth)[:, None]) & np.isfinite(scores)).sum(1)
    return hits / np.asarray(denominator, dtype=np.float64)


def titles_found(rows, own):
    """For each title query, whether its own paper is among the rows returned: a boolean array. Its sum is the number
    the book reports as titles found, out of 2,000."""
    return (np.asarray(rows) == np.asarray(own)[:, None]).any(1)


def returned_scores(queries, vectors, rows):
    """The dot product of each query with each paper in its returned list, float32, shape (m, k), whatever measure the
    index used to find them. A -1 slot is a missing paper and scores -inf, as in exact_top. Scoring every index's lists
    this way gives each one the same yardstick as the truth."""
    rows = np.asarray(rows)
    safe = np.where(rows >= 0, rows, 0)
    scores = np.einsum("qd,qkd->qk", np.asarray(queries, dtype=np.float32), np.asarray(vectors, dtype=np.float32)[safe])
    return np.where(rows >= 0, scores, -np.inf).astype(np.float32)
