"""The cluster index: k-means centres, each paper filed under its nearest centre, and the work a search does on them.

A search reads the centres, then the papers in the nearest few lists. The book counts that work itself (probe_work),
because faiss's own counter leaves out the centres and the papers a filter rejects.
"""
import faiss
import faiss.contrib.ivf_tools    # noqa: F401  add_preassigned, which files papers under given centres
import numpy as np

ROUNDS = 15


def kmeans(vectors, k, rounds=ROUNDS):
    """The book's k-means: k centres for the vectors, as float32 (k, 384). Several seconds at 100,000 papers.

    Each round files every paper under its highest-scoring centre, ties to the first centre (argmax does that). Then
    each centre moves to the mean of its papers: summed in float64, rescaled to length 2,000 and rounded to whole
    numbers. A centre with no papers keeps its value. The starting centres are rounded random rows, from seed 0.

    The sums are kept up to date rather than rebuilt: after the first round, only the papers that changed centre are
    added and taken away. Why: a rebuilt round adds up all the vectors again, though after the first few rounds only a
    small share of papers change centre, so the update does the same work in less time. It gives the same centres,
    because the vectors are whole numbers, so every float64 sum is exact in any order. clusters-by-hand sums the
    members afresh each round and asserts the same centres on all 100,000 papers; test_core checks it on small data."""
    rng = np.random.default_rng(0)
    centres = np.rint(vectors[rng.choice(len(vectors), k, replace=False)]).astype(np.float32)
    sums, prev = None, None
    for _ in range(rounds):
        assigned = assign(vectors, centres)
        counts = np.bincount(assigned, minlength=k)
        if prev is None:
            # The first round is the only one where every paper is new, so it sums them all, grouped by centre.
            sums = np.zeros((k, vectors.shape[1]), dtype=np.float64)
            nz = np.flatnonzero(counts)
            order = np.argsort(assigned, kind="stable")
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[nz]
            sums[nz] = np.add.reduceat(vectors[order].astype(np.float64), starts, axis=0)
        else:
            moved = np.flatnonzero(assigned != prev)
            if moved.size:
                rows = vectors[moved].astype(np.float64)
                np.add.at(sums, prev[moved], -rows)     # leave the old centre
                np.add.at(sums, assigned[moved], rows)         # join the new one
        prev = assigned
        nz = np.flatnonzero(counts)
        means = sums[nz] / counts[nz, None]
        means = means / np.linalg.norm(means, axis=1, keepdims=True) * 2000
        centres = centres.copy()
        centres[nz] = np.rint(means)
    return centres


def assign(vectors, centres):
    """Each paper's centre: the one with the highest dot product, ties to the first centre. int64, one per paper."""
    return (vectors @ centres.T).argmax(1)


def faiss_ivf(vectors, centres, assigned):
    """faiss's IVF index with these centres, each paper in the list `assigned` gives it.

    The index searches its centres through a quantizer it doesn't own, so the quantizer is kept alive with the index:
    the index only holds a pointer, and would fail if the quantizer were freed first."""
    quantizer = faiss.IndexFlatIP(centres.shape[1])
    quantizer.add(centres)
    # The metric is named, as in every faiss constructor in this book: faiss defaults to squared distance.
    index = faiss.IndexIVFFlat(quantizer, centres.shape[1], len(centres), faiss.METRIC_INNER_PRODUCT)
    index.is_trained = True                  # the centres are the training, so nothing is learned here
    faiss.contrib.ivf_tools.add_preassigned(index, vectors, assigned.astype(np.int64))
    index.referenced_objects = [quantizer]     # faiss's own keep-alive list, read before the index is freed
    return index


def inverted_lists(assigned, k):
    """The inverted file: a list of k arrays, the row numbers filed under each centre, in row order."""
    order = np.argsort(assigned, kind="stable")
    counts = np.bincount(assigned, minlength=k)
    return np.split(order, np.cumsum(counts)[:-1])


def ivf_search(queries, vectors, centres, lists, nprobe):
    """The probing search by hand: (rows, scores, work), rows and scores (m, 10), best first, ties to the lower row.

    For each query: score every centre and keep the nprobe best (ties to the first centre); gather the papers in
    those lists; score them with the full vectors; keep the ten best by score, then row. `work` is what probe_work
    counts: every centre plus every paper in the probed lists, rejected ones included. A query whose lists hold
    fewer than ten papers leaves the rest as row -1 and score -inf, a short list's gaps."""
    m = len(queries)
    rows = np.full((m, 10), -1, dtype=np.int64)
    scores = np.full((m, 10), -np.inf, dtype=np.float32)
    work = np.zeros(m, dtype=np.int64)
    probed = np.argsort(-(queries @ centres.T), 1, kind="stable")[:, :nprobe]
    for i in range(m):
        cand = np.concatenate([lists[c] for c in probed[i]])
        s = vectors[cand] @ queries[i]
        keep = np.lexsort((cand, -s))[:10]           # best score first; the lower row wins a tie
        rows[i, :len(keep)] = cand[keep]
        scores[i, :len(keep)] = s[keep]
        work[i] = len(centres) + len(cand)
    return rows, scores, work


def probe_work(queries, centres, sizes, nprobe):
    """The work per query, in vectors compared: every centre, plus every paper in the nprobe lists nearest the query.

    The lists are counted whole, including any paper a filter would reject, since the search reads them anyway.
    `sizes` is how many papers each list holds, np.bincount of assign's output. Ties between centres go to the first."""
    cs = queries @ centres.T
    top = np.argsort(-cs, 1, kind="stable")[:, :nprobe]     # stable: the lower centre number wins a tie
    return len(centres) + sizes[top].sum(1)
