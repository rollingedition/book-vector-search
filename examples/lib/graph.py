"""The graph index: a walk over links between papers, built and searched by hand for chapter 4, and faiss's HNSW graph.

A search walks the graph from an entry paper, always toward the query, keeping the best papers it has reached. The hand
version is for 5,000 papers, and the tests check it on small data. faiss_hnsw builds the graph that the other chapters
search. A score is a dot product: the higher the score, the nearer the paper.
"""
import heapq
import math

import faiss
import numpy as np

from lib.exact import score_recall
from lib.ivf import probe_work


def search_layer(vectors, query, entries, ef, links):
    """One walk over one layer of links, from the entry papers. It keeps the ef best papers it reaches.

    Returns (kept, compared): kept is (score, paper) pairs, best first, ties by the lower paper; compared is how many
    dot products the walk took, which is the work. Each step opens the best paper not yet opened and scores the links
    it hasn't seen. The walk stops when the list is full and the best paper still to open scores below the worst paper
    kept. Opening it could still lead to something better: that is what the walk gives up."""
    seen = set(entries)
    scores = [float(vectors[p] @ query) for p in entries]
    compared = len(entries)
    to_open = [(-s, p) for s, p in zip(scores, entries)]    # heap: the best paper to open comes first
    kept = [(s, p) for s, p in zip(scores, entries)]        # heap: the worst paper kept comes first
    heapq.heapify(to_open)
    heapq.heapify(kept)
    while to_open:
        negative, paper = heapq.heappop(to_open)
        if len(kept) >= ef and -negative < kept[0][0]:
            break
        new = [p for p in links[paper] if p not in seen]
        if not new:
            continue
        seen.update(new)
        compared += len(new)
        for p, s in zip(new, (vectors[new] @ query).tolist()):
            if len(kept) < ef or s > kept[0][0]:
                heapq.heappush(to_open, (-s, p))
                heapq.heappush(kept, (s, p))
                if len(kept) > ef:
                    heapq.heappop(kept)
    return sorted(kept, key=lambda sp: (-sp[0], sp[1])), compared


def select(vectors, scored, M, rule=True):
    """The papers a new paper links to, out of its candidates. `scored` is (score with the new paper, paper) pairs.

    With the neighbour rule, a candidate is kept only if it scores higher with the new paper than with every neighbour
    kept before it. A candidate that lies in the same direction as one already kept is closer to that one than to the
    new paper, so it adds little reach and is left out. Without the rule, the M best candidates are kept. At most M."""
    kept = []
    for score, paper in sorted(scored, key=lambda sp: (-sp[0], sp[1])):
        if not rule or all(float(vectors[paper] @ vectors[r]) < score for r in kept):
            kept.append(paper)
            if len(kept) == M:
                break
    return kept


def build_hnsw(vectors, M=16, efc=80, seed=0, rule=True):
    """An HNSW graph built by hand. Returns (layers, entry): layers[0] is the bottom layer and holds every paper, each
    layers[l] is a dict from paper to its links on that layer, and entry is the paper on the top layer.

    Each paper draws its top layer at random, from seed. Papers enter at the top and walk down; on each layer from
    their own down to the bottom they take links to the best candidates their walk found, and the links are two-way.
    A paper with too many links keeps the best of them again, with the neighbour rule when rule is on: 2M on the
    bottom layer and M above it. M and efc are the book's own choice."""
    rng = np.random.default_rng(seed)
    levels = np.floor(-np.log(rng.uniform(size=len(vectors))) * (1 / math.log(M))).astype(int)
    layers = [{} for _ in range(levels.max() + 1)]
    entry, top = 0, int(levels[0])
    for l in range(top + 1):
        layers[l][0] = []
    for paper in range(1, len(vectors)):
        query, level = vectors[paper], int(levels[paper])
        entries = [entry]
        for l in range(top, level, -1):                  # above its own top layer: one best paper per layer
            found, _ = search_layer(vectors, query, entries, 1, layers[l])
            entries = [found[0][1]]
        for l in range(min(level, top), -1, -1):         # from its own top layer to the bottom
            found, _ = search_layer(vectors, query, entries, efc, layers[l])
            cap = 2 * M if l == 0 else M
            layers[l][paper] = select(vectors, found, M, rule)
            for other in layers[l][paper]:
                layers[l][other].append(paper)           # two-way: the other paper links back
                if len(layers[l][other]) > cap:
                    scored = [(float(vectors[other] @ vectors[p]), p) for p in layers[l][other]]
                    layers[l][other] = select(vectors, scored, cap, rule)
            entries = [p for _, p in found]
        for l in range(min(level, top) + 1, level + 1):  # layers above the old top hold this paper alone
            layers[l][paper] = []
        if level > top:
            entry, top = paper, level
    return layers, entry


def search_hnsw(vectors, layers, entry, query, ef, k=10):
    """A search through a graph from build_hnsw: one best paper on each layer above the bottom, then a walk of width
    ef on the bottom layer. Returns (papers, compared): the k best papers, best first, and the dot products taken."""
    entries, compared = [entry], 0
    for links in reversed(layers[1:]):                   # from the top layer down to layer 1
        found, n = search_layer(vectors, query, entries, 1, links)
        entries, compared = [found[0][1]], compared + n
    found, n = search_layer(vectors, query, entries, ef, layers[0])
    return [p for _, p in found[:k]], compared + n


def search_layer_all(vectors, queries, entry, ef, links, k=10):
    """search_layer for each query, from one entry paper on one layer. Returns (found, work): the k best papers of each
    query, as an array, and the dot products taken in all."""
    found, work = [], 0
    for query in queries:
        kept, compared = search_layer(vectors, query, [entry], ef, links)
        found.append([paper for _, paper in kept[:k]])
        work += compared
    return np.array(found), work


def search_hnsw_all(vectors, queries, layers, entry, ef, k=10):
    """search_hnsw for each query. Returns (found, work), as search_layer_all does."""
    found, work = [], 0
    for query in queries:
        papers, compared = search_hnsw(vectors, layers, entry, query, ef, k)
        found.append(papers)
        work += compared
    return np.array(found), work


def faiss_hnsw(vectors, M, efc):
    """An HNSW graph over the vectors: M links kept per paper, efc candidates considered while each one is added.
    Built in one call. Costs 12 to 23 s at 100,000 papers.

    The metric is inner product. faiss's constructor defaults to squared distance, which ranks the same vectors in
    another order, so the metric is named here. efConstruction is set on the graph, since the constructor
    takes only M."""
    index = faiss.IndexHNSWFlat(vectors.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = efc
    index.add(vectors)
    return index


def faiss_rows(index, queries, width):
    """The ten rows faiss's graph returns for each query at one search width, best first."""
    index.hnsw.efSearch = width
    return index.search(queries, 10)[1]


def faiss_point(index, queries, tenth, width):
    """Recall at ten and the work per query of faiss's graph at one search width. Work is the comparisons faiss counts,
    so the recall is over the scores faiss returns: each is a dot product, exact in float32."""
    index.hnsw.efSearch = width
    faiss.cvar.hnsw_stats.reset()                    # faiss counts every query-to-paper comparison a search makes
    scores, _ = index.search(queries, 10)
    return score_recall(scores, tenth, 10).mean(), faiss.cvar.hnsw_stats.ndis / len(queries)


def ivf_point(ivf, centres, sizes, queries, tenth, nprobe):
    """Recall at ten and the work per query of the clusters at one nprobe, with the centres and the rejected papers
    counted by probe_work, since faiss's own count leaves them out."""
    ivf.nprobe = nprobe
    scores, _ = ivf.search(queries, 10)
    return score_recall(scores, tenth, 10).mean(), probe_work(queries, centres, sizes, nprobe).mean()
