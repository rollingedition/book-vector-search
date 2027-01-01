"""Chapter 10's shared code: the tuning rule, the paired bootstrap interval, the gate's clauses, and the measures that
the decision table and the gate both use. It changes no other module; the designs come from the modules that build them.

Every design is measured the same way: recall at ten is `filters.recall_at_ten` over exact search's truth, and titles
found is `exact.titles_found`. A difference is always new minus old, so a positive number is a gain.
"""
import hashlib

import faiss
import numpy as np

from lib import binary, codes, exact, figures, filters, graph, ivf

TARGET = 0.97                       # recall on the tuning half of both query sets, the bar every choice must reach
RESAMPLES = 10_000                  # bootstrap draws, as chapter 2 does
MARGIN = {"recall_titles": 0.005, "titles_found": 0.01, "recall_abstracts": 0.005}    # written before the run
PICKED = {"nprobe_316": 32, "nprobe_1265": 64, "search_width": 96, "sq8_depth": 20, "rabitq_depth": 100,
          "nprobe_codes": 32}
KNOB = {"clusters_316": "nprobe_316", "clusters_1265": "nprobe_1265", "graph": "search_width",
        "sq8": "sq8_depth", "rabitq": "rabitq_depth", "sq8_in_lists": "nprobe_codes"}
SWEEPS = {"clusters_316": (16, 24, 32), "clusters_1265": (36, 48, 64), "graph": (64, 96),
          "sq8": (20, 50), "rabitq": (20, 50, 100, 200), "sq8_in_lists": (16, 24, 32, 48)}
# The codes' sweeps start at 20, twice the page: ten rescored candidates are the same ten papers in another order.


def smallest_setting(sweep, target=TARGET):
    """The smallest setting whose recall reaches the target on both query sets' tuning halves, or None.

    `sweep` is a list of (setting, recall on titles, recall on abstracts), in increasing order of setting, each recall
    a per-query array over the tuning half. A mean a float hair under the target still reaches it."""
    assert [row[0] for row in sweep] == sorted(row[0] for row in sweep), "the sweep must run in order"
    for setting, on_titles, on_abstracts in sweep:
        if np.mean(on_titles) >= target - 1e-9 and np.mean(on_abstracts) >= target - 1e-9:
            return setting
    return None


def truth_scores(queries, vectors, allowed=None):
    """Exact search's tenth-and-better scores for each query: the truth every recall is judged against."""
    return exact.exact_top(queries, vectors, allowed=allowed)[1]


def recall(rows, vectors, queries, truth, passes=None):
    """Recall at ten per query for a design's rows, over the truth; passes is how many papers the filter lets through."""
    passes = len(vectors) if passes is None else passes
    return filters.recall_at_ten(vectors, queries, rows, truth, passes)[0]


def sweep_rows(name, built, queries, vectors, settings):
    """A design's rows at each setting: {setting: rows}. For the codes the candidates are scanned once, at the largest
    depth, and each smaller depth is its prefix, rescored: the same rows as a search at that depth."""
    if name not in ("sq8", "rabitq"):
        return {s: search(name, built, queries, vectors, setting=s) for s in settings}
    if name == "sq8":
        lo, span, one_byte = built
        candidates = codes.sq8_candidates(queries, one_byte, lo, span, max(settings))
    else:
        candidates = built.search(queries, max(settings))[1]
    scored = codes.rescore_depths(queries, vectors, candidates, settings)
    return {depth: scored[depth][0][:, :10] for depth in settings}


def tune_table(name, built, vectors, sets, tune, truth, settings):
    """(setting, recall on the tuning titles, recall on the tuning abstracts) for each setting, on the tuning half only.
    `sets` maps each query set's name to all its queries, and `truth` maps the same names to the tuning half's scores."""
    rows = {n: sweep_rows(name, built, q[tune], vectors, settings) for n, q in sets.items()}
    return [(s, recall(rows["titles"][s], vectors, sets["titles"][tune], truth["titles"]),
             recall(rows["abstracts"][s], vectors, sets["abstracts"][tune], truth["abstracts"])) for s in settings]


def clauses(rows, vectors, sets, own, truth):
    """The gate's three clauses for one design on a half, one value per question: recall on titles, titles found (True
    or False for each title) and recall on abstracts. `rows` maps each set's name to the design's rows for it."""
    return {"recall_titles": recall(rows["titles"], vectors, sets["titles"], truth["titles"]),
            "titles_found": exact.titles_found(rows["titles"], own),
            "recall_abstracts": recall(rows["abstracts"], vectors, sets["abstracts"], truth["abstracts"])}


def paired_interval(old, new, resamples=RESAMPLES, seed=0):
    """The mean of new minus old over the questions, and its bootstrap 95% interval: (mean, low, high).

    The questions are drawn with replacement, the same draws for any two arrays of the same length, so two changes
    measured on the same questions are compared on the same resamples."""
    diff = np.asarray(new, dtype=np.float64) - np.asarray(old, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    low, high = np.percentile(diff[draws].mean(1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def signed(value):
    """A number with its sign, to four decimals: +0.0130, -0.0090. Four, because a bound can lie that close to its margin."""
    return f"{value:+.4f}"


def fmt(interval):
    """An interval as the chapter prints it: the mean, then the bounds in brackets."""
    mean, low, high = interval
    return f"{signed(mean)} [{signed(low)}, {signed(high)}]"


def verdict(intervals, margins=MARGIN):
    """Whether a change passes: every clause's interval stays above minus its margin. Returns (passes, failed clauses)."""
    failed = sorted(name for name in margins if not intervals[name][1] > -margins[name])
    return not failed, failed


def found_changes(old_found, new_found):
    """Titles lost and titles gained between two per-query found arrays: (lost, gained), both counts."""
    old_found, new_found = np.asarray(old_found, bool), np.asarray(new_found, bool)
    return int((old_found & ~new_found).sum()), int((new_found & ~old_found).sum())


WORDS = {"recall_titles": "recall, titles", "titles_found": "titles found", "recall_abstracts": "recall, abstracts"}


def gate_figure(changes, old="the old design"):
    """One panel per change from `old`, which the axis names: each clause's interval as a bar, its mean as a dot, and its margin as a dashed line at minus
    the margin. A clause passes when its bar stays to the right of its dashed line. All panels share one horizontal
    scale, so that the same change reads the same way in each."""
    fig, axes = figures.new_figure(rows=len(changes), height=2.4 * len(changes), sharex=True)
    spans = [(low, high) for _, clauses in changes for _, low, high in clauses.values()]
    left, right = min(low for low, _ in spans) - 0.004, max(high for _, high in spans) + 0.004
    for ax, (title, clauses) in zip(np.atleast_1d(axes), changes):
        names = list(MARGIN)
        ax.set_xlim(left, right)
        for y, name in enumerate(names):
            mean, low, high = clauses[name]
            ax.plot([low, high], [y, y], color=figures.INK, linewidth=2.2, linestyle="-", zorder=2)
            ax.scatter(mean, y, color=figures.ACCENT, s=30, zorder=3)
            ax.plot([-MARGIN[name]] * 2, [y - 0.4, y + 0.4], color=figures.INK, linestyle="--", linewidth=1.2, zorder=1)
        ax.set_yticks(range(len(names)), [f"{WORDS[name]}, margin {MARGIN[name]}" for name in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
    np.atleast_1d(axes)[-1].set_xlabel(f"change from {old}, judging half (dashed line: minus the margin)", fontsize=8)
    return fig


# The designs at the settings the tuning picked. Each name is the decision table's row.
SETTING = {"clusters_316": PICKED["nprobe_316"], "clusters_1265": PICKED["nprobe_1265"],
           "graph": PICKED["search_width"], "sq8": PICKED["sq8_depth"], "rabitq": PICKED["rabitq_depth"],
           "sq8_in_lists": PICKED["nprobe_codes"]}
DESIGNS = ("exact", "clusters_316", "clusters_1265", "graph", "sq8", "rabitq", "sq8_in_lists")
FULL_BYTES = 384 * 4                # one full vector: 384 float32 numbers


def codes_in_lists(vectors, centres):
    """One-byte codes inside clusters: faiss's IndexIVFScalarQuantizer over the given centres. Only the range that the
    codes are cut with is learned here. Each code is the paper's own (by_residual False), not its offset from a centre."""
    quantizer = faiss.IndexFlatIP(centres.shape[1])
    quantizer.add(centres)
    index = faiss.IndexIVFScalarQuantizer(quantizer, centres.shape[1], len(centres), faiss.ScalarQuantizer.QT_8bit,
                                          faiss.METRIC_INNER_PRODUCT, False)
    index.train(vectors)                     # the quantizer already holds its centres, so k-means doesn't run
    index.add(vectors)
    index.referenced_objects = [quantizer]   # the index holds only a pointer to it
    return index


def build_designs(vectors, names=DESIGNS):
    """The named designs, each built once: the clusters with 316 and 1,265 lists, the graph (M 16, efConstruction 80),
    one-byte codes with their range, RaBitQ codes, and one-byte codes inside the 316 lists. Exact search has nothing to
    build."""
    built = {"exact": None}
    if "clusters_316" in names or "sq8_in_lists" in names:
        built["clusters_316"] = filters.cluster_index(vectors, 316)
    if "clusters_1265" in names:
        built["clusters_1265"] = filters.cluster_index(vectors, 1265)
    if "graph" in names:
        built["graph"] = graph.faiss_hnsw(vectors, 16, 80)
    if "sq8" in names:
        lo, span = codes.sq8_range(vectors)
        built["sq8"] = (lo, span, codes.sq8_encode(vectors, lo, span))
    if "rabitq" in names:
        built["rabitq"] = binary.faiss_rabitq(vectors)
    if "sq8_in_lists" in names:
        centres, sizes, _ = built["clusters_316"]
        built["sq8_in_lists"] = (centres, sizes, codes_in_lists(vectors, centres))
    return built


def search(name, built, queries, vectors, mask=None, setting=None):
    """Each design's ten best rows per query at its setting: the picked one unless `setting` names another (the gate
    compares settings the tuning did not pick). A mask (boolean over the papers) lets only the papers it marks be
    returned, and the selector for it is kept alive for the search. Short lists keep -1 in a missing slot."""
    setting = SETTING.get(name) if setting is None else setting      # exact search has no setting
    selector = None if mask is None else filters.selector_bitmap(mask)
    if name == "exact":
        return exact.exact_top(queries, vectors, allowed=None if mask is None else np.flatnonzero(mask))[0]
    if name.startswith("clusters"):
        index = built[2]
        if mask is None:
            index.nprobe = setting
            return index.search(queries, 10)[1]
        return filters.clusters_search(index, queries, setting, selector)
    if name == "graph":
        if mask is None:
            return graph.faiss_rows(built, queries, setting)
        return filters.graph_search(built, queries, setting, selector)[0]
    if name == "sq8":
        lo, span, one_byte = built
        if mask is None:
            candidates = codes.sq8_candidates(queries, one_byte, lo, span, setting)
        else:
            candidates = sq8_under(queries, one_byte, lo, span, setting, mask)
        return codes.rerank(queries, vectors, candidates)[0][:, :10]
    if name == "sq8_in_lists":                                      # the setting is nprobe; the depth is the codes' own
        params = faiss.SearchParametersIVF(nprobe=setting, sel=selector)
        candidates = built[2].search(queries, PICKED["sq8_depth"], params=params)[1]
        return keep_missing(queries, vectors, candidates)
    params = None if mask is None else faiss.SearchParameters(sel=selector)
    candidates = built.search(queries, setting, params=params)[1]       # the codes' candidates, then rescored
    return codes.rerank(queries, vectors, candidates)[0][:, :10]


def keep_missing(queries, vectors, candidates):
    """Rescore candidates that may hold -1 in a missing slot, and keep the ten best: a -1 scores below every paper, so it
    stays last and is still -1 in a short answer."""
    scores = np.einsum("qd,qkd->qk", queries, vectors[np.maximum(candidates, 0)])
    scores[candidates < 0] = -np.inf
    order = np.lexsort((candidates, -scores), axis=1)[:, :10]
    return np.take_along_axis(candidates, order, axis=1)


def work(name, built, queries):
    """The comparisons per query: the clusters' centres and every paper or code in the probed lists (probe_work), the graph's
    count from faiss (one mean for the batch), or every code scanned for the codes. Rescored vectors are reported apart."""
    if name.startswith("clusters") or name == "sq8_in_lists":
        centres, sizes, _ = built
        return ivf.probe_work(queries, centres, sizes, SETTING[name])
    if name == "graph":
        faiss.cvar.hnsw_stats.reset()
        graph.faiss_rows(built, queries, SETTING[name])
        return np.full(len(queries), faiss.cvar.hnsw_stats.ndis / len(queries))
    return np.full(len(queries), 100_000)


def graph_arrays_bytes(index):
    """The links of a faiss graph in memory: the neighbour ids, their offsets and the level of each paper, as faiss
    stores them. These are the graph's own bytes; its vectors are counted apart."""
    return sum(faiss.vector_to_array(part).nbytes for part in (index.hnsw.neighbors, index.hnsw.offsets, index.hnsw.levels))


def index_bytes(name, built, vectors):
    """The bytes each design holds in memory besides the full vectors: row numbers and centres for the clusters (an
    int64 row per paper), the graph's links, the codes and their range for the codes, and the RaBitQ codes and centre.
    Exact search holds none. Counted the same way for every design, as the decision table prints them."""
    n = len(vectors)
    if name == "exact":
        return 0
    if name.startswith("clusters"):
        return built[0].nbytes + n * 8
    if name == "graph":
        return graph_arrays_bytes(built)
    if name == "sq8":
        lo, span, one_byte = built
        return one_byte.nbytes + lo.nbytes + span.nbytes
    if name == "sq8_in_lists":
        return built[0].nbytes + n * (8 + built[2].code_size) + 2 * FULL_BYTES      # centres, row numbers, codes, range
    return n * built.sa_code_size() + FULL_BYTES


def papers_no_way_in(index):
    """Papers no search can reach: those not reached from the entry point along the base layer's links, by a
    breadth-first walk over the whole array at once. A paper's base links are the first 2M ids from its offset."""
    hnsw = index.hnsw
    n = index.ntotal
    width = faiss.vector_to_array(hnsw.cum_nneighbor_per_level)[1]
    offsets = faiss.vector_to_array(hnsw.offsets)[:n].astype(np.int64)
    neighbours = faiss.vector_to_array(hnsw.neighbors)
    cols = neighbours[offsets[:, None] + np.arange(width)].astype(np.int64)
    rows = np.repeat(np.arange(n), width)
    cols = cols.ravel()
    keep = cols >= 0
    rows, cols = rows[keep], cols[keep]
    reached = np.zeros(n, dtype=bool)
    reached[hnsw.entry_point] = True
    while True:
        new = cols[reached[rows] & ~reached[cols]]
        if new.size == 0:
            break
        reached[new] = True
    return int(n - reached.sum())


def digest(index):
    """The first 10 hex digits of the SHA-256 of the index's serialized bytes: equal digests mean the same index."""
    return hashlib.sha256(faiss.serialize_index(index).tobytes()).hexdigest()[:10]


def sq8_under(queries, one_byte, lo, span, depth, mask):
    """SQ8 under a filter, by the hand version: one-byte estimated scores, a paper the filter rejects scored -inf so it is
    never a candidate, and the depth best rows kept. Blocks of 250 queries, as exact.py does."""
    decoded = codes.sq8_decode(one_byte, lo, span)
    out = []
    for start in range(0, len(queries), 250):
        scores = queries[start:start + 250] @ decoded.T
        scores[:, ~mask] = -np.inf
        out.append(codes.best_rows(scores, depth))
    return np.concatenate(out)
