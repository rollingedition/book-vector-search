"""Filters: the rules a paper must pass, the faiss selectors that let an index skip the rest, and the searches and
measures the filter chapter uses. A filter's share is the part of the collection it lets through.

A bitmap selector holds a pointer to its array, not a copy, so `selector_bitmap` keeps the array as an attribute: freeing
it early gives different results on each run. A batch selector copies its rows, so it needs no such care.
"""
import faiss
import numpy as np

from lib import store
from lib.exact import exact_top, returned_scores, score_recall
from lib.figures import ACCENT, INK, MUTED, new_figure
from lib.ivf import assign, faiss_ivf, kmeans

CC_BY = "http://creativecommons.org/licenses/by/4.0/"
ONE_DAY = "2026-10-05"                     # the day with 1,774 papers, the count the chapter quotes
ONE_WEEK = ("2026-10-06", "2026-10-12")    # seven days, 10,050 papers


def group_rule(group):
    """A rule: the papers in one field group, such as econ or hep-th, as they're named in the table."""
    return lambda papers: papers.group == group


def submitted_between(first, last):
    """A rule: the papers submitted on or between two ISO dates, both ends included. ISO dates sort as text."""
    def rule(papers):
        day = papers.submitted.dt.strftime("%Y-%m-%d")
        return (day >= first) & (day <= last)
    return rule


# The four filters that most examples run, in the order the chapter reports them: (name, rule on the papers table).
FILTERS = (
    ("econ", group_rule("econ")),
    ("one_day", submitted_between(ONE_DAY, ONE_DAY)),
    ("one_week", submitted_between(*ONE_WEEK)),
    ("cc_by", lambda papers: papers.license == CC_BY),
)


def filter_mask(rule):
    """The rule's verdict on every paper: a boolean array over the 100,000, True for each paper the filter lets through."""
    mask = np.asarray(rule(store.load_papers()), dtype=bool)
    assert mask.shape == (store.N,), mask.shape
    return mask


def random_filter(share, rng):
    """A filter that lets through the given share of the papers, drawn at random: a boolean array. `rng` is the caller's
    generator, so each draw follows the one before it."""
    mask = np.zeros(store.N, dtype=bool)
    mask[rng.choice(store.N, size=round(share * store.N), replace=False)] = True
    return mask


def selector_batch(rows):
    """A faiss selector that lets through exactly these rows, given as an array of row numbers."""
    ids = np.sort(np.asarray(rows, dtype=np.int64))
    return faiss.IDSelectorBatch(len(ids), faiss.swig_ptr(ids))   # copies the rows into a set of its own


def selector_bitmap(mask):
    """A faiss selector from a boolean array over all papers: one bit per paper, least significant bit first."""
    bits = np.packbits(np.asarray(mask, dtype=bool), bitorder="little")
    selector = faiss.IDSelectorBitmap(len(mask), faiss.swig_ptr(bits))
    selector.kept_bits = bits               # kept alive with the selector: faiss holds only a pointer
    return selector


def graph_search(graph, queries, width, selector=None):
    """The graph's ten best papers at one search width, among those the selector lets through: (rows, work).

    Work is faiss's count of the papers the graph scored, including those the selector then rejected, per query. A
    missing slot is row -1."""
    params = faiss.SearchParametersHNSW(efSearch=width, sel=selector)
    faiss.cvar.hnsw_stats.reset()           # faiss counts from its last reset, so reset before each count
    _, rows = graph.search(queries, 10, params=params)
    return rows, faiss.cvar.hnsw_stats.ndis / len(queries)


def graph_recall(graph, vectors, queries, allowed, width):
    """The graph at one search width under a filter, judged against exact search over the papers that pass: returns
    (recall per query, short lists, work per query)."""
    rows, work = graph_search(graph, queries, width, selector_batch(allowed))
    truth = exact_top(queries, vectors, allowed=allowed)[1]
    recall, short = recall_at_ten(vectors, queries, rows, truth, len(allowed))
    return recall, short, work


def flat_index(vectors):
    """faiss's exact index over the vectors, with inner product named. It searches only the papers a selector lets through."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def scan_under_filter(flat, vectors, queries, allowed):
    """A scan of the papers that pass, from exact_top, checked against faiss's flat index with a selector of the same
    papers: returns (recall per query, work per query). Work is the papers that pass, since each is compared once."""
    rows, scores = exact_top(queries, vectors, allowed=allowed)
    selector = selector_batch(allowed)                  # named, so it lives through the search
    flat_scores, _ = flat.search(queries, 10, params=faiss.SearchParameters(sel=selector))   # scores, then rows
    assert np.array_equal(np.sort(scores, 1), np.sort(flat_scores, 1)), "the two routes disagree on the true ten"
    return score_recall(scores, flat_scores[:, -1], min(10, len(allowed))), len(allowed)


def clusters_search(ivf, queries, nprobe, selector):
    """The clusters' ten best papers that the selector lets through, probing nprobe lists. A missing slot is row -1."""
    params = faiss.SearchParametersIVF(nprobe=nprobe, sel=selector)
    _, rows = ivf.search(queries, 10, params=params)
    return rows


def cluster_index(vectors, k):
    """The book's clusters with k lists: (centres, sizes, index). The index is faiss's IVF over these centres."""
    centres = kmeans(vectors, k)
    assigned = assign(vectors, centres)
    return centres, np.bincount(assigned, minlength=k), faiss_ivf(vectors, centres, assigned)


def recall_at_ten(vectors, queries, found, truth_scores, passes):
    """Recall at ten per query under a filter, and how many queries got a short list.

    `found` is what an index returned, `truth_scores` the exact scores over the papers that pass (the tenth is the cut),
    `passes` how many papers pass. The denominator is min(10, passes), so a list shorter than ten is judged against
    what could have filled it, and its missing slots are misses."""
    found_scores = returned_scores(queries, vectors, found)
    recall = score_recall(found_scores, truth_scores[:, -1], min(10, passes))
    short = int(((np.asarray(found) >= 0).sum(1) < min(10, passes)).sum())   # fewer papers than could have filled it
    return recall, short


def narrowest_width(graph, vectors, queries, allowed, kinds, bar):
    """The narrowest search width at which every kind of question reaches the bar under this filter, or None for a scan.

    `kinds` is a list of boolean arrays over the queries, one per kind, and each kind's mean recall must reach the bar by
    itself, so a kind that does well can't hide one that doesn't. Widths double from 32. The search for one ends, with
    None, once the graph compares as many vectors as pass the filter, because a scan of those costs no more and is exact."""
    assert all(kind.any() for kind in kinds), "a kind has no questions, so its recall can't be measured"
    width = 32
    while True:
        recall, _, work = graph_recall(graph, vectors, queries, allowed, width)
        if work >= len(allowed):
            return None
        if all(recall[kind].mean() >= bar for kind in kinds):
            return width
        width *= 2


def run_route(width, graph, flat, vectors, queries, allowed):
    """The graph at this width, or a scan where the width is None: returns (recall per query, work per query)."""
    if width is None:
        return scan_under_filter(flat, vectors, queries, allowed)
    recall, _, work = graph_recall(graph, vectors, queries, allowed, width)
    return recall, work


def interval(recall):
    """The 95% bootstrap interval of a mean recall, as text: the questions are drawn again with replacement 10,000 times,
    as chapter 2 does, and the middle 95% of the means is kept."""
    draws = np.random.default_rng(0).integers(0, len(recall), size=(10_000, len(recall)))
    low, high = np.percentile(recall[draws].mean(1), [2.5, 97.5])
    return f"{low:.3f} to {high:.3f}"


def draw_share_recall(line_shares, line_recall, points):
    """Recall at ten against the share of papers a filter lets through, on a log scale. The random filters are a dashed
    line. Each named point is (label, share, recall, questions, (dx, dy, alignment)): the last places its label, in
    points from the dot, where it was seen to touch nothing."""
    fig, ax = new_figure()
    ax.plot(line_shares, line_recall, marker="o", markersize=4, color=MUTED, linestyle="--", zorder=2)
    ax.set(xscale="log", ylim=(-0.03, 1.02), xlabel="share of the papers the filter lets through (log scale)",
           ylabel="recall at ten")
    ax.text(0.03, 0.5, "random filters,\ncomputer science titles", color=MUTED, fontsize=10, va="top")
    for label, share, recall, questions, (dx, dy, side) in points:
        ax.scatter(share, recall, s=36, color=ACCENT, zorder=3)
        ax.annotate(f"{label}, {questions} titles", (share, recall), xytext=(dx, dy), textcoords="offset points",
                    ha=side, color=INK, fontsize=10)
    return fig
