"""Keeping an index true as papers arrive, change and leave: usearch's graph, which can delete, its search, its turnover,
and the figure of recall and work over the turnovers.

usearch keys each paper by the number it's given, here its row, so a result needs no mapping back to the paper. A delete
frees the key and leaves the vector and its links in their slot; the next paper added takes that slot over. The graph is
built on one thread: two build threads give a different graph on each run (one-graph-or-many).
"""
import numpy as np
from usearch.index import Index

from lib.exact import returned_scores, score_recall
from lib.figures import ACCENT, MUTED, new_figure
from lib.filters import selector_batch
from lib.graph import faiss_hnsw
from lib.ivf import assign, faiss_ivf, kmeans, probe_work

MAX_PAPERS = 50_000     # usearch is used at this many papers or fewer, in this book


def usearch_build(vectors, rows):
    """usearch's graph over vectors[rows], each paper keyed by its row number, built on one thread. The metric is inner
    product, named here as in every constructor. Costly: several seconds at 20,000 papers."""
    assert len(rows) <= MAX_PAPERS, len(rows)
    index = Index(ndim=vectors.shape[1], metric="ip", dtype="f32",
                  connectivity=16, expansion_add=128, expansion_search=64)
    index.add(np.asarray(rows, dtype=np.uint64), vectors[rows], threads=1, log=False)
    return index


def usearch_search(index, queries, width):
    """The ten rows usearch returns for each query at one search width, best first, with -1 where it returns fewer, and
    the work per query: the distances it computed. Keys are row numbers, so these rows are the papers themselves."""
    index.expansion_search = width
    found = index.search(queries, 10, threads=1)
    rows = np.full((len(queries), 10), -1, dtype=np.int64)
    if len(queries) == 1:                            # one query returns a single result, not a batch
        rows[0, :len(found.keys)] = found.keys
        return rows, found.computed_distances
    for i, count in enumerate(found.counts):
        rows[i, :count] = found.keys[i, :count]
    return rows, found.computed_distances / len(queries)


def turnover(index, vectors, leaving, arriving):
    """One turnover: the papers in `leaving` are deleted, then those in `arriving` are added under their own row numbers.
    Each arrival takes a slot that a delete has just freed: its vector is written over the old one and its own links are
    formed again. With as many arriving as leaving, no removed paper is left in the graph afterwards."""
    index.remove(np.asarray(leaving, dtype=np.uint64))
    index.add(np.asarray(arriving, dtype=np.uint64), vectors[arriving], threads=1, log=False)
    return index


def ivf_rows(ivf, queries, centres, sizes, nprobe, rows_of):
    """The rows a cluster index returns for each query at one nprobe, -1 where it returns fewer, and the work per query:
    the centres and every paper in the probed lists, the rejected ones included. `rows_of` maps the index's ids to
    rows: the identity where the ids are the rows, and the kept rows where the index was built on a subset."""
    ivf.nprobe = nprobe
    _, ids = ivf.search(queries, 10)
    rows = np.where(ids >= 0, rows_of[np.maximum(ids, 0)], -1)
    return rows, probe_work(queries, centres, sizes, nprobe).mean()


def sweep(run, settings, queries, vectors, tenth, gone):
    """Recall at ten and work per query at each setting, as {setting: (recall, work)}. run(setting) gives (rows, work).
    Also how many papers in `gone` the index returned over all the settings: a deleted paper must never come back."""
    points, returned_gone = {}, 0
    for setting in settings:
        rows, work = run(setting)
        points[setting] = (score_recall(returned_scores(queries, vectors, rows), tenth, 10).mean(), work)
        returned_gone += int(np.isin(rows, gone).sum())
    return points, returned_gone


def graph_points(index, widths, *asked):
    """sweep() for usearch's graph at each search width. `asked` is what sweep takes after its settings: the queries, the
    vectors, each query's true tenth score and the papers that have gone."""
    return sweep(lambda width: usearch_search(index, asked[0], width), widths, *asked)


def cluster_points(ivf, centres, nprobes, rows_of, *asked):
    """sweep() for clusters at each nprobe, with the lists at the sizes they have now. `asked` is as in graph_points."""
    sizes = list_sizes(ivf)
    return sweep(lambda nprobe: ivf_rows(ivf, asked[0], centres, sizes, nprobe, rows_of), nprobes, *asked)


def cluster_index(vectors, rows, k):
    """Clusters over the papers in `rows`: k centres learned from them, each paper filed under its nearest. The faiss
    index numbers its papers by position in `rows`, so a caller maps its ids back through rows. Returns the index and
    the centres."""
    centres = kmeans(vectors[rows], k)
    return faiss_ivf(vectors[rows], centres, assign(vectors[rows], centres)), centres


def list_sizes(ivf):
    """How many papers each list holds now, read from the index itself, so a delete shows as it leaves the lists."""
    return np.array([ivf.invlists.list_size(i) for i in range(ivf.nlist)])


def nearest_point(points, recall):
    """The setting whose recall is nearest the given one, from points {setting: (recall, work)}: (setting, recall, work).
    Two indexes are compared this way when neither has a setting with exactly the other's recall."""
    setting = min(points, key=lambda s: abs(points[s][0] - recall))
    return (setting,) + tuple(points[setting])


def faiss_graph_remove(vectors):
    """Asks faiss's graph to drop one paper and says what it did: 'refused' (its graph cannot drop a node, at any size, so
    a small graph shows it) or 'removed'."""
    try:
        faiss_hnsw(vectors[:100], 16, 80).remove_ids(selector_batch([0]))
        return "removed"
    except RuntimeError:
        return "refused"


def report(label, point):
    """Print one point's recall and work."""
    print(f"{label}_recall_titles: {point[0]:.3f}")
    print(f"{label}_work: {point[1]:,.0f}")


def beside(label, fresh, changed):
    """Print a fresh build's point (recall, work), then the changed index's setting with the nearest recall, from
    {setting: (recall, work)}: its recall and work, and its work over the fresh build's."""
    setting, recall, work = nearest_point(changed, fresh[0])
    print(f"{label}_fresh_recall_titles: {fresh[0]:.3f}")
    print(f"{label}_fresh_work: {fresh[1]:,.0f}")
    print(f"{label}_setting: {setting}")
    print(f"{label}_recall_titles: {recall:.3f}")
    print(f"{label}_work: {work:,.0f}")
    print(f"{label}_work_ratio: {work / fresh[1]:.1f}")


def draw_churn(turns, recall, work, fresh_recall, fresh_work):
    """Two panels over the turnovers: the churned graph's recall and work, with a dashed line for a fresh build of the
    same papers at the same width. The caller saves it, so the figure's name is in the example."""
    fig, (top, bottom) = new_figure(rows=2, height=4.2)
    top.plot(turns, recall, color=ACCENT, marker="o", label="churned graph")
    top.axhline(fresh_recall, color=MUTED, linestyle="--", label="fresh build")
    top.set_ylabel("recall at ten, titles")
    top.legend(loc="lower left")
    bottom.plot(turns, work, color=ACCENT, marker="o", label="churned graph")
    bottom.axhline(fresh_work, color=MUTED, linestyle="--", label="fresh build")
    bottom.legend(loc="upper left")
    bottom.set_ylabel("work per query")
    bottom.set_xlabel("quarter-turnovers since the first build")
    bottom.set_xticks(turns)
    return fig
