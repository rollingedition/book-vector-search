"""Tests for the PostgreSQL helpers: the server's folder is removed even when the example fails, exact SQL returns the NumPy
order on both packaged versions with an index in place, and a search's settings end with it. The tables hold 2,000 rows, so
the tests run in seconds.

Run from examples/: `python -m pytest lib/tests`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the examples folder, so `lib` imports
import lib  # noqa: E402,F401  threads and seeds first, as every example does
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from lib import postgres as pg  # noqa: E402
from lib import store  # noqa: E402
from lib.exact import exact_top  # noqa: E402


def test_server_folder_is_removed_when_the_block_raises(monkeypatch):
    made = []
    real_mkdtemp = pg.tempfile.mkdtemp

    def record(*args, **kwargs):
        folder = real_mkdtemp(*args, **kwargs)
        made.append(Path(folder))
        return folder

    monkeypatch.setattr(pg.tempfile, "mkdtemp", record)
    with pytest.raises(RuntimeError):
        with pg.server():
            raise RuntimeError("the example fails inside the block")
    assert made and not made[0].exists()


@pytest.mark.parametrize("version", sorted(pg.BINS))
def test_exact_search_gives_the_numpy_order_beside_an_index(version):
    vectors = store.load_vectors()
    queries, _ = pg.title_queries(10)
    truth, _ = exact_top(queries, vectors[:2000], k=10)
    with pg.server(version) as conn:
        pg.load_rows(conn, vectors, range(2000))
        pg.build_hnsw(conn)
        got = np.array([pg.exact_search(conn, query, k=10) for query in queries])
        cur = conn.cursor()
        cur.execute("SHOW enable_indexscan")
        assert cur.fetchone()[0] == "on"                # the setting ended with the transaction
    assert (got == truth).all()


def test_search_leaves_no_setting_behind_and_sorts_its_ten():
    vectors = store.load_vectors()
    queries, _ = pg.title_queries(10)
    with pg.server() as conn:
        pg.load_rows(conn, vectors, range(2000))
        pg.build_hnsw(conn)
        found = pg.search_padded(conn, queries, mode="relaxed_order", field="math", width=100)
        cur = conn.cursor()
        cur.execute("SHOW hnsw.iterative_scan")
        assert cur.fetchone()[0] == "off"
        cur.execute("SHOW hnsw.ef_search")
        assert cur.fetchone()[0] == "40"
    for query, rows in zip(queries, found):
        rows = rows[rows >= 0]
        scores = vectors[rows].astype(np.int64) @ query.astype(np.int64)
        assert rows.tolist() == rows[np.lexsort((rows, -scores))].tolist()
