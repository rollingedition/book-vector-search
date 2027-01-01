"""PostgreSQL with pgvector, for one example at a time: a throwaway server, the collection's first 30,000 papers in a table,
an HNSW index on their vectors, and the two searches that the chapter compares, one exact and one through the index. The
servers are the two PostgreSQL versions that pixeltable-pgserver packages with pgvector, run from their programs directly.
Each listens on a socket inside a folder that is removed when the example ends.

The scope is rows 0 to 29,999 (chapter 9's data note). Every value that goes into SQL is a bound parameter.
"""
import csv
import io
import os
import pwd
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pg8000.dbapi

from lib import store

if TYPE_CHECKING:
    import pixeltable_pgserver  # noqa: F401    # never loaded: it names the dependency for tools that read imports

ROWS = 30_000                                            # the rows in scope: 0 to 29,999
# The package's programs are all this book needs, so it is found and never loaded. Loading it asks for a private runtime
# folder, which it refuses wherever it can't see that root owns /tmp, as inside a user namespace.
PACKAGE = Path(find_spec("pixeltable_pgserver").origin).parent
BINS = {16: PACKAGE / "pginstall" / "bin", 18: PACKAGE / "pginstall18" / "bin"}     # PostgreSQL's major version: programs
# Run as root, the server would refuse to start, and the Python API would try a chown the namespace can't do. So the
# programs run as an ordinary user inside a user namespace: no network, and nothing outside the folder is written.
# initdb looks its user's name up, so the user is one that this machine has: the first that isn't root.
USER = next(user for user in pwd.getpwall() if user.pw_uid)
AS_USER = (["unshare", "--user", f"--map-user={USER.pw_uid}", f"--map-group={USER.pw_gid}"]
           if os.geteuid() == 0 else [])
MODES = ("off", "strict_order", "relaxed_order")          # pgvector's hnsw.iterative_scan settings


def _run(*command):
    done = subprocess.run([*AS_USER, *map(str, command)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def _stop(programs, data):
    # Best effort: a server that never started has nothing to stop, and the folder is removed either way.
    subprocess.run([*AS_USER, str(programs / "pg_ctl"), "-D", str(data), "-w", "-m", "fast", "stop"],
                   capture_output=True, text=True)


@contextmanager
def server(version=16):
    """A PostgreSQL server for one example, of major version 16 or 18. Yields a connection in autocommit mode. When the block
    ends, whether it returns or raises, the server stops and its folder is removed.

    Three of its options are for a throwaway server only. Never copy them into a service: `trust` lets anyone who reaches
    the socket in without a password, `fsync=off` can lose or corrupt the data in a crash, and `autovacuum=off` leaves dead
    rows in place. Autovacuum is off so that nothing cleans or analyses the table between two lines of an example."""
    programs = BINS[version]
    folder = Path(tempfile.mkdtemp(prefix="pg"))
    data = folder / "data"
    try:
        # trust: no password. Safe only because this server is reached through a socket in its own temporary folder.
        _run(programs / "initdb", "-D", data, "-U", "postgres", "-A", "trust", "-E", "UTF8", "--locale=C", "-N")
        # fsync=off and autovacuum=off: only for data that is deleted when the example ends.
        options = (f"-k {folder} -c listen_addresses='' -c fsync=off -c autovacuum=off -c shared_buffers=256MB "
                   "-c dynamic_shared_memory_type=mmap")
        try:
            _run(programs / "pg_ctl", "-D", data, "-w", "-l", folder / "log", "-o", options, "start")
            conn = pg8000.dbapi.connect(user="postgres", unix_sock=str(folder / ".s.PGSQL.5432"), database="postgres")
            conn.autocommit = True
            try:
                conn.cursor().execute("CREATE EXTENSION vector")
                yield conn
            finally:
                conn.close()
        finally:
            _stop(programs, data)
    finally:
        shutil.rmtree(folder)


def title_queries(count):
    """The first `count` title queries whose own paper is in rows 0 to 29,999, in query order: (queries, own_rows)."""
    q = store.load_queries()
    chosen = np.flatnonzero(q["title_rows"] < ROWS)[:count]
    return q["titles"][chosen], q["title_rows"][chosen]


def load_rows(conn, vectors, rows, table="papers"):
    """Create `table` and load these rows of the collection in one COPY: row_id, id, title, "group", withdrawn and the vector.
    Each vector is written as whole numbers, which pgvector reads back exactly."""
    papers = store.load_papers()
    conn.cursor().execute(f"DROP TABLE IF EXISTS {table}")
    conn.cursor().execute(f'CREATE TABLE {table} (row_id integer NOT NULL, id text NOT NULL, title text NOT NULL, '
                          '"group" text NOT NULL, withdrawn boolean NOT NULL, emb vector(384) NOT NULL)')
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    for row in rows:
        vector = "[" + ",".join(str(int(x)) for x in vectors[row]) + "]"
        writer.writerow([int(row), papers.id.iloc[row], papers.title.iloc[row], papers.group.iloc[row],
                         bool(papers.withdrawn.iloc[row]), vector])
    buffer.seek(0)
    conn.cursor().execute(f"COPY {table} FROM STDIN WITH (FORMAT csv)", stream=buffer)


def build_hnsw(conn, table="papers", name="papers_emb_hnsw", where=""):
    """An HNSW index on the vectors for inner product, with pgvector's default M and ef_construction written out. `where`,
    when given, is a condition written in the example's own code, and makes a partial index over the rows that meet it. The
    build gets 1 GB of maintenance memory and one parallel worker beside the leader: 2 threads at most."""
    cur = conn.cursor()
    cur.execute("SET maintenance_work_mem = '1GB'")
    cur.execute("SET max_parallel_maintenance_workers = 1")
    cur.execute(f"CREATE INDEX {name} ON {table} USING hnsw (emb vector_ip_ops) "
                f"WITH (m = 16, ef_construction = 64) {where}")


def vector_text(query):
    """A query vector as pgvector's text form, bound as a parameter: `[x,y,...]`."""
    return "[" + ",".join(repr(float(x)) for x in query) + "]"


@contextmanager
def settings(conn, **values):
    """A transaction in which these settings hold, as `SET LOCAL` makes them: they end with the transaction, so the next
    query on this connection doesn't inherit them. A double underscore stands for the dot: hnsw__ef_search."""
    cur = conn.cursor()
    cur.execute("BEGIN")
    try:
        for name, value in values.items():
            cur.execute("SELECT set_config(%s, %s, true)", (name.replace("__", "."), str(value)))    # true: SET LOCAL
        yield cur
        cur.execute("COMMIT")
    except BaseException:
        cur.execute("ROLLBACK")
        raise


def exact_search(conn, query, k=10, field=None, table="papers"):
    """The k papers nearest to `query` by inner product, ties to the lower row_id: the same order as the book's exact search.
    Index scans are off for the transaction, so no vector index can answer, whatever the version of PostgreSQL. The tie-break
    alone doesn't ensure that: from PostgreSQL 17 a query with one can use the index. `field`, when given, keeps only papers
    in that group. Ascending `<#>` is nearest first: pgvector's operator is the negative inner product."""
    where, params = ("", ()) if field is None else ('WHERE "group" = %s', (field,))
    with settings(conn, enable_indexscan="off") as cur:
        cur.execute(f"SELECT row_id FROM {table} {where} ORDER BY emb <#> %s::vector, row_id LIMIT %s",
                    (*params, vector_text(query), k))
        return np.array([row[0] for row in cur.fetchall()], dtype=np.int64)


def search(conn, query, k=10, mode="off", field=None, table="papers", width=40):
    """The k papers that the planner's own plan returns for `query`, nearest first and ties to the lower row_id. With an HNSW
    index in place that plan normally walks it, so the answer is approximate. The inner query takes the k papers from the
    index, and the outer one sorts those k: `+ 0` keeps the planner from trusting an order that relaxed_order doesn't keep.

    `mode` is pgvector's hnsw.iterative_scan (off, strict_order or relaxed_order) and `width` its hnsw.ef_search. Both hold
    for this query only. `field`, when given, keeps only papers in that group. The index applies it after its scan, so with
    `mode` off the list can be short, and it comes back short."""
    assert mode in MODES, mode
    where, params = ("", ()) if field is None else ('WHERE "group" = %s', (field,))
    with settings(conn, hnsw__iterative_scan=mode, hnsw__ef_search=width) as cur:
        cur.execute(f"SELECT row_id FROM (SELECT row_id, emb <#> %s::vector AS distance FROM {table} {where} "
                    "ORDER BY distance LIMIT %s) AS nearest ORDER BY distance + 0, row_id",
                    (vector_text(query), *params, k))
        return np.array([row[0] for row in cur.fetchall()], dtype=np.int64)


def search_padded(conn, queries, k=10, mode="off", field=None, table="papers", width=40):
    """search() for every query, as an int array (m, k). A short list is padded with -1, a slot that is a miss."""
    rows = np.full((len(queries), k), -1, dtype=np.int64)
    for i, query in enumerate(queries):
        found = search(conn, query, k, mode, field, table, width)
        rows[i, :len(found)] = found
    return rows


def vacuum(conn, table="papers"):
    """VACUUM the table, and say whether it cleaned the indexes too: True when it did, False when it passed them by because
    too few rows were dead. PostgreSQL reports which in the messages of VACUUM (VERBOSE)."""
    conn.notices.clear()
    conn.cursor().execute(f"VACUUM (VERBOSE) {table}")
    report = " ".join(notice.get(b"M", b"").decode() for notice in conn.notices)
    assert "index scan" in report, report
    return "index scan needed" in report


def paper_line(papers, row):
    """A paper as the book prints it: `id [group] title`, from the papers table (a DataFrame) at this row."""
    return f"{papers.id.iloc[row]} [{papers.group.iloc[row]}] {papers.title.iloc[row]}"


def plan_nodes(conn, sql, params=()):
    """The node names of the plan PostgreSQL picks for a query, from the top down, with "Filter" after a node that filters.
    Costs and row counts are left out: the names are what the example prints."""
    cur = conn.cursor()
    cur.execute("EXPLAIN (FORMAT JSON) " + sql, params)
    names = []

    def walk(node):
        names.append(node["Node Type"])
        if "Filter" in node:
            names.append("Filter")
        for child in node.get("Plans", []):
            walk(child)

    walk(cur.fetchone()[0][0]["Plan"])
    return names


def estimated_cost(conn, sql, params=()):
    """The planner's estimate of the whole cost of the plan it picks for a query, in the planner's own units, not in time."""
    cur = conn.cursor()
    cur.execute("EXPLAIN (FORMAT JSON) " + sql, params)
    return cur.fetchone()[0][0]["Plan"]["Total Cost"]


def estimated_rows(conn, sql, params=()):
    """The planner's estimate of how many rows the scan under the top node returns for a query. Before ANALYZE the estimate
    is a default guess, not a count."""
    cur = conn.cursor()
    cur.execute("EXPLAIN (FORMAT JSON) " + sql, params)
    return cur.fetchone()[0][0]["Plan"]["Plans"][0]["Plan Rows"]


def draw_plans(lanes):
    """The plans as two lanes of boxes, one box per node, read left to right from the top of the plan down. `lanes` is a list
    of (label, names): the label says which query, the names are plan_nodes' output. The figure draws only what it's given."""
    from matplotlib.patches import FancyBboxPatch
    from lib.figures import ACCENT, INK, MUTED, new_figure, save
    # Fixed sizes in axes units: a box's width, the distance from one box to the next, and a box's height.
    box, step, height = 0.22, 0.25, 0.36
    fig, ax = new_figure(height=2.6)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(lanes))
    for lane, (label, names) in enumerate(reversed(lanes)):
        y = lane + 0.3
        ax.text(0.0, y + 0.3, label, color=MUTED, fontsize=10, va="bottom")
        for i, name in enumerate(names):
            x = i * step
            ax.add_patch(FancyBboxPatch((x, y - height / 2), box, height, boxstyle="round,pad=0,rounding_size=0.02",
                                        fc="none", ec=ACCENT if i == 0 else MUTED, lw=1.0))
            ax.text(x + box / 2, y, name, color=INK, fontsize=10, ha="center", va="center")
            if i:
                ax.annotate("", xy=(x - 0.01, y), xytext=(x - step + box + 0.01, y),
                            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0))
    save(fig, "two-plans")
