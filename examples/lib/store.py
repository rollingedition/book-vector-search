"""Load the collection: 100,000 papers, their vectors and the two query sets. Every example reads the data through here,
so the files are read the same way everywhere, and a row number means the same paper in every chapter.

Row 0 is paper 0 in papers.parquet and vector 0 in the vectors. The data folder is found from this file, so no path
is printed or written into an example's output.
"""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent.parent / "data" / "arxiv-papers"
N = 100_000        # papers in the collection
DIM = 384          # numbers in each vector
SHARDS = 5         # vectors-1.npz to vectors-5.npz, 20,000 rows each, in row order


def load_papers():
    """The collection's table: one row per paper, in row order, with the columns papers.parquet gives (id, title,
    primary, group, categories, license, submitted, updated, nver, withdrawn). Returned as a pandas DataFrame."""
    return pq.read_table(DATA / "papers.parquet").to_pandas()


def load_vectors():
    """All 100,000 vectors, float32, shape (100000, 384). Row i is paper i. The shipped values are whole numbers, so
    float32 holds every dot product exactly."""
    parts = [np.load(DATA / f"vectors-{i}.npz")["vectors"] for i in range(1, SHARDS + 1)]
    X = np.concatenate(parts).astype(np.float32)
    assert X.shape == (N, DIM), X.shape    # a short or renamed shard fails here, not later as a wrong recall
    return X


def load_queries():
    """The two query sets, always named. Returns a dict with:
    - "titles": 2,000 paper titles from the collection, float32 (2000, 384). Each one's own paper is in the collection.
    - "title_rows": the row of each title's own paper, int64 (2000,).
    - "abstracts": 2,000 later papers, none in the collection, float32 (2000, 384).
    """
    q = np.load(DATA / "queries.npz", allow_pickle=False)
    return {
        "titles": q["titles"].astype(np.float32),
        "title_rows": q["title_rows"].astype(np.int64),
        "abstracts": q["abstracts"].astype(np.float32),
    }


def tune_judge(n):
    """The even and the odd indexes below n: (tuning, judging). A choice is made on the first and reported on the
    second, so no setting is picked with the numbers it's judged by."""
    idx = np.arange(n)
    return idx[0::2], idx[1::2]
