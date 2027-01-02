"""Embed a typed question with the pinned bge-small-en-v1.5 model, offline, the way the collection's vectors were made.

The model's files are fixed by revision and checked by SHA-256 when the runtime is built (examples/models.toml). This
module reads them from the local cache only, so a missing file is an error, not a silent download.
"""
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, Truncation

REPO = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"    # the full commit, as models.toml records it
PREFIX = "Represent this sentence for searching relevant passages: "   # the query prefix this model expects
SCALE = 2000     # the collection's vectors have length 2,000 and whole-number values, so a question's must too
_cache = {}


def _load():
    if not _cache:
        # local_files_only: a pinned file that isn't in the cache raises here, instead of being fetched.
        tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REVISION, local_files_only=True))
        tok.truncation = Truncation(max_length=256)    # the limit the shipped vectors were made with; the model takes 512
        model = hf_hub_download(REPO, "onnx/model.onnx", revision=REVISION, local_files_only=True)
        _cache["tok"] = tok.compile()      # a Tokenizer holds the settings; only its compiled form encodes
        _cache["sess"] = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return _cache["tok"], _cache["sess"]


def embed_question(text):
    """The question's vector: float32, length 2,000, whole numbers, as the collection's vectors are."""
    tok, sess = _load()
    enc = tok.encode(PREFIX + text)
    names = {i.name for i in sess.get_inputs()}
    feeds = {"input_ids": np.array([enc.ids], dtype=np.int64),
             "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
             "token_type_ids": np.array([enc.type_ids], dtype=np.int64)}
    feeds = {k: v for k, v in feeds.items() if k in names}     # only the inputs this export declares
    hidden = sess.run(None, feeds)[0]
    v = hidden[0, 0].astype(np.float32)    # the first token's state is the sentence vector, as at indexing time
    v = v / np.linalg.norm(v)
    return np.rint(v * SCALE).astype(np.float32)
