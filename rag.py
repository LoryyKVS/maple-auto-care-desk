# rag.py -- block 4: RAG over the shop's own policy files. chunk -> embed -> save index; search -> top chunks.
import json, os
import numpy as np
import config
from config import EMBED_MODEL, DOC_PREFIX, QUERY_PREFIX, DOCS_DIR, INDEX_PATH, TOP_K, MIN_SIM


def chunk_docs(text, source):
    """Split one document on blank lines. Each chunk keeps an id like cancellation.txt#0 for citations."""
    chunks = []
    for i, block in enumerate(text.split("\n\n")):
        block = block.strip()
        if len(block) >= 20:
            chunks.append({"id": f"{source}#{i}", "source": source, "text": block})
    return chunks


def embed(texts, prefix):
    """Unit-length vectors from the local embedding model (dot product = cosine)."""
    resp = config.client.embeddings.create(model=EMBED_MODEL, input=[prefix + t for t in texts])
    vectors = np.array([d.embedding for d in resp.data])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_index():
    chunks = []
    for fname in sorted(os.listdir(DOCS_DIR)):
        if fname.endswith(".txt"):
            with open(os.path.join(DOCS_DIR, fname), encoding="utf-8") as f:
                chunks.extend(chunk_docs(f.read(), fname))
    vectors = embed([c["text"] for c in chunks], DOC_PREFIX)
    for c, v in zip(chunks, vectors):
        c["embedding"] = v.tolist()
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    print(f"Indexed {len(chunks)} chunks from {len({c['source'] for c in chunks})} files -> {INDEX_PATH}")
    print(f"Vector size: {len(chunks[0]['embedding'])} numbers per chunk")


_CACHE = {}


def load_index():
    key = os.path.abspath(INDEX_PATH)
    if key not in _CACHE:
        with open(INDEX_PATH, encoding="utf-8") as f:
            chunks = json.load(f)
        _CACHE[key] = (chunks, np.array([c["embedding"] for c in chunks]))
    return _CACHE[key]


def search(query, top_k=TOP_K, min_sim=MIN_SIM):
    """Return [(chunk, score)] best first, dropping everything below min_sim."""
    chunks, matrix = load_index()
    q = embed([query], QUERY_PREFIX)[0]
    scores = matrix @ q
    order = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in order if scores[i] >= min_sim]


if __name__ == "__main__":
    build_index()
