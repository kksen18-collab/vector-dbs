# 02 · Embeddings & Vectorization

## Vectors vs. embeddings — not quite the same thing

These terms get used interchangeably, but there's a useful distinction:

- A **vector** is just math: an ordered list of numbers representing a point in n-dimensional space. Vectors exist everywhere — physics, graphics, statistics.
- An **embedding** is a *specific kind* of vector: one produced by a machine learning model such that **semantic relationships in the data are preserved as geometric relationships in the space**.

> **Bottom line:** all embeddings are vectors, but not all vectors are embeddings. An embedding is a vector that *encodes meaning* — similar content produces nearby vectors.

So `[3.4, 0.0]` describing a hiking distance is a vector. `text-embedding-3-small("the cat sat on the mat")` returning 1,536 floats is an embedding.

## The core property: semantic proximity

The entire value of embeddings rests on one property:

> **Text with similar meaning produces similar vectors.**

(See the embedding-space figure in [note 01](01-vector-database-fundamentals.md).) "cat" and "kitty" land close together in the embedding space; "cat" and "quarterly revenue" land far apart. This is what lets a vector database answer meaning-based queries with pure geometry — no keyword overlap required.

Embeddings matter for three reasons:

1. **They capture semantic meaning** — synonyms, paraphrases, and related concepts cluster together.
2. **They enable similarity measures** — closeness becomes computable (cosine, Euclidean, dot product).
3. **They tame high-dimensional data** — a paragraph of arbitrary text becomes a fixed-length numeric fingerprint.

## The ingestion pipeline: document → vector store

Every vector-database application shares the same write path:

```
┌──────────┐    ┌───────────┐    ┌────────────┐    ┌────────────┐
│ Document │ →  │ Splitting │ →  │ Embedding  │ →  │ Vector DB  │
│ (raw)    │    │ (chunks)  │    │ (model)    │    │ (storage)  │
└──────────┘    └───────────┘    └────────────┘    └────────────┘
```

1. **Splitting (chunking)** — large documents are split into smaller passages. Embedding models have context limits, and retrieval works best when each stored unit is a focused, self-contained chunk.
2. **Embedding** — each chunk goes through an embedding model (e.g., OpenAI `text-embedding-3-small`, or open-source models via `sentence-transformers`) and comes back as a vector like `[-0.0054, -0.0984, ..., 0.0756]`.
3. **Storage** — the vector DB stores three things together: the **embedding vector**, the **original text chunk**, and any **metadata** (source, timestamp, tags) for filtering.

```python
# Minimal illustration of the pipeline
from openai import OpenAI

client = OpenAI()

def embed(texts: list[str]) -> list[list[float]]:
    """Turn text chunks into embedding vectors."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in response.data]

chunks = [
    "Vector databases store embeddings for similarity search.",
    "PostgreSQL is a relational database with ACID guarantees.",
]
vectors = embed(chunks)
print(len(vectors[0]))  # 1536 dimensions
```

## The query path: question → answer

Reads mirror the write path — the crucial rule is that **the query must be embedded with the same model as the documents**, so both live in the same space:

```
query ──embed──▶ query_vector ──ANN search──▶ top-k nearest chunks ──▶ results
```

1. Embed the user's query/question.
2. The index compares the query vector against stored vectors and returns the **k most similar** entries.
3. Return the original text chunks attached to those vectors.

When an LLM is attached (RAG — covered fully in [note 05](05-rag-and-llm-integration.md)), the retrieved chunks are passed to the model **along with the question**, grounding its answer in your data:

```
top-k chunks + question ──▶ LLM ──▶ grounded answer
```

## What embeddings unlock beyond search

The same "similar meaning → nearby vectors" property powers several application patterns:

- **Search** — rank stored text by relevance to a query string.
- **Recommendations** — "items related to what you just viewed" = nearest neighbors of the current item.
- **Classification** — assign a label by finding which labeled examples a new item sits closest to.
- **Clustering & anomaly detection** — dense regions are topics/segments; outliers are anomalies.

---

**Next:** [03 · Similarity Search & Indexing →](03-similarity-search-and-indexing.md)
