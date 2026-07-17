# 01 · Vector Database Fundamentals

## What is a vector database?

A vector database stores data as **vectors** — arrays of floating-point numbers — in a high-dimensional space, and is purpose-built to answer one question extremely fast:

> *"Which stored items are most similar to this query?"*

Instead of matching exact values (`WHERE title = 'invoice'`), a vector database matches **meaning**. A query for *"kitten"* will surface documents about *"cats"* even though the strings share no characters, because their vector representations sit close together in the embedding space.

Two ideas make this work:

1. **Dimensionality** — each item is represented as a point in an n-dimensional space (commonly 384–3072 dimensions for text embeddings). Each dimension captures some learned feature of the data.
2. **Similarity search** — retrieval is a geometric problem: find the nearest neighbors of the query vector under a distance metric (cosine, Euclidean, dot product — covered in [note 03](03-similarity-search-and-indexing.md)).

## A quick intuition: vectors

A vector has a **magnitude** and a **direction**. Think of a hiking map: "Campsite 2 is 3.4 miles northeast of Campsite 1" is a vector — the direction (northeast) and the magnitude (3.4 miles) fully describe the relationship between two points.

Embedding models do the same thing for *concepts*: they place every piece of data at a coordinate, so relationships between items become measurable distances and angles.

![Embedding space](images/embedding-space.png)

*Similar meaning → nearby vectors: a query for "kitty" lands inside the animal cluster despite sharing no characters with "cat".*

## Why do vector databases exist?

**The vast majority of real-world data is unstructured** — emails, PDFs, support tickets, images, audio, video, logs. Estimates commonly put it at 80% or more of all enterprise data.

Traditional relational databases were never designed for this:

| Aspect | Relational DB (RDBMS) | Vector DB |
|---|---|---|
| Data model | Structured rows & columns | High-dimensional vectors + metadata |
| Schema | Defined up front; changes are disruptive | Schema-less / flexible |
| Query style | Exact matching & joins via SQL | Similarity / nearest-neighbor search |
| Unstructured data | Poor fit (BLOBs at best; not searchable by meaning) | The core use case |
| Guarantees | ACID transactions | Typically eventual consistency, optimized for read-heavy search |
| Indexing | B-trees, hash indexes on column values | ANN indexes (HNSW, IVF, LSH) on vector geometry |

### Where RDBMS hits its limits

- **Scalability of complex search** — fuzzy, cross-field, "find things like this" queries over large tables get slow and awkward in SQL.
- **Schema rigidity** — evolving the schema for constantly changing unstructured content is painful.
- **No notion of semantics** — `LIKE '%cat%'` will never find "kitten." Full-text search helps with keywords, but not with meaning.

> **My take as a data engineer:** this isn't "vector DBs replace Postgres." In real architectures they're complementary — the RDBMS remains the system of record for structured entities, while the vector store indexes the unstructured content *about* those entities. (Postgres itself can even play both roles via `pgvector`.)

## What a vector database gives you

- **Uniform representation** — text, images, and audio all become the same thing: a numeric vector. One storage and query model for every modality.
- **Similarity search as a first-class operation** — "top-k nearest neighbors" is the native query, not a bolted-on feature.
- **Efficient high-dimensional retrieval** — specialized indexes make search sub-linear, so you can query millions of vectors in milliseconds.
- **ML-native** — embeddings come straight from machine learning models, so the database plugs directly into AI pipelines (search, RAG, recommendations).
- **Real-time UX** — fast enough for interactive recommendations, live semantic search, and chatbot retrieval.

## Canonical use cases

1. **Image retrieval & visual similarity search** — e-commerce "find similar products" from a photo.
2. **Recommendation systems** — a streaming service embeds listening history and recommends nearest-neighbor songs.
3. **Natural language processing** — customer-support AI retrieves the most relevant knowledge-base entry for a user's question before answering.
4. **Fraud detection** — embed behavioral patterns; anomalous behavior shows up as vectors far from a user's normal cluster.
5. **Bioinformatics** — compare gene-expression profiles across patient samples by vector similarity.

---

**Next:** [02 · Embeddings & Vectorization →](02-embeddings-and-vectorization.md)
