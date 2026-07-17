# 09 · Hybrid Search: BM25 + Vectors

Pure vector search has a blind spot that shows up immediately in production: it's mediocre at **exact terms**. Ask a vector-only system for "error `E4032` in `payment_service.py`" and it may return conceptually similar text about payment errors — while missing the one document that literally contains `E4032`. Keyword search has the opposite blind spot: it nails exact terms but can't see that "car" and "automobile" are the same thing.

**Hybrid search runs both and fuses the results** — and in practice it beats either alone on most real workloads.

![Hybrid search](images/hybrid-search.png)

## The keyword side: BM25

BM25 is the ranking function behind classic search engines (Elasticsearch/Lucene). It scores a document for a query based on:

- **Term frequency (TF)** — how often the query terms appear in the document, with diminishing returns (the 10th occurrence adds less than the 2nd)
- **Inverse document frequency (IDF)** — rare terms count more ("E4032" is worth more than "the")
- **Length normalization** — long documents don't win just by containing more words

Strengths: exact matches, IDs, product codes, names, jargon, negations. Weakness: zero understanding of meaning — no synonyms, no paraphrase.

```python
from rank_bm25 import BM25Okapi

corpus = [doc.split() for doc in documents]
bm25 = BM25Okapi(corpus)
keyword_scores = bm25.get_scores("payment error E4032".split())
```

## The fusion problem

BM25 scores and cosine similarities live on incomparable scales, so you can't just add them. The standard solution is **Reciprocal Rank Fusion (RRF)**: ignore raw scores entirely and combine *ranks*:

$$\text{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)} \qquad (k = 60 \text{ by convention})$$

A document ranked #1 by both systems dominates; a document ranked #3 by one and unranked by the other still surfaces.

```python
def reciprocal_rank_fusion(result_lists: list[list[str]], k: int = 60) -> list[str]:
    """Each result_list is doc ids ordered best-first from one retriever."""
    scores: dict[str, float] = {}
    for results in result_lists:
        for rank, doc_id in enumerate(results, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

fused = reciprocal_rank_fusion([bm25_top_ids, vector_top_ids])
```

The alternative is a **weighted score blend** (`alpha * vector + (1 - alpha) * keyword` on normalized scores) — Weaviate and Pinecone expose an alpha knob for this. RRF is more robust when you don't want to tune weights.

## Hybrid search per database

| Database | Hybrid story |
|---|---|
| **pgvector** | Best-in-class for free: Postgres already has full-text search (`tsvector` / `ts_rank`). Run both queries, fuse with RRF in SQL (CTEs) or in app code. |
| **Weaviate** | Native `hybrid` query with an `alpha` parameter (0 = pure keyword, 1 = pure vector). |
| **Pinecone** | Sparse-dense vectors: store a BM25-style sparse vector alongside the dense one; single query does both. |
| **Chroma** | No native BM25 — run `rank_bm25` alongside and fuse in application code (as above). |
| **Milvus** | Native hybrid search with sparse + dense vectors and built-in RRF/weighted rankers. |

### pgvector example (one database, both retrievers)

```sql
WITH keyword AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, query) DESC) AS rank
    FROM documents, plainto_tsquery('english', 'payment error E4032') query
    WHERE tsv @@ query
    LIMIT 20
),
vector AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS rank
    FROM documents
    LIMIT 20
)
SELECT d.id, d.content,
       COALESCE(1.0 / (60 + keyword.rank), 0) +
       COALESCE(1.0 / (60 + vector.rank), 0) AS rrf_score
FROM documents d
LEFT JOIN keyword ON keyword.id = d.id
LEFT JOIN vector  ON vector.id  = d.id
WHERE keyword.id IS NOT NULL OR vector.id IS NOT NULL
ORDER BY rrf_score DESC
LIMIT 5;
```

## When hybrid is worth it

**Strong yes:** technical documentation, legal/medical text, e-commerce (SKUs, brand names), codebases, anything where users search for exact identifiers *and* concepts.

**Maybe skip:** small corpora where vector-only recall is already near-perfect, or purely conversational content with no exact-term queries.

> **Takeaway:** hybrid search is one of the cheapest accuracy wins available in RAG — no better model, no re-embedding, just a second (very cheap) retriever and a fusion step.

---

**Next:** [10 · Production Deployment →](10-production-deployment.md)
