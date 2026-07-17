# 10 · Production Deployment: Index Tuning, Scaling & Cost

Getting a demo working takes an afternoon. Production is where the trade-offs live: recall vs. latency vs. memory vs. money. This note covers the knobs that actually matter.

## HNSW parameter tuning

HNSW (see [note 03](03-similarity-search-and-indexing.md)) has three parameters that control the speed/accuracy/memory triangle. The names below are pgvector's; Chroma, Pinecone (pod-based), Weaviate, and Milvus expose the same concepts.

### Build-time parameters (require reindexing to change)

| Parameter | What it controls | Effect of increasing |
|---|---|---|
| `m` | Number of graph connections per node (default 16) | ↑ recall, ↑ memory (roughly linear), ↑ build time |
| `ef_construction` | Candidate list size while building (default 64) | ↑ index quality/recall, ↑ build time; no query-time cost |

### Query-time parameter (change any time)

| Parameter | What it controls | Effect of increasing |
|---|---|---|
| `ef_search` | Candidate list size during a query (default 40) | ↑ recall, ↑ latency — **this is your main dial** |

```sql
-- pgvector: tune per session or per query
SET hnsw.ef_search = 100;
SELECT id FROM documents ORDER BY embedding <=> $1 LIMIT 10;
```

![ef_search trade-off](images/ef-search-tradeoff.png)

### Tuning methodology (don't guess)

1. Build a ground-truth set: for ~100 representative queries, compute **exact** top-k via brute force.
2. Measure ANN recall@k and p95 latency at the default settings.
3. Raise `ef_search` until recall meets your target (e.g., ≥ 0.95); check latency is still acceptable.
4. Only if recall plateaus below target: rebuild with higher `m` / `ef_construction`.
5. Re-run this whenever the corpus grows ~10× — optimal settings drift with scale.

**Memory estimate (HNSW, rough):** `vectors × dimensions × 4 bytes` for the raw floats, plus graph overhead ≈ `vectors × m × 2 × ~10 bytes`. 1M × 1536-dim vectors ≈ ~6 GB raw + ~0.3 GB graph — plan RAM accordingly, because HNSW performs best fully memory-resident.

## Scaling strategies

**Vertical first.** A single beefy node with enough RAM for the index is dramatically simpler than a distributed system, and handles tens of millions of vectors fine (pgvector, Chroma, single-node Milvus).

When vertical runs out:

- **Read replicas** — vector search is read-heavy; replicas scale QPS without touching the write path (natural fit for pgvector).
- **Partitioning / namespaces** — split by tenant, time, or category so each query touches a fraction of the corpus (Pinecone namespaces, Postgres partitions, Milvus partitions).
- **Dimensionality reduction** — modern embedding models (e.g., OpenAI text-embedding-3) support shortening vectors (Matryoshka embeddings): 1536 → 512 dims cuts memory ~3× for a small recall cost.
- **Quantization** — store compressed vectors (scalar/product/binary quantization) to shrink memory 4–32×; usually paired with a reranking pass over full-precision vectors.
- **Managed / distributed** — when operating all of the above stops being worth your team's time, that's the actual argument for Pinecone or Zilliz/Milvus clusters.

## Cost analysis: think in infrastructure, not sticker prices

The pattern that matters (numbers change; the shape doesn't):

| Option | Cost shape | Hidden costs |
|---|---|---|
| **Chroma (self-hosted)** | One VM sized to fit index in RAM | Your ops time; no HA out of the box |
| **pgvector (managed PG)** | RDS/Cloud SQL instance you likely *already run*, upsized for RAM | Marginal — often the cheapest real-world option |
| **Pinecone (serverless)** | Pay per GB stored + per read/write unit | Costs scale with query volume; painless at low volume, watch it at high QPS |
| **Milvus (self-hosted cluster)** | Several nodes + etcd + object storage | Highest ops complexity; cheapest at very large scale |

Two rules from doing the math:

1. **Embedding costs usually dwarf database costs at ingestion time** — re-embedding a large corpus (e.g., after changing chunking) can cost more than months of database hosting. Cache embeddings; version your chunking.
2. **Compare at *your* scale, not the vendor's example scale.** Serverless looks free at 100k vectors and can look very different at 50M vectors with high QPS. Model: storage GB + monthly reads + monthly writes.

## Decision framework: 9 scenarios

My consolidated recommendations across everything in this repo:

| # | Scenario | Choice | Why |
|---|---|---|---|
| 1 | Local prototype / hackathon RAG | **Chroma** | Zero setup, embedded mode, LangChain-native |
| 2 | Startup MVP already on Postgres | **pgvector** | No new infra; vectors join your app data |
| 3 | Enterprise app, compliance, existing RDS/Aurora | **pgvector** | Inherits Postgres security, backups, IAM |
| 4 | SaaS needing zero-ops autoscaling | **Pinecone** | Serverless; no capacity planning |
| 5 | Exact-term-heavy domain (legal, code, e-comm) | **pgvector or Weaviate + hybrid** | Native keyword + vector fusion ([note 09](09-hybrid-search.md)) |
| 6 | 100M–1B+ vectors, dedicated infra team | **Milvus** | Built for horizontal scale, GPU support |
| 7 | Research / algorithm benchmarking | **Faiss** | Direct access to state-of-the-art ANN algorithms |
| 8 | Multi-tenant B2B (per-customer isolation) | **Pinecone namespaces or PG schemas/RLS** | Cheap logical isolation per tenant |
| 9 | Strict data residency / air-gapped | **pgvector, Milvus, or Weaviate self-hosted** | Anything but managed-only (rules out Pinecone) |

The meta-rule: **prototype on Chroma, deploy on pgvector, graduate to Pinecone/Milvus when measurements — not vibes — say you've outgrown Postgres.**

## Production checklist

- [ ] Recall@k measured against brute-force ground truth (not assumed)
- [ ] `ef_search` tuned to hit recall target at acceptable p95 latency
- [ ] Index fits in RAM (or quantization plan in place)
- [ ] Hybrid search evaluated if queries contain exact terms
- [ ] Chunking validated by reading actual chunks + recall measurement
- [ ] Embedding model + chunking strategy versioned (re-embedding is expensive)
- [ ] Metadata filters indexed; filtered-search recall spot-checked
- [ ] Cost modeled at 10× current scale

---

**← Back to [README](README.md)**
