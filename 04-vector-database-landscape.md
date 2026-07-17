# 04 · The Vector Database Landscape

The five databases I studied in depth: **Pinecone, Milvus, Chroma, Weaviate, and Faiss**. Each occupies a different point on the managed ↔ self-hosted and library ↔ full-database spectrum.

## Profiles

### Pinecone
- **What it is:** fully managed, cloud-only vector database (SaaS).
- **Strengths:** zero-ops deployment, real-time indexing and querying at scale, simple API, strong consistency focus.
- **Watch out for:** no self-hosting — you're committed to their cloud and pricing.

### Milvus
- **What it is:** open-source, built for large-scale, high-performance workloads.
- **Strengths:** supports both CPU and GPU execution, highly customizable, rich SDKs across many languages, deploys locally, self-hosted cloud, or on-prem.
- **Watch out for:** the most operationally complex of the five — it's a distributed system you have to run.

### Chroma
- **What it is:** open-source, AI-native embedding database; the fastest path from zero to working prototype.
- **Strengths:** developer-friendly, stores embeddings *plus* their metadata and documents together, free, easy Python integration, great fit for LangChain/RAG prototyping.
- **Watch out for:** Python-centric SDK story; fewer heavy-duty scaling features than Milvus/Pinecone.

### Weaviate
- **What it is:** open-source vector search engine with GraphQL and REST APIs.
- **Strengths:** modular architecture, built-in semantic/hybrid search features, automatic classification, knowledge-graph capabilities, wide SDK coverage (Python, Java, JS, .NET).
- **Watch out for:** more concepts to learn up front (schema, modules) than Chroma.

### Faiss (Facebook AI Similarity Search)
- **What it is:** not a database — a **library** of highly optimized similarity-search algorithms from Meta AI. Operates mainly in memory.
- **Strengths:** state-of-the-art ANN algorithm implementations, extremely fast, ideal for research and for embedding search *inside* your own system.
- **Watch out for:** no server, no REST API, no persistence layer, no metadata filtering — you build all of that yourself.

## Side-by-side comparison

### Deployment options

| Database | Local | Cloud | On-premises |
|---|---|---|---|
| Pinecone | ❌ | ✅ (managed) | ❌ |
| Milvus | ✅ | ✅ (self-hosted) | ✅ |
| Chroma | ✅ | ✅ (self-hosted) | ✅ |
| Weaviate | ✅ | ✅ (self-hosted) | ✅ |
| Faiss | ✅ | ❌ | ✅ |

### Integration & APIs

| Database | Language SDKs | REST | gRPC |
|---|---|---|---|
| Pinecone | Python, Node.js, Go, Rust | ✅ | ✅ |
| Milvus | Python, Java, Go, C++, Node.js | ✅ | ✅ |
| Chroma | Python (primary) | ✅ | ❌ |
| Weaviate | Python, Java, JavaScript, .NET | ✅ | ✅ |
| Faiss | C++, Python | ❌ | ❌ (it's a library) |

### Ecosystem & cost

| Database | Open source | Free tier | Pay-as-you-go | Enterprise plans |
|---|---|---|---|---|
| Pinecone | ❌ | ✅ | ✅ | ✅ |
| Milvus | ✅ | ✅ (OSS) | via Zilliz Cloud | via Zilliz Cloud |
| Chroma | ✅ | ✅ (OSS) | — | — |
| Weaviate | ✅ | ✅ | ✅ (cloud) | ✅ |
| Faiss | ✅ | ✅ (OSS) | — | — |

## "Which one should I use?" — a decision framework

The honest answer: **it depends on what you're trying to accomplish.** The dimensions that actually drive the decision:

1. **Project requirements** — scalability targets, latency/performance needs, data types (text vs. image vs. multimodal).
2. **Ease of use & integration** — developer experience, docs quality, community support, existing framework integrations (LangChain, LlamaIndex).
3. **Feature set** — hybrid search, metadata filtering, multi-tenancy, customization depth.
4. **Cost & infrastructure** — budget, and whether you *want* to run infrastructure at all.
5. **Security & compliance** — data residency, encryption, GDPR/HIPAA requirements.
6. **Vendor stability & support** — reputation, funding, support SLAs.

### Heuristics I landed on

| If you need... | Reach for |
|---|---|
| Fastest prototype / local RAG dev | **Chroma** |
| Managed, low-latency production service with no ops burden | **Pinecone** |
| Massive scale, self-hosted, full control | **Milvus** |
| Hybrid semantic + keyword search, knowledge-graph flavor | **Weaviate** |
| Raw ANN performance embedded in your own system / research | **Faiss** |
| You already run Postgres and have moderate scale | **pgvector** — often the pragmatic enterprise answer (full deep dive in [note 07](07-pgvector-for-production.md)) |

For nine concrete scenario-based recommendations (startup MVP, multi-tenant SaaS, air-gapped deployment, etc.), see the decision framework in [note 10](10-production-deployment.md).

![Decision flow](images/decision-flow.png)

### Recommended selection process

1. **Shortlist** 2–3 candidates against the criteria above.
2. **Prototype** the same workload on each — real data, real queries.
3. **Benchmark** latency, recall, and cost at your projected scale.
4. **Check community signals** — issue response times, release cadence, production war stories.

---

**Next:** [05 · RAG & LLM Integration →](05-rag-and-llm-integration.md)
