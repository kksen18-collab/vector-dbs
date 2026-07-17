# Vector Databases — From Fundamentals to Production

A structured knowledge base I built while studying vector databases end to end — from the math behind similarity search to production deployment: **Pinecone, Chroma, and pgvector**, hybrid search (BM25 + vectors), chunking strategies, HNSW index tuning, and LangChain (LCEL) RAG pipelines. Includes runnable Python and SQL examples throughout.

> **Background:** I'm a data engineer (Python / PostgreSQL / AWS) transitioning into AI engineering. This repo documents my learning on the storage layer that powers semantic search, RAG, and agentic AI systems.

![RAG pipeline overview](images/rag-pipeline.png)

## 📚 Contents

### Part I — Foundations

| # | Topic | What's covered |
|---|-------|----------------|
| 01 | [Vector Database Fundamentals](01-vector-database-fundamentals.md) | What vector DBs are, why they exist, and where traditional RDBMS falls short for unstructured data |
| 02 | [Embeddings & Vectorization](02-embeddings-and-vectorization.md) | Vectors vs. embeddings, the chunk → embed → store pipeline, semantic similarity |
| 03 | [Similarity Search & Indexing](03-similarity-search-and-indexing.md) | Cosine similarity, Euclidean distance, dot product (with worked math), ANN indexes: HNSW, LSH, k-d trees |
| 04 | [The Vector Database Landscape](04-vector-database-landscape.md) | Pinecone vs. Milvus vs. Chroma vs. Weaviate vs. Faiss — deployment, APIs, pricing |
| 05 | [RAG & LLM Integration](05-rag-and-llm-integration.md) | The full retrieval-augmented generation workflow with modern LangChain LCEL patterns |
| 06 | [Hands-On Lab: Chroma + OpenAI](06-hands-on-chroma-lab.md) | Build a semantic search engine and RAG pipeline, then measure latency, throughput, precision, and recall |

### Part II — Production

| # | Topic | What's covered |
|---|-------|----------------|
| 07 | [pgvector for Production](07-pgvector-for-production.md) | Vector search inside PostgreSQL — Docker setup, SQL + vectors in one query, HNSW vs. IVFFlat, Supabase as a managed backend |
| 08 | [Chunking Strategies](08-chunking-strategies.md) | Fixed, recursive, and semantic chunking — the decision that makes or breaks RAG retrieval quality |
| 09 | [Hybrid Search](09-hybrid-search.md) | BM25 keyword search + vector similarity, fused with Reciprocal Rank Fusion — per-database implementations |
| 10 | [Production Deployment](10-production-deployment.md) | HNSW parameter tuning (m, ef_construction, ef_search), scaling strategies, cost analysis, and a 9-scenario decision framework |

## 🔑 Key Takeaways

- **80%+ of the world's data is unstructured.** Relational databases can't search it by *meaning* — vector databases exist to solve exactly this.
- **Embeddings are the bridge.** An embedding model maps raw data into a high-dimensional space where semantic similarity becomes geometric proximity.
- **Chunking is where RAG quality is won or lost.** The database gets the attention; the chunking strategy determines whether retrieval actually works ([note 08](08-chunking-strategies.md)).
- **Hybrid search is the cheapest accuracy win.** Vector search misses exact terms (IDs, codes, names); BM25 misses meaning. Fusing both beats either alone ([note 09](09-hybrid-search.md)).
- **pgvector changes the default decision.** For teams already on Postgres, "add an extension" often beats "operate a new database" ([note 07](07-pgvector-for-production.md)).
- **ANN indexing is a dial, not a switch.** HNSW's `ef_search` trades recall for latency at query time — tune it against measured ground truth, not vendor benchmarks ([note 10](10-production-deployment.md)).
- **Prototype on Chroma, deploy on pgvector, graduate to Pinecone/Milvus** when measurements — not vibes — say you've outgrown Postgres.

## 🛠️ Tech Used

`Python` · `PostgreSQL + pgvector` · `Supabase` · `ChromaDB` · `Pinecone` · `OpenAI Embeddings API` · `LangChain (LCEL)` · `BM25 / rank_bm25` · `Docker` · `NumPy`

## 🎓 Attribution

Concepts studied via Paulo Dichone's *Vector Databases Fundamentals to Production* course (Udemy), supplemented with official documentation from [Chroma](https://docs.trychroma.com/), [Pinecone](https://docs.pinecone.io/), [pgvector](https://github.com/pgvector/pgvector), and [LangChain](https://python.langchain.com/). All notes and code here are written by me in my own words.

## 🚀 What I'm Building Next

Applying this to a production-style project: a document Q&A service with hybrid retrieval on pgvector, evaluated with recall@k against ground truth — watch this space.
