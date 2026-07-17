# 06 · Hands-On Lab: Chroma + OpenAI

Building a working vector database from scratch: insert data, run similarity queries, wire in OpenAI embeddings, and **measure** latency, throughput, precision, and recall.

## Environment setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install chromadb openai numpy
export OPENAI_API_KEY="sk-..."
```

Stack: Python, VS Code (or any editor), OpenAI API key. Pinecone requires a (free-tier) account for the managed-DB section at the end.

## 1. Create a Chroma database and insert data

Chroma's workflow: create a client → create a collection → add documents (it embeds them for you with a default local model unless you supply your own embedding function).

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="articles",
    metadata={"hnsw:space": "cosine"},  # similarity metric
)

collection.add(
    ids=["a1", "a2", "a3", "a4"],
    documents=[
        "Vector databases enable semantic search over unstructured data.",
        "PostgreSQL uses B-tree indexes and ACID transactions.",
        "Embeddings map text into high-dimensional numeric space.",
        "The stock market closed higher on strong earnings reports.",
    ],
    metadatas=[
        {"topic": "vectordb"}, {"topic": "rdbms"},
        {"topic": "ml"}, {"topic": "finance"},
    ],
)
```

## 2. Query by similarity

```python
results = collection.query(
    query_texts=["How does meaning-based search work?"],
    n_results=2,
    where={"topic": {"$ne": "finance"}},  # metadata filtering
)
print(results["documents"])
# → the vectordb and embeddings docs, despite zero keyword overlap
```

That's the core magic: the query shares almost no words with the results, but lands nearest to them in embedding space.

## 3. Upgrade to OpenAI embeddings

The default embedding function is fine for demos; production text search benefits from stronger models:

```python
from chromadb.utils import embedding_functions

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    model_name="text-embedding-3-small",
)

collection = client.get_or_create_collection(
    name="articles_openai",
    embedding_function=openai_ef,
    metadata={"hnsw:space": "cosine"},
)
```

Everything else — `add`, `query` — stays identical. Swapping embedding models is a one-line change.

## 4. Measure what matters

### Latency

```python
import time, statistics

def measure_latency(collection, queries: list[str], n_results: int = 5):
    timings = []
    for q in queries:
        start = time.perf_counter()
        collection.query(query_texts=[q], n_results=n_results)
        timings.append((time.perf_counter() - start) * 1000)
    timings.sort()
    return {
        "p50_ms": statistics.median(timings),
        "p95_ms": timings[int(len(timings) * 0.95) - 1],
        "mean_ms": statistics.mean(timings),
    }
```

### Throughput

```python
def measure_throughput(collection, queries: list[str], duration_s: float = 10):
    """Queries handled per second over a fixed window."""
    count, start = 0, time.perf_counter()
    while time.perf_counter() - start < duration_s:
        collection.query(query_texts=[queries[count % len(queries)]], n_results=5)
        count += 1
    return count / (time.perf_counter() - start)  # QPS
```

### Precision & recall

Given a small labeled set of (query → relevant document ids):

```python
def precision_recall_at_k(collection, ground_truth: dict[str, set[str]], k: int = 5):
    precisions, recalls = [], []
    for query, relevant_ids in ground_truth.items():
        res = collection.query(query_texts=[query], n_results=k)
        retrieved = set(res["ids"][0])
        hits = len(retrieved & relevant_ids)
        precisions.append(hits / len(retrieved))
        recalls.append(hits / len(relevant_ids))
    return {
        f"precision@{k}": sum(precisions) / len(precisions),
        f"recall@{k}": sum(recalls) / len(recalls),
    }
```

**Why recall matters specifically for vector DBs:** ANN indexes like HNSW are *approximate* — recall against exact brute-force search is the price paid for speed, and it's tunable (e.g., HNSW's `ef` parameter).

Scalability testing = re-running the above at 10×/100× corpus sizes and watching how p95 latency and memory move.

## 5. The full RAG loop (retrieval → LLM)

```python
from openai import OpenAI

llm = OpenAI()

def ask(collection, question: str, k: int = 3) -> str:
    hits = collection.query(query_texts=[question], n_results=k)
    context = "\n\n".join(hits["documents"][0])
    response = llm.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system",
             "content": "Answer using ONLY the provided context. "
                        "If the context is insufficient, say so."},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content

print(ask(collection, "Why can vector databases find results without keyword overlap?"))
```

## 6. Same idea, managed: Pinecone

Repeating the workflow on a managed service — create an account, explore the dashboard, create a serverless index, upsert, query:

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="...")
pc.create_index(
    name="articles",
    dimension=1536,               # must match the embedding model
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)
index = pc.Index("articles")

index.upsert(vectors=[
    {"id": "a1", "values": embedding_vector, "metadata": {"topic": "vectordb"}},
])
matches = index.query(vector=query_vector, top_k=3, include_metadata=True)
```

Key contrast with Chroma: Pinecone stores **vectors you provide** (embedding happens on your side or via their inference API), while Chroma can own the embedding step. Operationally, there's nothing to run — the trade-off discussed in [note 04](04-vector-database-landscape.md).

## Lab takeaways

- Standing up a working semantic search engine takes ~20 lines of Python — the hard engineering is in **chunking strategy, embedding model choice, metadata design, and evaluation**, not the database calls.
- Always benchmark on your own data: latency and recall numbers are workload-dependent.
- The retrieval quality ceiling is set by the embeddings; the retrieval speed ceiling is set by the index. Tune them independently.

---

**Next:** [07 · pgvector: Production Vector Search in PostgreSQL →](07-pgvector-for-production.md)
