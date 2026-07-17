# 07 · pgvector: Production Vector Search in PostgreSQL

The vector database enterprises are actually adopting isn't a new database at all — it's **pgvector**, an open-source extension that adds vector similarity search to PostgreSQL. For teams already running Postgres, it eliminates an entire class of problems: no new infrastructure, no data synchronization between systems, and vectors live *next to* the relational data they describe.

> **Why this matters to me as a data engineer:** most enterprise data already lives in Postgres (or RDS/Aurora). pgvector means the "vector database decision" can often be "add one extension to the database we already operate," with full ACID transactions, joins, and backups included.

## Setup

Fastest local setup is the official Docker image — Postgres with pgvector pre-installed:

```bash
docker run -d --name pgvector-db \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  pgvector/pgvector:pg17
```

Then enable the extension and create a table:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id         bigserial PRIMARY KEY,
    content    text NOT NULL,
    source     text,
    created_at timestamptz DEFAULT now(),
    embedding  vector(1536)          -- dimension must match your embedding model
);
```

Managed availability: AWS RDS/Aurora, GCP Cloud SQL/AlloyDB, Azure Database for PostgreSQL, Supabase, and Neon all support pgvector natively.

## Distance operators

pgvector exposes similarity as SQL operators:

| Operator | Metric | Use when |
|---|---|---|
| `<=>` | Cosine distance | Text embeddings (default choice) |
| `<->` | Euclidean (L2) distance | Magnitude matters, clustering |
| `<#>` | Negative inner product | Normalized vectors / max dot product |

```sql
-- Top-5 most similar documents to a query embedding
SELECT id, content, 1 - (embedding <=> $1) AS cosine_similarity
FROM documents
ORDER BY embedding <=> $1
LIMIT 5;
```

Note the pattern: `ORDER BY <distance operator> LIMIT k` is the canonical nearest-neighbor query — pgvector's indexes are built to accelerate exactly this shape.

## The killer feature: SQL + vectors together

This is what standalone vector DBs struggle to match — arbitrary relational filtering, joins, and vector search in one query:

```sql
-- Semantic search over docs, but only recent ones from a given source,
-- joined with their authors — all in one ACID-compliant query
SELECT d.content, u.name AS author,
       1 - (d.embedding <=> $1) AS similarity
FROM documents d
JOIN users u ON u.id = d.author_id
WHERE d.source = 'knowledge-base'
  AND d.created_at > now() - interval '90 days'
ORDER BY d.embedding <=> $1
LIMIT 10;
```

## Indexing: HNSW vs. IVFFlat

Without an index, every query is a sequential scan (exact but slow). pgvector supports two ANN index types:

```sql
-- HNSW: best recall/speed trade-off; slower to build, more memory
CREATE INDEX ON documents
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- IVFFlat: faster to build, less memory; requires data present BEFORE creation
CREATE INDEX ON documents
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);   -- rule of thumb: rows/1000, or sqrt(rows) for large tables
```

| | HNSW | IVFFlat |
|---|---|---|
| Build time / memory | Higher | Lower |
| Query speed & recall | Better | Good |
| Works on empty table | ✅ | ❌ (train on existing data) |
| Query-time tuning knob | `SET hnsw.ef_search = 100;` | `SET ivfflat.probes = 10;` |

Rule of thumb: **HNSW by default**; IVFFlat when build time or memory is the constraint. (Full parameter tuning in [note 10](10-production-deployment.md).)

## Python integration

```python
import psycopg
from pgvector.psycopg import register_vector
from openai import OpenAI

client = OpenAI()
conn = psycopg.connect("dbname=app")
register_vector(conn)

def embed(text: str) -> list[float]:
    return client.embeddings.create(
        model="text-embedding-3-small", input=text
    ).data[0].embedding

# Insert
conn.execute(
    "INSERT INTO documents (content, source, embedding) VALUES (%s, %s, %s)",
    ("Vector search inside Postgres via pgvector.", "notes", embed("Vector search inside Postgres via pgvector.")),
)

# Query
rows = conn.execute(
    "SELECT content FROM documents ORDER BY embedding <=> %s LIMIT 3",
    (embed("semantic search in SQL databases"),),
).fetchall()
```

LangChain ships a `PGVector` vector store, so pgvector drops into any LangChain RAG pipeline the same way Chroma or Pinecone does.

## Supabase: pgvector as a managed service

Supabase is Postgres-as-a-service with pgvector enabled out of the box — the fastest path to *hosted* pgvector without running Docker or RDS yourself. Everything above works unchanged; the production-specific concern is **connection management**:

- Serverless/short-lived clients should connect through Supabase's **connection pooler** (transaction mode, port 6543) rather than directly to Postgres (port 5432), because vector workloads from many concurrent app instances exhaust direct connections quickly.
- Long-lived backend services can use direct connections plus an application-side pool (e.g., `psycopg_pool`).

```python
# Supabase = ordinary Postgres: same driver, same SQL, pooled endpoint
import psycopg_pool

pool = psycopg_pool.ConnectionPool(
    "postgresql://postgres.<project>:<password>"
    "@aws-0-us-east-1.pooler.supabase.com:6543/postgres",
    min_size=1, max_size=10,
)
with pool.connection() as conn:
    rows = conn.execute(
        "SELECT content FROM documents ORDER BY embedding <=> %s LIMIT 3",
        (query_embedding,),
    ).fetchall()
```

This gives you the pgvector benefits (SQL + vectors, ACID, joins) with the Pinecone-style benefit of not operating the database — a strong middle option in the decision framework.

## When pgvector is (and isn't) the right call

**Choose pgvector when:**
- You already run Postgres and your team knows how to operate it
- Vectors need to join with relational data (users, permissions, orders)
- You need transactional consistency between records and their embeddings
- Corpus is roughly ≤ 10–50M vectors on a single node

**Look elsewhere when:**
- Billions of vectors / horizontal shard-everything scale → Milvus, Pinecone
- You want zero database operations at all → Pinecone
- You need vector-native features Postgres lacks (multi-vector queries, built-in embedding inference)

---

**Next:** [08 · Chunking Strategies →](08-chunking-strategies.md)
