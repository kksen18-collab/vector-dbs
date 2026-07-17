# 03 · Similarity Search & Indexing

## What "similarity" means for vectors

Vector similarity captures how *aligned* two data points are in the embedding space. It's influenced by three geometric properties:

- **Direction** — do the vectors point the same way?
- **Magnitude** — how long are they?
- **Relative position** — how far apart do they sit?

Different metrics weight these properties differently, which is why metric choice matters per use case.

## The three core distance metrics

### 1. Cosine similarity

Measures the **angle** between two vectors — magnitude is ignored entirely.

$$\text{cosine}(A, B) = \frac{A \cdot B}{\|A\| \, \|B\|}$$

- Range: **-1 to 1** (1 = same direction, 0 = orthogonal/unrelated, -1 = opposite)
- Higher = more similar

**Worked example** with A = (3, 1) and B = (2, 2):

| Step | Calculation | Result |
|---|---|---|
| Dot product | (3 × 2) + (1 × 2) | 8 |
| Magnitude of A | √(3² + 1²) = √10 | ≈ 3.162 |
| Magnitude of B | √(2² + 2²) = √8 | ≈ 2.828 |
| Cosine similarity | 8 / (√10 × √8) | **≈ 0.894** |

0.894 is close to 1 → these vectors point in very similar directions.

![Cosine similarity](images/cosine-similarity.png)

**Best for:** information retrieval, text mining, document similarity, topic modeling — anywhere document *length* shouldn't affect relevance. This is the default for most text-embedding workloads.

### 2. Euclidean distance (L2 norm)

The straight-line distance between two points:

$$d(A, B) = \sqrt{\sum_i (A_i - B_i)^2}$$

- Lower = more similar
- Sensitive to magnitude, unlike cosine

**Best for:** tasks where magnitude carries meaning, and clustering — it's the metric underlying k-means. Also common in anomaly/fraud detection, where "far from the normal cluster" is literally the signal.

### 3. Dot product

The unnormalized version of cosine:

$$A \cdot B = \sum_i A_i B_i$$

- Rewards vectors that are both *aligned* and *large*
- Cheapest to compute; equivalent to cosine when vectors are pre-normalized

**Best for:** image retrieval and matching, music/media recommendations, and neural-network internals (attention scores are dot products).

### Quick comparison

| Metric | Cares about magnitude? | Range | Typical use |
|---|---|---|---|
| Cosine | No | [-1, 1] | Text search, document similarity, collaborative filtering |
| Euclidean | Yes | [0, ∞) | Clustering, anomaly & fraud detection |
| Dot product | Yes | (-∞, ∞) | Image retrieval, recommendations, deep learning |

```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

a, b = np.array([3, 1]), np.array([2, 2])
print(f"dot:       {np.dot(a, b)}")            # 8
print(f"cosine:    {cosine_similarity(a, b):.3f}")  # 0.894
print(f"euclidean: {euclidean_distance(a, b):.3f}") # 1.414
```

## Indexing: how search stays fast at scale

Comparing a query against *every* stored vector (brute-force / exact k-NN) is O(n·d) — fine for 10k vectors, hopeless for 100M. Production vector databases use **Approximate Nearest Neighbor (ANN)** indexes that trade a small amount of recall for orders-of-magnitude speedups.

Key data structures used in vector databases (Chroma and others):

| Structure | Idea | Trade-off |
|---|---|---|
| **HNSW** (Hierarchical Navigable Small World graphs) | Multi-layer graph; search greedily hops from a sparse top layer down to dense bottom layers | Excellent speed/recall balance; the de-facto standard (used by Chroma, Weaviate, Milvus, pgvector); memory-hungry |
| **LSH** (Locality-Sensitive Hashing) | Hash functions designed so similar vectors collide into the same buckets | Very fast; recall is harder to tune |
| **k-d trees** | Recursive space partitioning along dimensions | Great in low dimensions; degrades badly past ~20 dims (curse of dimensionality) |
| **Inverted indexes** (IVF) | Cluster vectors; search only the closest clusters | Tunable speed/recall via number of probed clusters |
| **Priority queues** | Maintain the running top-k candidates during any of the above traversals | Supporting structure, not an index itself |

![HNSW layered search](images/hnsw-layers.png)

*HNSW search: enter at a sparse top layer, take long hops toward the target region, then descend into denser layers for precise short hops.*

## Evaluating a vector database

Metrics I track when benchmarking (hands-on measurement in [note 06](06-hands-on-chroma-lab.md)):

- **Latency** — time to complete a single query (p50/p95/p99 matter more than the mean).
- **Throughput** — queries processed per unit of time (QPS).
- **Precision** — of the results returned, how many were actually relevant?
- **Recall** — of all relevant items in the DB, how many did the ANN index actually find? (This is what approximation sacrifices.)
- **Memory usage** — HNSW especially can dominate RAM.
- **Scalability** — how do the above hold as the corpus grows 10×, 100×?

> **Engineering intuition:** ANN indexing is a dial, not a switch. Parameters like HNSW's `ef_search` let you trade recall for latency at query time — benchmark on *your* data, don't trust vendor numbers.

---

**Next:** [04 · The Vector Database Landscape →](04-vector-database-landscape.md)
