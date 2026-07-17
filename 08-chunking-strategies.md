# 08 · Chunking Strategies: Where RAG Quality Is Won or Lost

Chunking — how you split documents before embedding — is the single highest-leverage decision in a RAG pipeline. The database and the LLM get all the attention, but **retrieval can only ever be as good as the units you stored**. Bad chunking is the most common reason a RAG system "has the answer in the database but can't find it."

## Why chunking is hard

Two failure modes pull in opposite directions:

- **Chunks too large** → each embedding averages over multiple topics, so it sits "nowhere" in embedding space and matches queries poorly. Also wastes LLM context on irrelevant text.
- **Chunks too small** → embeddings are precise, but retrieved fragments lack the context needed to actually answer ("...as mentioned above, this rate applies" — what rate?!).

The goal: **each chunk should be a self-contained unit of meaning** — big enough to stand alone, small enough to be about one thing.

![Chunking strategies](images/chunking-strategies.png)

## Strategy 1: Fixed-size chunking

Split every N characters/tokens, with overlap so sentences cut at a boundary survive in at least one chunk.

```python
def fixed_chunks(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks
```

- ✅ Trivial, fast, predictable chunk sizes (nice for cost estimation)
- ❌ Blind to structure — happily splits mid-sentence, mid-table, mid-thought
- **Use for:** quick prototypes; uniform text with no meaningful structure

## Strategy 2: Recursive chunking (the sane default)

Try to split on the most meaningful boundary first (paragraphs), and only fall back to weaker boundaries (sentences → words → characters) when a piece is still too large. This is LangChain's `RecursiveCharacterTextSplitter`:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],  # strongest → weakest boundary
)
chunks = splitter.split_text(document_text)
```

- ✅ Respects document structure most of the time; great quality-to-effort ratio
- ✅ Variants exist for structured formats (Markdown headers, code by language)
- ❌ Still size-driven — a paragraph about two topics stays one chunk
- **Use for:** the default for most text; start here

## Strategy 3: Semantic chunking

Split where the *meaning* shifts, not where a size limit lands. Embed each sentence, walk through the document, and cut a chunk boundary wherever similarity between adjacent sentences drops below a threshold:

```python
import numpy as np

def semantic_chunks(sentences: list[str], embeddings: np.ndarray,
                    threshold: float = 0.75) -> list[str]:
    """Start a new chunk when adjacent-sentence similarity falls below threshold."""
    chunks, current = [], [sentences[0]]
    for i in range(1, len(sentences)):
        sim = np.dot(embeddings[i - 1], embeddings[i]) / (
            np.linalg.norm(embeddings[i - 1]) * np.linalg.norm(embeddings[i])
        )
        if sim < threshold:
            chunks.append(" ".join(current))
            current = []
        current.append(sentences[i])
    chunks.append(" ".join(current))
    return chunks
```

(LangChain packages this as `SemanticChunker` in `langchain_experimental`.)

- ✅ Chunks align with actual topic boundaries → cleaner embeddings, better retrieval
- ❌ Costs an embedding call per sentence at ingestion; threshold needs tuning per corpus
- **Use for:** high-value corpora where retrieval quality justifies ingestion cost

## Practical guidance

| Decision | Rule of thumb |
|---|---|
| Chunk size | 500–1,000 tokens for Q&A; smaller (~256) for precise fact lookup; larger for summarization |
| Overlap | 10–20% of chunk size |
| Structure available? | Split on it first (Markdown headers, HTML tags, code functions) — structure beats heuristics |
| Metadata | Always store source, section title, and position with each chunk — enables filtering and citations |
| Evaluation | Don't guess: build a small query→relevant-chunk ground-truth set and measure recall@k per strategy (see [note 06](06-hands-on-chroma-lab.md)) |

> **The amateur/production divide:** amateurs pick a chunk size once and never look at their chunks. Production teams *read* samples of their chunks, measure retrieval against ground truth, and iterate. The strategy matters less than the feedback loop.

---

**Next:** [09 · Hybrid Search →](09-hybrid-search.md)
