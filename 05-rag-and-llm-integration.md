# 05 · RAG & LLM Integration

Vector databases became mainstream because of one application pattern: **Retrieval-Augmented Generation (RAG)** — giving a large language model access to your data at query time instead of hoping it memorized the world.

## LLM refresher (just enough to understand RAG)

A **Large Language Model** is an AI model trained on massive text corpora to learn the statistical patterns of human language, enabling it to generate natural-language responses.

**Training, roughly:**
1. **Unsupervised pre-training** — the model learns relationships between words and concepts from raw text, then gets refined with supervised fine-tuning.
2. **The Transformer architecture** — the neural network design underpinning modern LLMs. Its **encoder-decoder** structure with a **self-attention mechanism** lets the model weigh every word in the input against every other word, capturing context and long-range relationships (e.g., translating "I eat an apple" → "Eu como uma maçã" requires knowing how each word relates to the others).

**What LLMs can do:** generate text, translate, summarize/rewrite, sentiment analysis, organize content, and converse naturally (chatbots). Examples: GPT family, LLaMA, BLOOM, FLAN-UL2.

**What LLMs can't do out of the box:** know *your* documents, *your* company data, or anything after their training cutoff. That's the gap RAG fills.

## The RAG workflow, end to end

![RAG workflow](images/rag-pipeline.png)

The key move is the last step: **the most similar retrieved chunks are passed to the LLM along with the user's question.** The model answers *grounded in retrieved context* rather than from parametric memory alone. This:

- gives the LLM knowledge it was never trained on (private docs, fresh data),
- dramatically reduces hallucination (it can cite what it retrieved),
- keeps data fresh without retraining — update the vector DB, not the model.

## LangChain: the glue layer

**LangChain** is an open-source framework for building LLM applications, and its core superpower is connecting LLMs to **external data sources and actions** — your documents, databases, APIs, and tools.

For the RAG use case, LangChain standardizes the pipeline: it takes a document, splits it into chunks, embeds them, and loads them into a **VectorStore** — with interchangeable components at every step (swap Chroma for Pinecone, or OpenAI embeddings for open-source ones, with one-line changes).

Modern LangChain uses **LCEL (LangChain Expression Language)** — chains composed with the `|` operator — instead of the deprecated `RetrievalQA`-style chain classes:

```python
# RAG with LangChain + Chroma, modern LCEL patterns (no deprecated chains)
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Ingestion
docs = TextLoader("company_handbook.txt").load()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=150
).split_documents(docs)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="./chroma_db",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Query time — LCEL: retrieval | prompt | model | parser
prompt = ChatPromptTemplate.from_template(
    "Answer using only this context:\n{context}\n\nQuestion: {question}"
)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | init_chat_model("gpt-4o-mini", model_provider="openai")
    | StrOutputParser()
)

print(rag_chain.invoke("What is our parental leave policy?"))
```

`init_chat_model` is the modern, provider-agnostic way to construct the LLM — swap `"openai"` for `"anthropic"` or others without changing imports. The LCEL composition makes each stage swappable and independently testable — change the retriever to pgvector or add hybrid search ([note 09](09-hybrid-search.md)) without touching the rest of the chain.

## What people build on this pattern

- **Data analysis assistants** — natural-language Q&A over large datasets and reports
- **Study helpers** — learn course material faster by querying it conversationally
- **Code analyzers** — debug and navigate a large unfamiliar codebase quickly
- **Customer support AI** — retrieve the right KB article, answer in natural language
- **Personal AI assistants** — grounded in your own notes/email/files
- **API-connected agents** — LLMs taking actions through external APIs (flight booking, money transfer) via frameworks like LangChain
- **Agent memory** — long-term memory for agentic systems is, under the hood, a vector store

> **Where I'm taking this:** RAG is the storage-layer foundation for agentic AI. Multi-agent systems (LangGraph, CrewAI, OpenAI Agents SDK) all need retrieval and memory — which is exactly this pattern.

---

**Next:** [06 · Hands-On Lab: Chroma + OpenAI →](06-hands-on-chroma-lab.md)
