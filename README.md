# 🦖 Dino-RAG — Learning LLMs, RAG & Vector Databases

A tiny Python project to learn how **local LLMs**, **RAG** and **vector databases** work together.
Use case: ask questions about a few paleontology papers and get answers grounded in those papers.

## Setup

```bash
python -m venv .venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install --upgrade -r ./requirements.txt 
```

## Run examples

   ```bash
   ollama serve
   ollama list
   ollama ps # shows models currently loaded
   ollama pull qwen3.5:9b # download model if needed
   ```

  ```bash
  cd C:\repos\llm-rag-example
  python .\step1_chat.py
  ```

---

## 1. The Big Picture

```text
             ┌──────────── INDEXING (once) ────────────┐
  PDFs ──► extract text ──► split into chunks ──► embedding model ──► vector DB
             └─────────────────────────────────────────┘

             ┌──────────── QUERYING (every question) ──┐
  Question ──► embedding model ──► search vector DB ──► top-k chunks
                                                          │
             prompt = question + chunks ──► chat LLM ──► answer
             └─────────────────────────────────────────┘
```

**RAG = Retrieval-Augmented Generation:** first *find* relevant text, then let the LLM *answer using* that text.
The LLM does not "learn" the papers — it just reads the relevant snippets each time you ask.

## 2. Do I need a second LLM?

Yes — but a small, special one: an **embedding model**.

| Model | Job | Example | Size |
| --- | --- | --- | --- |
| Embedding model | Turns text into vectors (lists of numbers) so similar meaning = close vectors | `nomic-embed-text` | ~300 MB |
| Chat LLM | Reads question + retrieved chunks, writes the answer | `llama3.2:3b`, `qwen2.5:3b` | ~2 GB |

Both run locally.

## 3. Tech Stack (simple on purpose)

| Part | Choice | Why |
| --- | --- | --- |
| Run models locally | [Ollama](https://ollama.com) | One installer, simple Python client, works on Windows |
| Vector DB | [Qdrant](https://qdrant.tech) (local mode) | `pip install`, runs inside Python, saves to a folder, works on Python 3.15 |
| PDF reading | `pypdf` | Simple text extraction |
| Language | Python 3.11+ | — |

**No LangChain / LlamaIndex at first** — we write the pipeline ourselves (~100 lines) to really understand it.
Frameworks can come later, once the basics are clear.

## 4. Planned Project Structure

```text
llm-rag-example/
├── README.md
├── requirements.txt
├── papers/          # put your PDFs here
├── qdrant_db/       # vector DB storage (auto-created, git-ignored)
├── ingest.py        # PDFs → chunks → embeddings → Qdrant
└── ask.py           # question → retrieve → LLM answer
```

## 5. Learning Path (small steps)

Each step is small and runnable on its own.

- [ ] **Step 0 – Setup**
  Install Ollama, pull models (`ollama pull llama3.2:3b`, `ollama pull nomic-embed-text`), create venv.
- [ ] **Step 1 – Talk to the LLM**
  Python script that sends a question to the local LLM. *Learn:* prompts, tokens, temperature.
- [ ] **Step 2 – Embeddings**
  Embed a few sentences, compare them with cosine similarity. *Learn:* what a vector "means".
- [ ] **Step 3 – Vector DB**
  Store sentences in Qdrant and search them. *Learn:* collections, points, similarity search, top-k.
- [ ] **Step 4 – Ingest papers** (`ingest.py`)
  Read PDFs, split into chunks (~500 words, small overlap), store with metadata (file, page). *Learn:* chunking.
- [ ] **Step 5 – RAG** (`ask.py`)
  Retrieve top chunks, build prompt, get answer with sources. *Learn:* prompt templates, grounding.
- [ ] **Step 6 – Experiment & improve**
  Try different chunk sizes, top-k values, models. Compare answers with/without RAG.
  Ask a question the papers *can't* answer — does the LLM admit it?

**Optional later:** simple web UI (Streamlit), re-ranking, hybrid search, try LangChain/LlamaIndex.

## 6. Data: Paleontology Papers

Start with **3–5 open-access PDFs**, e.g. from:

- [PLOS ONE](https://journals.plos.org/plosone/) (search "dinosaur")
- [Palaeontologia Electronica](https://palaeo-electronica.org)
- [PeerJ](https://peerj.com) (search "paleontology")

Example questions to test:

- *"How fast did Tyrannosaurus rex grow?"*
- *"What evidence suggests some dinosaurs had feathers?"*

## 7. Hardware Notes

**My machine:** i7-14700K (20 cores), 32 GB RAM, NVMe SSD, Intel UHD 770 (no dedicated GPU) → **CPU-only**.

| Model size | Example | Expected speed (CPU) | Verdict |
| --- | --- | --- | --- |
| 3B | `llama3.2:3b` | fast (~15–25 tokens/s) | ✅ start here |
| 7–8B | `qwen2.5:7b`, `llama3.1:8b` | ok (~6–10 tokens/s) | ✅ upgrade for better answers |
| 14B+ | — | slow (~2–4 tokens/s) | ⚠️ possible, but sluggish |

Switching models is a one-line change.

## 8. Why Qdrant (and not ChromaDB)?

Originally Chroma was planned, but **ChromaDB doesn't install on Python 3.15** yet (dependencies have no wheels).
Qdrant does, and it's the more "production-grade" option anyway (Rust, fast, strong filtering, scales well).

We use Qdrant's **local mode**: runs inside Python, saves to a folder, no server or Docker:

```python
from qdrant_client import QdrantClient
client = QdrantClient(path="./qdrant_db")
```

Later, the same code can talk to a real Qdrant server (e.g. in Docker) by changing only that line:
`QdrantClient(url="http://localhost:6333")`.

## 9. Learning Stack vs. Professional Stack

The **concepts stay the same** (chunk → embed → retrieve → generate); only the components change.

| Part | Learning (this project) | Professional / industry |
| --- | --- | --- |
| **LLM serving** | Ollama on CPU | **vLLM** / TGI on GPUs, or hosted API (Claude, OpenAI, Azure, AWS Bedrock) |
| **Embeddings** | Ollama `nomic-embed-text` | Hosted embedding API, or self-hosted with **TEI** (Text Embeddings Inference) |
| **Vector DB** | Qdrant (local mode) | **pgvector** (Postgres), **Qdrant**, Weaviate, Milvus, Pinecone (managed) |
| **PDF parsing** | pypdf | Docling, Unstructured, OCR for scans; proper tables/figures |
| **Retrieval** | plain vector search | **Hybrid search** (vector + keyword/BM25) + **re-ranker** |
| **App layer** | Python script | **FastAPI** service, often LangChain / LlamaIndex or custom |
| **Quality** | eyeballing answers | **Evaluation** sets & metrics (e.g. RAGAS), **observability** (e.g. Langfuse) |
| **Ops** | run locally | Docker + Kubernetes, GPU nodes, auth, per-user document permissions, caching |

Notes:

- **Ollama** is mainly a developer tool; **vLLM** is the usual choice for serving many users on GPUs.
- **pgvector** is very popular: many companies already run Postgres and don't want a second database.
- **Most real-world effort goes into retrieval quality** (chunking, hybrid search, re-ranking),
  not into picking a bigger LLM. If the right chunks aren't retrieved, even the best LLM can't answer well.

### What is re-ranking?

Two-stage retrieval:

1. **Vector search** (fast, rough): fetch e.g. the top 20–50 chunks.
2. **Re-ranker** (slower, precise): a small model reads *question + each chunk together* and scores
   how well the chunk actually answers the question. Keep only the best 3–5.

Why? Embeddings compare question and chunk *separately* (just vector distance), so they miss nuance.
A re-ranker (a "cross-encoder", e.g. `bge-reranker`) looks at both at once — more accurate, but too slow
to run on every chunk, hence the two stages.

**Possible Step 7:** Dockerize the project (Qdrant as a server container), or try pgvector.
