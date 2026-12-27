# AGENTS.md

This is a **learning project** (LLMs, embeddings, vector DBs, RAG, re-rankers, agents).
The goal is understanding and memorizing, not shipping fast. See README.md for the roadmap.

## How we work (always follow this)

1. **Concept first**: The AI assistant explains the idea of the next step (what, why, trade-offs).
   The AI assistant does **not** write the skeleton.
2. **User writes the skeleton**: The user creates the file with a docstring and numbered,
   commented steps (`# 1. ...`, `# TODO: ...`), no code yet.
3. **Discuss & adapt**: The AI assistant reviews the skeleton (missing steps, wrong order,
   misunderstood concepts) and asks questions. The user adjusts it until it's right.
4. **Guided implementation**: The AI assistant guides one step at a time. **The user writes the code
   themselves.** The AI assistant explains, gives hints, answers questions and reviews what was written.
   Don't hand over the full solution unless the user explicitly asks for it.
5. **Review**: After each step, the AI assistant reads the user's code, points out bugs or improvements,
   and explains *why*. The user fixes the code themselves.
6. **Run & observe**: Run the script and talk about the output (scores, rankings, surprises).
7. **Docs**: When a step is done, update README.md (tick the checklist, add learnings).

Keep explanations short and concrete, using tables or small diagrams where they help.
Prefer the simple-to-understand way over the "clever" way.

## Project facts

- Windows, CPU-only (i7-14700K, 32 GB RAM), Python 3.15 in `.venv`
- Models via Ollama: chat `qwen3.5:9b` / `qwen3.5:4b`, embeddings `nomic-embed-text`
  (use the `search_document:` / `search_query:` prefixes)
- Vector DB: Qdrant local mode (`./qdrant_db`)
- Python 3.15 limits: `chromadb`, `fastembed` and `onnxruntime` don't install;
  `sentence-transformers` + `torch` do (use them for cross-encoders / re-rankers)
- `papers/` (PDFs) is intentionally committed to git
- Scripts are numbered by learning step: `step1_chat.py`, `step2_embeddings.py`, ...
- Never run `git commit` / `git push`: the user commits themselves
