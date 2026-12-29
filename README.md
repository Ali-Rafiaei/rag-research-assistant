# Research Paper Assistant

[![Test and deploy](https://github.com/Ali-Rafiaei/rag-research-assistant/actions/workflows/deploy-to-space.yml/badge.svg)](https://github.com/Ali-Rafiaei/rag-research-assistant/actions/workflows/deploy-to-space.yml)

A RAG assistant for research papers: upload multiple PDFs and ask questions across all of them at once, with every answer citing the exact paper and page it came from.

![Demo](assets/showcase.gif)

🔗 **Live demo:** [HuggingFace Space](https://huggingface.co/spaces/AliRF/rag-research-assistant)

## What makes this different

"Chat with your PDF" is one of the most common LLM demos out there; this project pushes past
the single-document version in two ways:

- **Cross-paper comparison, not just multi-upload:** Retrieval uses
[Maximal Marginal Relevance](https://python.langchain.com/docs/integrations/vectorstores/)
instead of plain top-k similarity search, specifically so that a comparison
question ("how do these methods differ?") doesn't get flooded with chunks from whichever
single paper happens to score highest in the search. This means that every uploaded paper
gets a real chance to contribute to the answer.
- **Citations specific enough to verify:** Every claim is tagged `[filename, p.X]`, pointing at
the exact source and page from which it came.

## Features

- Upload up to 10 PDF research papers at once (30 MB each)
- Ask questions across all of them simultaneously
- Inline citations with filename and page number on every claim
- Automatic bibliography/references filtering, so citation-list text doesn't pollute retrieval
- Per-session state; safe for multiple people to use the public demo at the same time

## Tech stack

`LangChain` - `ChromaDB` - `sentence-transformers (all-MiniLM-L6-v2)` - `Gemini 2.5 Flash` - `Gradio`

## How it works

1. Each uploaded PDF is loaded page by page, the references section is stripped, and the text is split into overlapping chunks.
2. Chunks are embedded with sentence-transformers (all-MiniLM-L6-v2) and stored in ChromaDB, tagged with source filename and page number.
3. A question triggers retrieval: MMR pulls diverse chunks across all uploaded papers, plus each paper's opening chunk so general "what is this paper about" questions are grounded too.
4. The retrieved chunks and the question are sent to Gemini 2.5 Flash.
5. The answer comes back with inline `[filename, p.X]` citations pointing at the exact source.
6. GitHub Actions runs the tests on every pull request. Every push to `main` redeploys the live demo automatically, but only if the tests pass.

## Setup

Requires a free [Google AI Studio](https://aistudio.google.com/) API key.

```bash
git clone https://github.com/Ali-Rafiaei/rag-research-assistant.git
cd rag-research-assistant
pip install -r requirements.txt
```

Create a `.env` file in the project root with your API key:

```
GOOGLE_API_KEY=your-key-here
```

Run it:

```bash
python app.py
```

The defaults in `src/paperqa/config.py` can be changed with environment variables or in `.env`,
for example `CHUNK_SIZE=500`.

Open the local URL Gradio prints (usually `http://127.0.0.1:7860`), upload a few PDFs,
and start asking questions.

### Development

With [uv](https://docs.astral.sh/uv/), install the exact locked versions and run the tests:

```bash
uv sync
uv run pytest
```

`requirements.txt` is what the Hugging Face Space installs. If you change a dependency in
`pyproject.toml`, change it there too; a test fails if the two lists differ.

## Limitations

Being upfront about what this doesn't handle well:

- **No conversation memory:** Each question is answered independently. There's no
follow-up/chat history, so "what about the second one?" won't know what "the
second one" refers to.
- **No OCR:** Scanned or image-only PDFs won't yield extractable text,
since text extraction is purely `pypdf`-based.
- **References-section filtering is a heuristic, not a parser:** It looks for a line reading
exactly "References" or "Bibliography" and cuts from there, which works well on standard
IEEE-style papers, but isn't guaranteed on every formatting style.
- **Retrieval-based by design, even though these documents are short enough to fit in Gemini's context window whole:** A
production tool optimizing purely for answer quality on a handful of short papers
might skip chunking and retrieval entirely.
This project deliberately implements the full RAG pipeline (chunking, embedding, vector search)
because demonstrating those mechanics was the point of building it; the tradeoff was made
consciously, not out of necessity.
- **Vector store isn't persisted between sessions:** Every upload rebuilds it from
scratch, which is intentional for a public multi-user demo (see below), but means
re-uploading the same papers re-embeds them each time.

## Notes on design decisions

- Each upload gets its own Chroma collection with a random name. Keeping the store in Gradio's
per-session `gr.State` isn't enough: in-memory Chroma stores in one process share a database, so
stores with the same collection name share their data. An earlier version leaked papers between
visitors this way; see [docs/bugs.md](docs/bugs.md).
- The Chroma store is kept in memory, not on disk. A visitor's collection is deleted when they
upload again, or by Gradio after they leave or two hours pass. The uploaded PDFs are deleted about
two hours after upload.
