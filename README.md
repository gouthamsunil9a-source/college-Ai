# CollegeAI — Your Intelligent Academic Assistant

**Your academic knowledge, one conversation away.**

CollegeAI is a local-first PDF research assistant with a responsive Streamlit
interface. It extracts page text with PyPDF, chunks it with LangChain, embeds
it with Ollama's `nomic-embed-text`, stores vectors in Chroma or FAISS, and
answers questions with a configurable local chat model. Answers cite the
retrieved PDF pages that the model actually referenced.

## What changed from the original scripts

- PDF loading, chunking, storage, retrieval, prompts, and chat now have separate
  modules instead of duplicated ingestion and chat code.
- The old FAISS script accidentally contained both an index builder and a chat
  loop, and loaded pickle data with dangerous deserialization enabled.
- Stable chunk IDs and a manifest make repeat builds skip unchanged PDFs,
  replace changed source files, and verify that the embedding model matches.
- PDF files are parsed and indexed one at a time; unchanged PDFs are skipped
  before extraction and embedding, keeping peak memory bounded by one source PDF.
- Damaged, encrypted, empty, and image-only PDFs are reported and skipped so
  other readable PDFs can still be indexed.
- Retrieval can use similarity plus a relevance threshold or MMR. The model
  receives source-labeled passages, is told to treat PDF text as untrusted data,
  and only source tags it actually cites are displayed.
- Local chat history is bounded and can be cleared with `/clear`.
- The Streamlit UI adds document upload and management, an index dashboard,
  session history, source cards, and session-level model/retrieval settings.

The existing Chroma database is left untouched, but the new app uses its own
`college_rag` collection. Build the new index once before chatting.

## Requirements

- Python 3.10 or newer
- Streamlit 1.40 or newer (installed from `requirements.txt`)
- [Ollama](https://ollama.com/) installed and running locally
- Enough memory for the chosen local models

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Start the Ollama service in one terminal and leave it running:

```bash
ollama serve
```

In another terminal, download the models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

Copy `.env.example` to `.env` (`cp .env.example .env`) and adjust settings if
needed. The defaults use the `pdfs/` folder, Chroma, 700-character chunks, and
100-character overlap. All relative paths resolve from the project directory.

## Launch the application

```bash
streamlit run app.py
```

CollegeAI opens in your browser. The sidebar switches between:

- **Chat** — ask questions, use suggested prompts, copy or regenerate answers,
  give feedback, and inspect cited source snippets.
- **Documents** — drag in multiple PDFs, search the library, view processing
  status/page/chunk counts, re-index, download cited files, or delete a PDF and
  its vectors.
- **Knowledge Base** — see document/page/chunk totals, active models, database
  path, and last indexing activity.
- **Settings** — select Chroma or FAISS, change the chat model, temperature,
  Top K, retrieval strategy/threshold, optional local reranking, appearance,
  and conversation memory. These controls are session-scoped; edit `.env` for
  persistent defaults.

The interface calls the existing Python RAG services directly; uploads are
saved under `pdfs/`, and indexing, retrieval, citations, and deletion use the
same backend as the terminal tools. By default, Ollama runs locally. If
`OLLAMA_BASE_URL` points to a remote server, retrieved context is sent there.

## Build or update the index

Put PDF files in `pdfs/` (nested folders are supported), then run:

```bash
python build_database.py
```

Unchanged PDFs are skipped. Changed PDFs are replaced automatically. Force
re-indexing all readable files with:

```bash
python build_database.py --force
```

Choose FAISS instead of Chroma by setting `RAG_VECTOR_STORE=faiss` in `.env`,
or run the compatibility command:

```bash
python faissdb.py
```

The existing `chdb.py` remains a Chroma builder. Remove an indexed PDF using
its filename (or relative path under `pdfs/`):

```bash
python build_database.py --delete circular_001.pdf
```

FAISS's LangChain persistence format contains a Python pickle. The application
loads it only from the configured local index directory; never use an index
directory supplied by an untrusted source. Chroma is the safer default.

## Terminal chat

```bash
python chat.py
```

The legacy `python chatbot.py` command still launches the same chat interface.
Use `/clear` to clear conversation history, `/help` for commands, and `/quit`
to exit. The app reports an Ollama connection or model error instead of
silently returning an empty answer.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `RAG_VECTOR_STORE` | `chroma` | `chroma` or `faiss` |
| `RAG_PDF_DIR` | `pdfs` | Input directory |
| `RAG_CHROMA_DIR` / `RAG_FAISS_DIR` | `chroma_db` / `faiss_db` | Persistent index locations |
| `RAG_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model; must match the built index |
| `RAG_LLM_MODEL` | `llama3.2` | Local answer model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `RAG_TEMPERATURE` | `0` | LLM sampling temperature |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `700` / `100` | Chunking parameters in characters |
| `RAG_BATCH_SIZE` | `32` | Chunks per embedding/store operation |
| `RAG_RETRIEVAL_K` | `5` | Number of retrieved chunks |
| `RAG_RETRIEVAL_STRATEGY` | `similarity` | `similarity` or `mmr` |
| `RAG_SCORE_THRESHOLD` | `0.2` | Similarity relevance-score floor; only used with similarity |
| `RAG_MMR_FETCH_K` | `20` | Candidate count for MMR |
| `RAG_RERANKING_ENABLED` | `false` | Use local Ollama to rerank candidate passages |
| `RAG_RERANK_CANDIDATES` | `10` | Maximum candidates sent to the local reranker |
| `RAG_CONVERSATION_TURNS` | `4` | Number of recent turns retained in memory |

### Chunk-size trade-offs

Smaller chunks tend to improve pinpoint retrieval and reduce irrelevant
context, but can separate a fact from its explanation. Larger chunks preserve
more context and reduce the number of vectors, but may dilute relevance and
use more of the model's context window. Overlap helps preserve boundary
information, at the cost of extra embedding, storage, and duplicate text.
Tune the values against the length and structure of your college documents.

MMR favors diversity among retrieved passages; similarity thresholding removes
weak matches. They are alternatives. Optional LLM reranking uses the configured
local chat model for a second relevance pass and adds latency; enable it only
when its quality improvement on your PDFs justifies the extra inference.
Hybrid search is not enabled by default because it needs an additional lexical
index and document-specific evaluation.

## Tests

The focused unit tests do not require a running Ollama server:

```bash
python -m unittest discover -s tests -v
```

The first index build and each chat session do require Ollama and the models
listed above. Logs are written to `logs/college_rag.log` and the terminal.

## Project layout

```text
app.py                         Streamlit entrypoint
build_database.py              CLI index builder
chat.py                        Terminal chat
src/
  application.py               Shared upload/index/chat services
  chatbot.py                   Grounded answer generation and citations
  config.py                    Environment settings
  pdf_loader.py                Safe page extraction and incremental discovery
  retriever.py                 Similarity/MMR retrieval and citations
  vector_store.py              Persistent Chroma/FAISS indexes
  frontend/
    app.py                     Streamlit routing and session state
    styles/main.css            Responsive design system
    components/                Sidebar, chat, source, document, settings, dashboard
tests/
  test_rag_core.py             Backend unit tests
```
