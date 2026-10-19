# PDF Reader Agent

A local-first RAG (Retrieval-Augmented Generation) chatbot for chatting with your PDF, Markdown, and Text documents. Features both a **Streamlit web UI** and a **rich CLI**, with persistent conversations, source citations, and fully local embeddings.

## ✨ Features

- **Native PDF parsing** — No manual conversion needed (PyMuPDF + optional Docling)
- **Dual interface** — Streamlit web UI + terminal CLI
- **Persistent conversations** — Auto-saved, searchable history
- **Source transparency** — Every answer cites exact document chunks
- **Local embeddings** — Free, private, offline (ONNX MiniLM-L6-v2 via ChromaDB)
- **Free LLM via OpenRouter** — Automatic failover across free models
- **Document management** — Upload, list, delete, re-ingest from UI

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- OpenRouter API key (free at [openrouter.ai](https://openrouter.ai/keys))

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/pdf_reader_agent.git
cd pdf_reader_agent

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env with your OPENROUTER_API_KEY
```

### Run Web UI (Recommended)
```bash
streamlit run app.py
# Opens http://localhost:8501
```

### Run CLI
```bash
python -m agent.cli
```

## 📖 Usage

1. **Upload documents** — Drag & drop PDF, Markdown, or Text files in the sidebar
2. **Ingest** — Click "Ingest" to process (splits into chunks, embeds locally)
3. **Chat** — Ask questions in natural language
4. **Verify** — Click "Sources" to see exact chunks used for each answer
5. **History** — Past conversations auto-saved in sidebar

## 🛠️ Configuration

Edit `.env` or set environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | *required* | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | Primary model |
| `CHUNK_SIZE` | `1200` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K` | `5` | Chunks to retrieve per query |
| `HISTORY_MESSAGES` | `12` | Conversation turns to remember |

## 🧠 How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  PDF/MD/TXT │────▶│  Chunk &     │────▶│  ChromaDB       │
│  Document   │     │  Embed       │     │  (HNSW index)   │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
┌─────────────┐     ┌──────────────┐     ┌────────▼────────┐
│  Answer +   │◀────│  LLM (Free)  │◀────│  Retrieve Top-K │
│  Citations  │     │  (OpenRouter)│     │  + Build Prompt │
└─────────────┘     └──────────────┘     └─────────────────┘
```

**Two phases:**
1. **Ingestion** (once): Parse → Chunk → Embed → Persist
2. **Query** (per question): Embed query → ANN search → Prompt → Stream

## 📁 Project Structure

```
pdf_reader_agent/
├── app.py                 # Streamlit Web UI
├── requirements.txt       # Dependencies
├── .env.example          # Environment template
├── INTERVIEW_PREP.md     # Technical deep-dive for interviews
├── agent/
│   ├── config.py         # Settings & constants
│   ├── ingest.py         # PDF/MD parsing + chunking
│   ├── retriever.py      # ChromaDB search wrapper
│   ├── llm.py            # OpenRouter client + failover
│   ├── agent.py          # RAG orchestration
│   └── cli.py            # Rich terminal interface
└── data/
    ├── docs/             # Uploaded documents
    ├── db/               # ChromaDB vector store (gitignored)
    └── history/          # Saved conversations (gitignored)
```

## 🔧 Optional: Better PDF Parsing with Docling

For complex documents (tables, multi-column layouts, scanned PDFs):

```bash
pip install docling
```

Then select "docling" parser in the web UI sidebar. Falls back to PyMuPDF automatically if unavailable.

## 📝 Interview Prep

See [`INTERVIEW_PREP.md`](INTERVIEW_PREP.md) for a comprehensive technical deep-dive covering:
- Architecture & data flow
- Design decisions & trade-offs
- Component walkthroughs
- Bugs & challenges (STAR format)
- Likely interview Q&A
- Demo scripts

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch
3. Make your changes
4. Run tests: `python test_e2e.py` (if available)
5. Submit a PR

## 📄 License

MIT License — feel free to use, modify, and distribute.

## 🙏 Acknowledgments

- [ChromaDB](https://www.trychroma.com/) — Embedded vector database
- [PyMuPDF](https://pymupdf.readthedocs.io/) — Fast PDF parsing
- [Docling](https://github.com/docling-project/docling) — Advanced document understanding
- [Streamlit](https://streamlit.io/) — Rapid web app framework
- [OpenRouter](https://openrouter.ai/) — Free LLM gateway
- [Rich](https://rich.readthedocs.io/) — Beautiful terminal output