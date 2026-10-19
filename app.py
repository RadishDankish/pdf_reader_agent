"""
Streamlit Web UI for PDF Reader Agent — Personal Use Edition
A polished, feature-rich interface for chatting with your documents via RAG.
"""
import os
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

# Add project root to path for agent imports
ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from agent.agent import DocumentAgent
from agent.config import DOCS_DIR, DB_DIR, MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
from agent.ingest import ingest_file, parse_pdf_sections, parse_markdown_sections
from agent.retriever import Retriever

# ──────────────────────────────────────────────────────────────────────────────
# Constants & Paths
# ──────────────────────────────────────────────────────────────────────────────
HISTORY_DIR = ROOT / "data" / "history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

APP_TITLE = "📄 PDF Reader Agent"
APP_ICON = "📄"

# ──────────────────────────────────────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────────────────────────────────────
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "messages": [],                    # Current conversation
        "last_hits": [],                   # Last retrieval results
        "show_sources": False,             # Toggle source panels
        "current_session_id": None,        # Active history session
        "sessions": [],                    # List of saved sessions
        "sidebar_state": "expanded",       # Sidebar state
        "theme": "light",                  # Theme preference
        "settings_open": False,            # Settings panel
        "parser_choice": "auto",           # "auto", "pymupdf", "docling"
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Load session list on first run
    if not st.session_state.sessions:
        st.session_state.sessions = load_session_list()


# ──────────────────────────────────────────────────────────────────────────────
# Persistence Helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_session_list() -> list[dict]:
    """Load list of saved conversation sessions."""
    sessions = []
    for file in sorted(HISTORY_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
            sessions.append({
                "id": data.get("id", file.stem),
                "title": data.get("title", "Untitled"),
                "created": data.get("created", ""),
                "updated": data.get("updated", ""),
                "message_count": len(data.get("messages", [])),
                "file": file,
            })
        except Exception:
            continue
    return sessions


def save_session(session_id: str, title: str, messages: list[dict]) -> Path:
    """Save current conversation to disk."""
    now = datetime.now().isoformat()
    data = {
        "id": session_id,
        "title": title,
        "created": now,
        "updated": now,
        "messages": messages,
    }
    file = HISTORY_DIR / f"{session_id}.json"
    with open(file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return file


def load_session(session_id: str) -> Optional[dict]:
    """Load a conversation session."""
    file = HISTORY_DIR / f"{session_id}.json"
    if file.exists():
        with open(file, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def delete_session(session_id: str):
    """Delete a saved session."""
    file = HISTORY_DIR / f"{session_id}.json"
    if file.exists():
        file.unlink()
    st.session_state.sessions = load_session_list()


def export_conversation(messages: list[dict], format: str = "markdown") -> str:
    """Export conversation to markdown or JSON."""
    if format == "markdown":
        lines = [f"# Conversation Export — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]
        for msg in messages:
            role = "🧑 **You**" if msg["role"] == "user" else "🤖 **Assistant**"
            lines.append(f"## {role}\n\n{msg['content']}\n")
        return "\n".join(lines)
    else:
        return json.dumps(messages, ensure_ascii=False, indent=2)


# ──────────────────────────────────────────────────────────────────────────────
# Agent & Retrieval (Cached)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_agent() -> DocumentAgent:
    """Get cached DocumentAgent instance."""
    return DocumentAgent()


@st.cache_resource
def get_retriever() -> Retriever:
    """Get cached Retriever instance."""
    return Retriever()


def get_sources() -> dict[str, int]:
    """Get loaded document sources with chunk counts."""
    return get_retriever().sources()


def ingest_document(file_path: Path, parser: str = "auto") -> tuple[int, int]:
    """Ingest a document with optional parser override."""
    # For now, use built-in parser; Docling integration would go here
    return ingest_file(file_path)


# ──────────────────────────────────────────────────────────────────────────────
# UI Components
# ──────────────────────────────────────────────────────────────────────────────
def render_header():
    """Render the main header."""
    col1, col2, col3 = st.columns([1, 4, 1])
    with col1:
        st.markdown(f"# {APP_ICON}")
    with col2:
        st.markdown(f"# {APP_TITLE}")
    with col3:
        if st.button("🗂️ Sessions", help="Manage conversation history", use_container_width=True):
            st.session_state.sidebar_state = "expanded"
            st.rerun()


def render_sidebar():
    """Render the sidebar with document upload, sessions, and controls."""
    with st.sidebar:
        st.markdown("---")

        # ── Document Upload ──────────────────────────────────────────────
        st.subheader("📤 Add Document")
        uploaded = st.file_uploader(
            "Drag & drop PDF, Markdown, or Text",
            type=["pdf", "md", "markdown", "txt"],
            label_visibility="collapsed",
        )

        if uploaded:
            col1, col2 = st.columns([3, 1])
            with col1:
                parser = st.selectbox(
                    "Parser",
                    ["auto", "pymupdf", "docling"],
                    index=0,
                    help="Docling = better tables/layouts (slower). PyMuPDF = faster.",
                    label_visibility="collapsed",
                )
            with col2:
                if st.button("Ingest", type="primary", use_container_width=True):
                    with st.spinner(f"Ingesting {uploaded.name}..."):
                        try:
                            # Save to data/docs
                            DOCS_DIR.mkdir(parents=True, exist_ok=True)
                            file_path = DOCS_DIR / uploaded.name
                            with open(file_path, "wb") as f:
                                f.write(uploaded.getbuffer())
                            added, total = ingest_document(file_path, parser)
                            st.toast(f"✅ {added} chunks added (total: {total})", icon="🎉")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed: {e}")

        st.markdown("---")

        # ── Loaded Documents ─────────────────────────────────────────────
        st.subheader("📚 Your Library")
        sources = get_sources()
        if sources:
            for name, count in sources.items():
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"`{name}` — **{count}** chunks")
                with col2:
                    if st.button("🗑️", key=f"del_{name}", help="Remove document"):
                        try:
                            retriever = get_retriever()
                            existing = retriever._collection.get(where={"source": name})
                            if existing["ids"]:
                                retriever._collection.delete(ids=existing["ids"])
                            st.toast(f"Removed {name}", icon="🗑️")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed: {e}")
        else:
            st.caption("No documents yet. Upload one above!")

        st.markdown("---")

        # ── Conversation History ─────────────────────────────────────────
        st.subheader("💬 Conversations")

        # New chat button
        if st.button("➕ New Chat", use_container_width=True):
            start_new_session()

        st.caption("History")
        for sess in st.session_state.sessions[:10]:  # Show last 10
            col1, col2 = st.columns([5, 1])
            with col1:
                is_active = st.session_state.current_session_id == sess["id"]
                label = f"{'▶ ' if is_active else ''}{sess['title']}"
                if st.button(label, key=f"sess_{sess['id']}", use_container_width=True):
                    load_conversation(sess["id"])
            with col2:
                if st.button("🗑️", key=f"dels_{sess['id']}", help="Delete"):
                    delete_session(sess["id"])
                    if st.session_state.current_session_id == sess["id"]:
                        start_new_session()
                    st.rerun()

        st.markdown("---")

        # ── Settings ─────────────────────────────────────────────────────
        with st.expander("⚙️ Settings", expanded=st.session_state.settings_open):
            st.session_state.settings_open = True

            # Model info
            st.caption(f"Model: `{MODEL_NAME}`")

            # Retrieval settings
            st.number_input("Top-K", 1, 20, TOP_K, key="top_k", help="Chunks to retrieve")
            st.number_input("Chunk size", 200, 4000, CHUNK_SIZE, 100, key="chunk_size")
            st.number_input("Chunk overlap", 0, 500, CHUNK_OVERLAP, 50, key="chunk_overlap")

            # UI settings
            st.checkbox("Show sources by default", key="show_sources")
            st.selectbox("Theme", ["light", "dark"], key="theme", index=0 if st.session_state.theme == "light" else 1)

            # Export
            if st.session_state.messages:
                st.download_button(
                    "💾 Export Markdown",
                    export_conversation(st.session_state.messages, "markdown"),
                    file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                st.download_button(
                    "💾 Export JSON",
                    export_conversation(st.session_state.messages, "json"),
                    file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                    use_container_width=True,
                )

            # Danger zone
            with st.expander("🗑️ Danger Zone"):
                if st.button("Clear ALL documents", type="secondary"):
                    if st.checkbox("I understand this deletes the vector store"):
                        try:
                            retriever = get_retriever()
                            retriever._collection.delete(where={})
                            st.toast("Vector store cleared", icon="🧹")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed: {e}")

        st.markdown("---")
        st.caption(f"v1.0 · Local RAG · {MODEL_NAME.split('/')[-1]}")


def start_new_session():
    """Start a fresh conversation session."""
    session_id = str(uuid.uuid4())[:8]
    st.session_state.current_session_id = session_id
    st.session_state.messages = []
    st.session_state.last_hits = []
    get_agent().reset()
    # Save immediately so it appears in list
    save_session(session_id, f"Chat {datetime.now().strftime('%m/%d %H:%M')}", [])
    st.session_state.sessions = load_session_list()
    st.rerun()


def load_conversation(session_id: str):
    """Load a saved conversation."""
    data = load_session(session_id)
    if data:
        st.session_state.current_session_id = session_id
        st.session_state.messages = data.get("messages", [])
        st.session_state.last_hits = []
        agent = get_agent()
        agent.reset()
        # Restore history into agent
        for msg in data.get("messages", []):
            if msg["role"] == "user":
                agent.history.append({"role": "user", "content": msg["content"]})
            else:
                agent.history.append({"role": "assistant", "content": msg["content"]})
        st.rerun()


def save_current_session():
    """Save current conversation to disk."""
    if st.session_state.current_session_id and st.session_state.messages:
        # Auto-generate title from first user message
        first_user = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), "Untitled")
        title = first_user[:50] + ("..." if len(first_user) > 50 else "")
        save_session(st.session_state.current_session_id, title, st.session_state.messages)
        st.session_state.sessions = load_session_list()


def render_chat():
    """Render the main chat area."""
    agent = get_agent()

    # Empty state
    if not get_sources():
        st.info("👈 Upload a document from the sidebar to get started!")
        st.markdown("""
        ### How it works
        1. **Upload** a PDF, Markdown, or Text file
        2. **Ingest** — splits into semantic chunks, embeds locally (free, private)
        3. **Ask questions** — retrieves relevant excerpts, answers with citations
        4. **Verify** — click "Sources" to see exact text used
        """)
        return

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Show sources for assistant messages
            if msg["role"] == "assistant" and st.session_state.show_sources and st.session_state.last_hits:
                render_sources_panel(st.session_state.last_hits, key_suffix=msg.get("id", ""))

    # Chat input
    if prompt := st.chat_input("Ask about your documents... (Shift+Enter for new line)"):
        handle_user_message(prompt, agent)


def render_sources_panel(hits: list[dict], key_suffix: str = ""):
    """Render expandable source panels."""
    with st.expander("📖 Sources", expanded=True):
        for i, hit in enumerate(hits, 1):
            distance_color = "🟢" if hit["distance"] < 1.0 else "🟡" if hit["distance"] < 1.3 else "🔴"
            st.markdown(f"""
            <div style="background:#fff3e0;border:1px solid #ffb74d;border-radius:8px;padding:12px;margin:8px 0;">
                <strong>{distance_color} [{i}] {hit['source']} › {hit['heading']}</strong>
                <span style="float:right;color:#e65100;font-size:0.85em;">distance: {hit['distance']:.3f}</span>
                <div style="margin-top:8px;white-space:pre-wrap;font-family:monospace;font-size:0.9em;">{hit['text'][:800]}{'...' if len(hit['text']) > 800 else ''}</div>
            </div>
            """, unsafe_allow_html=True)


def handle_user_message(prompt: str, agent: DocumentAgent):
    """Process user message and stream response."""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt, "id": str(uuid.uuid4())[:8]})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            hits = agent.retrieve(prompt)
            st.session_state.last_hits = hits

        # Stream answer
        response_placeholder = st.empty()
        full_response = ""
        for token in agent.answer_stream(prompt, hits):
            full_response += token
            response_placeholder.markdown(full_response + "▌")
        response_placeholder.markdown(full_response)

        # Show sources if enabled
        if st.session_state.show_sources and hits:
            render_sources_panel(hits)

    # Save assistant response
    msg_id = str(uuid.uuid4())[:8]
    st.session_state.messages.append({"role": "assistant", "content": full_response, "id": msg_id})

    # Auto-save session
    save_current_session()


def render_footer():
    """Render footer with shortcuts hint."""
    st.markdown("---")
    st.markdown(
        "<center style='color:#888;font-size:0.85em;'>"
        "Shortcuts: <kbd>Ctrl</kbd>+<kbd>Enter</kbd> Send • "
        "<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>S</kbd> Sources • "
        "<kbd>Ctrl</kbd>+<kbd>N</kbd> New Chat"
        "</center>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="PDF Reader Agent",
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state=st.session_state.get("sidebar_state", "expanded"),
        menu_items={
            "Get Help": None,
            "Report a bug": None,
            "About": "Local RAG chatbot — private, free, yours.",
        },
    )

    # Custom CSS + Keyboard shortcuts
    st.markdown("""
    <style>
        /* Chat bubbles */
        .stChatMessage { border-radius: 12px !important; }
        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-thumb { background: #ccc; border-radius: 3px; }
        ::-webkit-scrollbar-thumb:hover { background: #aaa; }
        /* Toast position */
        .stToast { bottom: 80px !important; }
        /* Hide Streamlit branding */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header { visibility: hidden; }
        /* Focus styles for accessibility */
        button:focus-visible, [role="button"]:focus-visible {
            outline: 2px solid #1976d2 !important;
            outline-offset: 2px !important;
        }
    </style>
    <script>
    // Keyboard shortcuts
    document.addEventListener('keydown', function(e) {
        // Ctrl/Cmd + Enter = Send message (when focused on chat input)
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            const sendBtn = document.querySelector('button[data-testid="stChatInputSendButton"]');
            if (sendBtn && !sendBtn.disabled) {
                sendBtn.click();
                e.preventDefault();
            }
        }
        // Ctrl/Cmd + Shift + S = Toggle sources
        if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'S') {
            const sourcesBtn = Array.from(document.querySelectorAll('button')).find(
                b => b.textContent.includes('Sources') || b.textContent.includes('sources')
            );
            if (sourcesBtn) { sourcesBtn.click(); e.preventDefault(); }
        }
        // Ctrl/Cmd + N = New chat
        if ((e.ctrlKey || e.metaKey) && e.key === 'n') {
            const newBtn = Array.from(document.querySelectorAll('button')).find(
                b => b.textContent.includes('New Chat') || b.textContent.includes('new chat')
            );
            if (newBtn) { newBtn.click(); e.preventDefault(); }
        }
        // Escape = Close sidebar/expanders
        if (e.key === 'Escape') {
            const closeBtn = document.querySelector('[data-testid="stSidebarCollapseButton"]');
            if (closeBtn) { closeBtn.click(); }
        }
    });
    </script>
    """, unsafe_allow_html=True)

    init_session_state()

    # Auto-start first session if none
    if st.session_state.current_session_id is None:
        start_new_session()

    render_header()
    render_sidebar()
    render_chat()
    render_footer()


if __name__ == "__main__":
    main()