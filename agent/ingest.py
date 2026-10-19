import re
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from chromadb.config import Settings

from .config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, DB_DIR

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _client() -> "chromadb.api.ClientAPI":
    return chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))


def _try_import_docling():
    """Try to import docling, return converter or None."""
    try:
        from docling.document_converter import DocumentConverter
        return DocumentConverter()
    except ImportError:
        return None


def parse_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading_path, content) sections at heading boundaries."""
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            heading = " > ".join(path) if path else "(top)"
            sections.append((heading, content))
        buffer.clear()

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            path = path[: level - 1] + [title]
        buffer.append(line)
    flush()
    return sections


def parse_pdf_sections(pdf_path: Path) -> list[tuple[str, str]]:
    """Extract text from PDF and create sections based on font size/style heuristics.
    
    Returns list of (heading_path, content) tuples similar to markdown parsing.
    """
    doc = fitz.open(pdf_path)
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    buffer: list[str] = []
    
    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            heading = " > ".join(path) if path else "(top)"
            sections.append((heading, content))
        buffer.clear()

    for page_num, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                line_text = ""
                max_font_size = 0
                is_bold = False
                for span in line["spans"]:
                    line_text += span["text"]
                    if span["size"] > max_font_size:
                        max_font_size = span["size"]
                    if "bold" in span["font"].lower():
                        is_bold = True
                line_text = line_text.strip()
                if not line_text:
                    continue
                
                # Heuristic: larger font size + bold = potential heading
                # Adjust thresholds as needed
                if max_font_size > 14 and is_bold and len(line_text) < 100:
                    flush()
                    # Determine heading level by font size
                    if max_font_size > 20:
                        level = 1
                    elif max_font_size > 17:
                        level = 2
                    else:
                        level = 3
                    path = path[: level - 1] + [line_text]
                else:
                    buffer.append(line_text)
            # Add page break as paragraph separator
            buffer.append("")
    
    flush()
    doc.close()
    return sections


def parse_pdf_sections_docling(pdf_path: Path) -> list[tuple[str, str]]:
    """Parse PDF using Docling for superior structure extraction (tables, layouts, OCR).
    
    Returns list of (heading_path, content) tuples.
    Requires: pip install docling
    """
    converter = _try_import_docling()
    if converter is None:
        raise ImportError("Docling not installed. Run: pip install docling")

    # Docling converts to structured document with markdown export
    result = converter.convert(str(pdf_path))
    markdown = result.document.export_to_markdown()

    # Reuse markdown parser for consistent heading-path chunking
    return parse_markdown_sections(markdown)


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split long text into overlapping chunks, preferring paragraph/newline breaks."""
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = text.rfind("\n\n", start, end)
            if cut == -1 or cut <= start + size // 2:
                cut = text.rfind("\n", start, end)
            if cut != -1 and cut > start + size // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_file(file_path: Path, parser: str = "auto") -> tuple[int, int]:
    """Ingest a markdown or PDF file. Returns (chunks_added, total_chunks_in_store).
    
    Args:
        file_path: Path to the file to ingest
        parser: "auto" (try Docling for PDF, fallback to PyMuPDF), "pymupdf", "docling", or "markdown"
    """
    source = file_path.name
    suffix = file_path.suffix.lower()

    collection = _client().get_or_create_collection(COLLECTION_NAME)

    existing = collection.get(where={"source": source})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    # Determine parser
    use_docling = False
    if suffix == ".pdf":
        if parser == "docling":
            use_docling = True
        elif parser == "auto":
            # Try Docling first for better quality, fallback to PyMuPDF
            try:
                raw_sections = parse_pdf_sections_docling(file_path)
            except (ImportError, Exception):
                raw_sections = parse_pdf_sections(file_path)
        elif parser == "pymupdf":
            raw_sections = parse_pdf_sections(file_path)
        else:
            raise ValueError(f"Unknown parser: {parser}")
    elif suffix in (".md", ".markdown", ".txt"):
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        raw_sections = parse_markdown_sections(text)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: .pdf, .md, .txt")

    # If we didn't set raw_sections yet (Docling path), it was set above
    if 'raw_sections' not in locals():
        if use_docling:
            raw_sections = parse_pdf_sections_docling(file_path)
        else:
            raw_sections = parse_pdf_sections(file_path)

    raw: list[tuple[str, str]] = []
    for heading, content in raw_sections:
        for piece in _split_text(content, CHUNK_SIZE, CHUNK_OVERLAP):
            raw.append((heading, piece))

    batch_size = 50
    added = 0
    for i in range(0, len(raw), batch_size):
        part = raw[i : i + batch_size]
        ids = [f"{source}::{i + j}" for j in range(len(part))]
        documents = [piece for _, piece in part]
        metadatas = [
            {"source": source, "heading": heading, "chunk_index": i + j}
            for j, (heading, _) in enumerate(part)
        ]
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        added += len(part)

    return added, collection.count()
