"""knowledge/chunker.py

Two chunking strategies per UNILOAN_ARCHITECTURE_DESIGN.md Layer 4:
- Semantic clause-boundary chunking for policy/regulatory manuals.
- Fixed, field-aligned chunking for application forms (already structured
  by upstream OCR/parsing; no splitting needed, just atomization).

Re-running this on the same source with the same config must produce stable
chunk_ids, so downstream LTM upserts are idempotent.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable

from knowledge.schemas import Chunk, ChunkMetadata, SourceType

# Matches clause headers like "Section 7(a)(3)", "§ 120.150", "Part III.2.1"
_CLAUSE_HEADER_RE = re.compile(
    r"(?m)^(?:§\s?[\d.]+|Section\s+\d+[\w().]*|Part\s+[IVXLC]+\.\d+(?:\.\d+)*)"
    r"\b.*$"
)

DEFAULT_MAX_CHUNK_CHARS = 1800
DEFAULT_OVERLAP_CHARS = 200


def _stable_chunk_id(source_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_id}:{index}:{text[:64]}".encode()).hexdigest()[:16]
    return f"chk_{source_id}_{index:04d}_{digest}"


def _split_oversized_clause(
    text: str, max_chars: int, overlap: int
) -> list[str]:
    """Recursive character split for any single clause that exceeds max_chars.

    Falls back to paragraph boundaries, then sentence boundaries, then a
    hard character cut as the last resort.
    """
    if len(text) <= max_chars:
        return [text]

    for separator in ["\n\n", ". ", " "]:
        parts = text.split(separator)
        if len(parts) > 1:
            chunks: list[str] = []
            current = ""
            for part in parts:
                candidate = current + (separator if current else "") + part
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = part
            if current:
                chunks.append(current)

            if overlap > 0 and len(chunks) > 1:
                overlapped = [chunks[0]]
                for i in range(1, len(chunks)):
                    tail = chunks[i - 1][-overlap:]
                    overlapped.append(tail + separator + chunks[i])
                return overlapped
            return chunks

    # Last resort: hard cut, no natural boundary found.
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars - overlap)]


def chunk_policy_document(
    source_id: str,
    full_text: str,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Semantic clause-boundary chunking.

    Splits on detected clause headers first (preserves legal unit integrity),
    then recursively splits any clause that still exceeds max_chunk_chars.
    """
    headers = list(_CLAUSE_HEADER_RE.finditer(full_text))

    if not headers:
        # No detectable clause structure — treat the whole document as one
        # clause and fall through to recursive splitting.
        raw_clauses: list[tuple[str | None, str]] = [(None, full_text)]
    else:
        raw_clauses = []
        for i, match in enumerate(headers):
            start = match.start()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(full_text)
            clause_id = match.group().strip()
            raw_clauses.append((clause_id, full_text[start:end].strip()))

    chunks: list[Chunk] = []
    idx = 0
    for clause_id, clause_text in raw_clauses:
        if not clause_text:
            continue
        for piece in _split_oversized_clause(clause_text, max_chunk_chars, overlap_chars):
            chunks.append(
                Chunk(
                    chunk_id=_stable_chunk_id(source_id, idx, piece),
                    text=piece,
                    metadata=ChunkMetadata(
                        source_id=source_id,
                        source_type=SourceType.POLICY_MANUAL,
                        clause_id=clause_id,
                    ),
                )
            )
            idx += 1
    return chunks


def chunk_application_form(
    source_id: str, fields: dict[str, str]
) -> list[Chunk]:
    """Fixed, field-aligned chunking.

    Each form field becomes one atomic chunk. No splitting logic needed —
    the schema is already known. One chunk per field keeps Term Extractor's
    question-focused retrieval precise (it asks for one field at a time).
    """
    chunks: list[Chunk] = []
    for idx, (field_name, value) in enumerate(fields.items()):
        text = f"{field_name}: {value}"
        chunks.append(
            Chunk(
                chunk_id=_stable_chunk_id(source_id, idx, text),
                text=text,
                metadata=ChunkMetadata(
                    source_id=source_id,
                    source_type=SourceType.APPLICATION_FORM,
                    field_name=field_name,
                ),
            )
        )
    return chunks


def chunk_documents(
    documents: Iterable[tuple[str, SourceType, str | dict[str, str]]]
) -> list[Chunk]:
    """Batch entry point used by ingest.py.

    Each item is (source_id, source_type, content). For POLICY_MANUAL /
    REGULATORY_TEXT, content is the full text string. For APPLICATION_FORM,
    content is the parsed field dict.
    """
    all_chunks: list[Chunk] = []
    for source_id, source_type, content in documents:
        if source_type in (SourceType.POLICY_MANUAL, SourceType.REGULATORY_TEXT):
            assert isinstance(content, str)
            all_chunks.extend(chunk_policy_document(source_id, content))
        elif source_type == SourceType.APPLICATION_FORM:
            assert isinstance(content, dict)
            all_chunks.extend(chunk_application_form(source_id, content))
        else:
            raise ValueError(f"Unsupported source_type for chunking: {source_type}")
    return all_chunks
