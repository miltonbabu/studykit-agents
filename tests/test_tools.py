from __future__ import annotations

import pytest

from src.tools import DocumentChunk, DocumentError, load_document, search_document


def _tiny_pdf(text: str = "Transformer attention notes") -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def test_markdown_is_loaded_with_source_metadata() -> None:
    chunks = load_document("notes.md", "# Attention\n\nQueries, keys, and values power self-attention.")

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "chunk-0001"
    assert chunks[0].source == "notes.md"
    assert chunks[0].page is None
    assert "self-attention" in chunks[0].text


def test_pdf_text_is_extracted_with_a_one_based_page_number() -> None:
    chunks = load_document("transformers.pdf", _tiny_pdf())

    assert len(chunks) == 1
    assert chunks[0].page == 1
    assert "attention" in chunks[0].text.lower()


def test_long_text_becomes_multiple_stable_chunks() -> None:
    sentence = "Gradient descent updates model parameters using a loss gradient. "
    chunks = load_document("long.txt", sentence * 80, max_chars=250, overlap=50)

    assert len(chunks) > 2
    assert [chunk.chunk_id for chunk in chunks] == [
        f"chunk-{index:04d}" for index in range(1, len(chunks) + 1)
    ]
    assert all(len(chunk.text) <= 250 for chunk in chunks)


def test_search_ranks_the_relevant_chunk_first() -> None:
    chunks = [
        DocumentChunk("chunk-0001", "a.txt", None, "Gradient descent updates parameters using gradients from a loss."),
        DocumentChunk("chunk-0002", "b.txt", None, "TCP uses acknowledgements and retransmission for reliable delivery."),
        DocumentChunk("chunk-0003", "c.txt", None, "A primary key uniquely identifies each row in a relational table."),
    ]

    results = search_document("How does gradient descent update parameters?", chunks, top_k=2)

    assert results
    assert results[0]["chunk_id"] == "chunk-0001"
    assert results[0]["source"] == "a.txt"
    assert results[0]["score"] > 0
    assert len(results) <= 2


def test_search_returns_nothing_when_no_terms_match() -> None:
    chunks = [DocumentChunk("chunk-0001", "a.txt", None, "Queries, keys, and values drive attention.")]

    assert search_document("photosynthesis chlorophyll", chunks) == []


@pytest.mark.parametrize("filename", ["image.png", "archive.zip", "document"])
def test_unsupported_files_are_rejected(filename: str) -> None:
    with pytest.raises(DocumentError, match="supported"):
        load_document(filename, b"some text")


def test_empty_and_oversized_documents_are_rejected() -> None:
    with pytest.raises(DocumentError, match="empty"):
        load_document("empty.txt", b"   ")
    with pytest.raises(DocumentError, match="2 MB"):
        load_document("large.txt", b"a" * (2 * 1024 * 1024 + 1))
