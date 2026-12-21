from typing import Any


class DocumentChunker:
    """Split extracted document text into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 150,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")

        if overlap < 0:
            raise ValueError("overlap cannot be negative.")

        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: dict[str, Any]) -> list[dict[str, Any]]:
        text = document.get("text", "")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document text is required.")

        filename = document.get("filename", "unknown")

        chunks = []
        start = 0
        chunk_index = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            if end < text_length:
                boundary = text.rfind(" ", start, end)

                if boundary > start + self.chunk_size // 2:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": f"{filename}:{chunk_index}",
                    "filename": filename,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "start_char": start,
                    "end_char": end,
                })

            if end >= text_length:
                break

            next_start = end - self.overlap

            if next_start <= start:
                next_start = end

            start = next_start
            chunk_index += 1

        return chunks


document_chunker = DocumentChunker()
