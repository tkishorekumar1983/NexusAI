import math
import re
from collections import Counter
from typing import Any


class DocumentRetriever:
    """Lightweight keyword-based retrieval over document chunks."""

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())

    def search(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A non-empty search query is required.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if not chunks:
            return []

        query_terms = set(self._tokenize(query))
        if not query_terms:
            return []

        tokenized_chunks = [
            self._tokenize(chunk.get("text", ""))
            for chunk in chunks
        ]

        document_frequency = Counter()
        for tokens in tokenized_chunks:
            document_frequency.update(set(tokens))

        total_documents = len(chunks)
        scored_results = []

        for chunk, tokens in zip(chunks, tokenized_chunks):
            if not tokens:
                continue

            term_counts = Counter(tokens)
            document_length = len(tokens)
            score = 0.0

            for term in query_terms:
                frequency = term_counts.get(term, 0)
                if frequency == 0:
                    continue

                df = document_frequency[term]
                inverse_frequency = math.log(
                    1 + (total_documents - df + 0.5) / (df + 0.5)
                )

                score += inverse_frequency * (
                    frequency * 2.2
                ) / (
                    frequency + 1.2 * (
                        0.25 + 0.75 * document_length / 100
                    )
                )

            if score > 0:
                scored_results.append({
                    **chunk,
                    "relevance_score": round(score, 6),
                })

        scored_results.sort(
            key=lambda item: item["relevance_score"],
            reverse=True,
        )

        return scored_results[:top_k]


document_retriever = DocumentRetriever()
