"""Local lexical and embedding redundancy checks for generated study items."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Protocol


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_SIMILARITY_THRESHOLD = 0.86
DEFAULT_HYBRID_THRESHOLD = 0.78
DEFAULT_MIN_JACCARD = 0.18
DEFAULT_MIN_CONTAINMENT = 0.38

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    {
        "a", "about", "according", "after", "all", "also", "an", "and", "answer",
        "any", "are", "as",
        "at", "be", "before", "between", "both", "but", "by", "can", "could",
        "correct", "did", "do", "does", "during", "each", "either", "every",
        "explanation", "first", "for", "from", "how", "if", "in", "into", "is",
        "it", "its", "may",
        "might", "more", "most", "neither", "no", "not", "of", "on", "one",
        "note", "notes", "only", "or", "over", "question", "should", "so", "some",
        "such", "than", "that",
        "the", "then", "this", "three", "through", "to", "two", "under",
        "very", "was", "were", "what", "when", "where", "which", "while",
        "who", "why", "with", "within", "would",
    }
)


class SemanticGuardError(RuntimeError):
    """Raised when the local embedding model cannot run."""


class DuplicateGuard(Protocol):
    """Interface used by the workflow to check a generated study set."""

    def check(
        self,
        *,
        quiz: list[dict[str, Any]],
        flashcards: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return a serializable guard report with any duplicate findings."""


class DisabledDuplicateGuard:
    """No-op guard for deterministic tests and fake-mode demos."""

    def check(
        self,
        *,
        quiz: list[dict[str, Any]],
        flashcards: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "status": "disabled",
            "model": None,
            "similarity_threshold": None,
            "hybrid_threshold": None,
            "checked_count": len(quiz) + len(flashcards),
            "flagged": [],
        }


class LocalSemanticDuplicateGuard:
    """Find likely redundant items with local embeddings plus lexical overlap.

    The model runs on the local CPU through FastEmbed and is loaded lazily, so
    importing the app or running unrelated tests never downloads weights. Quiz
    questions are compared with earlier quiz questions, and flashcards with
    earlier flashcards. Keeping those collections separate allows a flashcard
    to reinforce a fact tested by a question without being rejected.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        hybrid_threshold: float = DEFAULT_HYBRID_THRESHOLD,
        min_jaccard: float = DEFAULT_MIN_JACCARD,
        min_containment: float = DEFAULT_MIN_CONTAINMENT,
        embedder: Embedder | None = None,
    ) -> None:
        if not 0 < hybrid_threshold <= similarity_threshold <= 1:
            raise ValueError("Similarity thresholds must satisfy 0 < hybrid <= strong <= 1.")
        if not 0 <= min_jaccard <= 1 or not 0 <= min_containment <= 1:
            raise ValueError("Lexical thresholds must be between 0 and 1.")
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.hybrid_threshold = hybrid_threshold
        self.min_jaccard = min_jaccard
        self.min_containment = min_containment
        self._embedder = embedder
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self.model_name)
            except Exception as exc:  # pragma: no cover - depends on local model cache
                raise SemanticGuardError(
                    "The local embedding model could not be loaded. Install the requirements "
                    "and allow the first run to download the model, then try again."
                ) from exc
        return self._model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            if self._embedder is not None:
                raw_vectors = self._embedder(texts)
                vectors = [[float(value) for value in vector] for vector in raw_vectors]
            else:
                vectors = [
                    [float(value) for value in vector]
                    for vector in self._load_model().embed(texts, batch_size=16)
                ]
        except SemanticGuardError:
            raise
        except Exception as exc:
            raise SemanticGuardError(
                "The local embedding model failed while checking generated items."
            ) from exc
        if len(vectors) != len(texts) or not vectors or not vectors[0]:
            raise SemanticGuardError("The local embedding model returned an invalid vector set.")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise SemanticGuardError("The local embedding model returned inconsistent vector sizes.")
        return vectors

    def check(
        self,
        *,
        quiz: list[dict[str, Any]],
        flashcards: list[dict[str, Any]],
    ) -> dict[str, Any]:
        findings = self._check_kind(quiz, item_type="question")
        findings.extend(self._check_kind(flashcards, item_type="flashcard"))
        return {
            "status": "completed",
            "model": self.model_name,
            "similarity_threshold": self.similarity_threshold,
            "hybrid_threshold": self.hybrid_threshold,
            "checked_count": len(quiz) + len(flashcards),
            "flagged": findings,
        }

    def _check_kind(
        self,
        items: list[dict[str, Any]],
        *,
        item_type: str,
    ) -> list[dict[str, Any]]:
        if len(items) < 2:
            return []
        texts = [self.item_text(item, item_type=item_type) for item in items]
        vectors = self._embed(texts)
        token_sets = [self._tokens(text) for text in texts]
        accepted: list[int] = []
        findings: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            matches: list[tuple[tuple[float, float, float], int, dict[str, Any]]] = []
            for previous in accepted:
                signal = self._signals(
                    vectors[index],
                    vectors[previous],
                    token_sets[index],
                    token_sets[previous],
                )
                if signal is not None:
                    matches.append(
                        (
                            (
                                signal["similarity"],
                                signal["lexical_containment"],
                                signal["lexical_jaccard"],
                            ),
                            previous,
                            signal,
                        )
                    )
            if not matches:
                accepted.append(index)
                continue
            _, previous, signal = max(matches, key=lambda match: match[0])
            earlier = items[previous]
            finding = {
                "item_id": item["id"],
                "item_type": item_type,
                "duplicate_of": earlier["id"],
                "duplicate_of_type": item_type,
                "match": signal["match"],
                "similarity": round(signal["similarity"], 4),
                "lexical_jaccard": round(signal["lexical_jaccard"], 4),
                "lexical_containment": round(signal["lexical_containment"], 4),
            }
            finding["reason"] = (
                f"Likely semantic duplicate of {earlier['id']} "
                f"(embedding similarity {signal['similarity']:.2f}; "
                f"lexical containment {signal['lexical_containment']:.2f})."
            )
            findings.append(finding)
        return findings

    @staticmethod
    def item_text(item: dict[str, Any], *, item_type: str) -> str:
        if item_type == "flashcard":
            return f"{item['front']}\nAnswer: {item['back']}"
        if item["type"] == "mcq":
            answer = item["options"][item["correct_index"]]
        else:
            answer = item["correct_answer"]
        return (
            f"{item['question']}\nCorrect answer: {answer}\n"
            f"Explanation: {item.get('explanation', '')}"
        )

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {
            token
            for token in _TOKEN_RE.findall(text.casefold())
            if len(token) > 1 and token not in _STOP_WORDS
        }

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        numerator = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return max(-1.0, min(1.0, numerator / (left_norm * right_norm)))

    def _signals(
        self,
        left_vector: Sequence[float],
        right_vector: Sequence[float],
        left_tokens: set[str],
        right_tokens: set[str],
    ) -> dict[str, Any] | None:
        similarity = self._cosine(left_vector, right_vector)
        union = left_tokens | right_tokens
        intersection = left_tokens & right_tokens
        jaccard = len(intersection) / len(union) if union else 0.0
        containment = (
            len(intersection) / min(len(left_tokens), len(right_tokens))
            if left_tokens and right_tokens
            else 0.0
        )
        if similarity >= self.similarity_threshold:
            match = "semantic"
        elif (
            similarity >= self.hybrid_threshold
            and jaccard >= self.min_jaccard
            and containment >= self.min_containment
        ):
            match = "hybrid"
        elif (
            min(len(left_tokens), len(right_tokens)) >= 4
            and jaccard >= 0.65
            and containment >= 0.85
        ):
            match = "lexical"
        else:
            return None
        return {
            "match": match,
            "similarity": similarity,
            "lexical_jaccard": jaccard,
            "lexical_containment": containment,
        }


@lru_cache(maxsize=4)
def get_local_duplicate_guard() -> LocalSemanticDuplicateGuard:
    """Return the cached app-wide guard so the local model loads only once."""

    return LocalSemanticDuplicateGuard()
