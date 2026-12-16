from __future__ import annotations

import pytest

from src.semantic_guard import LocalSemanticDuplicateGuard, SemanticGuardError


def question(
    item_id: str,
    text: str,
    *,
    answer: str = "Reference answer",
    explanation: str = "",
) -> dict[str, object]:
    return {
        "id": item_id,
        "type": "short_answer",
        "step": 1,
        "difficulty": "medium",
        "question": text,
        "correct_answer": answer,
        "explanation": explanation,
    }


def test_strong_embedding_match_flags_the_later_quiz_item() -> None:
    vectors = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    guard = LocalSemanticDuplicateGuard(embedder=lambda texts: vectors[: len(texts)])
    quiz = [
        question("q1", "How do plants turn sunlight into chemical energy?"),
        question("q2", "Explain the light-driven process that powers green plants."),
        question("q3", "What happens during mitochondrial cellular respiration?"),
    ]

    report = guard.check(quiz=quiz, flashcards=[])

    assert report["status"] == "completed"
    assert report["checked_count"] == 3
    assert len(report["flagged"]) == 1
    finding = report["flagged"][0]
    assert finding["item_id"] == "q2"
    assert finding["duplicate_of"] == "q1"
    assert finding["match"] == "semantic"
    assert finding["similarity"] == 1.0
    assert "q1" in finding["reason"]


def test_hybrid_match_uses_lexical_overlap_for_a_lower_embedding_score() -> None:
    vectors = [[1.0, 0.0], [0.8, 0.6]]
    guard = LocalSemanticDuplicateGuard(embedder=lambda texts: vectors[: len(texts)])
    quiz = [
        question(
            "q1",
            "TCP sender timeout retransmission unacknowledged data recovery "
            "sequence acknowledgments buffer latency protocol",
        ),
        question(
            "q2",
            "TCP sender timeout retransmission unacknowledged data recovery",
        ),
    ]

    report = guard.check(quiz=quiz, flashcards=[])

    finding = report["flagged"][0]
    assert finding["item_id"] == "q2"
    assert finding["match"] == "hybrid"
    assert finding["similarity"] < guard.similarity_threshold
    assert finding["lexical_containment"] >= guard.min_containment


def test_similar_embeddings_without_lexical_overlap_are_not_flagged() -> None:
    vectors = [[1.0, 0.0], [0.8, 0.6]]
    guard = LocalSemanticDuplicateGuard(embedder=lambda texts: vectors[: len(texts)])
    quiz = [
        question("q1", "alpha beta gamma delta epsilon zeta eta theta iota kappa"),
        question("q2", "lambda mu nu xi omicron pi rho sigma tau upsilon"),
    ]

    report = guard.check(quiz=quiz, flashcards=[])

    assert report["flagged"] == []


def test_near_identical_copy_is_caught_by_the_lexical_safeguard() -> None:
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    guard = LocalSemanticDuplicateGuard(embedder=lambda texts: vectors[: len(texts)])
    prompt = "Round robin very large quantum behaves like first come first served"
    quiz = [question("q1", prompt), question("q2", prompt)]

    report = guard.check(quiz=quiz, flashcards=[])

    assert report["flagged"][0]["match"] == "lexical"
    assert report["flagged"][0]["item_id"] == "q2"


def test_quiz_and_flashcards_are_checked_separately() -> None:
    vectors = [[1.0, 0.0], [1.0, 0.0]]
    guard = LocalSemanticDuplicateGuard(embedder=lambda texts: vectors[: len(texts)])
    quiz = [question("q1", "What does an index trade off?")]
    flashcards = [
        {"id": "f1", "step": 1, "difficulty": "easy", "front": "Index trade-off?", "back": "Writes"}
    ]

    report = guard.check(quiz=quiz, flashcards=flashcards)

    assert report["checked_count"] == 2
    assert report["flagged"] == []


def test_invalid_embedding_response_is_reported_clearly() -> None:
    guard = LocalSemanticDuplicateGuard(embedder=lambda texts: [[1.0, 0.0]])
    quiz = [question("q1", "alpha beta gamma delta"), question("q2", "other distinct words")]

    with pytest.raises(SemanticGuardError, match="invalid vector"):
        guard.check(quiz=quiz, flashcards=[])


def test_threshold_order_is_validated() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        LocalSemanticDuplicateGuard(hybrid_threshold=0.9, similarity_threshold=0.8)
