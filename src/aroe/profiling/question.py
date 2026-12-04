from dataclasses import dataclass

from .intent import Complexity, NarrowLookup, classify_intent
from .preferences import LengthBucket, LengthRequest, OutputFormat, extract_preferences

DEFAULT_LENGTH: dict[Complexity, LengthBucket] = {
    "direct_lookup": "short",
    "conditional_reasoning": "medium",
    "evidence_synthesis": "long",
    "unknown": "medium",
}


@dataclass(frozen=True)
class QuestionProfile:
    complexity: Complexity
    reason: str
    narrow_lookup: NarrowLookup | None
    answer_length: LengthBucket | LengthRequest
    output_format: OutputFormat | None
    citations: bool | None


def profile_question(question: str) -> QuestionProfile:
    task, preferences = extract_preferences(question)
    intent = classify_intent(task)
    return QuestionProfile(
        complexity=intent.complexity,
        reason=intent.reason,
        narrow_lookup=intent.narrow_lookup,
        answer_length=preferences.length if preferences.length is not None else DEFAULT_LENGTH[intent.complexity],
        output_format=preferences.format,
        citations=preferences.citations,
    )
