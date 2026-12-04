from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from .intent import Complexity, NarrowLookup, QuestionIntent, classify_intent
from .preferences import LengthBucket, LengthRequest, OutputFormat, ResponsePreferences, extract_preferences

IntentClassifier = Callable[[str], Awaitable[QuestionIntent | None]]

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
    classifier_source: Literal["rules", "ollama"] = "rules"


class QuestionProfiler:
    def __init__(self, classifier: IntentClassifier | None = None):
        self.classifier = classifier

    async def profile(self, question: str) -> QuestionProfile:
        task, preferences = extract_preferences(question)
        rules_intent = classify_intent(task)
        model_intent = await self.classifier(question) if self.classifier is not None else None
        return _build_profile(rules_intent, preferences, model_intent)


def profile_question(question: str) -> QuestionProfile:
    task, preferences = extract_preferences(question)
    return _build_profile(classify_intent(task), preferences)


def _build_profile(
    rules_intent: QuestionIntent,
    preferences: ResponsePreferences,
    model_intent: QuestionIntent | None = None,
) -> QuestionProfile:
    intent = model_intent if model_intent is not None else rules_intent
    return QuestionProfile(
        complexity=intent.complexity,
        reason=intent.reason,
        narrow_lookup=rules_intent.narrow_lookup if intent.complexity == "direct_lookup" else None,
        answer_length=preferences.length if preferences.length is not None else DEFAULT_LENGTH[intent.complexity],
        output_format=preferences.format,
        citations=preferences.citations,
        classifier_source="ollama" if model_intent is not None else "rules",
    )
