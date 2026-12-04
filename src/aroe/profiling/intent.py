import re
from dataclasses import dataclass
from typing import Literal

Complexity = Literal["direct_lookup", "conditional_reasoning", "evidence_synthesis", "unknown"]
NarrowLookup = Literal["submission_deadline"]

SUBMISSION_DEADLINE = re.compile(
    r"(?:what (?:is|was) |what's |when (?:is|was) |tell me |find |show me )"
    r"(?:the )?(?:final )?(?:submission )?deadline"
    r"(?: (?:in|from|according to) (?:this|the) (?:pdf|document|policy|amendment))?[?.]?"
)
SUBMISSION_DATE = re.compile(r"when (?:do|must|should) (?:i|we|teams) submit[?.]?")
CONDITIONAL_QUESTION = re.compile(r"(?:does|do|is|are|can|may|would|will)\b[^?;]*\??")
APPLICABILITY = re.compile(r"\b(?:apply|applies|applicable|eligible|qualify|qualifies|if)\b")
EXTENSION = re.compile(r"\bextend\b")
EXTENSION_SCOPE = re.compile(r"\b(?:for|to)\b")
COMPARISON = re.compile(
    r"(?:compare\b.+|what (?:changed|are the differences) between\b.+|"
    r"how (?:does|do)\b.+\bdiffer from\b.+|"
    r"list (?:all|every)\b.+\bdeadlines?\b.*)[?.]?"
)


@dataclass(frozen=True)
class QuestionIntent:
    complexity: Complexity
    reason: str
    narrow_lookup: NarrowLookup | None = None


def classify_intent(question: str) -> QuestionIntent:
    """Classify a normalized question with response instructions removed."""
    if SUBMISSION_DEADLINE.fullmatch(question) or SUBMISSION_DATE.fullmatch(question):
        return QuestionIntent(
            "direct_lookup", "The question asks for a single submission deadline.", "submission_deadline"
        )
    if COMPARISON.fullmatch(question):
        return QuestionIntent("evidence_synthesis", "The request asks to compare or collect multiple facts.")
    if is_conditional_question(question):
        return QuestionIntent("conditional_reasoning", "The question asks whether a rule or condition applies.")
    return QuestionIntent("unknown", "The question does not match a supported intent rule.")


def is_conditional_question(question: str) -> bool:
    if not CONDITIONAL_QUESTION.fullmatch(question):
        return False
    if APPLICABILITY.search(question):
        return True
    extension = EXTENSION.search(question)
    return extension is not None and EXTENSION_SCOPE.search(question, extension.end()) is not None
