import re
from dataclasses import dataclass, replace
from typing import Literal, cast

LengthBucket = Literal["short", "medium", "long"]
LengthUnit = Literal["words", "sentences", "paragraphs", "tokens"]
LengthQualifier = Literal["exact", "at_most", "at_least", "approximate"]
OutputFormat = Literal["bullets", "numbered_list", "table", "json", "paragraphs"]

COUNTS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
QUALIFIERS: dict[str | None, LengthQualifier] = {
    None: "exact", "exactly": "exact", "at most": "at_most", "at least": "at_least", "about": "approximate",
}
NUMERIC_LENGTH = re.compile(
    r"(?:(?:answer|respond) in |in |use )?"
    r"(?:(exactly|at most|at least|about) )?"
    r"([1-9][0-9]{0,5}|" + "|".join(COUNTS) + r") "
    r"(word|sentence|paragraph|token)s?"
)
FORMATS: dict[str, OutputFormat] = {
    "bullet points": "bullets",
    "bullets": "bullets",
    "a numbered list": "numbered_list",
    "a table": "table",
    "json": "json",
    "paragraphs": "paragraphs",
}
FORMAT_REQUEST = re.compile(r"(?:(?:answer|respond|format the answer) (?:in|as) |use )(.+)")
CITATIONS: dict[str, bool] = {
    "cite sources": True,
    "cite the sources": True,
    "cite the relevant pages": True,
    "include citations": True,
    "no citations": False,
    "do not cite sources": False,
}
QUALITATIVE_LENGTH: dict[str, LengthBucket] = {
    "answer briefly": "short",
    "keep it brief": "short",
    "keep it short": "short",
    "answer in detail": "long",
    "give a detailed answer": "long",
}
CLAUSE_BOUNDARY = re.compile(
    r"(?<=[.?!])\s+|[;\n]+|,\s*(?=(?:answer|respond|use|cite|include|keep)\b)"
)


@dataclass(frozen=True)
class LengthRequest:
    count: int
    unit: LengthUnit
    qualifier: LengthQualifier


@dataclass(frozen=True)
class ResponsePreferences:
    length: LengthRequest | LengthBucket | None = None
    format: OutputFormat | None = None
    citations: bool | None = None


def extract_preferences(question: str) -> tuple[str, ResponsePreferences]:
    """Return the task text and any recognized standalone response clauses."""
    normalized = question.casefold().replace("’", "'")
    task = []
    preferences = ResponsePreferences()
    for clause in CLAUSE_BOUNDARY.split(normalized):
        text = " ".join(clause.split())
        if not text:
            continue
        instruction = text.rstrip(".?!").strip().removeprefix("please ")
        updated = parse_instruction(instruction, preferences)
        if updated is None:
            task.append(text)
        else:
            preferences = updated
    return " ".join(task), preferences


def parse_instruction(text: str, preferences: ResponsePreferences) -> ResponsePreferences | None:
    if text in CITATIONS:
        return replace(preferences, citations=CITATIONS[text])
    if text in QUALITATIVE_LENGTH:
        return replace(preferences, length=QUALITATIVE_LENGTH[text])
    numeric = NUMERIC_LENGTH.fullmatch(text)
    if numeric:
        qualifier, quantity, unit = numeric.groups()
        count = COUNTS[quantity] if quantity in COUNTS else int(quantity)
        return replace(preferences, length=LengthRequest(count, cast(LengthUnit, unit + "s"), QUALIFIERS[qualifier]))
    output_format = FORMAT_REQUEST.fullmatch(text)
    if output_format and output_format[1] in FORMATS:
        return replace(preferences, format=FORMATS[output_format[1]])
    return None
