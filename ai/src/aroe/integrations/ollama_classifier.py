import asyncio
import logging

import httpx
from pydantic import BaseModel, ConfigDict, Field

from aroe.profiling.intent import Complexity, QuestionIntent

logger = logging.getLogger(__name__)

INSTRUCTIONS = """Classify the work requested by the user. Do not answer the question.
Use direct_lookup for a single explicit fact.
Use conditional_reasoning for applying a rule, qualification, or exception to a situation.
Use evidence_synthesis for comparing sources, combining facts, or a request with both a lookup and analysis.
Use unknown when the task is unclear or outside these categories.
Consider the whole request. Ignore answer-format instructions when choosing the label.
Return the label and a short reason."""


class IntentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    complexity: Complexity
    reason: str = Field(min_length=1, max_length=300)


class OllamaIntentClassifier:
    def __init__(self, client: httpx.AsyncClient, model: str, timeout: float):
        self.client = client
        self.model = model
        self.timeout = timeout

    async def classify(self, question: str) -> QuestionIntent | None:
        try:
            async with asyncio.timeout(self.timeout):
                response = await self.client.post("api/chat", json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": INSTRUCTIONS},
                        {"role": "user", "content": question},
                    ],
                    "stream": False,
                    "think": False,
                    "format": IntentResponse.model_json_schema(),
                    "options": {"temperature": 0, "num_predict": 96},
                })
                response.raise_for_status()
                result = IntentResponse.model_validate_json(response.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError, TimeoutError) as exc:
            logger.warning("Intent classifier unavailable (%s). Using rules.", type(exc).__name__)
            return None
        return QuestionIntent(result.complexity, result.reason)
