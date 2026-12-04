from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI

from aroe.config.settings import load_settings
from aroe.intake.storage import RunStore
from aroe.integrations.ollama_classifier import OllamaIntentClassifier
from aroe.profiling.question import QuestionProfiler
from aroe.resources.monitor import start_resource_monitor

from .routes import router
from .runs import router as runs_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    app.state.run_store = RunStore(settings.intake)
    async with AsyncExitStack() as stack:
        classifier = None
        model = settings.profiling.classifier_model
        if model is not None:
            timeout = settings.profiling.classifier_timeout_seconds
            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url=str(settings.deployment.ollama_url), timeout=timeout, trust_env=False,
            ))
            classifier = OllamaIntentClassifier(client, model, timeout).classify
        app.state.question_profiler = QuestionProfiler(classifier)
        app.state.resource_monitor = await stack.enter_async_context(start_resource_monitor(settings))
        yield


app = FastAPI(title="AROE", lifespan=lifespan)
app.include_router(router)
app.include_router(runs_router)
