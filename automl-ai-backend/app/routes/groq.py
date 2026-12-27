import os
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import config, sessions, store
from app.ml.recipe import recipe_hash
from app.utils import groq_assistant
from app.utils import mongodb_client as db
from app.utils.logger import log

router = APIRouter()


class PromptContext(BaseModel):
    currentStep: str = Field("upload", max_length=40)
    column: Optional[str] = Field(None, max_length=500)


class AssistantRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    context: PromptContext = PromptContext()


def _facts(session: store.Session) -> dict:
    payload = db.load_results(session.session_id)
    return {
        "df": session.df, "recipe": session.recipe, "results": payload,
        "stale": bool(payload) and payload.get("recipe_hash") != recipe_hash(session.recipe),
        "prediction": session.last_prediction,
    }


@router.get("/context")
def context(page: str = Query("assistant", max_length=40), column: Optional[str] = Query(None, max_length=500),
            session: store.Session = Depends(sessions.require_session)):
    """Exactly what a question would send to the provider, apart from the question itself."""
    return {
        "provider": "Groq",
        "model": os.getenv("GROQ_MODEL") or groq_assistant.DEFAULT_GROQ_MODEL,
        "configured": bool(config.GROQ_API_KEY),
        "facts": groq_assistant.build_context(page, _facts(session), column),
    }


@router.post("/suggest")
async def suggest(request: AssistantRequest, session: store.Session = Depends(sessions.require_session)):
    """Stream an answer."""
    api_key = config.GROQ_API_KEY
    if not api_key:
        raise sessions.error(503, "ASSISTANT_UNAVAILABLE",
                             "The assistant is not configured on this server. Everything else works without it.")

    def prepare():
        return groq_assistant.build_prompt(
            request.context.currentStep, _facts(session), request.prompt, request.context.column)

    messages = await run_in_threadpool(prepare)

    async def generate():
        try:
            async for token in groq_assistant.stream_groq_response(api_key, messages):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            log.error("Assistant stream failed", error=type(exc).__name__)
            yield "data: Error: The assistant could not answer.\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})
