from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import settings
from .llm import LLMError, generate_brief, generate_expansion, is_llm_configured
from .retrieval import retrieve_sources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("larpmax.main")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Larpmax", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SearchRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=400)


class ExpandRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=400)
    node_title: str = Field(min_length=1, max_length=400)
    node_summary: str = Field(default="", max_length=1600)


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "llm_configured": is_llm_configured(),
        "model": settings.groq_model,
        "demo_mode": settings.demo_mode or not bool(settings.groq_api_key),
        "sources_enabled": ["openalex", "semantic_scholar", "arxiv", "wikipedia", "hacker_news", "marginalia"]
        + (["tavily"] if settings.tavily_api_key else []),
    }


async def _brief_stream(topic: str, request: Request):
    try:
        yield _sse(
            {
                "type": "status",
                "stage": "retrieving",
                "message": "Searching papers, overviews, and practitioner chatter…",
            }
        )
        sources = await retrieve_sources(topic)
        if await request.is_disconnected():
            return
        if not sources:
            yield _sse(
                {
                    "type": "error",
                    "message": "Couldn't find enough sources for that topic. Try a slightly broader or differently worded query.",
                }
            )
            return

        yield _sse({"type": "sources", "sources": sources})
        if is_llm_configured():
            message = "Reading the sources and writing your brief…"
        else:
            message = "Assembling a source-backed demo brief (GROQ_API_KEY not set)…"
        yield _sse({"type": "status", "stage": "synthesizing", "message": message})

        brief = await generate_brief(topic, sources)
        if await request.is_disconnected():
            return
        yield _sse({"type": "brief", "brief": brief.model_dump()})
        yield _sse({"type": "done"})
    except LLMError as exc:
        yield _sse({"type": "error", "message": str(exc)})
    except Exception:  # noqa: BLE001
        logger.exception("Failed to build brief for topic=%r", topic)
        yield _sse(
            {
                "type": "error",
                "message": "Something went wrong while building the brief. Please try again.",
            }
        )


@app.post("/api/brief-stream")
async def brief_stream(payload: SearchRequest, request: Request) -> StreamingResponse:
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=422, detail="Topic is required.")
    return StreamingResponse(
        _brief_stream(topic, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/brief")
async def brief(payload: SearchRequest) -> dict:
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=422, detail="Topic is required.")
    sources = await retrieve_sources(topic)
    if not sources:
        raise HTTPException(
            status_code=404,
            detail="Couldn't find enough sources for that topic. Try a broader query.",
        )
    try:
        result = await generate_brief(topic, sources)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return result.model_dump()


@app.post("/api/expand")
async def expand(payload: ExpandRequest) -> dict:
    topic = payload.topic.strip()
    node_title = payload.node_title.strip()
    if not topic or not node_title:
        raise HTTPException(status_code=422, detail="Topic and node title are required.")

    if topic.lower() in node_title.lower():
        query = node_title
    elif node_title.lower() in topic.lower():
        query = topic
    else:
        query = f"{topic} {node_title}".strip()
    sources = await retrieve_sources(query, max_sources=min(settings.max_sources, 10))
    if not sources:
        raise HTTPException(
            status_code=404,
            detail="Couldn't find deeper sources for this branch. Try another idea.",
        )
    try:
        result = await generate_expansion(topic, node_title, payload.node_summary, sources)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return result.model_dump()
