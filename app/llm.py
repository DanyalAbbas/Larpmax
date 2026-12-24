from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx

from .config import settings
from .fallback import build_demo_brief, build_demo_expansion
from .models import (
    Brief,
    CanonItem,
    CitedText,
    ExpandPoint,
    ExpandResult,
    HowPeopleTalk,
    JargonItem,
    KeyIdea,
    KnowYourLimits,
    Landscape,
    LarpCheckItem,
    Layers,
    MentalModel,
    Source,
)
from .retrieval import normalize_title

logger = logging.getLogger("larpmax.llm")


class LLMError(Exception):
    """A user-facing error from the synthesis step."""


def is_llm_configured() -> bool:
    return bool(settings.groq_api_key) and not settings.demo_mode


BRIEF_SYSTEM_PROMPT = """You are Larpmax, an engine that turns real research sources into a "larp brief": a compact, grounded briefing that lets a smart outsider hold their own in a real conversation about a topic.

Hard rules:
- Ground every factual claim in the provided sources. Use ONLY the sources for facts, numbers, names, dates, and attributions.
- Every cited block has a "citations" array of source IDs like ["s1", "s3"]. Cite the specific source(s) that support the claim. Never invent IDs.
- The sources are retrieved automatically and may include off-topic results that merely share a word with the topic (for example, papers about "gambits" in ecology for a chess opening). Ignore any source that is not actually about the requested topic.
- Interpret the topic in its most specific, real-world sense. Never substitute a different meaning of the topic's words or drift into a related-sounding subject.
- If the provided sources do not actually cover the requested topic, say so plainly and briefly in the brief instead of inventing facts, lore, or a different topic. Do not fill gaps from memory.
- If the sources do not support something important, say so plainly or leave it out. Do not fill gaps from memory.
- Separate well-established points ("consensus") from genuinely debated or uncertain ones ("contested"). If the sources only show one side, say so in the point.
- Be specific and sharp. No filler, no throat-clearing, no generic AI phrasing, no repeated caveats.
- Write like a brilliant friend who actually knows the field: concrete examples, precise terms, clear mental models.
- "know_your_limits" should be candid about what a newcomer could not honestly claim after reading this brief, and give graceful phrasing for what to say instead.
- larp_check: exactly 4 questions. 3 recall/understanding questions answerable from the brief, and 1 "explain it back" prompt with a model answer.
- Keep it tight: thirty_second 2-4 sentences; each layer 2-4 sentences; 4-6 key ideas; 2-3 consensus points; 2-3 contested points; 5-7 jargon terms; 4-6 canon items.
- Return ONLY valid JSON matching the requested schema. No markdown fences, no commentary."""

BRIEF_SCHEMA = """{
  "title": "string — the topic, sharpened",
  "one_liner": "string — one punchy sentence on why this matters",
  "thirty_second": {"text": "string — 2-4 sentences a smart person could say out loud", "citations": ["s1"]},
  "mental_model": {"text": "string — how it actually works / core intuition", "where_it_breaks": "string — where the analogy or model fails", "citations": ["s1"]},
  "layers": {
    "eli5": {"text": "string", "citations": ["s1"]},
    "practitioner": {"text": "string", "citations": ["s1"]},
    "expert": {"text": "string", "citations": ["s1"]}
  },
  "jargon": [{"term": "string", "meaning": "string"}],
  "key_ideas": [{"title": "string — rabbit hole title", "summary": "string — 1-2 sentences", "citations": ["s1"]}],
  "landscape": {
    "consensus": [{"text": "string", "citations": ["s1"]}],
    "contested": [{"text": "string", "citations": ["s1"]}]
  },
  "canon": [{"name": "string — paper/book/person/project/idea", "kind": "paper|book|person|project|concept", "why": "string", "source_id": "s1 or empty string"}],
  "how_people_talk": {
    "framings": ["string"],
    "good_questions": ["string"],
    "analogies": ["string"]
  },
  "know_your_limits": {
    "dont_claim": ["string"],
    "say_instead": ["string"]
  },
  "larp_check": [{"question": "string", "answer": "string", "kind": "recall|explain"}]
}"""

EXPAND_SYSTEM_PROMPT = """You are Larpmax. You are expanding one branch of a topic into a deeper mini-brief, grounded ONLY in the provided sources.

Rules:
- Use ONLY the provided sources for facts, names, numbers, and attributions.
- Cite source IDs (like "s1") in every citations array. Never invent IDs.
- Ignore sources that are off-topic or only share an incidental word with the parent topic or branch. Never substitute a different meaning of the topic's words.
- If the sources do not support a point, omit it or say so. If they do not cover the branch at all, state that plainly instead of inventing details.
- Be specific and concrete; no filler.
- Return ONLY valid JSON matching the requested schema. No markdown fences, no commentary."""

EXPAND_SCHEMA = """{
  "title": "string — the branch, sharpened",
  "explanation": {"text": "string — 2-4 sentences explaining this branch", "citations": ["s1"]},
  "key_points": [{"text": "string — one concrete detail, mechanism, example, or tradeoff", "citations": ["s1"]}],
  "follow_ups": ["string — a natural next question to go deeper on"]
}"""


def _source_models(sources: list[dict[str, Any]] | list[Source]) -> list[Source]:
    return [source if isinstance(source, Source) else Source(**source) for source in sources]


def _format_sources_for_prompt(sources: list[Source], snippet_limit: int = 1000) -> str:
    blocks: list[str] = []
    for source in sources:
        snippet = re.sub(r"\s+", " ", source.snippet or "").strip()[:snippet_limit]
        parts = [
            f"[{source.id}] type={source.type}",
            f"title={source.title}",
        ]
        if source.authors:
            parts.append(f"authors={', '.join(source.authors[:4])}")
        if source.year:
            parts.append(f"year={source.year}")
        if source.venue:
            parts.append(f"venue={source.venue}")
        if source.citation_count:
            parts.append(f"citations={source.citation_count}")
        block = " | ".join(parts)
        if snippet:
            block += f"\n  excerpt: {snippet}"
        blocks.append(block)
    return "\n\n".join(blocks)


def _extract_json(content: str) -> dict[str, Any]:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("No JSON object found in model response")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Model response was not a JSON object")
    return parsed


async def _request_groq(messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    if not settings.groq_api_key:
        raise LLMError("GROQ_API_KEY is not set.")

    last_error = "No model responded."
    timeout = httpx.Timeout(100.0, connect=10.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in settings.models:
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.35,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            if "gpt-oss" in model:
                payload["reasoning_effort"] = "low"

            for attempt in range(4):
                try:
                    response = await client.post(
                        f"{settings.groq_base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {settings.groq_api_key}",
                            "Content-Type": "application/json",
                            "Accept": "application/json",
                            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                        },
                        json=payload,
                    )
                except httpx.TimeoutException as exc:
                    last_error = "The model took too long to respond. Try again."
                    logger.warning("Groq timeout for %s: %s", model, exc)
                    break
                except httpx.HTTPError as exc:
                    last_error = "Could not reach Groq. Check your connection and try again."
                    logger.warning("Groq request error for %s: %s", model, exc)
                    break

                if response.status_code == 200:
                    try:
                        data = response.json()
                        content = data["choices"][0]["message"]["content"]
                        return _extract_json(content)
                    except Exception as exc:  # noqa: BLE001
                        last_error = "The model returned an unreadable response. Try again."
                        logger.warning("Groq parse error for %s: %s", model, exc)
                        break

                body_text = response.text[:800]
                body_lower = body_text.lower()

                if response.status_code in {401, 403}:
                    raise LLMError(
                        "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
                    )

                if response.status_code == 429:
                    last_error = "Groq rate limit hit. Wait a few seconds and try again."
                    if attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    break

                if response.status_code == 400 and "reasoning_effort" in body_lower:
                    payload.pop("reasoning_effort", None)
                    continue

                if response.status_code == 400 and "temperature" in body_lower:
                    payload.pop("temperature", None)
                    continue

                if response.status_code == 400 and "max_tokens" in body_lower and "max_completion_tokens" in body_lower:
                    payload["max_completion_tokens"] = payload.pop("max_tokens")
                    continue

                if response.status_code == 400 and "response_format" in body_lower and "json" in body_lower:
                    payload.pop("response_format", None)
                    continue

                if response.status_code in {400, 404} and any(
                    needle in body_lower
                    for needle in ("model", "decommission", "does not exist", "not found", "not supported")
                ):
                    last_error = f"Model {model} is unavailable."
                    logger.warning("Groq model unavailable %s: %s", model, body_text)
                    break

                if response.status_code >= 500:
                    last_error = "Groq is having trouble right now. Try again in a moment."
                    logger.warning("Groq %s for %s: %s", response.status_code, model, body_text)
                    break

                last_error = "The synthesis request failed. Try again."
                logger.warning("Groq %s for %s: %s", response.status_code, model, body_text)
                break

    raise LLMError(last_error)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        for key in ("text", "point", "summary", "explanation", "content", "meaning", "title"):
            candidate = value.get(key)
            if candidate:
                return _as_text(candidate)
        return ""
    if isinstance(value, list):
        return " ".join(text for text in (_as_text(item) for item in value) if text)
    return str(value).strip()


def _build_aliases(sources: list[Source]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for source in sources:
        aliases[source.id.lower()] = source.id
        aliases[str(source.number)] = source.id
        if source.url:
            aliases[source.url.strip().lower().rstrip("/")] = source.id
        if source.title:
            title_norm = normalize_title(source.title)
            if title_norm:
                aliases[title_norm] = source.id
    return aliases


def _resolve_ref(ref: Any, valid_ids: set[str], aliases: dict[str, str]) -> str | None:
    if isinstance(ref, dict):
        ref = (
            ref.get("id")
            or ref.get("source_id")
            or ref.get("source")
            or ref.get("url")
            or ref.get("title")
            or ""
        )
    text = str(ref).strip()
    if not text:
        return None
    low = text.lower()
    if low in aliases:
        return aliases[low]
    low = low.strip("[]() ")
    if low in aliases:
        return aliases[low]
    if low in valid_ids:
        return low
    match = re.search(r"\bs(\d+)\b", low)
    if match and f"s{match.group(1)}" in valid_ids:
        return f"s{match.group(1)}"
    if low.isdigit() and f"s{low}" in valid_ids:
        return f"s{low}"
    return None


def _citations(value: Any, valid_ids: set[str], aliases: dict[str, str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in aliases or stripped.lower().rstrip("/") in aliases:
            items: list[Any] = [stripped]
        elif re.fullmatch(r"[\[\(\s]*s?\d+(?:\s*[,;]\s*s?\d+)+[\]\)\s]*", stripped, re.I):
            items = re.split(r"\s*[,;]\s*", stripped.strip("[]() "))
        else:
            items = [stripped]
    elif isinstance(value, dict):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []
    resolved: list[str] = []
    for item in items:
        source_id = _resolve_ref(item, valid_ids, aliases)
        if source_id and source_id not in resolved:
            resolved.append(source_id)
    return resolved


def _cited(value: Any, valid_ids: set[str], aliases: dict[str, str]) -> CitedText:
    if isinstance(value, dict):
        text = _as_text(
            value.get("text")
            or value.get("point")
            or value.get("explanation")
            or value.get("summary")
            or value.get("content")
            or ""
        )
        citations = _citations(
            value.get("citations")
            or value.get("sources")
            or value.get("source_ids")
            or value.get("source_id"),
            valid_ids,
            aliases,
        )
        return CitedText(text=text, citations=citations)
    return CitedText(text=_as_text(value))


def _cited_list(value: Any, valid_ids: set[str], aliases: dict[str, str]) -> list[CitedText]:
    if value is None:
        return []
    if isinstance(value, dict):
        items: list[Any] = [value]
    elif isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = [value]
    else:
        return []
    result: list[CitedText] = []
    for item in items:
        cited = _cited(item, valid_ids, aliases)
        if cited.text:
            result.append(cited)
    return result


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: list[Any] = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = [value]
    result: list[str] = []
    for item in items:
        text = _as_text(item)
        if text and text not in result:
            result.append(text)
    return result


def _jargon_list(value: Any) -> list[JargonItem]:
    items: list[JargonItem] = []
    if isinstance(value, dict):
        for term, meaning in value.items():
            term_text = _as_text(term)
            meaning_text = _as_text(meaning)
            if term_text and meaning_text:
                items.append(JargonItem(term=term_text, meaning=meaning_text))
        return items
    if not isinstance(value, list):
        return items
    for entry in value:
        if isinstance(entry, dict):
            term = _as_text(entry.get("term") or entry.get("name") or entry.get("word"))
            meaning = _as_text(entry.get("meaning") or entry.get("definition") or entry.get("description"))
        else:
            text = _as_text(entry)
            if ":" in text:
                term, meaning = (part.strip() for part in text.split(":", 1))
            elif "—" in text:
                term, meaning = (part.strip() for part in text.split("—", 1))
            else:
                term, meaning = text, ""
        if term and meaning:
            items.append(JargonItem(term=term, meaning=meaning))
    return items


def _canon_list(value: Any, valid_ids: set[str], aliases: dict[str, str]) -> list[CanonItem]:
    if not isinstance(value, list):
        return []
    allowed_kinds = {"paper", "book", "person", "project", "concept"}
    items: list[CanonItem] = []
    for entry in value:
        if isinstance(entry, dict):
            name = _as_text(entry.get("name") or entry.get("title"))
            if not name:
                continue
            kind = _as_text(entry.get("kind") or entry.get("type")).lower()
            if kind not in allowed_kinds:
                kind = "concept"
            why = _as_text(entry.get("why") or entry.get("description") or entry.get("reason"))
            source_ref = (
                entry.get("source_id")
                or entry.get("source")
                or entry.get("citation")
                or entry.get("url")
            )
            source_id = _resolve_ref(source_ref, valid_ids, aliases) or ""
            items.append(CanonItem(name=name, kind=kind, why=why, source_id=source_id))
        else:
            name = _as_text(entry)
            if name:
                items.append(CanonItem(name=name))
    return items


def _larp_check_list(value: Any, fallback_answer: str = "") -> list[LarpCheckItem]:
    items: list[LarpCheckItem] = []
    if not isinstance(value, list):
        return items
    for entry in value:
        if isinstance(entry, dict):
            question = _as_text(entry.get("question") or entry.get("prompt"))
            answer = _as_text(entry.get("answer") or entry.get("model_answer") or entry.get("a"))
            kind = _as_text(entry.get("kind") or entry.get("type")).lower()
            if kind not in {"recall", "explain"}:
                kind = "recall"
        else:
            question, answer, kind = _as_text(entry), "", "recall"
        if question:
            items.append(LarpCheckItem(question=question, answer=answer, kind=kind))
    if not items and fallback_answer:
        items.append(
            LarpCheckItem(
                question="Explain this topic in 30 seconds.",
                answer=fallback_answer,
                kind="explain",
            )
        )
    return items


def normalize_brief(
    raw: dict[str, Any],
    topic: str,
    sources: list[Source],
    demo: bool = False,
) -> Brief:
    valid_ids = {source.id for source in sources}
    aliases = _build_aliases(sources)

    def dict_field(key: str) -> dict[str, Any]:
        value = raw.get(key)
        return value if isinstance(value, dict) else {}

    layers_raw = dict_field("layers")
    mental_raw = dict_field("mental_model")
    landscape_raw = dict_field("landscape")
    talk_raw = dict_field("how_people_talk")
    limits_raw = dict_field("know_your_limits")

    mental_model_value = raw.get("mental_model")
    mental_citations = (
        mental_raw.get("citations")
        or mental_raw.get("sources")
        or (mental_model_value.get("citations") if isinstance(mental_model_value, dict) else None)
    )

    thirty_raw = raw.get("thirty_second")
    if isinstance(thirty_raw, dict):
        thirty_second = _cited(thirty_raw, valid_ids, aliases)
    else:
        thirty_second = CitedText(text=_as_text(thirty_raw))

    key_ideas: list[KeyIdea] = []
    for entry in raw.get("key_ideas") or []:
        if isinstance(entry, dict):
            title = _as_text(entry.get("title") or entry.get("name"))
            summary = _as_text(entry.get("summary") or entry.get("description") or entry.get("text"))
            citations = _citations(
                entry.get("citations") or entry.get("sources") or entry.get("source_ids"),
                valid_ids,
                aliases,
            )
        else:
            title, summary, citations = _as_text(entry), "", []
        if title or summary:
            key_ideas.append(
                KeyIdea(title=title or summary[:60], summary=summary, citations=citations)
            )

    brief = Brief(
        topic=topic,
        title=_as_text(raw.get("title")) or topic,
        one_liner=_as_text(raw.get("one_liner") or raw.get("tldr")),
        thirty_second=thirty_second,
        mental_model=MentalModel(
            text=_as_text(mental_raw.get("text") or mental_raw.get("explanation") or (mental_model_value if isinstance(mental_model_value, str) else "")),
            where_it_breaks=_as_text(
                mental_raw.get("where_it_breaks")
                or mental_raw.get("breaks")
                or mental_raw.get("limits")
                or mental_raw.get("failure_modes")
            ),
            citations=_citations(mental_citations, valid_ids, aliases),
        ),
        layers=Layers(
            eli5=_cited(layers_raw.get("eli5"), valid_ids, aliases),
            practitioner=_cited(layers_raw.get("practitioner"), valid_ids, aliases),
            expert=_cited(layers_raw.get("expert"), valid_ids, aliases),
        ),
        jargon=_jargon_list(raw.get("jargon")),
        key_ideas=key_ideas,
        landscape=Landscape(
            consensus=_cited_list(
                landscape_raw.get("consensus")
                if isinstance(landscape_raw, dict)
                else raw.get("consensus"),
                valid_ids,
                aliases,
            ),
            contested=_cited_list(
                landscape_raw.get("contested")
                if isinstance(landscape_raw, dict)
                else raw.get("contested"),
                valid_ids,
                aliases,
            ),
        ),
        canon=_canon_list(raw.get("canon"), valid_ids, aliases),
        how_people_talk=HowPeopleTalk(
            framings=_str_list(talk_raw.get("framings")),
            good_questions=_str_list(talk_raw.get("good_questions") or talk_raw.get("questions")),
            analogies=_str_list(talk_raw.get("analogies")),
        ),
        know_your_limits=KnowYourLimits(
            dont_claim=_str_list(limits_raw.get("dont_claim") or limits_raw.get("do_not_claim")),
            say_instead=_str_list(limits_raw.get("say_instead") or limits_raw.get("say")),
        ),
        larp_check=_larp_check_list(raw.get("larp_check"), fallback_answer=thirty_second.text),
        sources=sources,
        demo=demo,
    )
    return brief


def normalize_expansion(
    raw: dict[str, Any],
    node_title: str,
    sources: list[Source],
    demo: bool = False,
) -> ExpandResult:
    valid_ids = {source.id for source in sources}
    aliases = _build_aliases(sources)
    points: list[ExpandPoint] = []
    for entry in raw.get("key_points") or []:
        if isinstance(entry, dict):
            text = _as_text(entry.get("text") or entry.get("point") or entry.get("explanation"))
            citations = _citations(
                entry.get("citations") or entry.get("sources") or entry.get("source_ids"),
                valid_ids,
                aliases,
            )
        else:
            text, citations = _as_text(entry), []
        if text:
            points.append(ExpandPoint(text=text, citations=citations))
    explanation = _cited(raw.get("explanation"), valid_ids, aliases)
    if not explanation.text and not points:
        raise LLMError("The model returned an empty expansion. Try again.")
    return ExpandResult(
        title=_as_text(raw.get("title")) or node_title,
        explanation=explanation,
        key_points=points,
        follow_ups=_str_list(raw.get("follow_ups") or raw.get("followups")),
        sources=sources,
        demo=demo,
    )


async def generate_brief(topic: str, sources: list[dict[str, Any]] | list[Source]) -> Brief:
    source_models = _source_models(sources)
    if not is_llm_configured():
        return build_demo_brief(topic, source_models)

    messages = [
        {"role": "system", "content": BRIEF_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Topic: {topic}\n\n"
                f"Sources:\n{_format_sources_for_prompt(source_models)}\n\n"
                f"Use only sources that are genuinely about this exact topic. If the sources are insufficient or off-topic, say so plainly rather than inventing or switching to another topic.\n\n"
                f"Return JSON with exactly this shape (replace all placeholders; use only source IDs from above):\n"
                f"{BRIEF_SCHEMA}"
            ),
        },
    ]
    raw = await _request_groq(messages, max_tokens=4096)
    brief = normalize_brief(raw, topic, source_models)
    if not (brief.one_liner or brief.thirty_second.text or brief.key_ideas):
        raise LLMError("The model returned an empty brief. Try again.")
    return brief


async def generate_expansion(
    topic: str,
    node_title: str,
    node_summary: str,
    sources: list[dict[str, Any]] | list[Source],
) -> ExpandResult:
    source_models = _source_models(sources)
    if not is_llm_configured():
        return build_demo_expansion(node_title, source_models)

    messages = [
        {"role": "system", "content": EXPAND_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Parent topic: {topic}\n"
                f"Branch to expand: {node_title}\n"
                f"Branch summary: {node_summary}\n\n"
                f"Sources:\n{_format_sources_for_prompt(source_models)}\n\n"
                f"Use only sources that are genuinely about this branch and parent topic. If they do not cover it, say so plainly instead of inventing details.\n\n"
                f"Return JSON with exactly this shape (replace all placeholders; use only source IDs from above):\n"
                f"{EXPAND_SCHEMA}"
            ),
        },
    ]
    raw = await _request_groq(messages, max_tokens=2200)
    return normalize_expansion(raw, node_title, source_models)
