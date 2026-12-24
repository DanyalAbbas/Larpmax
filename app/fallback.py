from __future__ import annotations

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


def _truncate(text: str, limit: int = 420) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _pick_primary(sources: list[Source]) -> Source | None:
    for preferred_type in ("overview", "paper", "preprint", "web", "discussion"):
        for source in sources:
            if source.type == preferred_type and source.snippet:
                return source
    return sources[0] if sources else None


def build_demo_brief(topic: str, sources: list[Source]) -> Brief:
    """Assemble a useful source map without an LLM, so the app works before a key is set."""
    primary = _pick_primary(sources)
    primary_text = _truncate(primary.snippet if primary else "", 520)
    primary_citations = [primary.id] if primary else []

    papers = [s for s in sources if s.type in {"paper", "preprint"}]
    overviews = [s for s in sources if s.type == "overview"]

    eli5 = overviews[0] if overviews else primary
    practitioner = papers[0] if papers else primary
    expert = papers[1] if len(papers) > 1 else (papers[0] if papers else primary)

    def layer_text(source: Source | None) -> CitedText:
        if not source:
            return CitedText()
        return CitedText(text=_truncate(source.snippet, 560), citations=[source.id])

    key_sources = (papers[:3] + overviews[:1] + [s for s in sources if s not in papers[:3] + overviews[:1]])[:4]
    key_ideas = [
        KeyIdea(
            title=source.title,
            summary=_truncate(source.snippet, 300) or f"Retrieved source from {source.venue or source.type}.",
            citations=[source.id],
        )
        for source in key_sources
    ]

    canon_sources = (papers or sources)[:5]
    canon = [
        CanonItem(
            name=source.title,
            kind="paper" if source.type in {"paper", "preprint"} else "concept",
            why=" ".join(
                part
                for part in [
                    f"{source.venue}" if source.venue else "",
                    f"({source.year})" if source.year else "",
                    f"{source.citation_count:,} citations" if source.citation_count else "",
                ]
                if part
            ),
            source_id=source.id,
        )
        for source in canon_sources
    ]

    thirty_text = primary_text or f"No source excerpts were available for {topic}."
    if not primary_text:
        thirty_text = f"A source map for {topic} was retrieved, but the excerpts were empty."

    larp_check = [
        LarpCheckItem(
            question=f"Explain {topic} in 30 seconds.",
            answer=thirty_text,
            kind="explain",
        )
    ]
    if papers:
        larp_check.append(
            LarpCheckItem(
                question="Name one foundational or representative source on this topic and why it matters.",
                answer=f"{papers[0].title} ({papers[0].venue or 'paper'}, {papers[0].year or 'n.d.'}).",
                kind="recall",
            )
        )

    return Brief(
        topic=topic,
        title=topic,
        one_liner="A source-backed starter brief assembled without AI synthesis. Add GROQ_API_KEY for the full Larpmax treatment.",
        thirty_second=CitedText(text=thirty_text, citations=primary_citations),
        mental_model=MentalModel(
            text=primary_text or "Add a Groq API key to generate a synthesized mental model.",
            where_it_breaks="Demo mode does not synthesize tradeoffs or failure modes. Read the cited sources directly.",
            citations=primary_citations,
        ),
        layers=Layers(
            eli5=layer_text(eli5),
            practitioner=layer_text(practitioner),
            expert=layer_text(expert),
        ),
        jargon=[],
        key_ideas=key_ideas,
        landscape=Landscape(
            consensus=[
                CitedText(
                    text="See the retrieved sources for the current state of the topic. Demo mode does not judge consensus.",
                    citations=[s.id for s in sources[:4]],
                )
            ],
            contested=[],
        ),
        canon=canon,
        how_people_talk=HowPeopleTalk(
            framings=[f"Start from the overview and papers gathered for “{topic}”."],
            good_questions=[
                "What problem does this solve, and what did people do before it?",
                "Where does the standard explanation break down?",
            ],
            analogies=[],
        ),
        know_your_limits=KnowYourLimits(
            dont_claim=["Don't claim depth from a demo brief — this is a source map, not a synthesis."],
            say_instead=["I've just started reading about this; here's the overview I have so far."],
        ),
        larp_check=larp_check,
        sources=sources,
        demo=True,
    )


def build_demo_expansion(node_title: str, sources: list[Source]) -> ExpandResult:
    primary = _pick_primary(sources)
    explanation_text = _truncate(primary.snippet if primary else "", 520)
    citations = [primary.id] if primary else []
    key_points = [
        ExpandPoint(
            text=_truncate(source.snippet, 300) or f"Retrieved source: {source.title}",
            citations=[source.id],
        )
        for source in sources[:4]
    ]
    return ExpandResult(
        title=node_title,
        explanation=CitedText(text=explanation_text, citations=citations),
        key_points=key_points,
        follow_ups=[
            "What are the main criticisms or limits?",
            "How is this used in practice?",
        ],
        sources=sources,
        demo=True,
    )
