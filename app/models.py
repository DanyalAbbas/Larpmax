from __future__ import annotations

from pydantic import BaseModel, Field


class Source(BaseModel):
    id: str
    number: int
    title: str
    url: str = ""
    type: str = "web"
    snippet: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    citation_count: int | None = None
    source_api: str = ""


class CitedText(BaseModel):
    text: str = ""
    citations: list[str] = Field(default_factory=list)


class MentalModel(BaseModel):
    text: str = ""
    where_it_breaks: str = ""
    citations: list[str] = Field(default_factory=list)


class Layers(BaseModel):
    eli5: CitedText = Field(default_factory=CitedText)
    practitioner: CitedText = Field(default_factory=CitedText)
    expert: CitedText = Field(default_factory=CitedText)


class JargonItem(BaseModel):
    term: str = ""
    meaning: str = ""


class KeyIdea(BaseModel):
    title: str = ""
    summary: str = ""
    citations: list[str] = Field(default_factory=list)


class Landscape(BaseModel):
    consensus: list[CitedText] = Field(default_factory=list)
    contested: list[CitedText] = Field(default_factory=list)


class CanonItem(BaseModel):
    name: str = ""
    kind: str = "concept"
    why: str = ""
    source_id: str = ""


class HowPeopleTalk(BaseModel):
    framings: list[str] = Field(default_factory=list)
    good_questions: list[str] = Field(default_factory=list)
    analogies: list[str] = Field(default_factory=list)


class KnowYourLimits(BaseModel):
    dont_claim: list[str] = Field(default_factory=list)
    say_instead: list[str] = Field(default_factory=list)


class LarpCheckItem(BaseModel):
    question: str = ""
    answer: str = ""
    kind: str = "recall"


class Brief(BaseModel):
    topic: str = ""
    title: str = ""
    one_liner: str = ""
    thirty_second: CitedText = Field(default_factory=CitedText)
    mental_model: MentalModel = Field(default_factory=MentalModel)
    layers: Layers = Field(default_factory=Layers)
    jargon: list[JargonItem] = Field(default_factory=list)
    key_ideas: list[KeyIdea] = Field(default_factory=list)
    landscape: Landscape = Field(default_factory=Landscape)
    canon: list[CanonItem] = Field(default_factory=list)
    how_people_talk: HowPeopleTalk = Field(default_factory=HowPeopleTalk)
    know_your_limits: KnowYourLimits = Field(default_factory=KnowYourLimits)
    larp_check: list[LarpCheckItem] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    demo: bool = False


class ExpandPoint(BaseModel):
    text: str = ""
    citations: list[str] = Field(default_factory=list)


class ExpandResult(BaseModel):
    title: str = ""
    explanation: CitedText = Field(default_factory=CitedText)
    key_points: list[ExpandPoint] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    demo: bool = False
