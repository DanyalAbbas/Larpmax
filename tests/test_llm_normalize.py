from app.fallback import build_demo_brief, build_demo_expansion
from app.llm import normalize_brief, normalize_expansion
from app.models import Source


def make_sources() -> list[Source]:
    return [
        Source(
            id="s1",
            number=1,
            title="Raft Consensus Algorithm",
            url="https://example.com/raft",
            type="paper",
            snippet="Raft is a consensus algorithm designed to be easy to understand.",
            authors=["Jane Doe"],
            year=2014,
            venue="USENIX ATC",
            citation_count=5000,
        ),
        Source(
            id="s2",
            number=2,
            title="Raft (algorithm)",
            url="https://en.wikipedia.org/wiki/Raft_(algorithm)",
            type="overview",
            snippet="Raft is a consensus algorithm for managing a replicated log.",
            venue="Wikipedia",
        ),
        Source(
            id="s3",
            number=3,
            title="Raft discussion",
            url="https://news.ycombinator.com/item?id=1",
            type="discussion",
            snippet="100 points on Hacker News.",
        ),
    ]


def test_normalize_brief_filters_and_resolves_citations():
    raw = {
        "title": "Raft",
        "one_liner": "A readable consensus algorithm.",
        "thirty_second": {
            "text": "Raft keeps replicated logs in sync via a leader.",
            "citations": ["s1", 2, "s99", "https://example.com/raft"],
        },
        "mental_model": {
            "text": "A leader appends entries and replicates them.",
            "where_it_breaks": "Network partitions complicate leader leases.",
            "citations": ["s1"],
        },
        "layers": {
            "eli5": {"text": "A team captain keeps everyone's notes in sync.", "citations": ["s2"]},
            "practitioner": {"text": "Leader election uses randomized timeouts.", "citations": ["s1"]},
            "expert": {"text": "Log matching and safety properties.", "citations": ["s1"]},
        },
        "jargon": [{"term": "term", "meaning": "election term"}],
        "key_ideas": [{"title": "Leader election", "summary": "Randomized timeouts.", "citations": ["s1"]}],
        "landscape": {
            "consensus": [{"text": "Raft is used in etcd.", "citations": ["s2"]}],
            "contested": [{"text": "Paxos vs Raft.", "citations": ["s1"]}],
        },
        "canon": [{"name": "Raft paper", "kind": "paper", "why": "The original.", "source_id": "s1"}],
        "how_people_talk": {
            "framings": ["Understandability"],
            "good_questions": ["How does leader election work?"],
            "analogies": ["Parliament"],
        },
        "know_your_limits": {
            "dont_claim": ["You have run Raft in production."],
            "say_instead": ["I've read the paper."],
        },
        "larp_check": [{"question": "What is Raft?", "answer": "A consensus algorithm.", "kind": "recall"}],
    }

    brief = normalize_brief(raw, "Raft consensus", make_sources())

    assert brief.topic == "Raft consensus"
    assert brief.title == "Raft"
    assert brief.thirty_second.citations == ["s1", "s2"]
    assert brief.mental_model.citations == ["s1"]
    assert brief.layers.eli5.citations == ["s2"]
    assert brief.landscape.consensus[0].citations == ["s2"]
    assert brief.canon[0].source_id == "s1"
    assert brief.larp_check[0].question == "What is Raft?"
    assert len(brief.sources) == 3
    assert brief.demo is False


def test_normalize_brief_falls_back_to_explain_question():
    raw = {
        "title": "X",
        "one_liner": "Y",
        "thirty_second": {"text": "X is a thing.", "citations": ["s1"]},
        "larp_check": [],
    }
    brief = normalize_brief(raw, "X", make_sources())
    assert len(brief.larp_check) == 1
    assert brief.larp_check[0].kind == "explain"


def test_normalize_expansion():
    raw = {
        "title": "Leader election",
        "explanation": {"text": "Nodes elect a leader.", "citations": ["s1", "nope"]},
        "key_points": [{"text": "Randomized timeouts avoid split votes.", "citations": [1]}],
        "follow_ups": ["What happens during a partition?"],
    }
    result = normalize_expansion(raw, "Leader election", make_sources())
    assert result.explanation.citations == ["s1"]
    assert result.key_points[0].citations == ["s1"]
    assert result.follow_ups == ["What happens during a partition?"]


def test_normalize_brief_resolves_comma_separated_citations():
    raw = {
        "title": "Raft",
        "one_liner": "Consensus made understandable.",
        "thirty_second": {"text": "Raft replicates a log.", "citations": "s1, s2"},
        "canon": [{"name": "Raft", "kind": "paper", "source_id": "s1"}],
    }
    brief = normalize_brief(raw, "Raft", make_sources())
    assert brief.thirty_second.citations == ["s1", "s2"]


def test_demo_brief_and_expansion_work_without_llm():
    sources = make_sources()
    brief = build_demo_brief("Raft consensus", sources)
    assert brief.demo is True
    assert brief.sources == sources
    assert brief.thirty_second.text
    assert brief.larp_check
    assert brief.key_ideas

    expansion = build_demo_expansion("Leader election", sources)
    assert expansion.demo is True
    assert expansion.sources == sources
    assert expansion.explanation.text
    assert expansion.key_points
