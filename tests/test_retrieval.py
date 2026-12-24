import httpx

from app.retrieval import (
    _canonical_url,
    _dedupe_and_rank,
    _enrich_web_items,
    _extract_match_excerpt,
    _fold_token,
    _parse_marginalia_html,
    _term_present,
    _text_signature,
    fetch_arxiv,
    fetch_hn,
    fetch_marginalia,
    fetch_openalex,
    fetch_semantic_scholar,
    fetch_tavily,
    fetch_wikipedia,
    normalize_title,
    query_terms,
    reconstruct_abstract,
    search_query,
)


def test_search_query_strips_question_wrappers():
    assert search_query("Why do central banks raise interest rates?") == "central banks raise interest rates"
    assert search_query("What is Raft consensus?") == "Raft consensus"
    assert search_query("Explain CRISPR base editing") == "CRISPR base editing"
    assert search_query("The attention economy") == "attention economy"
    assert search_query("Raft") == "Raft"
    assert search_query("Can you explain Raft consensus?") == "Raft consensus"
    assert search_query("How does CRISPR work?") == "CRISPR"
    assert search_query('Tell me about "Raft consensus"?') == "Raft consensus"
    assert search_query("deep work") == "deep work"
    assert search_query("What does X mean?") == "X"


def test_query_terms_handles_unicode_symbols_and_short_tokens():
    assert query_terms("C programming") == ["c", "programming"]
    assert query_terms("C++") == ["c++"]
    assert query_terms("C#") == ["c#"]
    assert query_terms("Vitamin D deficiency") == ["vitamin", "d", "deficiency"]
    assert query_terms("World War 2") == ["world", "war", "2"]
    assert query_terms("Gödel's incompleteness theorem") == ["godel", "incompleteness", "theorem"]
    assert query_terms("Schrödinger equation") == ["schrodinger", "equation"]
    assert query_terms("AI alignment") == ["ai", "alignment"]
    assert query_terms("p vs np") == ["p", "np"]


def test_fold_token_preserves_common_words():
    assert _fold_token("speed") == "speed"
    assert _fold_token("thing") == "thing"
    assert _fold_token("bring") == "bring"
    assert _fold_token("using") == "using"
    assert _fold_token("series") == "series"
    assert _fold_token("species") == "species"
    assert _fold_token("consensus") == "consensus"
    assert _fold_token("analysis") == "analysis"
    assert _fold_token("running") == "run"
    assert _fold_token("applied") == "apply"
    assert _fold_token("gambits") == "gambit"
    assert _fold_token("c++") == "c++"


def test_term_present_avoids_false_positives():
    false_positives = [
        ("javascript", "A guide to Java programming"),
        ("database", "We analyzed the data carefully"),
        ("blockchain", "Blocking ads in browsers"),
        ("software", "Soft robotics actuators"),
        ("hardware", "Hard problems in math"),
        ("typescript", "Static type checking"),
        ("openai", "Open source licenses"),
        ("chatgpt", "Group chat protocols"),
        ("framework", "Frames per second in video"),
        ("machine", "Mach 5 hypersonic flight"),
        ("quantum", "Quant trading strategies"),
        ("react", "Chemical reaction kinetics"),
        ("table", "A stable equilibrium"),
        ("graph", "Digital photography basics"),
        ("alien", "Salience maps in vision"),
        ("light", "Commercial flight safety"),
        ("c++", "Learning C programming"),
        ("2", "Published in 2024"),
    ]
    for term, text in false_positives:
        _, raw_set, folded = _text_signature(text)
        assert not _term_present(term, raw_set, folded), f"{term!r} falsely matched {text!r}"

    true_positives = [
        ("godel", "Gödel's incompleteness theorems"),
        ("algorithm", "Algorithmic game theory"),
        ("distributed", "Distributed systems and distribution"),
        ("c++", "Modern C++ templates"),
        ("2", "World War 2 history"),
        ("d", "Vitamin D supplements"),
        ("gambit", "List of chess gambits"),
    ]
    for term, text in true_positives:
        _, raw_set, folded = _text_signature(text)
        assert _term_present(term, raw_set, folded), f"{term!r} failed to match {text!r}"


def test_reconstruct_abstract():
    inverted = {"world": [1], "hello": [0], "again": [2]}
    assert reconstruct_abstract(inverted) == "hello world again"
    assert reconstruct_abstract(None) == ""


def test_normalize_title():
    assert normalize_title("Raft: A Consensus Algorithm!") == "raft a consensus algorithm"


def test_dedupe_and_rank_prefers_relevant_and_assigns_ids():
    groups = {
        "papers": [
            {
                "title": "Relevant Paper",
                "url": "https://example.com/a",
                "type": "paper",
                "snippet": "Abstract here.",
                "citation_count": 10,
                "rank": 0,
            },
            {
                "title": "Relevant Paper",
                "url": "https://example.com/duplicate",
                "type": "paper",
                "snippet": "Duplicate.",
                "citation_count": 1000,
                "rank": 0,
            },
            {
                "title": "Less Relevant Paper",
                "url": "https://example.com/b",
                "type": "paper",
                "snippet": "Abstract here.",
                "citation_count": 1,
                "rank": 5,
            },
        ],
        "overviews": [
            {
                "title": "Overview",
                "url": "https://example.com/overview",
                "type": "overview",
                "snippet": "Overview text.",
                "rank": 0,
            }
        ],
        "discussions": [],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=10)
    assert [source["id"] for source in sources] == ["s1", "s2", "s3"]
    assert [source["number"] for source in sources] == [1, 2, 3]
    assert sources[0]["title"] == "Relevant Paper"
    assert sources[1]["title"] == "Less Relevant Paper"
    assert sources[2]["type"] == "overview"
    assert "rank" not in sources[0]


def test_dedupe_and_rank_filters_off_topic_noise_for_multiword_query():
    groups = {
        "papers": [
            {
                "title": "Learning to avoid the behavioral gambit",
                "url": "https://example.com/ecology",
                "type": "paper",
                "snippet": "Behavioral ecology strategies.",
                "citation_count": 50,
                "rank": 0,
            },
            {
                "title": "Alien civilizations and their games",
                "url": "https://example.com/aliens",
                "type": "paper",
                "snippet": "Speculative astrobiology.",
                "citation_count": 20,
                "rank": 1,
            },
        ],
        "overviews": [
            {
                "title": "List of chess gambits",
                "url": "https://en.wikipedia.org/wiki/List_of_chess_gambits",
                "type": "overview",
                "snippet": "Alien Gambit – B15 – 1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Ng5 h6 6.Nxf7",
                "rank": 0,
            },
            {
                "title": "Gambit (Marvel Comics)",
                "url": "https://en.wikipedia.org/wiki/Gambit_(Marvel_Comics)",
                "type": "overview",
                "snippet": "Gambit is a superhero appearing in Marvel Comics.",
                "rank": 1,
            },
        ],
        "discussions": [],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=10, query="alien gambit")
    assert [source["title"] for source in sources] == ["List of chess gambits"]


def test_dedupe_and_rank_falls_back_when_nothing_matches_query():
    groups = {
        "papers": [
            {
                "title": "Some Paper",
                "url": "https://example.com/paper",
                "type": "paper",
                "snippet": "Unrelated text.",
                "rank": 0,
            }
        ],
        "overviews": [],
        "discussions": [],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=10, query="zzz qqq")
    assert [source["title"] for source in sources] == ["Some Paper"]


def test_extract_match_excerpt_finds_phrase_window():
    text = (
        "This is a list of chess gambits organized by opening. "
        "Mieses Gambit – B12 – 1.e4 c6 2.d4 d5 3.Be3 "
        "Alien Gambit – B15 – 1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Ng5 h6 6.Nxf7 "
        "Other entries follow."
    )
    excerpt = _extract_match_excerpt(text, ["alien", "gambit"])
    assert "Alien Gambit – B15" in excerpt
    assert "6.Nxf7" in excerpt


async def test_fetch_wikipedia_uses_full_extract_for_matching_window():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w/api.php":
            if request.url.params.get("list") == "search":
                return httpx.Response(
                    200,
                    json={
                        "query": {
                            "search": [
                                {
                                    "title": "List of chess gambits",
                                    "snippet": "Mieses Gambit ... Alien Gambit – B15",
                                }
                            ]
                        }
                    },
                )
            if request.url.params.get("prop") == "extracts":
                return httpx.Response(
                    200,
                    json={
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "List of chess gambits",
                                    "extract": (
                                        "This is a list of chess gambits. "
                                        "Alien Gambit – B15 – 1.e4 c6 2.d4 d5 3.Nc3 dxe4 "
                                        "4.Nxe4 Nf6 5.Ng5 h6 6.Nxf7. Other entries follow."
                                    ),
                                }
                            }
                        }
                    },
                )
        if request.url.path.startswith("/api/rest_v1/page/summary/"):
            return httpx.Response(
                200,
                json={
                    "title": "List of chess gambits",
                    "extract": "This is a list of chess gambits.",
                    "content_urls": {
                        "desktop": {"page": "https://en.wikipedia.org/wiki/List_of_chess_gambits"}
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_wikipedia(client, "alien gambit")
    assert len(results) == 1
    assert "Alien Gambit – B15" in results[0]["snippet"]
    assert "6.Nxf7" in results[0]["snippet"]


async def test_fetch_marginalia_parses_and_filters_results():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://www.chess.com/openings/Caro-Kann-Defense-Alien-Gambit",
                        "title": "Caro-Kann Defense: Alien Gambit",
                        "description": "The Alien Gambit is a chess opening.",
                    },
                    {
                        "url": "http://127.0.0.1/internal",
                        "title": "Local thing",
                        "description": "Should be filtered.",
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_marginalia(client, "alien gambit")
    assert len(results) == 1
    assert results[0]["source_api"] == "marginalia"
    assert results[0]["type"] == "web"
    assert results[0]["venue"] == "chess.com"


def test_parse_marginalia_html_extracts_results():
    markup = """
    <main>
      <h2 class="text-md">
        <a href="https://www.chess.com/openings/Caro-Kann-Defense-Alien-Gambit">Caro-<wbr>Kann Defense:<wbr> Alien Gambit</a>
      </h2>
      <div><p class="mt-2">The Alien Gambit is a chess opening created by Witty_<wbr>Alien.</p></div>
      <h2><a href="http://127.0.0.1/private">Private</a></h2>
      <div><p>Should be skipped.</p></div>
    </main>
    """
    results = _parse_marginalia_html(markup, limit=4)
    assert len(results) == 1
    assert results[0]["title"] == "Caro-Kann Defense: Alien Gambit"
    assert results[0]["url"] == "https://www.chess.com/openings/Caro-Kann-Defense-Alien-Gambit"
    assert "Witty_Alien" in results[0]["snippet"]
    assert results[0]["venue"] == "chess.com"


def test_dedupe_and_rank_keeps_proximity_matches_for_two_term_query():
    groups = {
        "papers": [
            {
                "title": "In Search of an Understandable Consensus Algorithm",
                "url": "https://raft.github.io/raft.pdf",
                "type": "paper",
                "snippet": "Raft is a consensus algorithm for managing a replicated log.",
                "citation_count": 5000,
                "rank": 0,
            }
        ],
        "overviews": [
            {
                "title": "Raft (algorithm)",
                "url": "https://en.wikipedia.org/wiki/Raft_(algorithm)",
                "type": "overview",
                "snippet": "Raft is a consensus algorithm for managing a replicated log.",
                "rank": 0,
            }
        ],
        "discussions": [
            {
                "title": "Why Raft consensus beats Paxos",
                "url": "https://news.ycombinator.com/item?id=123",
                "type": "discussion",
                "snippet": "100 points and 50 comments on Hacker News.",
                "citation_count": 100,
                "points": 100,
                "rank": 0,
            }
        ],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=14, query="raft consensus")
    titles = [source["title"] for source in sources]
    assert "In Search of an Understandable Consensus Algorithm" in titles
    assert "Raft (algorithm)" in titles
    assert "Why Raft consensus beats Paxos" in titles


def test_dedupe_and_rank_canonicalizes_urls_and_balances_and_backfills():
    assert _canonical_url("https://arxiv.org/abs/1706.03762v7") == _canonical_url(
        "http://arxiv.org/abs/1706.03762"
    )
    assert _canonical_url("https://www.example.com/post/?utm_source=hn#top") == _canonical_url(
        "https://example.com/post"
    )
    assert _canonical_url("https://news.ycombinator.com/item?id=1") != _canonical_url(
        "https://news.ycombinator.com/item?id=2"
    )

    groups = {
        "papers": [
            {
                "title": f"Paper {i}",
                "url": f"https://example.com/p{i}",
                "type": "paper",
                "snippet": "Raft consensus algorithm.",
                "rank": i,
            }
            for i in range(6)
        ],
        "overviews": [
            {
                "title": "Raft overview",
                "url": "https://en.wikipedia.org/wiki/Raft_(algorithm)",
                "type": "overview",
                "snippet": "Raft consensus algorithm.",
                "rank": 0,
            }
        ],
        "discussions": [
            {
                "title": "Raft HN",
                "url": "https://news.ycombinator.com/item?id=1",
                "type": "discussion",
                "snippet": "Raft consensus discussion.",
                "rank": 0,
            }
        ],
        "web": [
            {
                "title": "Raft blog",
                "url": "https://blog.example.com/raft",
                "type": "web",
                "snippet": "Raft consensus guide.",
                "rank": 0,
            }
        ],
    }
    small = _dedupe_and_rank(groups, max_sources=4, query="raft consensus")
    assert {item["type"] for item in small} == {"paper", "overview", "discussion", "web"}

    web_heavy = {
        "papers": [],
        "overviews": [],
        "discussions": [],
        "web": [
            {
                "title": f"Web {i}",
                "url": f"https://example.com/w{i}",
                "type": "web",
                "snippet": "Raft consensus guide.",
                "rank": i,
            }
            for i in range(5)
        ],
    }
    filled = _dedupe_and_rank(web_heavy, max_sources=5, query="raft consensus")
    assert len(filled) == 5


def test_extract_match_excerpt_handles_accents_and_many_first_term_hits():
    filler = "alien " * 60 + "intro text " * 20
    text = f"{filler} The Alien Gambit (B15) is a sharp chess opening. Gödel's incompleteness theorem proves limits."
    excerpt = _extract_match_excerpt(text, ["alien", "gambit"])
    assert "Alien Gambit" in excerpt

    accent_excerpt = _extract_match_excerpt(text, ["godel", "incompleteness"])
    assert "Gödel's incompleteness" in accent_excerpt


async def test_fetch_arxiv_keeps_two_letter_terms_and_skips_errors():
    seen_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append(request.url.params["search_query"])
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/api/errors#incorrect_id_format</id>
            <title>Error</title>
            <summary>Bad query</summary>
            <published>2024-01-01T00:00:00Z</published>
          </entry>
          <entry>
            <id> http://arxiv.org/abs/2401.00001v1 </id>
            <title>AI Alignment Survey</title>
            <summary>Overview of AI alignment.</summary>
            <published>2024-01-01T00:00:00Z</published>
          </entry>
        </feed>"""
        return httpx.Response(200, text=xml)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_arxiv(client, "AI alignment")
    assert seen_queries == ["all:AI AND all:alignment"]
    assert len(results) == 1
    assert results[0]["title"] == "AI Alignment Survey"
    assert results[0]["url"] == "http://arxiv.org/abs/2401.00001v1"


async def test_fetch_openalex_skips_retracted_and_cleans_jats():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "display_name": "Retracted Paper",
                        "is_retracted": True,
                        "abstract_inverted_index": {"bad": [0]},
                    },
                    {
                        "display_name": "Good Paper",
                        "is_retracted": False,
                        "abstract_inverted_index": {"<jats:p>Raft": [0], "works.</jats:p>": [1]},
                        "doi": "https://doi.org/10.1/good",
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_openalex(client, "raft")
    assert len(results) == 1
    assert results[0]["title"] == "Good Paper"
    assert results[0]["snippet"] == "Raft works."


async def test_fetch_semantic_scholar_handles_null_data():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": None})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_semantic_scholar(client, "raft")
    assert results == []


async def test_fetch_hn_includes_story_text():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "objectID": "42",
                        "title": "Ask HN: How does Raft handle split votes?",
                        "story_text": "<p>Randomized election timeouts prevent repeated split votes.</p>",
                        "points": 50,
                        "num_comments": 12,
                        "author": "alice",
                        "created_at": "2024-05-01T00:00:00Z",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_hn(client, "raft")
    assert len(results) == 1
    assert "Randomized election timeouts" in results[0]["snippet"]


async def test_fetch_tavily_handles_malformed_and_local_urls(monkeypatch):
    from app import retrieval

    monkeypatch.setattr(retrieval.settings, "tavily_api_key", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Bad URL", "url": "not-a-url", "content": "x"},
                    {"title": "Local", "url": "http://127.0.0.1/secret", "content": "x"},
                    {"title": "Valid", "url": "https://www.example.com/raft", "content": "Raft info."},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_tavily(client, "raft")
    assert len(results) == 1
    assert results[0]["venue"] == "example.com"


async def test_fetch_marginalia_encodes_slashes_in_query():
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"results": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await fetch_marginalia(client, "TCP/IP")
    assert "/public/search/TCP%2FIP" in seen_paths[0]


async def test_fetch_wikipedia_filters_disambiguation_when_articles_exist():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w/api.php":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "Raft", "snippet": "Raft may refer to..."},
                            {"title": "Raft (algorithm)", "snippet": "Consensus algorithm."},
                        ]
                    }
                },
            )
        if request.url.path.endswith("/Raft"):
            return httpx.Response(
                200,
                json={
                    "type": "disambiguation",
                    "title": "Raft",
                    "extract": "Raft may refer to several things.",
                },
            )
        if request.url.path.endswith("/Raft_(algorithm)"):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "Raft (algorithm)",
                    "extract": "Raft is a consensus algorithm.",
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_wikipedia(client, "raft consensus")
    assert [item["title"] for item in results] == ["Raft (algorithm)"]


async def test_enrich_web_items_prioritizes_relevant_short_snippets():
    fetched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fetched.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<main><p>Raft consensus uses a replicated log and leader election with randomized timeouts.</p></main>",
        )

    items = [
        {"title": "Unrelated A", "url": "https://a.example/x", "snippet": "Completely different topic."},
        {"title": "Unrelated B", "url": "https://b.example/y", "snippet": "Another unrelated page."},
        {"title": "Raft Consensus Guide", "url": "https://c.example/raft", "snippet": "Short Raft note."},
        {"title": "Raft Paper Notes", "url": "https://d.example/raft2", "snippet": "Raft consensus."},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await _enrich_web_items(client, items, ["raft", "consensus"], limit=2)
    assert fetched[0] == "https://c.example/raft" or fetched[1] == "https://c.example/raft"
    assert "https://d.example/raft2" in fetched
    assert "replicated log" in items[2]["snippet"]


def test_dedupe_and_rank_keeps_wikipedia_with_same_title_as_paper():
    groups = {
        "papers": [
            {
                "title": "Gödel's Incompleteness Theorems",
                "url": "https://doi.org/10.1/godel",
                "type": "paper",
                "snippet": "Gödel's incompleteness theorems in mathematical logic.",
                "citation_count": 200,
                "rank": 0,
            },
            {
                "title": "Gödel's incompleteness theorems",
                "url": "https://semanticscholar.org/paper/godel",
                "type": "paper",
                "snippet": "Duplicate paper entry.",
                "citation_count": 100,
                "rank": 1,
            },
        ],
        "overviews": [
            {
                "title": "Gödel's incompleteness theorems",
                "url": "https://en.wikipedia.org/wiki/G%C3%B6del%27s_incompleteness_theorems",
                "type": "overview",
                "snippet": "Gödel's incompleteness theorems are two theorems of mathematical logic.",
                "rank": 0,
            }
        ],
        "discussions": [],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=10, query="Gödel incompleteness theorem")
    assert [(s["type"], s["source_api"] if "source_api" in s else s["url"]) for s in sources] == [
        ("paper", "https://doi.org/10.1/godel"),
        ("overview", "https://en.wikipedia.org/wiki/G%C3%B6del%27s_incompleteness_theorems"),
    ]


def test_dedupe_and_rank_dedupes_hn_by_linked_url_and_strips_field():
    groups = {
        "papers": [],
        "overviews": [],
        "discussions": [
            {
                "title": "Raft Is So Fetch",
                "url": "https://news.ycombinator.com/item?id=1",
                "linked_url": "https://www.cockroachlabs.com/blog/raft-is-so-fetch",
                "type": "discussion",
                "snippet": "214 points on HN.",
                "citation_count": 214,
                "points": 214,
                "rank": 0,
            },
            {
                "title": "Raft explained through Mean Girls (2019)",
                "url": "https://news.ycombinator.com/item?id=2",
                "linked_url": "http://cockroachlabs.com/blog/raft-is-so-fetch/",
                "type": "discussion",
                "snippet": "136 points on HN.",
                "citation_count": 136,
                "points": 136,
                "rank": 1,
            },
            {
                "title": "Raft consensus in etcd",
                "url": "https://news.ycombinator.com/item?id=3",
                "linked_url": "https://etcd.io/docs/raft",
                "type": "discussion",
                "snippet": "90 points on HN.",
                "citation_count": 90,
                "points": 90,
                "rank": 2,
            },
        ],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=10, query="raft")
    assert [s["title"] for s in sources] == ["Raft Is So Fetch", "Raft consensus in etcd"]
    assert all("linked_url" not in s for s in sources)


def test_dedupe_and_rank_tightens_three_term_queries_when_full_matches_exist():
    groups = {
        "papers": [
            {
                "title": "Code Comprehension for Move Semantics in C++",
                "url": "https://example.com/p1",
                "type": "paper",
                "snippet": "C++ move semantics improves performance.",
                "rank": 0,
            },
            {
                "title": "Checking C++11 Move Semantics",
                "url": "https://example.com/p2",
                "type": "paper",
                "snippet": "Automatic checking of C++ move semantics.",
                "rank": 1,
            },
        ],
        "overviews": [
            {
                "title": "Move semantics",
                "url": "https://en.wikipedia.org/wiki/Move_semantics",
                "type": "overview",
                "snippet": "C++ first introduced move semantics in C++11.",
                "rank": 0,
            },
            {
                "title": "General semantics",
                "url": "https://en.wikipedia.org/wiki/General_semantics",
                "type": "overview",
                "snippet": "General semantics describes how people move ideas through language.",
                "rank": 1,
            },
        ],
        "discussions": [],
        "web": [],
    }
    sources = _dedupe_and_rank(groups, max_sources=10, query="C++ move semantics")
    titles = [s["title"] for s in sources]
    assert "Move semantics" in titles
    assert "General semantics" not in titles


async def test_fetch_wikipedia_handles_rate_limit_and_bad_json():
    calls = 0

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, text="")

    async with httpx.AsyncClient(transport=httpx.MockTransport(rate_limit_handler)) as client:
        assert await fetch_wikipedia(client, "raft consensus") == []
    assert calls == 2

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler)) as client:
        assert await fetch_wikipedia(client, "raft consensus") == []
