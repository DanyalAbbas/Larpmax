# Larpmax

**A hybrid search engine for becoming conversationally fluent in anything, fast.**

Type a topic. Larpmax pulls real sources (papers, overviews, practitioner chatter), synthesizes a grounded "larp brief", and gives you rabbit holes plus an active-recall self-check. The goal is that by the time you're in the room, it isn't a larp anymore.

> If you can't defend it, don't claim it.

## What's in the MVP

- **Grounded brief** — 30-second version, mental model (and where it breaks), ELI5 / practitioner / expert layers, jargon decoder, consensus vs. contested landscape, canon, how people talk about it, and "know your limits".
- **Real sources** — OpenAlex, Semantic Scholar, arXiv, Wikipedia, Hacker News Algolia, and Marginalia web search (free, no key); optional Tavily web results if you add a key. Query-term relevance filtering drops off-topic noise, Wikipedia full-text extracts surface exact matches, and top web pages are fetched for grounded excerpts. Every claim block carries citation chips that open the supporting excerpt.
- **Rabbit holes** — expand any key idea into a deeper, separately sourced mini-brief; follow-up questions start a new search.
- **Larp Check** — recall/explain questions with reveal + "Got it / Not yet" grading, saved per topic in `localStorage`.
- **Library + export** — save briefs locally and export the whole brief as Markdown.
- **Works without an API key** — if `GROQ_API_KEY` is unset, Larpmax runs in demo mode: it still retrieves real sources and assembles a source map, clearly labelled as a demo.
- **Extreme brainrot maximalist UI** — Y2K/GeoCities collage energy with retro windows, marquees, sticker suggestions, a LARP-o-meter synced to Larp Check progress, a fake `brainrot.fm` player, visitor odometer, blinkies, guestbook/webring easter eggs, and an emoji cursor trail on desktop. Animations are disabled under `prefers-reduced-motion`, and all brief features remain accessible.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
cp .env.example .env
# Optional for full synthesis: put your Groq key in .env
uv run uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>.

Run the tests:

```bash
uv run pytest -q
```

## Configuration

All keys are **server-side only** and live in `.env` (never in the browser or the static frontend).

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | No (demo mode without it) | Groq API key for synthesis. |
| `GROQ_MODEL` | No | Primary model. Default: `openai/gpt-oss-120b`. |
| `GROQ_FALLBACK_MODELS` | No | Comma-separated fallbacks, default `llama-3.3-70b-versatile,openai/gpt-oss-20b`. |
| `GROQ_BASE_URL` | No | Defaults to `https://api.groq.com/openai/v1`. |
| `OPENALEX_MAILTO` | No | Contact email for OpenAlex's polite pool. |
| `TAVILY_API_KEY` | No | Enables extra open-web results. |
| `REQUEST_TIMEOUT` | No | Per-source HTTP timeout in seconds (default `12`). |
| `MAX_SOURCES` | No | Cap on retrieved sources per brief (default `14`). |
| `LARPMAX_DEMO` | No | Set to `1` to force demo mode even with a key. |

## How it works

```
topic
  → query cleanup (strip question wrappers)
  → parallel retrieval: OpenAlex · Semantic Scholar · arXiv · Wikipedia · HN · Marginalia · Tavily?
  → Wikipedia extract matching + web page excerpt enrichment
  → dedupe + query-term relevance/citation ranking → balanced source list (s1…sN)
  → Groq JSON-mode synthesis with strict citation IDs
  → citation validation (drops unknown IDs, resolves numeric/URL/title refs)
  → streamed SSE: status → sources → brief → done
```

- `app/retrieval.py` — source adapters, query cleanup, dedupe/ranking.
- `app/llm.py` — Groq client with model/parameter fallbacks, prompts, and normalization/validation of model JSON.
- `app/fallback.py` — deterministic demo brief/expansion built from retrieved sources.
- `app/main.py` — FastAPI routes: `/`, `/api/health`, `/api/brief-stream` (SSE), `/api/brief`, `/api/expand`.
- `static/` — dependency-free frontend (HTML/CSS/JS). No build step.

### API

```bash
# Stream a brief (SSE)
curl -N -X POST http://127.0.0.1:8000/api/brief-stream \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Raft consensus algorithm"}'

# Non-streaming brief (handy for testing)
curl -X POST http://127.0.0.1:8000/api/brief \
  -H 'Content-Type: application/json' \
  -d '{"topic":"CRISPR base editing"}'

# Expand a rabbit hole
curl -X POST http://127.0.0.1:8000/api/expand \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Raft consensus algorithm","node_title":"Leader election","node_summary":"Randomized timeouts."}'
```

## Grounding rules

1. The LLM only receives retrieved source excerpts and must cite source IDs (`s1`, `s2`, …).
2. Any citation ID that doesn't exist is dropped during normalization.
3. Sources are never invented by the model; the `sources` array always comes from retrieval.
4. Demo mode never pretends to synthesize: it labels itself and only surfaces retrieved excerpts.
5. Source links are restricted to `http(s)` URLs before rendering.

## Known limitations / next steps

- **No streaming tokens yet** — SSE streams stage updates and the final brief; Groq synthesis is a single JSON-mode call. Next: stream sections or use a heartbeat for long generations.
- **Retrieval quality varies by domain** — STEM topics have strong paper coverage; niche/general topics lean more on Wikipedia and Marginalia web results. Semantic Scholar and OpenAlex are occasionally rate-limited without keys. Next: curated source packs, Exa/Tavily, and a learned reranker.
- **No persistence beyond localStorage** — accounts, server-side library, spaced repetition, and a skill graph are Phase 2.
- **No conversation simulator yet** — Phase 2.
- **Citation precision isn't evaluated automatically yet** — next: golden set + entailment check to enforce the ≥95% citation precision target.
