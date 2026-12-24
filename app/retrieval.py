from __future__ import annotations

import asyncio
import html
import ipaddress
import logging
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import httpx

from .config import settings

logger = logging.getLogger("larpmax.retrieval")

USER_AGENT = "Larpmax/0.1 (grounded learning briefs; https://github.com/larpmax)"
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom"}
MARGINALIA_SEARCH_URL = "https://api.marginalia.nu/public/search/"
MARGINALIA_HTML_URL = "https://search.marginalia.nu/search"
MARGINALIA_TIMEOUT = httpx.Timeout(1.5, connect=1.0)
MARGINALIA_HTML_TIMEOUT = httpx.Timeout(8.0, connect=3.0)
MARGINALIA_WAIT_SECONDS = 1.1
PAGE_TIMEOUT = httpx.Timeout(4.0, connect=2.0)
MAX_PAGE_BYTES = 300_000

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "mean",
    "meaning", "more", "most", "my", "not", "of", "on", "or", "our", "really",
    "should", "so", "some", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "versus", "very", "vs", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "work", "working", "works", "would", "you", "your",
}

_DERIVATIONAL_SUFFIXES = {
    "able", "al", "ally", "ary", "ation", "e", "ed", "er", "ers", "es",
    "ible", "ic", "ical", "ing", "ion", "ions", "ism", "ist", "ity", "ive",
    "ization", "ize", "ized", "izing", "ly", "ment", "ness", "or", "ors",
    "ory", "ry", "s", "tion", "y",
}

_KEEP_PLURAL = {
    "analysis", "basis", "bios", "calculus", "campus", "chaos", "corpus",
    "cosmos", "crisis", "dos", "genus", "hypothesis", "ios", "linux", "redis",
    "series", "species", "status", "thesis", "virus",
}

_KEEP_ED = {
    "agreed", "bleed", "breed", "creed", "embed", "exceed", "freed", "greed",
    "proceed", "speed", "succeed",
}

_TRACKING_PARAMS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref"}

_TOKEN_RE = re.compile(r"(?<![^\W_])[a-z](?:\+\+|#)(?=$|[^\w+#])|[^\W_]+")
_CONTRACTION_RE = re.compile(r"['’](?:s|t|m|d|re|ve|ll)\b", re.I)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _tokenize(text: str) -> list[str]:
    normalized = _strip_accents(text or "").lower()
    normalized = _CONTRACTION_RE.sub("", normalized)
    return _TOKEN_RE.findall(normalized)


def clean_text(value: Any) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            positioned.append((pos, word))
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned)


def normalize_title(title: str) -> str:
    folded = _strip_accents(title or "").lower()
    return re.sub(r"[^\w]+", " ", folded.replace("_", " ")).strip()


def _canonical_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
    except ValueError:
        return raw.lower().rstrip("/")
    host = (parsed.hostname or "").lower().removeprefix("www.").rstrip(".")
    path = parsed.path.rstrip("/")
    if host.endswith("arxiv.org"):
        path = re.sub(r"(/abs/[^/]+)v\d+$", r"\1", path)
        path = re.sub(r"(/pdf/[^/]+?)v\d+(\.pdf)?$", r"\1\2", path)
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    query_pairs.sort()
    query = urlencode(query_pairs)
    return urlunparse(("", host, path, "", query, "")).lstrip("/")


def clean_query(query: str) -> str:
    query = re.sub(r"\s+", " ", query).strip()
    if len(query) > 240:
        query = query[:240].rsplit(" ", 1)[0]
    return query


QUESTION_PREFIX = re.compile(
    r"^(?:(?:"
    r"can\s+you|could\s+you|would\s+you|can\s+i|should\s+i|how\s+do\s+i|how\s+can\s+i|"
    r"can|could|should|would|do|does|did|is|are|was|were|why|how|what|when|where|who|which|"
    r"explain|tell\s+me\s+about|give\s+me(?:\s+an?\s+overview\s+of)?|overview\s+of"
    r")\b[\s,:-]*)+",
    re.I,
)

QUESTION_TRAILING_VERB = re.compile(r"\s+(?:work|works|mean|means|stand\s+for)$", re.I)


def _strip_outer_quotes(text: str) -> str:
    text = text.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    return text


def search_query(query: str) -> str:
    """Turn a natural question into a better keyword query for source APIs."""
    cleaned = clean_query(query)
    unwrapped = _strip_outer_quotes(re.sub(r"[?!]+$", "", cleaned).strip())
    reduced = QUESTION_PREFIX.sub("", unwrapped).strip()
    had_prefix = reduced != unwrapped
    reduced = _strip_outer_quotes(re.sub(r"^[?]+|[?!]+$", "", reduced).strip())
    if had_prefix:
        trimmed = QUESTION_TRAILING_VERB.sub("", reduced).strip()
        if trimmed:
            reduced = trimmed
    reduced = re.sub(r"^(?:a|an|the)\s+", "", reduced, flags=re.I).strip()
    return reduced if (len(reduced) >= 2 or (had_prefix and reduced)) else (unwrapped or cleaned)


def query_terms(query: str) -> list[str]:
    """Extract distinctive search terms used to score source relevance."""
    terms: list[str] = []
    tokens = _tokenize(query)
    for token in tokens:
        if token in STOPWORDS:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _collapse_double(stem: str) -> str:
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] in {"b", "d", "g", "m", "n", "p", "r", "t"}:
        return stem[:-1]
    return stem


def _fold_token(token: str) -> str:
    if any(ch in token for ch in ("+", "#")) or token.isdigit():
        return token
    if token in _KEEP_PLURAL or token in _KEEP_ED:
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ied"):
        return token[:-3] + "y"
    if len(token) >= 6 and token.endswith("ing"):
        raw_stem = token[:-3]
        stem = _collapse_double(raw_stem)
        if len(stem) >= 4 or (stem != raw_stem and len(stem) >= 3):
            return stem
    if len(token) >= 6 and token.endswith("ed") and not token.endswith("eed"):
        raw_stem = token[:-2]
        stem = _collapse_double(raw_stem)
        if len(stem) >= 4 or (stem != raw_stem and len(stem) >= 3):
            return stem
    if len(token) > 4 and token.endswith(("sses", "ches", "shes", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", "os")):
        return token[:-1]
    return token


def _text_signature(text: str) -> tuple[list[str], set[str], set[str]]:
    raw = _tokenize(text)
    raw_set = set(raw)
    folded = {_fold_token(token) for token in raw}
    return raw, raw_set, folded


def _is_derivational_match(short: str, long: str) -> bool:
    return (
        len(short) >= 6
        and long.startswith(short)
        and long[len(short) :] in _DERIVATIONAL_SUFFIXES
    )


def _term_present(term: str, raw_set: set[str], folded: set[str]) -> bool:
    if term in raw_set:
        return True
    if len(term) <= 2 or any(ch in term for ch in ("+", "#")) or term.isdigit():
        return False
    folded_term = _fold_token(term)
    if folded_term in folded:
        return True
    if len(folded_term) >= 6:
        for token in folded:
            if _is_derivational_match(folded_term, token) or _is_derivational_match(token, folded_term):
                return True
    return False


def _term_coverage(terms: list[str], text: str) -> int:
    if not terms:
        return 0
    _, raw_set, folded = _text_signature(text)
    return sum(1 for term in terms if _term_present(term, raw_set, folded))


def _contains_token_sequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    folded_needle = [_fold_token(t) for t in needle]
    folded_hay = [_fold_token(t) for t in haystack]
    width = len(folded_needle)
    for idx in range(len(folded_hay) - width + 1):
        if folded_hay[idx : idx + width] == folded_needle:
            return True
    return False


def _min_term_span(raw_tokens: list[str], terms: list[str]) -> int | None:
    """Return the shortest token span containing all query terms, or None."""
    if len(terms) < 2 or not raw_tokens:
        return None
    term_positions: list[list[int]] = []
    for term in terms:
        folded_term = _fold_token(term)
        positions: list[int] = []
        for idx, token in enumerate(raw_tokens):
            if token == term or (
                len(term) > 2
                and not any(ch in term for ch in ("+", "#"))
                and not term.isdigit()
                and _fold_token(token) == folded_term
            ):
                positions.append(idx)
        if not positions:
            return None
        term_positions.append(positions)

    best_span: int | None = None
    pointers = [0] * len(term_positions)
    while True:
        current = [(term_positions[i][pointers[i]], i) for i in range(len(term_positions))]
        low_pos, low_idx = min(current)
        high_pos, _ = max(current)
        span = high_pos - low_pos + 1
        if best_span is None or span < best_span:
            best_span = span
            if best_span == len(terms):
                return best_span
        pointers[low_idx] += 1
        if pointers[low_idx] >= len(term_positions[low_idx]):
            break
    return best_span


def _min_terms_required(count: int) -> int:
    if count <= 0:
        return 0
    if count <= 2:
        return count
    return max(2, math.ceil(count * 0.5))


def _relevance(item: dict[str, Any], terms: list[str], query_norm: str = "") -> tuple[int, float, bool]:
    """Return (matched term count, relevance bonus, strong phrase/proximity hit)."""
    if not terms:
        return 0, 0.0, False
    title = str(item.get("title") or "")
    snippet = str(item.get("snippet") or "")
    venue = str(item.get("venue") or "")
    authors = " ".join(item.get("authors") or [])
    combined = f"{title} {snippet} {venue} {authors}"
    content = f"{title} {snippet}"
    content_tokens, _, _ = _text_signature(content)
    _, raw_set, folded = _text_signature(combined)
    title_tokens, title_raw_set, title_folded = _text_signature(title)
    coverage = sum(1 for term in terms if _term_present(term, raw_set, folded))
    title_coverage = sum(1 for term in terms if _term_present(term, title_raw_set, title_folded))

    phrase_in_title = len(terms) >= 2 and _contains_token_sequence(title_tokens, terms)
    phrase_in_text = len(terms) >= 2 and _contains_token_sequence(content_tokens, terms)
    if not phrase_in_text and len(terms) >= 2 and query_norm:
        phrase_in_text = query_norm in normalize_title(f"{title} {snippet} {venue}")

    min_span = _min_term_span(content_tokens, terms) if len(terms) >= 2 else None
    near_hit = min_span is not None and min_span <= max(len(terms) + 4, 8)
    strong_hit = phrase_in_title or phrase_in_text or near_hit

    ratio = coverage / len(terms)
    bonus = ratio * 0.95 + (title_coverage / len(terms)) * 0.3
    if phrase_in_title:
        bonus += 0.45
    elif phrase_in_text:
        bonus += 0.35
    elif near_hit and min_span is not None:
        bonus += 0.25 if min_span <= len(terms) + 2 else 0.15
    if item.get("is_disambiguation"):
        bonus -= 0.8
    return coverage, bonus, strong_hit


def _fold_with_offsets(text: str) -> tuple[str, list[int]]:
    folded_chars: list[str] = []
    offsets: list[int] = []
    for idx, ch in enumerate(text):
        norm = _strip_accents(ch).lower()
        for out_ch in norm:
            folded_chars.append(out_ch)
            offsets.append(idx)
    return "".join(folded_chars), offsets


def _extract_match_excerpt(
    text: str,
    terms: list[str],
    *,
    before: int = 150,
    after: int = 520,
    max_len: int = 900,
) -> str:
    """Return a compact excerpt around the most query-relevant part of a page."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text or not terms:
        return ""
    lower, offsets = _fold_with_offsets(text)
    if not lower:
        return ""
    phrase = " ".join(terms)
    positions: list[int] = []

    if len(terms) >= 2:
        phrase_pattern = r"\W+".join(re.escape(term) for term in terms)
        for match in re.finditer(phrase_pattern, lower):
            positions.append(match.start())
            if len(positions) >= 10:
                break

    per_term_limit = 15
    for term in terms:
        count = 0
        if len(term) <= 2 or any(ch in term for ch in ("+", "#")) or term.isdigit():
            pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
        else:
            pattern = rf"(?<!\w){re.escape(term)}\w*"
        for match in re.finditer(pattern, lower):
            positions.append(match.start())
            count += 1
            if count >= per_term_limit:
                break

    if not positions:
        for term in terms:
            for match in re.finditer(re.escape(term), lower):
                positions.append(match.start())
                break
    if not positions:
        return ""

    # Deduplicate nearby candidate starts to avoid wasting work
    positions.sort()
    deduped: list[int] = []
    for pos in positions:
        if not deduped or pos - deduped[-1] > 40:
            deduped.append(pos)

    phrase_re = re.compile(r"\W+".join(re.escape(term) for term in terms)) if len(terms) >= 2 else None
    term_res = [
        re.compile(
            rf"(?<!\w){re.escape(term)}(?!\w)"
            if (len(term) <= 2 or any(ch in term for ch in ("+", "#")) or term.isdigit())
            else rf"(?<!\w){re.escape(term)}\w*"
        )
        for term in terms
    ]

    best_index = deduped[0]
    best_score = -1.0
    for position in deduped:
        window = lower[max(0, position - before) : min(len(lower), position + after)]
        _, raw_set, folded = _text_signature(window)
        coverage = sum(1 for term in terms if _term_present(term, raw_set, folded))
        occurrences = sum(min(len(regex.findall(window)), 4) for regex in term_res)
        score = coverage * 4.0 + occurrences
        if phrase_re and phrase_re.search(window):
            score += len(terms) * 3.0
        elif phrase in window:
            score += len(terms) * 3.0
        if score > best_score:
            best_score = score
            best_index = position

    folded_start = max(0, best_index - before)
    folded_end = min(len(lower), best_index + after)
    start = offsets[folded_start]
    end = offsets[folded_end - 1] + 1 if folded_end > 0 else len(text)
    excerpt = text[start:end].strip()
    if start > 0:
        first_space = excerpt.find(" ")
        if first_space != -1 and first_space < 40:
            excerpt = excerpt[first_space + 1 :]
    if end < len(text):
        last_space = excerpt.rfind(" ")
        if last_space != -1 and last_space > len(excerpt) - 40:
            excerpt = excerpt[:last_space]
    if len(excerpt) > max_len:
        excerpt = excerpt[:max_len].rsplit(" ", 1)[0]
    return excerpt.strip()


def _is_public_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." in host
    return not (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )


async def fetch_openalex(client: httpx.AsyncClient, query: str, limit: int = 9) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "search": query,
        "per-page": limit,
        "sort": "relevance_score:desc",
    }
    if settings.openalex_mailto:
        params["mailto"] = settings.openalex_mailto
    response = await client.get("https://api.openalex.org/works", params=params)
    response.raise_for_status()
    results = response.json().get("results") or []

    items: list[dict[str, Any]] = []
    for rank, work in enumerate(results):
        if work.get("is_retracted") or work.get("type") == "paratext":
            continue
        title = clean_text(work.get("display_name") or work.get("title"))
        if not title:
            continue
        abstract = clean_text(reconstruct_abstract(work.get("abstract_inverted_index")))
        source = (work.get("primary_location") or {}).get("source") or {}
        authors = [
            clean_text((authorship.get("author") or {}).get("display_name"))
            for authorship in (work.get("authorships") or [])[:5]
        ]
        authors = [author for author in authors if author]
        url = (
            work.get("doi")
            or (work.get("open_access") or {}).get("oa_url")
            or work.get("id")
            or ""
        ).strip()
        items.append(
            {
                "title": title,
                "url": url,
                "type": "paper",
                "snippet": abstract[:1400],
                "authors": authors,
                "year": work.get("publication_year"),
                "venue": clean_text(source.get("display_name")),
                "citation_count": work.get("cited_by_count"),
                "source_api": "openalex",
                "rank": rank,
            }
        )
    return items


async def fetch_semantic_scholar(
    client: httpx.AsyncClient, query: str, limit: int = 5
) -> list[dict[str, Any]]:
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,year,venue,citationCount,authors,url,openAccessPdf",
    }
    response = await client.get(
        "https://api.semanticscholar.org/graph/v1/paper/search", params=params
    )
    if response.status_code == 429:
        logger.info("Semantic Scholar rate-limited; skipping")
        return []
    response.raise_for_status()

    items: list[dict[str, Any]] = []
    for rank, paper in enumerate(response.json().get("data") or []):
        title = clean_text(paper.get("title"))
        if not title:
            continue
        authors = [
            clean_text(author.get("name"))
            for author in (paper.get("authors") or [])[:5]
        ]
        url = paper.get("url") or ((paper.get("openAccessPdf") or {}).get("url")) or ""
        items.append(
            {
                "title": title,
                "url": url,
                "type": "paper",
                "snippet": clean_text(paper.get("abstract"))[:1400],
                "authors": [author for author in authors if author],
                "year": paper.get("year"),
                "venue": clean_text(paper.get("venue")),
                "citation_count": paper.get("citationCount"),
                "source_api": "semantic_scholar",
                "rank": rank,
            }
        )
    return items


async def fetch_arxiv(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict[str, Any]]:
    raw_terms = [
        term.strip("-")
        for term in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]*", query)
    ]
    terms = [
        term
        for term in raw_terms
        if term
        and term.lower() not in STOPWORDS
        and (len(term) >= 3 or term.isupper() or term.isdigit() or term.lower() in {"ai", "ml", "rl", "os", "db", "ip", "vr", "ar", "qc", "np", "gc", "io"})
    ][:6]
    phrase = re.sub(r'["\n\r]+', " ", query).strip()
    params: dict[str, Any] = {
        "search_query": " AND ".join(f"all:{term}" for term in terms) if terms else f'all:"{phrase}"',
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    response = await client.get("https://export.arxiv.org/api/query", params=params)
    response.raise_for_status()
    root = ET.fromstring(response.text)
    entries = root.findall("a:entry", ARXIV_NS)

    if not entries and phrase and terms and len(terms) < len(raw_terms):
        params["search_query"] = f'all:"{phrase}"'
        response = await client.get("https://export.arxiv.org/api/query", params=params)
        response.raise_for_status()
        root = ET.fromstring(response.text)
        entries = root.findall("a:entry", ARXIV_NS)

    items: list[dict[str, Any]] = []
    for rank, entry in enumerate(entries):
        link = entry.findtext("a:id", default="", namespaces=ARXIV_NS).strip()
        if "arxiv.org/api/errors" in link:
            continue
        title = clean_text(entry.findtext("a:title", default="", namespaces=ARXIV_NS))
        if not title:
            continue
        summary = clean_text(entry.findtext("a:summary", default="", namespaces=ARXIV_NS))
        published = entry.findtext("a:published", default="", namespaces=ARXIV_NS).strip()
        year = int(published[:4]) if published[:4].isdigit() else None
        authors = [
            clean_text(author.findtext("a:name", default="", namespaces=ARXIV_NS))
            for author in entry.findall("a:author", ARXIV_NS)[:5]
        ]
        items.append(
            {
                "title": title,
                "url": link,
                "type": "preprint",
                "snippet": summary[:1400],
                "authors": [author for author in authors if author],
                "year": year,
                "venue": "arXiv",
                "citation_count": None,
                "source_api": "arxiv",
                "rank": rank,
            }
        )
    return items


async def fetch_wikipedia(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict[str, Any]]:
    terms = query_terms(query)
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,
        "srprop": "snippet",
        "format": "json",
    }
    response = await client.get("https://en.wikipedia.org/w/api.php", params=params)
    payload: dict[str, Any] | None = None
    if response.status_code in {429, 503}:
        await asyncio.sleep(0.4)
        response = await client.get("https://en.wikipedia.org/w/api.php", params=params)
    if response.status_code == 429:
        logger.info("Wikipedia rate-limited; skipping")
        return []
    if response.status_code == 200:
        try:
            data = response.json()
        except ValueError:
            logger.warning("Wikipedia returned invalid JSON for %r", query)
            return []
        if isinstance(data, dict) and data.get("error"):
            # CirrusSearch occasionally returns a transient "too busy" error; retry once.
            await asyncio.sleep(0.4)
            response = await client.get("https://en.wikipedia.org/w/api.php", params=params)
            if response.status_code == 429:
                logger.info("Wikipedia rate-limited on retry; skipping")
                return []
        elif isinstance(data, dict):
            payload = data
    response.raise_for_status()
    if payload is None:
        try:
            parsed = response.json()
        except ValueError:
            logger.warning("Wikipedia returned invalid JSON for %r", query)
            return []
        payload = parsed if isinstance(parsed, dict) else {}
    if payload.get("error"):
        logger.warning("Wikipedia search error for %r: %s", query, payload.get("error"))
    search_results = (payload.get("query") or {}).get("search") or []
    entries = [
        (str(item.get("title")), clean_text(item.get("snippet")))
        for item in search_results
        if item.get("title")
    ]

    async def fetch_extract(title: str) -> str:
        try:
            extract_response = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                },
            )
            if extract_response.status_code != 200:
                return ""
            pages = ((extract_response.json().get("query") or {}).get("pages") or {})
            for page in pages.values():
                extract = clean_text(page.get("extract"))
                if extract:
                    return extract
        except Exception as exc:  # noqa: BLE001
            logger.debug("Wikipedia extract failed for %s: %s", title, exc)
        return ""

    async def fetch_summary(title: str, search_snippet: str, rank: int) -> dict[str, Any] | None:
        try:
            slug = quote(title.replace(" ", "_"), safe="()_,-")
            summary_response = await client.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
            )
            summary_data = summary_response.json() if summary_response.status_code == 200 else {}
            extract = clean_text(summary_data.get("extract"))
            resolved_title = clean_text(summary_data.get("title") or title)
            is_disambiguation = summary_data.get("type") == "disambiguation"

            snippet = extract
            if terms and _term_coverage(terms, f"{resolved_title} {extract}") < len(terms):
                full_extract = await fetch_extract(title)
                matched = _extract_match_excerpt(full_extract, terms)
                if matched:
                    snippet = matched
                    if (
                        extract
                        and _term_coverage(terms, extract) < len(terms)
                        and extract[:80].lower() not in snippet.lower()
                    ):
                        remaining = max(0, 1200 - len(snippet))
                        if remaining > 80:
                            snippet = f"{snippet} {extract[:remaining]}"
                elif search_snippet and _term_coverage(terms, search_snippet) > _term_coverage(terms, extract):
                    snippet = f"{search_snippet} {extract}".strip()
            elif not snippet:
                snippet = search_snippet

            if not snippet:
                return None
            desktop = (summary_data.get("content_urls") or {}).get("desktop") or {}
            item: dict[str, Any] = {
                "title": resolved_title,
                "url": desktop.get("page")
                or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                "type": "overview",
                "snippet": snippet[:1400],
                "authors": [],
                "year": None,
                "venue": "Wikipedia",
                "citation_count": None,
                "source_api": "wikipedia",
                "rank": rank,
            }
            if is_disambiguation:
                item["is_disambiguation"] = True
            return item
        except Exception as exc:  # noqa: BLE001
            logger.debug("Wikipedia summary failed for %s: %s", title, exc)
            return None

    results = await asyncio.gather(
        *(fetch_summary(title, search_snippet, rank) for rank, (title, search_snippet) in enumerate(entries))
    )
    items = [item for item in results if item]
    non_disambig = [item for item in items if not item.get("is_disambiguation")]
    return non_disambig if non_disambig else items


async def fetch_hn(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict[str, Any]]:
    response = await client.get(
        "https://hn.algolia.com/api/v1/search",
        params={"query": query, "tags": "story", "hitsPerPage": limit},
    )
    response.raise_for_status()

    items: list[dict[str, Any]] = []
    for rank, hit in enumerate(response.json().get("hits") or []):
        title = clean_text(hit.get("title"))
        if not title:
            continue
        points = hit.get("points") or 0
        comments = hit.get("num_comments") or 0
        created = str(hit.get("created_at") or "")[:4]
        object_id = hit.get("objectID") or ""
        story_text = clean_text(hit.get("story_text"))
        snippet = f"{points} points and {comments} comments on Hacker News."
        if story_text:
            snippet += f" {story_text[:900]}"
        linked_url = str(hit.get("url") or "").strip()
        if linked_url:
            snippet += f" Linked article: {linked_url}"
        items.append(
            {
                "title": title,
                "url": f"https://news.ycombinator.com/item?id={object_id}",
                "type": "discussion",
                "snippet": snippet[:1400],
                "authors": [clean_text(hit.get("author"))] if hit.get("author") else [],
                "year": int(created) if created.isdigit() else None,
                "venue": "Hacker News",
                "citation_count": points,
                "source_api": "hn_algolia",
                "rank": rank,
                "points": points,
                "linked_url": linked_url,
            }
        )
    return items


async def fetch_tavily(client: httpx.AsyncClient, query: str, limit: int = 3) -> list[dict[str, Any]]:
    if not settings.tavily_api_key:
        return []
    response = await client.post(
        "https://api.tavily.com/search",
        json={
            "api_key": settings.tavily_api_key,
            "query": query,
            "max_results": limit,
            "search_depth": "basic",
        },
    )
    response.raise_for_status()
    items: list[dict[str, Any]] = []
    for rank, result in enumerate(response.json().get("results") or []):
        title = clean_text(result.get("title"))
        url = str(result.get("url") or "").strip()
        if not title or not _is_public_http_url(url):
            continue
        host = (urlparse(url).hostname or "").removeprefix("www.")
        items.append(
            {
                "title": title,
                "url": url,
                "type": "web",
                "snippet": clean_text(result.get("content"))[:1400],
                "authors": [],
                "year": None,
                "venue": host,
                "citation_count": None,
                "source_api": "tavily",
                "rank": rank,
            }
        )
    return items


def _marginalia_item(raw_url: str, raw_title: str, raw_description: str, rank: int) -> dict[str, Any] | None:
    raw_url = html.unescape(str(raw_url or "")).strip()
    title = clean_text(re.sub(r"(?i)<wbr\s*/?>", "", str(raw_title or "")))
    if not title or not _is_public_http_url(raw_url):
        return None
    description = clean_text(re.sub(r"(?i)<wbr\s*/?>", "", str(raw_description or "")))
    host = (urlparse(raw_url).hostname or "").removeprefix("www.")
    return {
        "title": title,
        "url": raw_url,
        "type": "web",
        "snippet": description[:1400],
        "authors": [],
        "year": None,
        "venue": host,
        "citation_count": None,
        "source_api": "marginalia",
        "rank": rank,
    }


def _parse_marginalia_html(text: str, limit: int = 4) -> list[dict[str, Any]]:
    pattern = re.compile(
        r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>\s*</h2>'
        r"(.*?)(?=<h2[^>]*>\s*<a[^>]+href=\"|</main>|$)",
        re.S | re.I,
    )
    items: list[dict[str, Any]] = []
    for rank, (raw_url, raw_title, tail) in enumerate(pattern.findall(text)):
        if len(items) >= limit:
            break
        description_match = re.search(r"<p[^>]*>(.*?)</p>", tail, re.S | re.I)
        description = description_match.group(1) if description_match else ""
        item = _marginalia_item(raw_url, raw_title, description, rank)
        if item:
            items.append(item)
    return items


async def _fetch_marginalia_html(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, Any]]:
    headers = {
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        response = await client.get(
            MARGINALIA_HTML_URL,
            params={"query": query},
            timeout=MARGINALIA_HTML_TIMEOUT,
            headers=headers,
        )
        if response.status_code != 200:
            return []
        text = response.text
        if "Wait A Moment" in text:
            match = re.search(r'href="(/search\?[^"]+)"', text)
            if not match:
                return []
            href = html.unescape(match.group(1))
            await asyncio.sleep(MARGINALIA_WAIT_SECONDS)
            response = await client.get(
                "https://search.marginalia.nu" + href,
                timeout=MARGINALIA_HTML_TIMEOUT,
                headers=headers,
            )
            if response.status_code != 200:
                return []
            text = response.text
    except Exception as exc:  # noqa: BLE001
        logger.debug("Marginalia HTML search failed: %s", exc)
        return []
    return _parse_marginalia_html(text, limit)


async def fetch_marginalia(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict[str, Any]]:
    url = MARGINALIA_SEARCH_URL + quote(query, safe="")
    payload: dict[str, Any] | None = None
    try:
        response = await client.get(
            url,
            timeout=MARGINALIA_TIMEOUT,
            headers={"Accept": "application/json"},
        )
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict):
                payload = data
    except Exception as exc:  # noqa: BLE001
        logger.debug("Marginalia API failed, falling back to HTML: %s", exc)

    if payload is not None:
        items: list[dict[str, Any]] = []
        for rank, result in enumerate(payload.get("results") or []):
            if len(items) >= limit:
                break
            if not isinstance(result, dict):
                continue
            item = _marginalia_item(
                str(result.get("url") or ""),
                str(result.get("title") or ""),
                str(result.get("description") or ""),
                rank,
            )
            if item:
                items.append(item)
        if items:
            return items

    return await _fetch_marginalia_html(client, query, limit)


def _html_to_text(raw: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|svg|template)[^>]*>.*?</\1>", " ", raw)
    text = re.sub(r"(?is)<!--.*?-->", " ", text)
    main_match = re.search(r"(?is)<main\b[^>]*>(.*?)</main>", text)
    if main_match:
        text = main_match.group(1)
    else:
        article_match = re.search(r"(?is)<article\b[^>]*>(.*?)</article>", text)
        if article_match:
            text = article_match.group(1)
        else:
            text = re.sub(r"(?is)<(nav|footer|aside)\b[^>]*>.*?</\1>", " ", text)
    text = re.sub(
        r"(?i)<(?:/?(?:p|div|li|tr|h[1-6]|section|article|blockquote|td|th)|br\s*/?)>",
        " ",
        text,
    )
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def _fetch_page_excerpt(client: httpx.AsyncClient, url: str, terms: list[str]) -> str:
    if not terms or not _is_public_http_url(url):
        return ""
    try:
        async with client.stream(
            "GET",
            url,
            timeout=PAGE_TIMEOUT,
            follow_redirects=False,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
            },
        ) as response:
            if response.status_code != 200:
                return ""
            content_type = response.headers.get("content-type", "").lower()
            if content_type and not any(
                kind in content_type for kind in ("text/html", "application/xhtml", "text/plain")
            ):
                return ""
            chunks: list[bytes] = []
            size = 0
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
                size += len(chunk)
                if size >= MAX_PAGE_BYTES:
                    break
            raw = b"".join(chunks)[:MAX_PAGE_BYTES].decode(
                response.encoding or "utf-8", errors="replace"
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Page fetch failed for %s: %s", url, exc)
        return ""
    text = _html_to_text(raw)
    return _extract_match_excerpt(text, terms, before=120, after=1100, max_len=1400)


async def _enrich_web_items(
    client: httpx.AsyncClient, items: list[dict[str, Any]], terms: list[str], limit: int = 3
) -> None:
    if not items or not terms:
        return
    def candidate_priority(item: dict[str, Any]) -> tuple[float, int]:
        _, bonus, _ = _relevance(item, terms)
        snippet_len = len(str(item.get("snippet") or ""))
        needs_snippet = 1 if snippet_len < 220 else 0
        return (bonus + needs_snippet * 0.25, -snippet_len)

    candidates = sorted(
        (item for item in items if _is_public_http_url(str(item.get("url") or ""))),
        key=candidate_priority,
        reverse=True,
    )[:limit]
    if not candidates:
        return
    excerpts = await asyncio.gather(
        *(_fetch_page_excerpt(client, str(item["url"]), terms) for item in candidates),
        return_exceptions=True,
    )
    for item, excerpt in zip(candidates, excerpts):
        if isinstance(excerpt, Exception) or not excerpt:
            continue
        existing = str(item.get("snippet") or "")
        new_cov = _term_coverage(terms, excerpt)
        old_cov = _term_coverage(terms, existing)
        if new_cov > old_cov or (new_cov == old_cov and len(excerpt) > len(existing) + 80):
            item["snippet"] = excerpt[:1400]


def _source_score(item: dict[str, Any]) -> float:
    score = 0.0
    snippet = str(item.get("snippet") or "").strip()
    if snippet:
        score += 0.35
        if len(snippet) >= 80:
            score += 0.1
    citations = item.get("citation_count") or 0
    if citations:
        score += min(math.log10(citations + 1) / 8.0, 0.45)
    score += max(0.0, 0.4 - 0.05 * (item.get("rank") or 0))
    if item.get("type") == "preprint":
        score += 0.1
    return score


def _dedupe_and_rank(
    groups: dict[str, list[dict[str, Any]]], max_sources: int, query: str = ""
) -> list[dict[str, Any]]:
    terms = query_terms(query)
    query_norm = normalize_title(" ".join(terms)) if terms else normalize_title(query)
    min_required = _min_terms_required(len(terms))

    def relevance_bonus(item: dict[str, Any]) -> float:
        return _relevance(item, terms, query_norm)[1]

    def paper_key(item: dict[str, Any]) -> float:
        return _source_score(item) + relevance_bonus(item)

    def discussion_key(item: dict[str, Any]) -> float:
        return (
            _source_score(item)
            + min(math.log10((item.get("points") or 0) + 1) / 8.0, 0.15)
            + relevance_bonus(item)
        )

    prepared = {
        "papers": sorted(groups.get("papers", []), key=paper_key, reverse=True),
        "overviews": sorted(groups.get("overviews", []), key=paper_key, reverse=True),
        "discussions": sorted(groups.get("discussions", []), key=discussion_key, reverse=True),
        "web": sorted(groups.get("web", []), key=paper_key, reverse=True),
    }

    if terms:
        filtered: dict[str, list[dict[str, Any]]] = {}
        for bucket, items in prepared.items():
            filtered[bucket] = [
                item
                for item in items
                if _relevance(item, terms, query_norm)[0] >= min_required
            ]
        if any(filtered.values()):
            prepared = filtered
            if len(terms) == 2:
                strong_filtered: dict[str, list[dict[str, Any]]] = {}
                for bucket, items in prepared.items():
                    strong_filtered[bucket] = [
                        item
                        for item in items
                        if _relevance(item, terms, query_norm)[2]
                    ]
                if any(strong_filtered.values()):
                    prepared = strong_filtered
            elif len(terms) == 3:
                full_filtered: dict[str, list[dict[str, Any]]] = {}
                full_count = 0
                for bucket, items in prepared.items():
                    matched = [
                        item
                        for item in items
                        if _relevance(item, terms, query_norm)[0] == 3
                    ]
                    full_filtered[bucket] = matched
                    full_count += len(matched)
                if full_count >= 3:
                    prepared = full_filtered

    seen_urls: set[str] = set()

    def unique(bucket_name: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        seen_titles: set[str] = set()
        seen_linked: set[str] = set()
        for item in items:
            title_key = normalize_title(item.get("title", ""))
            url_key = _canonical_url(item.get("url") or "")
            linked_key = _canonical_url(item.get("linked_url") or "") if bucket_name == "discussions" else ""
            if not title_key or title_key in seen_titles:
                continue
            if url_key and url_key in seen_urls:
                continue
            if linked_key and linked_key in seen_linked:
                continue
            seen_titles.add(title_key)
            if url_key:
                seen_urls.add(url_key)
            if linked_key:
                seen_linked.add(linked_key)
            kept.append(item)
        return kept

    bucket_caps = [
        ("papers", 6),
        ("overviews", 2),
        ("discussions", 3),
        ("web", 3),
    ]

    deduped_by_bucket = {
        name: unique(name, prepared[name])
        for name, _ in bucket_caps
    }

    # Take up to each bucket's quota, reserving room proportionally when max_sources is small.
    total_cap = sum(cap for _, cap in bucket_caps)
    selected_by_bucket: dict[str, list[dict[str, Any]]] = {}
    overflow: list[tuple[float, str, dict[str, Any]]] = []

    if max_sources < total_cap:
        # Allocate at least 1 slot per non-empty bucket before expanding up to quotas.
        alloc = {name: 0 for name, _ in bucket_caps}
        remaining = max_sources
        for name, _ in bucket_caps:
            if remaining > 0 and deduped_by_bucket[name]:
                alloc[name] = 1
                remaining -= 1
        while remaining > 0:
            progressed = False
            for name, cap in bucket_caps:
                if remaining > 0 and alloc[name] < min(cap, len(deduped_by_bucket[name])):
                    alloc[name] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
        caps = alloc
    else:
        caps = dict(bucket_caps)

    for name, _ in bucket_caps:
        items = deduped_by_bucket[name]
        cap = caps[name]
        selected_by_bucket[name] = items[:cap]
        score_fn = discussion_key if name == "discussions" else paper_key
        for item in items[cap:]:
            overflow.append((score_fn(item), name, item))

    ordered: list[dict[str, Any]] = []
    for name, _ in bucket_caps:
        ordered.extend(selected_by_bucket[name])

    if len(ordered) < max_sources and overflow:
        overflow.sort(key=lambda entry: entry[0], reverse=True)
        for _, _, item in overflow:
            if len(ordered) >= max_sources:
                break
            ordered.append(item)

    ordered = ordered[:max_sources]

    sources: list[dict[str, Any]] = []
    for index, item in enumerate(ordered, start=1):
        source = dict(item)
        source["id"] = f"s{index}"
        source["number"] = index
        source.pop("rank", None)
        source.pop("points", None)
        source.pop("is_disambiguation", None)
        source.pop("linked_url", None)
        sources.append(source)
    return sources


async def retrieve_sources(query: str, max_sources: int | None = None) -> list[dict[str, Any]]:
    query = clean_query(query)
    if not query:
        return []
    api_query = search_query(query)
    limit_total = max_sources or settings.max_sources

    timeout = httpx.Timeout(settings.request_timeout, connect=5.0)
    async with httpx.AsyncClient(
        timeout=timeout,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/xml, text/xml, */*"},
        follow_redirects=True,
    ) as client:
        tasks = {
            "openalex": fetch_openalex(client, api_query),
            "semantic_scholar": fetch_semantic_scholar(client, api_query),
            "arxiv": fetch_arxiv(client, api_query),
            "wikipedia": fetch_wikipedia(client, api_query),
            "hn": fetch_hn(client, api_query),
            "tavily": fetch_tavily(client, api_query),
            "marginalia": fetch_marginalia(client, api_query),
        }
        names = list(tasks.keys())
        results = await asyncio.gather(*(tasks[name] for name in names), return_exceptions=True)

        web_items: list[dict[str, Any]] = []
        for name, result in zip(names, results):
            if name in {"tavily", "marginalia"} and not isinstance(result, Exception):
                web_items.extend(result)
        await _enrich_web_items(client, web_items, query_terms(api_query))

    groups: dict[str, list[dict[str, Any]]] = {
        "papers": [],
        "overviews": [],
        "discussions": [],
        "web": [],
    }
    for name, result in zip(names, results):
        if isinstance(result, Exception):
            logger.warning("Source adapter %s failed: %s", name, result)
            continue
        for item in result:
            item_type = item.get("type")
            if item_type in {"paper", "preprint"}:
                groups["papers"].append(item)
            elif item_type == "overview":
                groups["overviews"].append(item)
            elif item_type == "discussion":
                groups["discussions"].append(item)
            else:
                groups["web"].append(item)

    sources = _dedupe_and_rank(groups, limit_total, query=api_query)
    logger.info("Retrieved %d sources for query=%r", len(sources), query)
    return sources
