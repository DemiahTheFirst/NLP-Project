"""Normalise raw payloads into clean document rows.

Pure transform: it takes the collector-shaped `{source, payload}` items (read
back from `raw_documents` by the graph) and returns document dicts for
`db.py` to insert. The article-and-English filter runs here and simply drops
items that should not enter the curated layer. Exact duplicates are left to the
insert-or-ignore write in `db.py`, which collapses them on the id.
"""

import datetime as dt
import hashlib
import html
import re

from langdetect import detect, DetectorFactory, LangDetectException

import config

DetectorFactory.seed = 42

BLOCK_TAGS = ("script", "style", "ix:header")


def _clean_filing(raw_html):
    """Filing HTML turned into readable text."""
    text = raw_html or ""
    for tag in BLOCK_TAGS:
        text = re.sub(rf"<{tag}\b.*?</{tag}>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _to_datetime(value):
    """Source date to datetime: a unix timestamp or an ISO 8601 string, or None."""
    if not value:
        return None
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value, dt.timezone.utc)
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _extract_newsapi(p):
    return {
        "title": p.get("title") or "",
        "body": p.get("description") or "",
        "url": p.get("url") or "",
        "published_at": _to_datetime(p.get("publishedAt")),
        "source_type": "news",
    }


def _extract_finnhub(p):
    return {
        "title": p.get("headline") or "",
        "body": p.get("summary") or "",
        "url": p.get("url") or "",
        "published_at": _to_datetime(p.get("datetime")),
        "source_type": "news",
    }


def _extract_yfinance(p):
    content = p["content"]
    title = content.get("title") or ""
    return {
        "title": title,
        "body": content.get("summary") or title,
        "url": (content.get("canonicalUrl") or {}).get("url") or "",
        "published_at": _to_datetime(content.get("pubDate")),
        "source_type": "news",
    }


def _extract_edgar(p):
    filing_date = p.get("filing_date") or ""
    return {
        "title": f"{config.COMPANY} {p.get('form', '')} {filing_date}".strip(),
        "body": _clean_filing(p.get("document")),
        "url": p.get("url") or "",
        "published_at": _to_datetime(filing_date),
        "source_type": "filing",
    }


def _bluesky_url(uri):
    """A bsky.app web link from an at:// post uri, or empty if it does not parse."""
    parts = uri.split("/")
    if uri.startswith("at://") and len(parts) >= 5:
        return f"https://bsky.app/profile/{parts[2]}/post/{parts[-1]}"
    return ""


def _extract_bluesky(p):
    record = p.get("record") or {}
    return {
        "title": "",
        "body": record.get("text") or "",
        "url": _bluesky_url(p.get("uri") or ""),
        "published_at": _to_datetime(record.get("createdAt")),
        "source_type": "social",
    }


_EXTRACTORS = {
    "newsapi": _extract_newsapi,
    "finnhub": _extract_finnhub,
    "yfinance": _extract_yfinance,
    "edgar": _extract_edgar,
    "bluesky": _extract_bluesky,
}


def _host(url):
    match = re.search(r"://([^/?#:]+)", url or "")
    host = match.group(1).lower() if match else ""
    return host[4:] if host.startswith("www.") else host


def _is_blocklisted_url(url):
    host = _host(url)
    if not host:
        return False
    parts = host.split(".")
    candidates = {".".join(parts[i:]) for i in range(len(parts))}
    return bool(candidates & config.NON_ARTICLE_HOSTS)


def _is_non_english(text):
    text = text.strip()
    if len(text) < config.MIN_CHARS_FOR_LANGUAGE:
        return False
    try:
        return detect(text) not in config.ALLOWED_LANGUAGES
    except LangDetectException:
        return False


def _doc_id(title, body):
    return hashlib.sha256(f"{title}\n{body}".encode("utf-8")).hexdigest()


def normalise(items):
    """Turn raw `{source, payload}` items into clean document dicts.

    Drops items on a blocklisted host or in a non-allowed language, and items
    with no title and no body. Returns rows ready for `db.py` to insert.
    """
    documents = []
    for item in items:
        extract = _EXTRACTORS.get(item["source"])
        if extract is None:
            continue
        fields = extract(item["payload"])
        title, body, url = fields["title"], fields["body"], fields["url"]
        if not title and not body:
            continue
        if _is_blocklisted_url(url) or _is_non_english(title + " " + body):
            continue
        documents.append({
            "id": _doc_id(title, body),
            "source": item["source"],
            "source_type": fields["source_type"],
            "title": title,
            "body": body,
            "url": url,
            "published_at": fields["published_at"],
        })
    return documents