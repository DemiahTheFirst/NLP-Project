"""Collectors for the five public sources. Each returns raw payloads tagged
with their source. Nothing here touches the database."""

import datetime as dt

import requests
import yfinance as yf

import config


def collect_newsapi(query):
    resp = requests.get(
        config.NEWSAPI_URL,
        headers={"X-Api-Key": config.env("NEWSAPI_KEY")},
        params={
            "q": query,
            "language": config.NEWSAPI_LANGUAGE,
            "pageSize": config.NEWSAPI_PAGE_SIZE,
            "sortBy": "publishedAt",
        },
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return [{"source": "newsapi", "payload": a} for a in resp.json().get("articles", [])]


def collect_finnhub(tickers):
    today = dt.date.today()
    start = today - dt.timedelta(days=config.FINNHUB_LOOKBACK_DAYS)
    items = []
    for ticker in tickers:
        resp = requests.get(
            config.FINNHUB_URL,
            params={
                "symbol": ticker,
                "from": start.isoformat(),
                "to": today.isoformat(),
                "token": config.env("FINNHUB_KEY"),
            },
            timeout=config.REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        items += [{"source": "finnhub", "payload": i} for i in resp.json()]
    return items


def collect_edgar():
    headers = {"User-Agent": config.env("SEC_USER_AGENT")}
    subs = requests.get(config.SEC_SUBMISSIONS_URL.format(cik=config.SEC_CIK), headers=headers, timeout=config.REQUEST_TIMEOUT)
    subs.raise_for_status()
    recent = subs.json()["filings"]["recent"]

    rows = list(zip(recent["form"], recent["accessionNumber"],
                    recent["primaryDocument"], recent["filingDate"]))
    rows.sort(key=lambda r: r[3], reverse=True)  # newest first

    selected, counts = [], {}
    for form, accession, document, filing_date in rows:
        wanted = config.SEC_FILING_COUNTS.get(form)
        if not wanted or counts.get(form, 0) >= wanted:
            continue
        counts[form] = counts.get(form, 0) + 1
        selected.append((form, accession, document, filing_date))

    out = []
    cik_plain = config.SEC_CIK.lstrip("0")
    for form, accession, document, filing_date in selected:
        url = config.SEC_ARCHIVE_URL.format(cik=cik_plain, accession=accession.replace("-", ""), document=document)
        doc = requests.get(url, headers=headers, timeout=config.REQUEST_TIMEOUT)
        doc.raise_for_status()
        out.append({"source": "edgar", "payload": {
            "form": form,
            "accession": accession,
            "filing_date": filing_date,
            "url": url,
            "document": doc.text,
        }})
    return out


def collect_yfinance_news(tickers):
    items = []
    for ticker in tickers:
        news = yf.Ticker(ticker).news or []
        items += [{"source": "yfinance", "payload": i} for i in news]
    return items


def collect_bluesky(queries):
    items = []
    for query in queries:
        resp = requests.get(
            config.BLUESKY_SEARCH_URL,
            params={"q": query, "limit": config.BLUESKY_LIMIT, "sort": "latest"},
            headers={"User-Agent": "NVIDIA-NLP-Exam"},
            timeout=config.REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        items += [{"source": "bluesky", "payload": post} for post in resp.json().get("posts", [])]
    return items


def collect_selected(plan):
    """Run the planner's selected external collectors plus the fixed EDGAR base.

    EDGAR (NVIDIA's CIK) always runs as the internal base; each external source
    runs only if the plan selected it. Returns the raw items; the caller writes them.
    """
    tickers = [c.ticker for c in plan.companies]
    items = collect_edgar()
    if "newsapi" in plan.sources:
        items += collect_newsapi(plan.collection.newsapi_query)
    if "finnhub" in plan.sources:
        items += collect_finnhub(tickers)
    if "yfinance" in plan.sources:
        items += collect_yfinance_news(tickers)
    if "bluesky" in plan.sources:
        items += collect_bluesky(plan.collection.bluesky_queries)
    return items


def collect_yfinance_info():
    try:
        info = yf.Ticker(config.TICKER).info or {}
    except Exception:
        info = {}
    return {
        "industry": info.get("industry") or config.COMPANY_OVERVIEW_FALLBACK["industry"],
        "sector": info.get("sector") or config.COMPANY_OVERVIEW_FALLBACK["sector"],
    }

