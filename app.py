"""Streamlit dashboard: reads the stored snapshot and renders the intelligence panels.

Read-only. The Refresh control runs the agent; `graph` is imported inside
the handler so the three models load only on a refresh, not on a plain page view.
The panels sit in two packed columns so neither column leaves row-aligned dead space.
"""

from datetime import datetime
from statistics import mean

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.storage import db

SOURCE_NAMES = {
    "newsapi": "NewsAPI",
    "finnhub": "Finnhub",
    "yfinance": "Yahoo Finance",
    "edgar": "SEC EDGAR",
    "bluesky": "Bluesky",
}

LEVEL_GOOD = {"High": "green", "Medium": "blue", "Low": "gray"}
LEVEL_ALERT = {"High": "red", "Medium": "orange", "Low": "gray"}
RECENT_LIMIT = 5
TREND_DAYS = 3  # sentiment trend window, half-day buckets; short because the corpus is days old
SENTIMENT_COLOURS = {"positive": "#2E7D32", "neutral": "#9E9E9E", "negative": "#C62828"}
LINK_COLUMN = st.column_config.LinkColumn("Link", display_text="Open")

STYLE = """
<style>
[data-testid="stStatusWidget"] {display: none;}
.block-container {padding-top: 2rem; padding-bottom: 1rem;}
[data-testid="stVerticalBlockBorderWrapper"] {padding: 0.2rem 0.8rem;}
[data-testid="stVerticalBlock"] {gap: 0.4rem;}
h4 {color: #76B900; margin: 0.1rem 0 0.3rem 0; font-size: 1rem;}
</style>
"""

COLUMNS = ["Title", "Source", "Type", "Companies", "Published", "Sentiment", "Link"]
BUILDERS = {
    "Title": lambda d: d["title"],
    "Source": lambda d: SOURCE_NAMES.get(d["source"], d["source"]),
    "Type": lambda d: d["source_type"],
    "Companies": lambda d: ", ".join(d["companies"]) if d["companies"] else "",
    "Published": lambda d: d["published_at"] or "",
    "Sentiment": lambda d: f"{d['doc_sentiment_label']} ({d['doc_sentiment_score']:+.2f})" if d["doc_sentiment_label"] else "",
    "Link": lambda d: d["url"],
}


def load_snapshot():
    """Return results grouped by kind, all documents, and the counts."""
    db.init()
    results = {}
    for row in db.read_results():
        results.setdefault(row["kind"], []).append(row["payload"])
    return results, db.read_documents(), db.overview()


def badge(label, value, scheme):
    """A coloured Streamlit badge whose colour comes from the scheme."""
    return f":{scheme.get(value, 'gray')}-badge[{label}: {value}]"


def tag(value):
    """A violet badge for a categorical value, underscores shown as spaces."""
    return f":violet-badge[{value.replace('_', ' ')}]"


def doc_table(docs, columns):
    """A compact table of documents with a link column, columns chosen per use."""
    frame = pd.DataFrame([{c: BUILDERS[c](d) for c in columns} for d in docs])
    st.dataframe(frame, hide_index=True, width="stretch", column_config={"Link": LINK_COLUMN})


def finding(headline, detail, ids, docs_by_id):
    """One finding: title and badges on a line, description and evidence behind a popover."""
    st.markdown(headline)
    with st.popover("Details"):
        st.write(detail)
        cited = [docs_by_id[i] for i in ids if i in docs_by_id]
        if cited:
            doc_table(cited, ["Title", "Source", "Type", "Published", "Sentiment", "Link"])


def overview_panel(results, counts):
    overview = (results.get("overview") or [{}])[0]
    a = st.columns(3)
    a[0].metric("Company", config.COMPANY)
    a[1].metric("Industry", overview.get("industry", ""))
    a[2].metric("Sector", overview.get("sector", ""))
    b = st.columns(3)
    b[0].metric("Documents", counts["document_count"])
    b[1].metric("Collected", counts["raw_count"])
    b[2].metric("Sources", counts["source_count"])
    st.caption(f"Last updated: {overview.get('last_updated', 'never')}")


def opportunity_monitor(results, docs_by_id):
    items = results.get("opportunity", [])
    if not items:
        st.write("None identified.")
        return
    for o in items:
        finding(
            f"**{o['title']}** {badge('Impact', o['impact_level'], LEVEL_GOOD)} {badge('Confidence', o['confidence'], LEVEL_GOOD)}",
            o["description"], o["evidence"], docs_by_id,
        )


def risk_monitor(results, docs_by_id):
    items = results.get("risk", [])
    if not items:
        st.write("None identified.")
        return
    for r in items:
        finding(
            f"**{r['title']}** {tag(r['category'])} {badge('Severity', r['severity_level'], LEVEL_ALERT)} {badge('Confidence', r['confidence'], LEVEL_GOOD)}",
            r["description"], r["evidence"], docs_by_id,
        )


def recommendations(results, docs_by_id):
    items = results.get("recommendation", [])
    if not items:
        st.write("None identified.")
        return
    for r in items:
        st.markdown(
            f"**{r['recommendation']}** {badge('Priority', r['priority'], LEVEL_ALERT)} "
            f"{badge('Risk', r['expected_risk_level'], LEVEL_ALERT)} {tag(r['risk_category'])}"
        )
        with st.popover("Details"):
            st.write(r["expected_impact"])
            for a in r.get("addresses", []):
                st.markdown(f"- {tag(a['kind'])} {a['title']}")
            cited = [docs_by_id[i] for i in r["evidence"] if i in docs_by_id]
            if cited:
                doc_table(cited, ["Title", "Source", "Type", "Published", "Sentiment", "Link"])


def market_intelligence(results, documents, docs_by_id):
    news = sorted(
        (d for d in documents if d["source_type"] == "news"),
        key=lambda d: d["published_at"] or datetime.min,
        reverse=True,
    )
    filings = [d for d in documents if d["source_type"] == "filing"]
    competitor = [d for d in news if d["companies"] and any(c != config.COMPANY for c in d["companies"])]
    trends = results.get("trend", [])

    with st.expander(f"Recent news ({len(news)})"):
        doc_table(news[:RECENT_LIMIT], ["Title", "Source", "Published", "Link"])
    with st.expander(f"Competitor activity ({len(competitor)})"):
        doc_table(competitor[:RECENT_LIMIT], ["Title", "Companies", "Published", "Link"])
    with st.expander(f"Announcements and filings ({len(filings)})"):
        doc_table(filings, ["Title", "Published", "Link"])

    st.markdown("**Trends**")
    if not trends:
        st.write("None identified.")
        return
    for t in trends:
        finding(f"**{t['title']}** {tag(t['category'])}", t["description"], t["evidence"], docs_by_id)


def _sentiment_treemap(col, docs, title):
    """A treemap of the positive/neutral/negative mix for one source, or a note if empty."""
    counts = {label: sum(1 for d in docs if d["doc_sentiment_label"] == label) for label in SENTIMENT_COLOURS}
    frame = pd.DataFrame({"sentiment": list(counts), "count": list(counts.values())})
    frame = frame[frame["count"] > 0]
    if frame.empty:
        col.markdown(f"**{title}**")
        col.write("None identified.")
        return
    fig = px.treemap(frame, path=["sentiment"], values="count", color="sentiment",
                     color_discrete_map=SENTIMENT_COLOURS, title=title)
    fig.update_layout(height=200, margin=dict(t=28, l=0, r=0, b=0), title_font_size=13)
    fig.update_traces(textinfo="label+percent root")
    col.plotly_chart(fig, width="stretch")


def _sentiment_trend(scored):
    """Half-day mean sentiment per source over the last TREND_DAYS, indexed by bucket."""
    dated = [d for d in scored if d["published_at"]]
    if not dated:
        return None
    frame = pd.DataFrame({
        "time": pd.to_datetime([d["published_at"] for d in dated], utc=True),
        "sentiment": [d["doc_sentiment_score"] for d in dated],
        "source": ["Public" if d["source_type"] == "social" else "News" for d in dated],
    })
    frame = frame[frame["time"] >= frame["time"].max() - pd.Timedelta(days=TREND_DAYS)]
    frame["bucket"] = frame["time"].dt.floor("12h")
    return frame.groupby(["bucket", "source"])["sentiment"].mean().unstack("source")


def sentiment_analysis(documents):
    scored = [d for d in documents if d["doc_sentiment_score"] is not None]
    if not scored:
        st.write("None identified.")
        return
    news = [d["doc_sentiment_score"] for d in scored if d["source_type"] == "news"]
    social = [d["doc_sentiment_score"] for d in scored if d["source_type"] == "social"]
    cards = st.columns(2)
    cards[0].metric("News sentiment", round(mean(news), 2) if news else "n/a")
    cards[1].metric("Public sentiment", round(mean(social), 2) if social else "n/a")

    maps = st.columns(2)
    _sentiment_treemap(maps[0], [d for d in scored if d["source_type"] == "news"], "News mix")
    _sentiment_treemap(maps[1], [d for d in scored if d["source_type"] == "social"], "Public mix")

    trend = _sentiment_trend(scored)
    if trend is not None and not trend.empty:
        st.caption(f"Half-day mean sentiment, last {TREND_DAYS} days")
        st.line_chart(trend)

    st.caption("Score is FinBERT's signed confidence, -1 (negative) to +1 (positive); filings excluded.")


def ceo_briefing(results):
    briefing = (results.get("briefing") or [None])[0]
    if not briefing:
        st.write("None identified.")
        return
    st.markdown("**What happened**")
    st.write(briefing["what_happened"])
    st.markdown("**Why it matters**")
    st.write(briefing["why_it_matters"])
    st.markdown("**What next**")
    st.write(briefing["what_next"])


@st.dialog("Document database", width="large")
def documents_dialog(documents):
    sources = sorted({d["source"] for d in documents})
    choice = st.selectbox("Source", ["All"] + sources, format_func=lambda s: SOURCE_NAMES.get(s, s))
    query = st.text_input("Search titles")

    shown = documents
    if choice != "All":
        shown = [d for d in shown if d["source"] == choice]
    if query:
        needle = query.lower()
        shown = [d for d in shown if needle in (d["title"] or "").lower()]
    shown = sorted(shown, key=lambda d: d["published_at"] or datetime.min, reverse=True)

    table = pd.DataFrame([{c: BUILDERS[c](d) for c in COLUMNS} for d in shown])
    st.caption(f"{len(shown)} documents")
    event = st.dataframe(
        table, hide_index=True, width="stretch",
        on_select="rerun", selection_mode="single-row",
        column_config={"Link": LINK_COLUMN},
    )

    if event.selection.rows:
        d = shown[event.selection.rows[0]]
        st.markdown(f"#### {d['title']}")
        meta = pd.DataFrame({
            "Field": ["Source", "Type", "Published", "Companies", "Sentiment", "Link"],
            "Value": [
                SOURCE_NAMES.get(d["source"], d["source"]),
                d["source_type"],
                d["published_at"] or "unknown",
                ", ".join(d["companies"]) if d["companies"] else "none tagged",
                f"{d['doc_sentiment_label']} ({d['doc_sentiment_score']:+.2f})" if d["doc_sentiment_label"] else "n/a",
                d["url"],
            ],
        })
        st.table(meta)
        st.write(d["body"] or "")


def boxed(title, render, *args):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        render(*args)


st.set_page_config(page_title=f"{config.COMPANY} Strategic Intelligence", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)

results, documents, counts = load_snapshot()
docs_by_id = {d["id"]: d for d in documents}

with st.sidebar:
    st.header(config.COMPANY)
    focus = st.text_input("Focus (optional)", value="China export controls")
    collect = st.checkbox("Collect new data", value=config.COLLECT)
    if st.button("Refresh", width="stretch"):
        with st.spinner("Refreshing the snapshot, this loads the models and runs the agent."):
            from src import graph
            graph.run(collect=collect, focus=focus)
        st.rerun()
    if st.button("Document database", width="stretch"):
        documents_dialog(documents)

st.title(f"{config.COMPANY} Strategic Intelligence")

left, right = st.columns(2)
with left:
    boxed("CEO Briefing", ceo_briefing, results)
    boxed("Opportunity Monitor", opportunity_monitor, results, docs_by_id)
    boxed("Market Intelligence", market_intelligence, results, documents, docs_by_id)
with right:
    boxed("Company Overview", overview_panel, results, counts)
    boxed("Risk Monitor", risk_monitor, results, docs_by_id)
    boxed("Sentiment", sentiment_analysis, documents)
    boxed("Strategic Recommendations", recommendations, results, docs_by_id)