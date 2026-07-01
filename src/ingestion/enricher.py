"""Enrich documents with company tags and news sentiment.

`tag_companies` is plain text matching. `score_sentiment` uses the FinBERT
classifier loaded once in `nlp.py` and passed in. `enrich` walks the documents
and returns one enrichment record per document for `db.py` to write. Tags are
applied to every document; sentiment is scored on news and social posts.
"""

import re

import config


def tag_companies(text, companies):
    """Company tags found in the text, matched as whole words over the planner's set."""
    found = []
    for tag in companies:
        flags = 0 if tag in config.CASE_SENSITIVE_TAGS else re.IGNORECASE
        if re.search(rf"\b{re.escape(tag)}\b", text, flags):
            found.append(tag)
    return found


def score_sentiment(text, classifier):
    """FinBERT label and signed-confidence score for a piece of text."""
    result = classifier(text)[0]
    label, score = result["label"], result["score"]
    signed = {"positive": score, "negative": -score, "neutral": 0.0}[label]
    return signed, label


def enrich(documents, companies, classifier):
    """Tag the planner's companies on every document and score sentiment on news and social documents.

    Returns one record per document with the enrichment fields for `db.py` to write.
    """
    records = []
    for doc in documents:
        text = f"{doc['title']}\n{doc['body']}"
        score, label = None, None
        if doc["source_type"] in ("news", "social"):
            score, label = score_sentiment(text, classifier)
        records.append({
            "id": doc["id"],
            "companies": tag_companies(text, companies),
            "doc_sentiment_score": score,
            "doc_sentiment_label": label,
        })
    return records