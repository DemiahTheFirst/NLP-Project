"""SQLite access, the only path to the relational store.

Built on the `orm.py` tables. Everything that touches SQLite goes through here:
the graph writes the raw and document layers and the results, the engine
resolves citations, and the dashboard reads. Reads return plain dicts so nothing
downstream depends on SQLAlchemy. Exact duplicates collapse on the content-hash
primary keys through insert-or-ignore.
"""

import hashlib
import json

from sqlalchemy import create_engine, delete, func, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import sessionmaker

import config
from src.models.orm import Base, Document, RawDocument, Result

engine = create_engine(f"sqlite:///{config.SQLITE_PATH}")
Session = sessionmaker(engine)


def init():
    """Create the data directory and the tables if they do not exist."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)


def _raw_id(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def write_raw(items):
    """Store raw payloads, skipping any already held with the same payload hash."""
    rows = [{"id": _raw_id(it["payload"]), "source": it["source"], "raw": it["payload"]} for it in items]
    if not rows:
        return
    with Session() as s:
        s.execute(sqlite_insert(RawDocument).values(rows).on_conflict_do_nothing())
        s.commit()


def read_raw():
    """Return the raw payloads as `{source, payload}` for the normaliser."""
    with Session() as s:
        return [{"source": r.source, "payload": r.raw} for r in s.scalars(select(RawDocument)).all()]


def write_documents(documents):
    """Store clean documents, collapsing exact duplicates on the content-hash id."""
    if not documents:
        return
    with Session() as s:
        s.execute(sqlite_insert(Document).values(documents).on_conflict_do_nothing())
        s.commit()


def _document_dict(d):
    return {
        "id": d.id,
        "source": d.source,
        "source_type": d.source_type,
        "title": d.title,
        "body": d.body,
        "url": d.url,
        "published_at": d.published_at,
        "companies": d.companies,
        "doc_sentiment_score": d.doc_sentiment_score,
        "doc_sentiment_label": d.doc_sentiment_label,
    }


def read_documents():
    """Return all documents as dicts for the indexer and enricher."""
    with Session() as s:
        return [_document_dict(d) for d in s.scalars(select(Document)).all()]


def apply_enrichment(records):
    """Write company tags and sentiment back onto each document by id."""
    with Session() as s:
        for r in records:
            s.execute(
                update(Document)
                .where(Document.id == r["id"])
                .values(
                    companies=r["companies"],
                    doc_sentiment_score=r["doc_sentiment_score"],
                    doc_sentiment_label=r["doc_sentiment_label"],
                )
            )
        s.commit()


def write_results(results):
    """Replace the results table with the new findings, one row per `{kind, payload}`."""
    with Session() as s:
        s.execute(delete(Result))
        if results:
            s.execute(sqlite_insert(Result).values(results))
        s.commit()


def read_results():
    """Return the findings as `{kind, payload}` for the dashboard to group by kind."""
    with Session() as s:
        return [{"kind": r.kind, "payload": r.payload} for r in s.scalars(select(Result)).all()]


def get_documents(ids):
    """Look up documents by id for citations: id to title, url, date and source type."""
    with Session() as s:
        docs = s.scalars(select(Document).where(Document.id.in_(list(ids)))).all()
        return {
            d.id: {"title": d.title, "url": d.url, "published_at": d.published_at, "source_type": d.source_type}
            for d in docs
        }


def overview():
    """Counts for the Company Overview panel: retained documents, raw collected, distinct sources."""
    with Session() as s:
        return {
            "document_count": s.scalar(select(func.count()).select_from(Document)),
            "raw_count": s.scalar(select(func.count()).select_from(RawDocument)),
            "source_count": s.scalar(select(func.count(func.distinct(Document.source)))),
        }