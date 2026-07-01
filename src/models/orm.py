"""SQLAlchemy tables: raw_documents, documents, results."""

import datetime as dt

from sqlalchemy import Column, DateTime, Float, Integer, JSON, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def _utcnow():
    return dt.datetime.now(dt.timezone.utc)


class RawDocument(Base):
    __tablename__ = "raw_documents"

    id = Column(String, primary_key=True)              # hash of the raw payload
    source = Column(String, nullable=False)
    collected_at = Column(DateTime, default=_utcnow, nullable=False)
    raw = Column(JSON, nullable=False)


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True)              # hash of the cleaned text (title + body)
    source = Column(String, nullable=False)
    source_type = Column(String, nullable=False)       # news, filing or social
    title = Column(String, nullable=False)
    body = Column(String, nullable=False)
    url = Column(String, nullable=False)
    published_at = Column(DateTime)
    companies = Column(JSON)
    doc_sentiment_score = Column(Float)                # news and social
    doc_sentiment_label = Column(String)               # news and social


class Result(Base):
    __tablename__ = "results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    kind = Column(String, nullable=False)
    payload = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=_utcnow, nullable=False)