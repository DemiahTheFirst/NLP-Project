"""Chroma access, the only path to the vector store.

Writes chunk vectors during the index step and serves hybrid retrieval to the
engine. For a query the EnsembleRetriever fuses a BM25 lexical search with a
dense bge-small search and returns the query's top chunks. The bge-small
embedding model is loaded once in nlp.py and passed in.
"""

from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

import config

COLLECTION = "chunks"


def build_store(embeddings):
    """Open the Chroma collection, creating it on first use.

    Args:
        embeddings: the bge-small embedding model, loaded once in nlp.py.
    """
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )


def add_chunks(store, chunks):
    """Embed and upsert chunk records to Chroma, keyed on the chunk id.

    Each record is {id, text, metadata: {parent_id}} from the indexer. The write
    upserts on the id, so re-indexing after a re-plan overwrites a chunk rather
    than duplicating it.
    """
    store.add_texts(
        texts=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        ids=[c["id"] for c in chunks],
    )


def build_retriever(store):
    """Build the hybrid BM25-plus-dense retriever over every stored chunk."""
    stored = store.get(include=["documents", "metadatas"])
    bm25 = BM25Retriever.from_texts(stored["documents"], metadatas=stored["metadatas"])
    bm25.k = config.CHUNKS_PER_QUERY
    dense = store.as_retriever(search_kwargs={"k": config.CHUNKS_PER_QUERY})
    return EnsembleRetriever(
        retrievers=[bm25, dense],
        weights=config.RETRIEVAL_WEIGHTS,
        c=config.RRF_K,
    )


def retrieve(retriever, query):
    """Return the query's top chunks as {text, parent_id}."""
    docs = retriever.invoke(query)[: config.CHUNKS_PER_QUERY]
    return [{"text": doc.page_content, "parent_id": doc.metadata["parent_id"]} for doc in docs]