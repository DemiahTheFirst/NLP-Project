"""Chunk clean documents for the vector store.

Pure transform: it takes the clean document rows and returns chunk records,
each `{id, text, metadata}`, for `vector_store.py` to embed and write to Chroma.
It does not embed and does not touch Chroma. The splitter is built once with
`build_splitter` and passed in, so the chunking itself stays a pure function.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

import config


def build_splitter():
    """Build the token splitter from the bge-small tokeniser, sized to its 512-token limit."""
    tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=config.CHUNK_TOKENS,
        chunk_overlap=config.CHUNK_OVERLAP_TOKENS,
    )


def chunk_documents(documents, splitter):
    """Split each document into chunks for the vector store.

    Social posts are skipped: they feed sentiment only, not the evidence base.
    Returns chunk records `{id, text, metadata}`, where text is the document's
    title and body and metadata carries only the parent document id.
    """
    chunks = []
    for doc in documents:
        if doc["source_type"] == "social":
            continue
        text = f"{doc['title']}\n{doc['body']}"
        for n, piece in enumerate(splitter.split_text(text)):
            chunks.append({
                "id": f"{doc['id']}-{n}",
                "text": piece,
                "metadata": {"parent_id": doc["id"]},
            })
    return chunks