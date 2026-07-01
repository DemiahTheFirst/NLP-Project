"""The three analysers: opportunity, risk and trend.

`analyse` runs one dimension end to end. It pools the dimension's retrieved
chunks into one numbered evidence block, makes a single LLM call, validates each
returned finding against its schema, maps the cited passage numbers to distinct
document ids, drops findings with no valid citation, and adds the confidence
label for opportunities and risks. It returns the findings for the graph to
store; it does not touch the database itself.
"""

import json

from pydantic import ValidationError

from src.engine import prompts, scoring
from src.models.schemas import Opportunity, Risk, Trend
from src.storage import vector_store

SCHEMAS = {"opportunity": Opportunity, "risk": Risk, "trend": Trend}
SCORED = ("opportunity", "risk")


def analyse(dimension, queries, retriever, generate):
    """Run one dimension and return its validated, scored findings.

    Args:
        dimension: "opportunity", "risk" or "trend".
        queries: the planner's retrieval queries for the dimension.
        retriever: the hybrid retriever from vector_store.build_retriever.
        generate: a callable (system_prompt, user_prompt) -> str, from nlp.py.
    """
    chunks = _gather(queries, retriever)
    raw = generate(prompts.ANALYSER_SYSTEM, _prompt(dimension, chunks))
    return _build(dimension, _parse(raw), chunks)


def _gather(queries, retriever):
    """Gather the queries' results into one list, in order."""
    pooled = []
    for query in queries:
        pooled.extend(vector_store.retrieve(retriever, query))
    return pooled


def _prompt(dimension, chunks):
    """Fill the user template with the numbered evidence and the dimension's spec."""
    spec = prompts.ANALYSER_DIMENSIONS[dimension]
    evidence = "\n".join(f"[{number}] {chunk['text']}" for number, chunk in enumerate(chunks, start=1))
    return prompts.ANALYSER_USER.format(
        instruction=spec["instruction"],
        rubric=spec["rubric"],
        category_line=spec["category_line"],
        evidence=evidence,
        schema=spec["schema"],
    )


def _parse(raw):
    """Parse the model's JSON output into a list of finding dicts."""
    return json.loads(raw)


def _build(dimension, items, chunks):
    """Validate each finding, resolve its citations to documents, and add confidence."""
    schema = SCHEMAS[dimension]
    parent_ids = [chunk["parent_id"] for chunk in chunks]
    findings = []
    for item in items:
        try:
            finding = schema.model_validate(item)
        except ValidationError:
            continue
        documents = _cited_documents(finding.evidence, parent_ids)
        if not documents:
            continue
        record = finding.model_dump()
        record["evidence"] = documents
        if dimension in SCORED:
            record["confidence"] = scoring.confidence_from_count(len(documents))
        findings.append(record)
    return findings


def _cited_documents(evidence, parent_ids):
    """Map cited passage numbers to distinct document ids, dropping out-of-range ones."""
    documents = []
    for number in evidence:
        index = number - 1
        if 0 <= index < len(parent_ids) and parent_ids[index] not in documents:
            documents.append(parent_ids[index])
    return documents