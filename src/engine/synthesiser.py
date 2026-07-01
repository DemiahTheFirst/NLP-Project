"""CEO synthesiser: recommendations and a briefing from the analyser findings."""

import json

from pydantic import ValidationError

import config
from src.engine import prompts
from src.models.schemas import Briefing, Recommendation

KINDS = ("opportunity", "risk", "trend")


def synthesise(findings, generate, feedback=""):
    """Recommendations, a briefing and the ordered findings, from the findings grouped by kind.

    Returns a (recommendations, briefing, ordered) triple, the first empty and
    the briefing None when there are no findings. Recommendations are validated
    one by one (the invalid dropped) and shape-checked (each cites at least one
    in-range finding, capped at three) but still carry their finding-number
    citations; the graph resolves them to document ids after validation. The
    briefing is returned as is. Priority and risk are the model's own fields.
    """
    ordered = _order(findings)
    if not ordered:
        return [], None, ordered
    raw = generate(prompts.SYNTHESISER_SYSTEM, _prompt(ordered, feedback))
    data = json.loads(raw)
    briefing = Briefing.model_validate(data["briefing"])
    recommendations = _validate(data["recommendations"])
    return _shape_check(recommendations, ordered), briefing.model_dump(), ordered


def feedback_text(reason):
    """The revise injection: the validator's reason for the synthesiser to address."""
    return prompts.SYNTHESISER_FEEDBACK.format(reason=reason)


def resolve(recommendations, ordered):
    """Stored records: cited findings expanded to document ids and to the findings addressed."""
    records = []
    for rec in recommendations:
        record = rec.model_dump()
        record["evidence"] = _cited_documents(rec.evidence, ordered)
        record["addresses"] = _addressed(rec.evidence, ordered)
        records.append(record)
    return records


def _order(findings):
    """Flatten the grouped findings into one list in the fixed kind order, tagging each with its kind."""
    ordered = []
    for kind in KINDS:
        for finding in findings.get(kind, []):
            ordered.append({"kind": kind, **finding})
    return ordered


def _prompt(ordered, feedback):
    """Number the findings from 1, each shown as kind, title, description and its level or category, and fill the template."""
    lines = []
    for number, finding in enumerate(ordered, start=1):
        tags = []
        if "impact_level" in finding:
            tags.append("impact: " + finding["impact_level"])
        if "severity_level" in finding:
            tags.append("severity: " + finding["severity_level"])
        if "category" in finding:
            tags.append("category: " + finding["category"])
        suffix = " (" + ", ".join(tags) + ")" if tags else ""
        lines.append("[{}] {}: {}. {}{}".format(
            number, finding["kind"], finding["title"], finding["description"], suffix))
    return prompts.SYNTHESISER_USER.format(
        findings="\n".join(lines),
        feedback=feedback,
        max_recommendations=config.MAX_RECOMMENDATIONS,
        rec_schema=prompts.RECOMMENDATION_SCHEMA,
        briefing_schema=prompts.BRIEFING_SCHEMA,
    )


def _validate(items):
    """Validate each recommendation on its own, dropping the invalid ones."""
    recommendations = []
    for item in items:
        try:
            recommendations.append(Recommendation.model_validate(item))
        except ValidationError:
            continue
    return recommendations


def _shape_check(recommendations, ordered):
    """Keep recommendations that cite at least one in-range finding, at most the cap."""
    kept = []
    for rec in recommendations:
        if any(1 <= number <= len(ordered) for number in rec.evidence):
            kept.append(rec)
        if len(kept) == config.MAX_RECOMMENDATIONS:
            break
    return kept


def _addressed(evidence, ordered):
    """The findings a recommendation cites, as kind and title, in citation order."""
    items = []
    for number in evidence:
        index = number - 1
        if 0 <= index < len(ordered):
            f = ordered[index]
            items.append({"kind": f["kind"], "title": f["title"]})
    return items


def _cited_documents(evidence, ordered):
    """Distinct document ids behind the cited findings, dropping finding numbers out of range."""
    documents = []
    for number in evidence:
        index = number - 1
        if 0 <= index < len(ordered):
            for doc_id in ordered[index]["evidence"]:
                if doc_id not in documents:
                    documents.append(doc_id)
    return documents
