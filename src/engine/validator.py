"""Validator: do the cited findings justify the recommendations as a set?

`validate` makes one LLM call over the whole recommendation set, each shown with
its cited findings by kind, title and description, and returns a pass or fail
with a reason. It runs on the synthesiser's finding-number citations, before the
graph resolves them to document ids, so it tests the leap the synthesiser made.
"""

import json

from src.engine import prompts
from src.models.schemas import Verdict


def validate(recommendations, ordered, generate):
    """Pass or fail the recommendation set against its cited findings."""
    if not recommendations:
        return Verdict(verdict="pass", reason="no recommendations to validate")
    raw = generate(prompts.VALIDATOR_SYSTEM, prompts.VALIDATOR_USER.format(
        recommendations=_format(recommendations, ordered),
        schema=prompts.VALIDATOR_SCHEMA,
    ))
    return Verdict.model_validate(json.loads(raw))


def _format(recommendations, ordered):
    """Each recommendation with its cited findings, by kind, title and description."""
    blocks = []
    for number, rec in enumerate(recommendations, start=1):
        cited = _cited_findings(rec.evidence, ordered)
        blocks.append("[{}] {}\nCited findings:\n{}".format(number, rec.recommendation, cited))
    return "\n\n".join(blocks)


def _cited_findings(evidence, ordered):
    """The cited findings as kind, title and description, dropping numbers out of range."""
    lines = []
    for number in evidence:
        index = number - 1
        if 0 <= index < len(ordered):
            f = ordered[index]
            lines.append("- {}: {}. {}".format(f["kind"], f["title"], f["description"]))
    return "\n".join(lines)
