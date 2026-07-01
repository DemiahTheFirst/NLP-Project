"""Sufficiency check: are the findings enough, or is a re-plan needed?

`check` makes one LLM call over the findings and their per-dimension and
sub-category counts, so a thin or empty sub-category is visible, and returns a
verdict with the gaps. It reads what the analysers already produced and does no
retrieval of its own.
"""

import json

from src.engine import prompts
from src.models.schemas import Sufficiency

DIMENSIONS = ("opportunity", "risk", "trend")
SUBCATEGORIES = {
    "opportunity": [],
    "risk": ["competitive", "regulatory", "supply_chain", "sentiment"],
    "trend": ["technology", "customer_behaviour", "industry"],
}


def check(findings, generate):
    """Judge whether the findings cover the goal, returning a verdict and the gaps."""
    raw = generate(prompts.SUFFICIENCY_SYSTEM, prompts.SUFFICIENCY_USER.format(
        findings=_format(findings),
        schema=prompts.SUFFICIENCY_SCHEMA,
    ))
    return Sufficiency.model_validate(json.loads(raw))


def _format(findings):
    """Per dimension: the count, the count per sub-category, then each finding's title."""
    blocks = []
    for dimension in DIMENSIONS:
        items = findings.get(dimension, [])
        lines = [f"{dimension}: {len(items)} findings"]
        for sub in SUBCATEGORIES[dimension]:
            count = sum(1 for f in items if f.get("category") == sub)
            lines.append(f"  {sub}: {count}")
        lines += [f"  - {f['title']}" for f in items]
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
