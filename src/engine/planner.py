"""Task planner: the goal turned into a plan of companies, collection terms and queries.

`plan` makes one LLM call and returns a validated Plan, with the retrieval
queries capped per dimension and NVIDIA guaranteed present. `feedback_text`
builds the re-plan injection from the previous plan and the sufficiency gaps.
"""

import json

import config
from src.engine import prompts
from src.models.schemas import Company, Plan


def plan(generate, feedback="", focus=""):
    """Plan the investigation. `focus` narrows the goal; `feedback` is the re-plan injection."""
    raw = generate(prompts.PLANNER_SYSTEM, prompts.PLANNER_USER.format(
        focus=prompts.PLANNER_FOCUS.format(focus=focus) if focus else "",
        feedback=feedback,
        max_queries=config.MAX_QUERIES_PER_DIMENSION,
        chunks_per_query=config.CHUNKS_PER_QUERY,
        schema=prompts.PLANNER_SCHEMA,
    ))
    result = Plan.model_validate(json.loads(raw))
    _cap_queries(result)
    _ensure_target(result)
    return result


def feedback_text(previous, gaps):
    """The re-plan injection: the previous queries and the gaps the new plan must close."""
    previous_queries = previous.queries.opportunity + previous.queries.risk + previous.queries.trend
    return prompts.PLANNER_FEEDBACK.format(
        gaps=", ".join(gaps),
        previous_queries="; ".join(previous_queries),
    )


def _cap_queries(result):
    """Cap each dimension's queries at the configured maximum, a backstop to the prompt's budget."""
    queries = result.queries
    queries.opportunity = queries.opportunity[: config.MAX_QUERIES_PER_DIMENSION]
    queries.risk = queries.risk[: config.MAX_QUERIES_PER_DIMENSION]
    queries.trend = queries.trend[: config.MAX_QUERIES_PER_DIMENSION]


def _ensure_target(result):
    """Guarantee NVIDIA is in the company set even if the model omitted it."""
    present = any(c.name.upper() == config.COMPANY or c.ticker.upper() == config.TICKER
                  for c in result.companies)
    if not present:
        result.companies.insert(0, Company(name=config.COMPANY, ticker=config.TICKER))
