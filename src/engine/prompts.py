"""The five LLM prompts: planner, analyser, sufficiency, synthesiser, validator.

Schema strings are kept as separate values and passed into the templates via
.format(), so the templates themselves hold no literal braces.
"""

PLANNER_SYSTEM = (
    "You are a strategic intelligence planner for NVIDIA. Your job is to decide what "
    "evidence to gather to answer the CEO's question: which sources to query, which "
    "companies to monitor, what news and posts to collect, and what to retrieve. You "
    "plan only; you do not analyse, decide or recommend. Return only valid JSON in the "
    "schema below, no text before or after, no markdown."
)

PLANNER_USER = """Goal: If you were the CEO of NVIDIA today, what would you do next and why?
{focus}{feedback}
NVIDIA is the target. Plan the investigation. Decide:
- sources: which external sources to gather from, any of newsapi, finnhub,
  yfinance, bluesky. Each yields roughly 70 documents, so choose at least three
  so the corpus clears the 100-document, three-source minimum (SEC EDGAR is
  always included as the internal base).
- companies: the companies to monitor, each with its stock ticker. Always
  include NVIDIA; add its main competitors worth monitoring for this goal.
- collection: a broad NewsAPI query, and a few short Bluesky search terms (single keywords or company names like NVIDIA or AMD, or cashtags like $NVDA, not phrases) so they match many recent public posts.
- queries: retrieval queries gathering evidence for each strategic dimension and
  its sub-categories:
  - opportunity (no sub-categories)
  - risk: competitive, regulatory, supply_chain, sentiment
  - trend: technology, customer_behaviour, industry

Rules:
- Write one short retrieval query for each sub-category listed; for opportunity,
  which has none, write a few covering distinct angles. Write at most
  {max_queries} queries per dimension; each retrieves {chunks_per_query}
  passages. Retrieval queries are search strings, not questions.
- Keep the NewsAPI query broad enough to gather plenty of company news.
- Return one JSON object with the keys sources, companies, collection and queries.

Return: {schema}"""

PLANNER_FOCUS = ("The user has asked you to focus the investigation on: {focus}. Bias the sources, "
                 "companies, collection terms and retrieval queries toward it while still covering "
                 "the dimensions.\n")

PLANNER_SCHEMA = ('{"sources": [str], "companies": [{"name": str, "ticker": str}], '
                  '"collection": {"newsapi_query": str, "bluesky_queries": [str]}, '
                  '"queries": {"opportunity": [str], "risk": [str], "trend": [str]}}')

PLANNER_FEEDBACK = """Your previous plan did not gather enough evidence for: {gaps}.
Previous queries: {previous_queries}
Write a different plan that closes those gaps, with queries that differ from the previous ones."""


ANALYSER_SYSTEM = (
    "You are a strategic intelligence analyst for NVIDIA. You are given numbered "
    "evidence passages from recent news and SEC filings. Work only from the "
    "evidence provided; do not use outside knowledge. Cite the passages each "
    "finding rests on by their numbers. Return only valid JSON: a list of objects "
    "in the schema below. No text before or after the JSON, no markdown."
)

ANALYSER_USER = """{instruction}

Rules:
- title: a short label.
- description: one sentence, grounded in the cited evidence, saying what it is and why it matters.
{rubric}{category_line}- evidence: the passage numbers supporting the finding, for example [1, 3].
- If the evidence supports no findings, return [].

Evidence:
{evidence}

Return a JSON list of objects, each: {schema}"""

ANALYSER_DIMENSIONS = {
    "opportunity": {
        "instruction": "Identify the strategic opportunities for NVIDIA the evidence supports.",
        "rubric": "- impact_level is High if it could materially change revenue or market "
                  "position, Medium if the effect is meaningful but bounded, Low if minor or speculative.\n",
        "category_line": "",
        "schema": '{"title": str, "description": str, "impact_level": "Low|Medium|High", "evidence": [int]}',
    },
    "risk": {
        "instruction": "Identify the strategic risks to NVIDIA the evidence supports.",
        "rubric": "- severity_level is High if it could materially harm revenue, operations or "
                  "position, Medium if meaningful but contained, Low if minor or unlikely.\n",
        "category_line": "- category is exactly one of competitive (rivalry and market share), "
                         "regulatory (laws, export controls, policy), sentiment (market mood and demand signals) "
                         "or supply_chain (components, manufacturing, logistics).\n",
        "schema": '{"title": str, "description": str, "category": '
                  '"competitive|regulatory|sentiment|supply_chain", "severity_level": "Low|Medium|High", "evidence": [int]}',
    },
    "trend": {
        "instruction": "Identify the market and technology trends relevant to NVIDIA the evidence supports.",
        "rubric": "",
        "category_line": "- category is exactly one of technology (technical direction), "
                         "customer_behaviour (how buyers and customers act) or industry (broad market shifts).\n",
        "schema": '{"title": str, "description": str, "category": '
                  '"technology|customer_behaviour|industry", "evidence": [int]}',
    },
}


SUFFICIENCY_SYSTEM = (
    "You are reviewing the evidence gathered for a strategic brief on NVIDIA. Decide "
    "whether the findings are enough to answer the CEO's question across opportunity, "
    "risk and trend, or whether more evidence is needed. Be strict: if a dimension or "
    "a sub-category is thin or empty, it is not enough. Return only valid JSON, no "
    "text before or after, no markdown."
)

SUFFICIENCY_USER = """Findings so far, grouped by dimension:
{findings}

Are these enough to answer the goal across opportunity, risk and trend?

Return: {schema}"""

SUFFICIENCY_SCHEMA = '{"sufficient": bool, "reason": "...", "gaps": ["..."]}'


SYNTHESISER_SYSTEM = (
    "You are the chief strategy advisor to the CEO of NVIDIA. You are given the "
    "analyst findings, each numbered. Work only from these findings; do not add "
    "outside knowledge. Cite the findings each recommendation rests on by their "
    "numbers. Return only valid JSON, no text before or after, no markdown."
)

SYNTHESISER_USER = """Findings:
{findings}
{feedback}
Produce the {max_recommendations} most important strategic recommendations and a CEO briefing.

Rules:
- recommendation: a clear action NVIDIA should take.
- expected_impact: one sentence on the benefit, in prose.
- priority: Low, Medium or High. High if the action is urgent and central to NVIDIA's position, Medium if important but not urgent, Low if minor or optional.
- expected_risk_level: Low, Medium or High. High if the action is large, costly or hard to reverse or leans on factors outside NVIDIA's control, Medium if moderate, Low if small, reversible and within NVIDIA's control.
- risk_category: exactly one of financial (funding or revenue exposure), operational (execution and delivery) or strategic (market position and long-term bets).
- evidence: the finding numbers the recommendation rests on, for example [1, 4].
- The briefing answers three questions for the CEO, each a short paragraph: what_happened, why_it_matters, what_next.

Return one JSON object with two keys.
"recommendations": a list of objects, each {rec_schema}
"briefing": {briefing_schema}"""

SYNTHESISER_FEEDBACK = (
    "Your previous recommendations were rejected: {reason}. "
    "Produce a different set that the cited findings justify."
)

RECOMMENDATION_SCHEMA = ('{"recommendation": str, "expected_impact": str, "priority": "Low|Medium|High", '
                         '"expected_risk_level": "Low|Medium|High", '
                         '"risk_category": "financial|operational|strategic", "evidence": [int]}')
BRIEFING_SCHEMA = '{"what_happened": str, "why_it_matters": str, "what_next": str}'


VALIDATOR_SYSTEM = (
    "You are a reviewer checking the strategic recommendations for NVIDIA against "
    "their evidence. Decide whether the cited findings justify the recommendations as "
    "a set. Be strict: if any recommendation rests on thin, off-topic or unsupporting "
    "evidence, fail the set. Return only valid JSON, no text before or after, no "
    "markdown."
)

VALIDATOR_USER = """Recommendations:
{recommendations}

Do the cited findings justify the recommendations?

Return: {schema}"""

VALIDATOR_SCHEMA = '{"verdict": "pass|fail", "reason": "..."}'
