"""The agent graph: plan, collect and ingest, retrieve and analyse, decide, validate, write.

A LangGraph state machine fixes the order and the two loops; the model makes the
decisions at the nodes. The graph runs Goal, Plan, Retrieve, Analyse, Decide,
Recommend, Validate. Two loops, each capped at `RETRY_LIMIT`: sufficiency returns
to the planner and re-runs from collection against the gap; validation returns to
the synthesiser to regenerate the recommendations in memory. No results are written
until the final node, so a prerequisite failure leaves the last snapshot intact.
"""

import logging
from datetime import datetime
from typing import TypedDict

from langgraph.graph import START, END, StateGraph

import config
from src import nlp
from src.ingestion import collectors, enricher, indexer, normaliser
from src.storage import db, vector_store
from src.engine import analysers, planner, sufficiency, synthesiser, validator

DIMENSIONS = ("opportunity", "risk", "trend")

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    """Data carried between graph nodes; each node returns only the keys it sets."""
    collect: bool          # run mode: fetch from the APIs, or reuse the stored raw layer
    focus: str             # optional topic the user enters to narrow the goal

    # plan
    plan: object           # the planner's Plan: companies, collection terms, queries

    # collect and ingest
    retriever: object      # hybrid retriever over the indexed chunks
    profile: dict          # company industry and sector, for the overview row

    # engine
    findings: dict         # analyser findings grouped by dimension
    recommendations: list  # validated recommendations, still citing finding numbers
    briefing: dict         # the CEO briefing
    ordered: list          # findings flattened in the fixed kind order, for citation

    # sufficiency loop (re-plan)
    proceed: bool          # findings sufficient, or the retry cap reached
    gaps: list             # under-covered dimensions, fed to the next plan
    replans: int           # re-plans done so far, against RETRY_LIMIT

    # validation loop (revise)
    accept: bool           # set validated, or the retry cap reached
    reason: str            # the validator's reason, fed to the revise
    revisions: int         # revises done so far, against RETRY_LIMIT


def plan_node(state):
    """Write the plan; on a re-plan, feed the previous plan and the gaps into the prompt."""
    previous, gaps = state.get("plan"), state.get("gaps")
    feedback = planner.feedback_text(previous, gaps) if previous and gaps else ""
    return {"plan": planner.plan(nlp.generate, feedback, state.get("focus", ""))}


def collect_and_ingest_node(state):
    """Collect, normalise, index and enrich, then build the retriever.

    These stages are prerequisites; a failure names the stage and aborts the run,
    leaving the last snapshot untouched.
    """
    plan = state["plan"]
    stage = "collect"
    try:
        if state["collect"]:
            db.write_raw(collectors.collect_selected(plan))
        # reuse mode stays offline, so it takes the config default instead of calling yfinance
        profile = collectors.collect_yfinance_info() if state["collect"] else dict(config.COMPANY_OVERVIEW_FALLBACK)
        stage = "normalise"
        db.write_documents(normaliser.normalise(db.read_raw()))
        documents = db.read_documents()
        stage = "index"
        chunks = indexer.chunk_documents(documents, indexer.build_splitter())
        store = vector_store.build_store(nlp.embeddings)
        vector_store.add_chunks(store, chunks)
        stage = "enrich"
        companies = [c.name for c in plan.companies]
        db.apply_enrichment(enricher.enrich(documents, companies, nlp.classifier))
        stage = "retrieve"
        retriever = vector_store.build_retriever(store)
    except Exception as error:
        raise RuntimeError(stage) from error
    return {"retriever": retriever, "profile": profile}


def retrieve_and_analyse_node(state):
    """Run each dimension's analyser over its planned queries, guarded one by one."""
    queries, retriever = state["plan"].queries, state["retriever"]
    planned = {"opportunity": queries.opportunity, "risk": queries.risk, "trend": queries.trend}
    findings = {}
    for dimension, dimension_queries in planned.items():
        try:
            findings[dimension] = analysers.analyse(dimension, dimension_queries, retriever, nlp.generate)
        except Exception:
            log.exception("analyser '%s' failed", dimension)
            findings[dimension] = []
    return {"findings": findings}


def sufficiency_node(state):
    """Judge whether the findings are enough; if not and the cap allows, record the gaps to re-plan."""
    result = sufficiency.check(state["findings"], nlp.generate)
    replans = state.get("replans", 0)
    proceed = result.sufficient or replans >= config.RETRY_LIMIT
    update = {"proceed": proceed}
    if not proceed:
        update["gaps"] = result.gaps
        update["replans"] = replans + 1
    return update


def synthesise_node(state):
    """Produce the recommendations and briefing; on a revise, feed the validator's reason in."""
    reason = state.get("reason")
    feedback = synthesiser.feedback_text(reason) if reason else ""
    try:
        recommendations, briefing, ordered = synthesiser.synthesise(
            state["findings"], nlp.generate, feedback)
    except Exception:
        log.exception("synthesiser failed")
        recommendations, briefing, ordered = [], None, []
    return {"recommendations": recommendations, "briefing": briefing, "ordered": ordered}


def validate_node(state):
    """Validate the set against its cited findings; if it fails and the cap allows, record the reason to revise."""
    verdict = validator.validate(state["recommendations"], state["ordered"], nlp.generate)
    revisions = state.get("revisions", 0)
    accept = verdict.verdict == "pass" or revisions >= config.RETRY_LIMIT
    update = {"accept": accept}
    if not accept:
        update["reason"] = verdict.reason
        update["revisions"] = revisions + 1
    return update


def write_results_node(state):
    """Resolve citations to document ids and write every result row in one call."""
    records = synthesiser.resolve(state["recommendations"], state["ordered"])
    rows = []
    for dimension in DIMENSIONS:
        rows += [{"kind": dimension, "payload": record} for record in state["findings"].get(dimension, [])]
    rows += [{"kind": "recommendation", "payload": record} for record in records]
    if state.get("briefing") is not None:
        rows.append({"kind": "briefing", "payload": state["briefing"]})
    rows.append({
        "kind": "overview",
        "payload": {**state["profile"], "last_updated": datetime.now().isoformat(timespec="seconds")},
    })
    db.write_results(rows)
    return {}


def after_sufficiency(state):
    """Proceed to the synthesiser, or loop back to the planner to re-plan."""
    return "synthesise" if state["proceed"] else "plan"


def after_validate(state):
    """Write the results, or loop back to the synthesiser to revise."""
    return "write" if state["accept"] else "synthesise"


def build_graph():
    """Wire the nodes and the two conditional loops into a compiled graph."""
    graph = StateGraph(State)
    graph.add_node("plan", plan_node)
    graph.add_node("collect_and_ingest", collect_and_ingest_node)
    graph.add_node("retrieve_and_analyse", retrieve_and_analyse_node)
    graph.add_node("sufficiency", sufficiency_node)
    graph.add_node("synthesise", synthesise_node)
    graph.add_node("validate", validate_node)
    graph.add_node("write_results", write_results_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "collect_and_ingest")
    graph.add_edge("collect_and_ingest", "retrieve_and_analyse")
    graph.add_edge("retrieve_and_analyse", "sufficiency")
    graph.add_conditional_edges("sufficiency", after_sufficiency,
                                {"plan": "plan", "synthesise": "synthesise"})
    graph.add_edge("synthesise", "validate")
    graph.add_conditional_edges("validate", after_validate,
                                {"synthesise": "synthesise", "write": "write_results"})
    graph.add_edge("write_results", END)
    return graph.compile()


def run(collect=config.COLLECT, focus=""):
    """Run one full refresh through the agent graph and replace the stored snapshot."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    db.init()
    try:
        build_graph().invoke({"collect": collect, "focus": focus})
    except RuntimeError as error:
        log.exception("stage '%s' failed, aborting", error)


if __name__ == "__main__":
    run()
