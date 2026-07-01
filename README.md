# NVIDIA Strategic Intelligence Agent

## 1. Introduction and Scope

The system is a strategic intelligence agent for NVIDIA. It collects live public information, organises it into a searchable knowledge base, and reasons over that evidence to produce executive recommendations answering what the company should do next and why. NVIDIA was chosen as a single-business target with heavy public coverage whose filings describe the whole company rather than isolated segments. The agent identifies which competitors to track, its own decision rather than a fixed list, which for NVIDIA reliably includes AMD and Intel.

The scope is one agent run. Its goal is the fixed CEO question, optionally narrowed by a focus the user enters on the dashboard (for example "China" or "datacentres in Europe"); given that, the agent plans the investigation, which sources to query, which companies to monitor, what to collect and what to retrieve, gathers at least one hundred documents across three or more independent public sources, curates and indexes them, classifies news and public sentiment, retrieves evidence for the fixed strategic dimensions, judges whether that evidence suffices and re-plans if not, and has a local language model turn the evidence into opportunities, risks, trends and a small set of prioritised recommendations, each tied to the documents that support it and validated against that evidence before it is stored. Commercial model APIs are excluded by the brief, so every model is open and self-hosted. The sections below cover the architecture, the technology stack, the data sources, the data model, the agent loop, the tasks that perform retrieval and AI reasoning, the main design decisions, and the system's limitations.

## 2. System Architecture

The system is structured as a single agent that plans, gathers and reasons over evidence and then validates its recommendations, orchestrated as a LangGraph graph and sitting between the public sources and a read-only dashboard, shown in Figure 1. This is a plan-and-execute design: the agent plans the whole investigation first and the plan is then executed in a fixed order, so the autonomy is in the model's decisions rather than the step order (Section 8).

![C4 diagram](c4-diagram.png)

*Figure 1. System architecture. Three roles: LLM reasoning (the planner, analyser, synthesiser, sufficiency, validator), tools beyond the LLM (collectors, hybrid retriever, FinBERT), and memory (SQLite, Chroma).*

The agent works to a fixed loop, traced in Figure 3 and walked through step by step in Section 6: plan, collect and ingest, retrieve and analyse, a sufficiency check that can loop back to the planner, then synthesise and a validation check that can loop back to the synthesiser. The model performs the reasoning at each step; the graph only fixes the order and the two loops.

Components never touch the stores directly. A data access layer mediates all persistence: a vector-store wrapper is the only path to Chroma and a SQLAlchemy layer is the only path to SQLite. Ingestion writes documents to SQLite and chunk vectors to Chroma through that layer, the engine retrieves evidence from Chroma and writes its results to SQLite through it, and the read-only Streamlit dashboard reads those results from SQLite and never queries the engine. Keeping every read and write on one auditable path lets the dashboard simply render whatever snapshot the last refresh produced, with no live querying of its own.

## 3. Technology Stack

The stack is built from open components, so the whole system runs on one self-hosted server with no external services.

| Layer | Choice |
|---|---|
| Relational store | SQLite via SQLAlchemy |
| Vector store | Chroma via `langchain_chroma`, persisted to disk |
| Embedding model | bge-small-en-v1.5 |
| Sentiment model | FinBERT |
| Reasoning LLM | Qwen3 8B |
| Agent orchestration | LangGraph (graph, state, conditional loops) |
| Retrieval | LangChain `EnsembleRetriever`, hybrid BM25 and dense |
| Output validation | Pydantic |
| Dashboard | Streamlit |

LangChain provides the text splitter, the Chroma wrapper, the BM25 retriever and the ensemble retriever. LangGraph provides the orchestration: it sequences the steps, carries the working state and enforces the two loops. The agent is the Qwen3 model reasoning at the planner, the analyser, the sufficiency check, the synthesiser and the validator, rather than any single component.

## 4. Data Sources and Collection

Collection draws on five independent public sources, in two tiers. The internal knowledge base is the target's own data, fixed to NVIDIA: SEC EDGAR supplies NVIDIA's regulatory filings, its disclosures of financial position, risk factors and material events (the latest annual 10-K, the latest quarterly 10-Q and the five most recent 8-Ks, fetched by the company's CIK), and yfinance supplies the company-profile metadata used for the overview. The external sources are selected and gathered to the planner's plan: the planner chooses which of NewsAPI, Finnhub, yfinance news and Bluesky to query for the goal, then NewsAPI supplies general news for the query it writes, Finnhub and yfinance supply company news for the tickers it names (NVIDIA and the competitors it monitors), and Bluesky supplies public posts for its finance-framed queries, used as a public-sentiment signal only and not as retrievable evidence (Section 9). Each source yields roughly 70 documents, so the planner is told to select enough to keep the run above the brief's 100-document, three-source minimum. Tickers are model-knowable (NVDA, AMD, INTC), so the agent supplies them; the CIK is not, so EDGAR stays fixed as the internal base.

Each item is stored as `news`, `filing` or `social` (the `source_type` field).

## 5. Data Model

The collected text and the analysis results are stored in SQLite, and only the chunk vectors live in Chroma. SQLite holds three tables, shown in Figure 2.

```mermaid
erDiagram
    raw_documents ||--|| documents : "transformed into"
    documents ||..o{ results : "cited in evidence (JSON, not a FK)"
    raw_documents {
        string id PK "hash of the raw payload"
        string source
        datetime collected_at
        json raw "untouched payload"
    }
    documents {
        string id PK "hash of the cleaned text"
        string source
        string source_type "news | filing | social"
        string title
        string body "cleaned text"
        string url
        datetime published_at "nullable"
        json companies "tags, added at enrich"
        float doc_sentiment_score "news and social"
        string doc_sentiment_label "news and social"
    }
    results {
        int id PK
        string kind "opportunity|risk|trend|<br>recommendation|briefing|overview"
        json payload "the finding payload"
        datetime created_at
    }
```

*Figure 2. Entity model of the SQLite store.*

`raw_documents` holds the untouched API payloads, which is the load layer described in Section 6. `documents` holds the curated text and its metadata: source, type, title, URL, publication date, company tags and sentiment. `results` holds one row per finding, plus a single overview row carrying the run's summary fields, the company industry and sector and the refresh timestamp, which the dashboard reads without recomputing.

A document's primary key is a hash of its cleaned title and body, so an exact duplicate, for instance the same article returned by two feeds, hashes to the same key, and an insert-or-ignore write keeps the single existing row, collapsing such copies even across different URLs without a separate deduplication pass. Near-duplicates are retained by design: a wire story re-edited by several outlets differs in title or body, hashes differently, and is kept as a distinct editorial signal rather than removed as noise. `published_at`, the company tags and the two sentiment fields are nullable, because a date is sometimes absent and the tags and sentiment are added later at the enrich stage, with sentiment populated for news and social. The tables carry no foreign keys: a finding cites its evidence as a JSON array of document ids, a soft reference rather than a join, since the rows are written and read once per refresh with no joins needed. Chunk vectors sit in Chroma keyed by document id, so a chunk never duplicates the document's metadata.

## 6. Data Flow and the Agent Loop

The collect-and-ingest stage follows an extract, load, transform order: the untouched payloads are loaded into the raw layer first, and every later step transforms from the stored copy rather than the live response. This gives one raw audit copy and makes the transforms re-runnable, so cleaning, chunking or analysis can be changed and re-applied without spending API quota to re-fetch. The agent's order is fixed by the graph, not chosen by the model. Figure 3 traces one run.

![Agent loop](agent-flow.png)

*Figure 3. The agent loop: goal to plan, the two stages, the sufficiency and validation checks, and the two loop-backs.*

A run proceeds as Figure 3 shows. The Task Planner reads the goal and writes the plan: the companies and tickers to monitor, the collection terms and the retrieval queries grouped by dimension. The collect-and-ingest stage pulls from the sources the plan selects, with EDGAR always included, and loads the raw payloads, then normalises and cleans them (filing HTML and inline XBRL, a host blocklist and an English-only filter), indexes the retrievable documents to Chroma with social posts excluded, and enriches them with company tags and sentiment. The retrieve-and-analyse stage runs the planned queries through hybrid retrieval and the analyser produces the findings, covered in Section 7. The agent judges whether the findings are sufficient and, if not, returns to the planner, which re-plans from collection against the gap, capped in config; once sufficient, the synthesiser produces the recommendations and a briefing, and the validator checks the recommendations against their cited findings, returning a failing set to be regenerated once within a config cap, after which the revised set is shown. Every result row is written to SQLite in one final call, so a late failure never discards findings already produced. A reuse mode can skip collection and work from the stored raw layer, keeping development and the demonstration off the API quota.

## 7. AI Reasoning

### 7.1 Retrieval

Retrieval is hybrid and identical across the dimensions. For each query the planner has written, an ensemble retriever runs a dense search and a lexical search and fuses their ranked lists. The dense search embeds text with bge-small, a 384-dimensional bi-encoder with a 512-token input limit, and ranks chunks by cosine similarity; because documents are embedded once at index time, the dense search is a fast vector comparison. bge-small was chosen because it is on the brief's recommended list and because it outperforms the course's MiniLM baseline on retrieval quality: on the MTEB English retrieval benchmark it scores 51.71 nDCG@10 against MiniLM's 41.95 [1], [2]. The lexical search is BM25, which ranks on exact term overlap and so catches tickers, product names and figures that a paraphrase-based dense search can rank around.

The two lists are merged by reciprocal rank fusion, with the RRF constant at 60 [3]. Fusing on ranks rather than raw scores avoids having to normalise the incompatible BM25 and cosine scales, and the equal 0.5 weights give the two searches the same say. Each query keeps its three top chunks, and a dimension pools the chunks from its queries, which code caps at four per dimension, into the evidence for one model call, so a dimension pools at most twelve chunks. Social posts are not indexed, so they never appear in this pool.

### 7.2 Reasoning Engine

The agent's reasoning runs on one open language model, Qwen3 8B, loaded once and called through a single generate function that decodes greedily (`do_sample=False`) with the model's thinking mode disabled, so a run is reproducible on a fixed setup and the reply is the direct JSON the parser expects. The same function serves the reasoning points: the planner, the analyser, the sufficiency judgement, the synthesiser and the validator.

The planner reads the goal and the user's optional focus and writes the whole plan, which external sources to query, the companies and tickers, the collection terms and the retrieval queries that cover the strategic dimensions, guided by its prompt and the fixed taxonomy rather than a stored query list. When a focus is given it biases the plan toward that topic. One analyser is then run once for each of the three dimensions, opportunity, risk and trend. For a dimension it runs the planner's queries, pools the retrieved evidence, and makes one call that returns each finding as a titled item with a short description and the specific chunks it rests on, cited by bracketed number. The agent then judges, in one further call, whether the findings are sufficient; if not, control returns to the planner, which re-plans from collection against the named gap, capped in config. Once sufficient, the CEO synthesiser reads the findings, grouped and numbered in a fixed order, and produces at most three prioritised recommendations and an executive briefing. Each recommendation names the findings it addresses, carries those documents as its evidence, and states an expected impact, an execution risk level and a risk category.

Validation has two layers. Every model output must be valid JSON against a Pydantic schema, the shape check: an invalid finding is dropped and the rest kept, and a citation index outside the shown range is discarded, so every finding displayed cites at least one real passage. The validator then makes the substance check, one call judging whether the recommendations' cited findings justify them as a set; if the set fails it is returned to the synthesiser to be regenerated once with the reason, capped in config, after which the revised set is shown as the agent's best attempt. The model returns the qualitative levels itself, a finding's impact or severity and a recommendation's priority and risk category, as its own judgement over the evidence. Confidence is the one value the model is not asked for: code computes it from the count of distinct documents a finding cites, one for Low, two for Medium, three or more for High.

### 7.3 Sentiment

Sentiment is classified by FinBERT [4], a finance-tuned encoder with a classification head, used off the shelf because no labelled sentiment data exists for this corpus to fine-tune one within the project's scope. It scores each news and social document once, on its title and summary, returning a label, positive, negative or neutral, and a signed confidence score. This text is short and does not approach the model's 512-token limit, so it is not chunked, with truncation enabled as a safeguard for the occasional longer item. Filings are excluded: their length exceeds the model's input limit and their formal, non-opinion text makes a document-level sentiment label meaningless. The social posts feed a public-sentiment reading shown in the dashboard, but are a measured signal only, never retrieved or cited as evidence (Section 9).

## 8. Design Decisions

The reasoning behind each choice is given where the component is introduced above. This section consolidates the tunable parameters and the headline decisions for reference.

| Parameter | Value |
|---|---|
| Chunk size | 510 content tokens (with bge-small's CLS and SEP tokens this reaches its 512-token limit) |
| Chunk overlap | 64 tokens |
| Chunks kept per query | 3 |
| Query cap per dimension | 4 |
| Retrieval weights (BM25 / dense) | 0.5 / 0.5 |
| RRF constant `k` | 60 |
| Confidence thresholds | 1 / 2 / 3+ distinct documents map to Low / Medium / High |
| Maximum recommendations | 3 |
| Retry cap per loop (`RETRY_LIMIT`) | 1 (re-plan once, revise once) |
| Decoding | greedy (`do_sample=False`) |
| Max new tokens | 1024 |

| Decision | Rationale |
|---|---|
| Plan-and-execute agent, not ReAct | the model plans up front, then the steps run in a fixed order because each builds on the one before, analyse needs the retrieved evidence, recommend needs the analysis [5][6][7]. The agency is in the step decisions, the plan, the sufficiency check and the validation, not in their order; a ReAct loop re-choosing the next step each time would have no choice to make here |
| Split stores, SQLite and Chroma | relational records and similarity search each handled by the engine suited to them |
| ELT order | one raw audit copy, transforms re-runnable without re-fetching |
| Exact deduplication via the content-hash key | identical text collapses on the key, with no separate dedup pass; near-duplicates kept as a distinct editorial signal |
| Hybrid retrieval with RRF | combines lexical and semantic recall without normalising two score scales |
| bge-small embeddings | higher MTEB retrieval score than the MiniLM baseline [1], [2] |
| Qwen3 8B, greedy | open, recommended, reproducible on a fixed setup |
| FinBERT off the shelf | finance-tuned, needs no labelled data [4] |
| Social posts feed sentiment only | repetitive and low-authority, kept out of the evidence base to protect the confidence count |
| One analyser per dimension, shared prompt | one prompt to maintain, consistent structure across dimensions |
| Cite by passage number, code maps to ids | the model copies short integers reliably, not long hashes |
| LLM validator plus Pydantic | Pydantic checks shape, the validator checks whether the cited findings justify the recommendation set; the two are not redundant |
| Keyword company tagging, not NER | the agent's small company set makes entity recognition unnecessary at this scope |

## 9. Reproducibility and Limitations

Confidence is a breadth-of-citation signal, the count of distinct documents behind a finding, not a measure of whether the finding is true. Retrieval rests on dense vector and BM25 matching, with no further check that a matched passage actually supports the finding it is cited for. A recommendation's priority and risk are reasoned qualitative judgements rather than data-derived metrics, since no financial or implementation data is collected. Coverage depends on the plan the planner writes, so weak queries return weak evidence; the sufficiency loop is meant to catch this but does not guarantee it. The agent cannot drill down: it plans and executes in fixed passes, reads only retrieved chunks rather than whole documents, and cannot fire a follow-up query off a single finding, which suits a high-level CEO brief rather than document-level forensics. Collection is agent-driven for the external sources while the target's own filings and profile stay fixed; a re-plan re-runs from collection, which re-does ingestion but is idempotent through the content-hash key and can gather genuinely new data. Each run is a single time-ranged snapshot, so the document count and the sentiment reflect that window.

Social posts feed the public-sentiment reading only; they are not retrieved and never cited as evidence. An individual post is low-authority and the stream is repetitive, so under exact-only dedup admitting posts to the evidence base would inflate the distinct-document confidence count. Promoting them to evidence would need more complex duplicate handling, scoped out for the one-week timeline.

## References

[1] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB Leaderboard, retrieval (English, classic/v1)," Hugging Face Spaces. [Online]. Available: https://huggingface.co/spaces/mteb/leaderboard_legacy. Accessed: 20 June 2026.

[2] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB: Massive Text Embedding Benchmark," arXiv:2210.07316, 2022.

[3] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," in Proc. 32nd Int. ACM SIGIR Conf., 2009, pp. 758-759.

[4] D. Araci, "FinBERT: Financial sentiment analysis with pre-trained language models," arXiv:1908.10063, 2019.

[5] L. Wang, C. Ma, X. Feng, Z. Zhang, H. Yang, J. Zhang, Z. Chen, J. Tang, X. Chen, Y. Lin, W. X. Zhao, Z. Wei, and J. Wen, "A survey on large language model based autonomous agents," Frontiers of Computer Science, vol. 18, no. 6, p. 186345, 2024, doi: 10.1007/s11704-024-40231-1.

[6] L. Wang, W. Xu, Y. Lan, Z. Hu, Y. Lan, R. K.-W. Lee, and E.-P. Lim, "Plan-and-Solve prompting: improving zero-shot chain-of-thought reasoning by large language models," in Proc. 61st Annual Meeting of the Association for Computational Linguistics (Vol. 1: Long Papers), 2023, pp. 2609-2634.

[7] LangChain, "Plan-and-execute agents," LangChain Blog, Feb. 13, 2024. [Online]. Available: https://www.langchain.com/blog/planning-agents