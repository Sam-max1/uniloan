# UNILOAN (Underwriting Network Intelligence for Loan Origination, Analysis & Navigation) — Memory-Based Agent Architecture Design

## Project Summary
UNILOAN is a multi-agent small-business loan review pipeline. Four LangGraph-orchestrated agents — Term Extractor, Compliance Checker, Credit Risk Scorer, Review Synthesizer — convert a raw loan application into a cited, risk-banded decision packet with contradiction detection and counterfactual explanations. The system is built for back-office underwriting teams and compliance auditors, not applicants. Core constraint: every factual claim in a decision must be traceable to a retrieved policy clause, graph edge, or document span, and any auto-decision below a confidence/risk threshold must escalate to a human reviewer whose override is logged and fed back into evaluation.

## Use Case Classification
Other — specify: Multi-Agent Financial Underwriting & Compliance Review System. Closest standard category is Compliance Agent, but UNILOAN's scope extends to structured term extraction, credit risk scoring, and cross-agent decision synthesis beyond policy checking alone.

## Assumptions
- Loan applications arrive as scanned/structured documents; OCR and document parsing occur upstream of Query Understanding.
- The policy/compliance corpus (SBA, Reg B, state usury law, internal lending policy) is static and read-mostly, updated by the compliance team through an explicit ingestion pipeline — never written to by agents.
- The 50-case golden dataset is frozen and versioned; every eval re-run (baseline vs. improved) uses the identical fixture so that reported deltas are not confounded by dataset drift.
- The MCP evidence server exposes external evidence sources (credit bureau, business registry, prior-default lookups) as MCP tools consumed by `tool_caller.py`, not as direct point-to-point API integrations.
- Human-in-the-loop reviewers hold one of three roles — Underwriter, Compliance Officer, Auditor — with differentiated read, write, and LTM-approval rights.
- LLM-as-judge scoring in the eval pipeline uses a model/prompt independent of the reasoning agents, to avoid self-grading bias in the judge-agreement metric.
- Escalation to human review triggers on confidence < 0.75, an unresolved contradiction, or a High risk band. Exact thresholds are not stated in the project description and are flagged in Open Questions.
- Deployment is single-tenant for one lending institution; no multi-tenant data isolation is required at this stage.
- Rate limiting protects a single hosted LLM provider's API credits via a token-bucket limiter at the FastAPI gateway.
- UNILOAN has no applicant-facing conversational interface. Query Understanding operates on structured document intake, not multi-turn natural-language dialogue; "sessions" are scoped to a case ID, not a chat thread.

## System Architecture Diagram (ASCII)
```
┌──────────────────────────────────────────────────────────────────────────┐
│                              UNILOAN PIPELINE                              │
│                                                                            │
│ Application Intake → Query Understanding → Retrieval Layer → Memory Layer│
│  (forms, docs)        (intake parsing,         (policy KB,        ↕      │
│                        constraint extract)      precedent, KG)  Working/ │
│                                  ↓                                Episodic/│
│                          Reasoning Engine                          LTM    │
│              (Term Extractor → Compliance Checker →                      │
│               Credit Risk Scorer → Review Synthesizer)                   │
│                                  ↓                                        │
│                      Action / Response (Decision Packet,                 │
│                       PDF export, SSE timeline, escalation)              │
│                                  ↑                                        │
│                          Reflection Loop ─────────────────────────────┐  │
│                  (outcome_evaluator, learning_extractor)              │  │
│                                  │                                     │  │
│                          Memory Update (via Memory Manager,           │  │
│                          gated by Compliance Officer for LTM)         │  │
└──────────────────────────────────────────────────────────────────────────┘

FIVE-STEP REASONING CYCLE (per case, per agent node)
01 → Understand   (intake classification, constraint extraction)
02 → Retrieve     (hybrid policy search, semantic precedent, KG traversal, MCP evidence)
03 → Reason       (per-agent chain-of-thought, evidence synthesis, contradiction check)
04 → Act          (decision packet, PDF export, SSE event, or escalation)
05 → Reflect ──→  (outcome_evaluator score, override capture) ──→ feeds Memory Layer
```

## Layer-by-Layer Design

### Layer 1 — Query Understanding
**In Scope:** Partial — reinterpreted as Application Intake Understanding. No applicant-facing multi-turn chat; the "user" of this layer is the document intake pipeline and the human auditor.
**Components:**
- `intent_classifier.py`: classifies intake as new application / amendment / appeal / human-auditor override query.
- `query_rewriter.py`: normalizes inconsistent form fields and free-text loan-purpose statements into canonical schema fields.
- `constraint_extractor.py`: extracts requested amount, term length, collateral type, jurisdiction, product type as hard constraints for downstream agents.
- `goal_state_detector.py`: defines terminal state per intake type — decision packet for new applications, delta report for amendments, resolved log entry for override queries.
**Memory Tier Involvement:** Working (case state initialization), Episodic (read-only check for prior submissions by the same borrower).
**Retrieval Strategies Active:** None directly — this layer scopes Layer 2 but does not retrieve.
**Key Design Decisions:**
- Treat each application as a case-ID-scoped session, not a chat turn: a case lifecycle spans extraction through possible escalation, which a single-turn model cannot represent.
- No applicant-facing NL interface: UNILOAN is an internal underwriting tool; conversational state tracking is replaced by case-ID continuity across resubmissions.
**Dependencies:** Feeds Layer 2 (retrieval scoping) and Layer 3 (working memory initialization).
**External Integrations:** Upstream OCR/document parsing service (assumed, not built here).

### Layer 2 — Retrieval Layer
**In Scope:** Yes
**Components:** `retriever.py`, `query_expander.py`, `reranker.py`, `context_expander.py`, `retrieval_router.py`
**Memory Tier Involvement:** Reads Long-Term Memory (policy KB, entity graph), reads Episodic Memory (prior case precedent).
**Retrieval Strategies Active:** Hybrid (policy clause lookup), Semantic (precedent matching), Multi-Query (ambiguous regulatory phrasing), Re-Ranking (mandatory on all candidate sets), Context Expansion (parent policy section, KG one-hop neighbors).
**Key Design Decisions:**
- Hybrid search is mandatory for policy lookup: regulatory text contains exact statutory terms that pure semantic similarity under-retrieves.
- `retrieval_router.py` routes by requesting agent identity, not generic intent classification: each agent has a fixed, narrow retrieval contract, making role-based routing more deterministic than open classification.
**Dependencies:** Layer 4 (chunked/indexed corpus), Layer 3 (episodic precedent reads).
**External Integrations:** Qdrant, Neo4j, MCP evidence server (treated as a retrieval source, not only a tool call).

### Layer 3 — Memory Architecture
**In Scope:** Yes — all three tiers plus Memory Manager.
**Components:** `working_memory.py`, `episodic_memory.py`, `long_term_memory.py`, `memory_manager.py`
**Memory Tier Involvement:** All three.
**Retrieval Strategies Active:** N/A — this layer is the read/write target, not a strategy.
**Key Design Decisions:**
- The LangGraph state object IS working memory: avoids a duplicate session-state layer; Redis is used only for SSE pub/sub fanout, not as memory of record.
- Long-term memory writes require Compliance Officer sign-off: prevents agent-generated corrections from silently altering policy interpretation without review (Design Principle 3 and 7).
**Dependencies:** Layer 2 (read), Layer 6 (write trigger), Layer 8 (write gate enforcement).
**External Integrations:** PostgreSQL, Qdrant, Neo4j, Redis (pub/sub only).

### Layer 4 — Knowledge Structures
**In Scope:** Yes
**Components:** `chunker.py`, `metadata_enricher.py`, `graph_builder.py`, `hierarchy_mapper.py`, `index_config/`
**Memory Tier Involvement:** Feeds Long-Term Memory.
**Retrieval Strategies Active:** Supports all five by structuring the corpus they run against.
**Key Design Decisions:**
- Semantic clause-boundary chunking for policy manuals; fixed, field-aligned chunking for application forms — policy text needs coherent legal units, forms have a known schema.
- `graph_builder.py` extracts Borrower, Guarantor, Business Entity, Collateral, and Prior Default entities with guarantees/owns/defaulted_on/secured_by relationships, because Credit Risk Scorer requires multi-hop traversal that flat chunks cannot answer.
**Dependencies:** Feeds Layer 2, Layer 3 (LTM).
**External Integrations:** None beyond the chosen databases.

### Layer 5 — Reasoning Engine
**In Scope:** Yes — the core of UNILOAN.
**Components:** `reasoning_chain.py`, `evidence_synthesizer.py`, `decision_engine.py`, `tool_caller.py`, `response_formatter.py`, plus four LangGraph node modules: `term_extractor.py`, `compliance_checker.py`, `credit_risk_scorer.py`, `review_synthesizer.py`.
**Memory Tier Involvement:** Reads Working/Episodic/LTM, writes Working.
**Retrieval Strategies Active:** Consumes Layer 2 output per agent.
**Key Design Decisions:**
- LangGraph models the four agents as a conditional graph, not a fixed pipeline: Compliance Checker can short-circuit to escalation before Credit Risk Scorer runs on a hard policy violation; ambiguous/edge cases route back to Term Extractor for re-extraction.
- `evidence_synthesizer.py` owns contradiction detection between Term Extractor's stated purpose and Compliance Checker's document findings, matching the project's explicit Review Synthesizer role.
- `decision_engine.py` escalates when confidence < 0.75, OR a contradiction is unresolved, OR risk band = High; no auto-decision is permitted in this state.
**Dependencies:** Layers 1–3 as input; feeds Layer 6, Layer 7 (trace), Layer 9 (`agent_runner.py`).
**External Integrations:** Anthropic Claude (reasoning model), MCP evidence server (tool_caller target), PDF rendering library.

### Layer 6 — Reflection Loop
**In Scope:** Yes
**Components:** `outcome_evaluator.py`, `learning_extractor.py`, `memory_updater.py`, `feedback_integrator.py`, `improvement_log.py`
**Memory Tier Involvement:** Writes Episodic directly; gates writes to LTM.
**Retrieval Strategies Active:** N/A
**Key Design Decisions:**
- `outcome_evaluator.py` runs in two modes — offline (golden dataset, independent LLM-as-judge) and online (agent decision vs. human override) — matching the project's explicit baseline/improved eval separation.
- `feedback_integrator.py` weights human override above LLM-judge score: an override is ground-truth correction by an accountable human in a regulated workflow; judge score is a proxy.
**Dependencies:** Layer 5 output, Layer 3 (writes), Layer 8 (gates LTM writes).
**External Integrations:** LangSmith (trace ingestion, judge agreement, drift detection).

### Layer 7 — Observability & Evaluation
**In Scope:** Yes
**Components:** `tracer.py`, `eval_pipeline.py`, `online_monitor.py`, `golden_dataset.json`, `eval_metrics.py`
**Memory Tier Involvement:** Reads Episodic for online drift comparisons.
**Retrieval Strategies Active:** N/A
**Key Design Decisions:**
- LangSmith owns durable trace storage and eval scoring; FastAPI SSE owns the real-time agent-timeline UI by subscribing to the same per-node events.
- `golden_dataset.json` is frozen and versioned per run: the debugging loop (fail → trace → fix → re-run → delta) requires the same fixture to isolate the effect of a fix.
**Dependencies:** Layer 5 (trace source), Layer 6 (eval consumes reflection signals).
**External Integrations:** LangSmith, FastAPI SSE endpoint.

### Layer 8 — Security & Safety
**In Scope:** Yes
**Components:** `input_guard.py`, `content_filter.py`, `output_filter.py`, `access_controller.py`
**Memory Tier Involvement:** Enforces access across all three tiers.
**Retrieval Strategies Active:** N/A
**Key Design Decisions:**
- `input_guard.py` treats the adversarial-case category in the golden dataset as a first-class test surface: it scans document text for injection patterns before any agent prompt is constructed.
- `access_controller.py` enforces three roles — Underwriter (working/episodic read, no LTM write), Compliance Officer (LTM write approval), Auditor (read-only across all tiers plus override log) — separating who can act from who can approve durable knowledge changes.
**Dependencies:** Wraps Layers 1, 2, 5, 9.
**External Integrations:** PII detection library, secrets manager.

### Layer 9 — Infrastructure & Orchestration
**In Scope:** Yes
**Components:** `main.py`, `config.py`, `agent_runner.py`, `session_manager.py`, `docker-compose.yml`, `Dockerfile`, `pyproject.toml`
**Memory Tier Involvement:** N/A
**Retrieval Strategies Active:** N/A
**Key Design Decisions:**
- LangGraph selected per project requirement: native support for conditional/cyclic agent graphs, working-memory checkpointing, and LangSmith integration.
- FastAPI runs as the SSE transport alongside LangGraph, not embedded in `agent_runner.py`, so the same runner can later serve a batch evaluation harness without an HTTP server.
- Rate limiting is a token-bucket limiter at the FastAPI gateway, protecting hosted LLM credits per the project requirement.
**Dependencies:** Depends on all Layers 1–8.
**External Integrations:** Docker, GitHub Actions, hosted LLM API, Qdrant/Neo4j/Postgres/Redis containers.

### Layer 10 — Agent Context & Rules (`.claude/`)
**In Scope:** Yes, mandatory.
**Components:** `CLAUDE.md`, `AGENTS.md`, `.claude/rules/code-style.md`, `.claude/rules/testing.md`, `.claude/rules/memory-policy.md`
**Memory Tier Involvement:** Documents policy for all three tiers.
**Retrieval Strategies Active:** N/A
**Key Design Decisions:**
- `AGENTS.md` documents the four UNILOAN agents as distinct roles with explicit tool inventories, keeping future coding-agent edits scoped to the correct LangGraph node.
**Dependencies:** None (documentation layer).
**External Integrations:** None.

## Memory Architecture Detail

### Working Memory Design
Scope: a single loan case, from intake to decision packet or escalation resolution. Content: case ID, raw application fields, OCR text, extracted terms with confidence, compliance flags, risk band, contradiction list, SSE event log. Implementation: LangGraph Pydantic state object, checkpointed per node transition, mirrored to a Redis pub/sub channel keyed by case ID for FastAPI SSE fanout. Eviction: cleared from Redis one hour after decision packet emission or escalation resolution; full state is summarized into Episodic Memory before clearing.

### Episodic Memory Design
Scope: history of processed cases, outcomes, human overrides, and eval run results. Content: case summary (extracted terms, decision, risk band, confidence), override records (who, when, why, original vs. corrected decision), per-case judge score, drift flags. Implementation: PostgreSQL tables (`cases`, `overrides`, `eval_runs`), retrievable by user ID, case ID, time range, risk band. Write trigger: end of case lifecycle (decision emitted or override logged), and end of each `eval_pipeline.py` run.

### Long-Term Memory Design
Scope: durable policy/regulatory knowledge and verified entity graph, independent of any single case. Content: chunked policy manuals with clause IDs, verified borrower/guarantor/collateral entity graph, confirmed prior-default records. Vector DB: Qdrant — self-hostable, native hybrid search, metadata filtering by jurisdiction/product type. Graph DB: Neo4j — multi-hop borrower/guarantor/default traversal for Credit Risk Scorer. Ingestion: explicit pipeline run by the compliance team on policy updates; agents never write directly — `memory_updater.py` can only propose additions, gated by Compliance Officer approval.

### Memory Manager Logic
Promote: an episodic case record's confirmed prior-default or guarantor linkage is promoted to the Neo4j entity graph only after a deduplication check and Compliance Checker high-confidence confirmation. Evict: working memory case state evicted per the policy above; episodic records past the regulatory retention period (assumed 7 years) are archived, not deleted. Summarize: working memory is compressed to a case summary before the episodic write — raw OCR text and intermediate reasoning traces live only in LangSmith (Layer 7), with its own retention policy. Route: requests routed by requesting agent role — Term Extractor never queries the policy KB; Compliance Checker queries policy KB plus episodic precedent; Credit Risk Scorer queries the entity graph plus episodic outcome history; Review Synthesizer queries working memory only.

## Knowledge Structure Design
| Structure | Content in this project | Implementation | Retrieval role |
|-----------|------------------------|----------------|-----------------|
| Documents | Loan applications, financial statements, policy manuals, regulatory texts | Original files retained for audit trail | Source truth for all extraction and compliance checks |
| Chunks | Policy clauses (semantic, clause-boundary), application form fields (fixed, schema-aligned) | `chunker.py` | Fast field-level and clause-level retrieval |
| Knowledge Graph | Borrower, Guarantor, Business Entity, Collateral, Prior Default entities and relationships | Neo4j via `graph_builder.py` | Multi-hop credit risk reasoning |
| Hierarchies | Federal → State → Internal → Product-specific policy taxonomy | `hierarchy_mapper.py` | Scoped policy retrieval by jurisdiction/product |
| Tags & Metadata | Confidence score, source span, clause ID, risk band, PII flag, access tier | `metadata_enricher.py` | Filtering, ranking, provenance, RBAC enforcement |

## Retrieval Strategy Matrix
| Query Type | Primary Strategy | Secondary Strategy | Re-ranking | Context Expansion |
|------------|------------------|---------------------|------------|---------------------|
| Compliance policy lookup | Hybrid Search | Multi-Query Retrieval | Yes | Yes (parent clause) |
| Credit risk precedent lookup | Semantic Search | Knowledge Graph traversal | Yes | Yes (one-hop entities) |
| Term extraction field lookup | Question-Focused retrieval | None | No | No |
| Contradiction detection / synthesis | Context Expansion | Multi-Query Retrieval | Yes | Yes (full cross-agent context) |
| Human auditor ad hoc query | Hybrid Search | Semantic Search | Yes | Yes (full case trace) |

## Reasoning Loop Configuration
- **Understand:** Intake parsing classifies document type and case type; determines which agents run and in what order (deterministic for clean cases, conditional for ambiguous/edge cases).
- **Retrieve:** Term Extractor pulls field schemas; Compliance Checker retrieves policy clauses (hybrid + rerank); Credit Risk Scorer retrieves precedent (episodic) and entity graph (Neo4j); MCP evidence server supplies external bureau/registry data.
- **Reason:** Each agent reasons within its scope; Review Synthesizer performs cross-agent evidence synthesis, contradiction detection, and counterfactual generation.
- **Act:** Emit decision packet (approve/deny/escalate) with risk band and confidence; render PDF; emit SSE events to the live timeline; escalate to human queue if thresholds are breached.
- **Reflect:** `outcome_evaluator.py` scores against the golden dataset (offline) or against human override (online); `learning_extractor.py` identifies failure patterns; `memory_updater.py` writes corrections via the Memory Manager, gated by human approval for LTM.

## Reflection Loop Design
Signals captured per case: outcome score (pass/fail), judge agreement, drift flag, ablation result, override agreement/disagreement. What gets written to memory: case summaries and override records always go to Episodic; only confirmed, deduplicated, recurring corrections go to Long-Term, gated by Compliance Officer sign-off. Improvement metric: final-outcome accuracy on the frozen 50-case golden dataset, tracked per debugging cycle in `improvement_log.py` — current baseline-to-improved trajectory is 98% (3 failures) to 100% (0 failures, 0 regressions) after one targeted fix.

## Design Principles Compliance
1. **Retrieve before guessing:** Compliance Checker and Credit Risk Scorer must cite a retrieved clause ID or graph edge for every flag or score; Term Extractor marks any field it cannot ground in document text as low-confidence rather than inferring it.
2. **Keep context focused and fresh:** Working memory is scoped per case ID and evicted post-decision; Credit Risk Scorer's default time filter excludes episodic records past the retention window.
3. **Store only what is useful:** The Memory Manager promotion gate requires a confirmed, deduplicated, high-confidence linkage before any LTM write; routine clean-case approvals are not promoted.
4. **Prefer structured knowledge:** Application fields, policy clauses, and the entity graph are all structured and tagged before any agent reasons over them; no agent reasons over raw OCR text directly.
5. **Reflect continuously and improve:** Every case ends in `outcome_evaluator` scoring or `feedback_integrator` logging; `improvement_log.py` tracks the 98%→100% trajectory as the operating example.
6. **Rank relevance before reasoning:** `reranker.py` runs on all Layer 2 outputs before `reasoning_chain.py`, except Term Extractor's exact-key field lookup, which has no relevance signal to rank.
7. **Separate memory from raw context:** Only case summaries (not raw retrieved chunks) are written to Episodic Memory; only verified entities (not retrieval results) are written to Long-Term Memory.

## Technology Stack
| Layer | Component | Technology | Justification |
|-------|-----------|------------|----------------|
| Retrieval | Vector DB | Qdrant | Self-hostable, native hybrid search, metadata filtering for jurisdiction/product type, fits the Dockerized stack requirement |
| Retrieval | Graph DB | Neo4j | Multi-hop borrower/guarantor/default traversal for Credit Risk Scorer |
| Memory | Working memory backend | LangGraph state + Redis pub/sub | LangGraph state is memory of record; Redis is transport for SSE fanout only |
| Memory | Episodic store | PostgreSQL | Structured, queryable by case ID/time/risk band; fits relational audit requirements |
| Orchestration | Framework | LangGraph | Conditional/cyclic multi-agent graph, checkpointing, native LangSmith tracing |
| LLM | Reasoning model | Claude (Anthropic, Sonnet-class) | Strong structured extraction and citation-grounded reasoning at production latency/cost |
| LLM | Judge model | Claude, isolated prompt/context from reasoning agents | Independent judge avoids self-grading bias in judge-agreement metric |
| Embedding | Embedding model | Voyage AI voyage-3-large | High retrieval quality on financial/legal text, integrates with the Anthropic-aligned stack |

## Cross-Cutting Concerns
### Latency Budget
Query Understanding (intake parsing, OCR excluded): P50 300ms / P95 800ms. Retrieval per agent call (hybrid + rerank): P50 400ms / P95 1.2s. Memory read (episodic/LTM): P50 150ms / P95 400ms. Reasoning per agent LLM call: P50 2s / P95 5s; four-agent sequential-to-conditional flow: P50 6–8s / P95 18s end-to-end for a clean case. Reflection write (async, non-blocking to decision emission): P50 500ms / P95 2s.

### Failure Modes & Fallbacks
OCR/parsing failure → escalate to human intake queue without invoking agents. Retrieval timeout against Qdrant/Neo4j → retry once with backoff, then fall back to episodic-only context with a low-confidence flag — never an ungrounded LLM guess. LLM API failure/rate-limit → `agent_runner.py` retries with exponential backoff, then escalates rather than emitting a partial-data decision. Unresolved contradiction → forced escalation; `decision_engine.py` cannot auto-decide in this state. LangSmith outage → case processing continues, but `eval_pipeline.py` runs block until restored.

### Memory Growth & Cost
Episodic storage grows linearly with case volume; bounded by the regulatory archive policy (assumed 7-year retention) moving cold records to cheaper storage. LTM growth is bounded by the deliberate promotion gate, expected to grow slowly via policy updates and confirmed new entities, not per case. Working memory in Redis is bounded by concurrent in-flight cases × TTL.

### Hallucination Risk Profile
Highest risk: Term Extractor misreading a financial figure from a scanned document — mitigated by per-field confidence scoring and escalation below threshold. Second: Credit Risk Scorer's narrative risk rationale — mitigated by requiring `evidence_synthesizer.py` to cite the specific graph edge or clause backing each factor; unsupported factors are dropped. Highest-risk surface for plausible-but-ungrounded output: Review Synthesizer's counterfactual explanations — mitigated by generating counterfactuals only as perturbations of already-cited evidence, never free generation.

## Open Questions
- The 0.75 confidence escalation threshold is an assumption; it should be calibrated against the ambiguous-case distribution in the golden dataset.
- PII retention/encryption requirements (state-specific lending data law) are unspecified; the three-role access model may not match the actual institution's RBAC.
- Billing model for MCP evidence server calls (credit bureau, business registry) is unspecified; the rate-limiting design assumes the LLM API is the only binding cost constraint.
- Multi-tenancy (single lender vs. platform serving multiple lenders) is unspecified; current design assumes single-tenant.
- The specific judge model/prompt used for LLM-as-judge scoring is not named in the project description.
