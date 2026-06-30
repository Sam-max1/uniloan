# UNILOAN — Implementation Plan

## Checklist Legend
- [ ] Not started
- [~] In progress
- [x] Complete

## Phase 0 — Project Scaffold & Agent Context
- [ ] Initialize repository structure
- [ ] Configure `pyproject.toml`: LangGraph, FastAPI, LangSmith SDK, Qdrant client, neo4j driver, psycopg, redis, anthropic SDK, reportlab/pypdf for PDF export
- [ ] Set up `docker-compose.yml` with app, Qdrant, Neo4j, Postgres, Redis services
- [ ] Create `.env.example`: `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, `QDRANT_URL`, `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD`, `POSTGRES_DSN`, `REDIS_URL`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `RATE_LIMIT_RPM`
- [ ] Write `UNILOAN.md`: UNILOAN overview, four-agent LangGraph pipeline, three memory tiers plus Memory Manager gate
- [ ] Write `AGENTS.md`: Term Extractor / Compliance Checker / Credit Risk Scorer / Review Synthesizer roles, tool inventory (MCP evidence server, policy retriever, KG traversal), per-agent memory read/write map
- [ ] Write `.claude/rules/code-style.md`: typed Pydantic schemas for every agent input/output, LangGraph node naming convention
- [ ] Write `.claude/rules/testing.md`: per-layer coverage gates, frozen-50-case re-run protocol with mandatory delta report on any agent prompt/logic change
- [ ] Write `.claude/rules/memory-policy.md`: working memory eviction at 1hr post-decision, episodic write triggers, LTM promotion requires Compliance Officer approval, PII fields restricted to Underwriter and Compliance roles
- [ ] Write `README.md`

## Phase 1 — Knowledge Structures & Data Pipeline
- [ ] `chunker.py`: clause-boundary semantic chunking for policy manuals, fixed field-aligned chunking for application forms
- [ ] `metadata_enricher.py`: attaches jurisdiction, product type, clause ID, confidence, PII flag, access tier to every chunk
- [ ] `graph_builder.py`: extracts entity types and relationships for Borrower / Guarantor / Business Entity / Collateral / Prior Default
- [ ] `hierarchy_mapper.py`: maps documents and chunks to Federal → State → Internal → Product-specific taxonomy
- [ ] `index_config/`: per-index configuration files (policy index, application form index, entity graph config)
- [ ] Data ingestion script: source → chunk → embed → index pipeline

## Phase 2 — Memory Architecture
- [ ] `working_memory.py`: session-scoped context structure
- [ ] `episodic_memory.py`: session summary store + retrieval interface
- [ ] `long_term_memory.py`: vector DB + graph DB read/write interface
- [ ] `memory_manager.py`: promote, evict, summarize, route methods

## Phase 3 — Retrieval Layer
- [ ] `retriever.py`: unified retrieval interface
- [ ] `query_expander.py`: multi-query variant generation
- [ ] `reranker.py`: cross-encoder or LLM-based relevance scoring
- [ ] `context_expander.py`: sibling chunk and graph node expansion
- [ ] `retrieval_router.py`: strategy selection logic
- [ ] `prompts/retrieval_templates.py`: five retrieval prompt patterns

## Phase 4 — Query Understanding
- [ ] `intent_classifier.py`: query type taxonomy — new application / amendment / appeal / auditor override query
- [ ] `query_rewriter.py`: field-name expansion/disambiguation and loan-purpose categorization
- [ ] `constraint_extractor.py`: amount, term, collateral type, jurisdiction, product type extraction
- [ ] `goal_state_detector.py`: terminal answer definition per query type
- [ ] Conversational state tracking integration with working memory (case-ID continuity for amendments/appeals)

## Phase 5 — Reasoning Engine
- [ ] `reasoning_chain.py`: chain-of-thought over retrieved context
- [ ] `evidence_synthesizer.py`: multi-source merging and contradiction resolution
- [ ] `decision_engine.py`: respond / retrieve-more / use-tool / escalate logic
- [ ] `tool_caller.py`: MCP evidence server tools with input/output schemas
- [ ] `response_formatter.py`: JSON decision packet and PDF export
- [ ] `agent_runner.py`: full five-step loop with error handling and retry

## Phase 6 — Reflection Loop
- [ ] `outcome_evaluator.py`: offline golden-dataset scoring and online override-comparison scoring
- [ ] `learning_extractor.py`: reusable fact and pattern identification
- [ ] `memory_updater.py`: validated learning write via Memory Manager
- [ ] `feedback_integrator.py`: human override audit log and thumbs feedback channels
- [ ] `improvement_log.py`: time-ordered learning record

## Phase 7 — Security & Safety
- [ ] `input_guard.py`: injection and PII risks for loan applications
- [ ] `content_filter.py`: hallucination and toxicity thresholds
- [ ] `output_filter.py`: compliance and format requirements
- [ ] `access_controller.py`: memory tier access rules by user role

## Phase 8 — Observability & Evaluation
- [ ] `tracer.py`: per-stage latency and I/O capture
- [ ] `golden_dataset.json`: 50 curated query/answer/source triples
- [ ] `eval_pipeline.py`: offline batch scoring against golden dataset
- [ ] `online_monitor.py`: live traffic sampling
- [ ] `eval_metrics.py`: target thresholds for faithfulness, context precision/recall, hallucination rate

## Phase 9 — Infrastructure & Entry
- [ ] `main.py`: application entry point
- [ ] `config.py`: environment-driven configuration
- [ ] `session_manager.py`: session create, resume, terminate
- [ ] Dockerfile (app)
- [ ] Dockerfile (frontend, if in scope)
- [ ] `docker-compose.yml`: finalized with all services
- [ ] `healthcheck.py`: dependency and model availability probe
- [ ] `seed.py`: initial knowledge base population
- [ ] `migrate.py`: schema and index evolution script

## Phase 10 — Tests
- [ ] `test_retrieval.py`: precision/recall on golden set per strategy
- [ ] `test_memory.py`: working memory scope, episodic write/read, long-term retrieval
- [ ] `test_reasoning.py`: chain-of-thought correctness, tool call validation
- [ ] `test_reflection.py`: learning extraction and memory update correctness
- [ ] `test_security.py`: injection probes, PII detection, output filter coverage
- [ ] `test_integration.py`: end-to-end five-step loop

## Phase 11 — Documentation
- [ ] `docs/architecture.md`: system overview and layer-by-layer description
- [ ] `docs/memory-design.md`: memory tier policies, eviction rules, growth projections
- [ ] `docs/api-reference.md`: endpoint and tool schemas
- [ ] `docs/deployment.md`: infra setup, environment variables, index initialization

## Dependency Map
| Component | Depends On | Blocks |
|-----------|------------|--------|
| `memory_manager.py` | All three memory stores | `reasoning_chain.py`, `reflection loop` |
| `retriever.py` | `index_config/`, `chunker.py`, `metadata_enricher.py` | `reasoning_chain.py` |
| `reasoning_chain.py` | `retriever.py`, `memory_manager.py` | `agent_runner.py` |
| `agent_runner.py` | All layers 1–6 | `main.py` |
| `outcome_evaluator.py` | `golden_dataset.json`, `agent_runner.py` | `memory_updater.py` |

## Completion Gates
| Gate | Criterion | Phases Required |
|------|-----------|-----------------|
| Retrieval baseline | Semantic + hybrid precision ≥ target on golden set | 1, 3 |
| Memory integrity | Working memory cleared at session end; episodic writes verified | 2 |
| Reasoning correctness | Five-step loop completes without hallucination on golden set | 4, 5 |
| Reflection active | Every session emits ≥1 learning signal; memory update confirmed | 6 |
| Security clearance | All injection probes fail as expected | 7 |
| Eval baseline | Offline eval pass rate ≥ threshold | 8 |
| Production readiness | Healthcheck passes; memory growth within projection; costs within budget | 9 |
