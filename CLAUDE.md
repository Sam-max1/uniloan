# CLAUDE.md — UNILOAN Context

## What This Is
UNILOAN (Underwriting Network Intelligence for Loan Origination, Analysis & Navigation) is a multi-agent small-business loan
review pipeline orchestrated with LangGraph. Four agents run in sequence with
conditional branching:

1. Term Extractor — pulls structured loan terms from the application.
2. Compliance Checker — flags missing docs, prior defaults, policy violations.
3. Credit Risk Scorer — assigns risk band, confidence, escalation flag.
4. Review Synthesizer — resolves contradictions, produces the final decision packet.

A wrong call here is not a bad string output. It is a missed working-capital
decision or an approved risk nobody caught. Every factual claim the agents make
must trace to a retrieved policy clause, graph edge, or document span. No
agent generates a decision from parametric knowledge alone.

## Memory Tier Design
- **Working memory**: LangGraph state object, scoped to one case ID, mirrored
  to Redis pub/sub for the FastAPI SSE timeline. Evicted 1hr post-decision.
- **Episodic memory**: Postgres — case summaries, human overrides, eval run
  results. Written at end of case lifecycle and end of each eval run.
- **Long-term memory**: Qdrant (policy/regulatory text, hybrid search) +
  Neo4j (borrower/guarantor/collateral/default entity graph). Writes require
  Compliance Officer sign-off via the Memory Manager — agents propose, humans
  approve.
- **Memory Manager** (`memory/memory_manager.py`): the only component allowed
  to promote, evict, summarize, or route across tiers. No other module talks
  to more than one memory tier directly.

## Key Design Decisions
- LangGraph chosen over LangChain/AutoGen/LlamaIndex: native conditional/cyclic
  agent graphs, checkpointed state, first-class LangSmith tracing.
- Hybrid search (BM25 + semantic) is mandatory for policy lookup — exact
  statutory terms get lost in pure embedding similarity.
- Re-ranking is mandatory before any retrieved context reaches a reasoning
  node. No unranked context enters `reasoning_chain.py`.
- Escalation to a human reviewer is forced when confidence < 0.75, OR a
  contradiction is unresolved, OR risk band = High. No auto-decision in that
  state, no exceptions.
- The 50-case golden dataset (`observability/golden_dataset.json`) is frozen.
  Every fix is validated by: case fails → LangSmith trace → fix one target →
  re-run the same frozen set → report the delta. Do not regenerate the
  dataset to make a fix look better.

## Full Architecture Reference
See `UNILOAN_ARCHITECTURE_DESIGN.md` and `UNILOAN_IMPLEMENTATION_PLAN.md` for the
complete layer-by-layer design, retrieval strategy matrix, and phased build
checklist. This file is the summary; those are the source of truth.
