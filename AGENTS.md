# AGENTS.md — UNILOAN Agent Roles & Reasoning Configuration

## Agent Roster

### 1. Term Extractor (`agents/term_extractor.py`)
- **Reads**: working memory (raw application fields, OCR text)
- **Writes**: working memory (structured terms + per-field confidence)
- **Retrieval**: question-focused field lookup only. No policy KB access.
- **Tools**: none.
- **Escalates when**: any required field confidence < 0.6.

### 2. Compliance Checker (`agents/compliance_checker.py`)
- **Reads**: working memory (extracted terms), LTM policy KB (Qdrant hybrid),
  episodic memory (prior submissions by same borrower)
- **Writes**: working memory (compliance flags, cited clause IDs)
- **Retrieval**: hybrid search (primary) + multi-query (ambiguous regulatory
  phrasing), reranked, with parent-clause context expansion.
- **Tools**: `tool_caller.py` → MCP evidence server (business registry,
  prior-default lookup).
- **Escalates when**: a hard policy violation is found — short-circuits the
  graph directly to escalation, skipping Credit Risk Scorer.

### 3. Credit Risk Scorer (`agents/credit_risk_scorer.py`)
- **Reads**: working memory, LTM entity graph (Neo4j), episodic outcome
  history
- **Writes**: working memory (risk band, confidence score)
- **Retrieval**: semantic precedent search + graph traversal (one-hop
  borrower/guarantor/collateral neighbors), reranked.
- **Tools**: `tool_caller.py` → MCP evidence server (credit bureau).
- **Escalates when**: risk band = High, or confidence < 0.75.

### 4. Review Synthesizer (`agents/review_synthesizer.py`)
- **Reads**: working memory only (full cross-agent state).
- **Writes**: final decision packet, contradiction list, counterfactual
  explanations.
- **Retrieval**: none directly — operates on prior agents' cited evidence.
- **Tools**: `response_formatter.py` (JSON + PDF export).
- **Escalates when**: an unresolved contradiction remains between Term
  Extractor's stated purpose and Compliance Checker's findings.

## Reasoning Loop Configuration (per case)
1. **Understand** — `query_understanding/` classifies intake type, extracts
   hard constraints (amount, term, collateral, jurisdiction).
2. **Retrieve** — each agent calls `retrieval_router.py`, which routes by
   requesting agent identity (see roster above), not generic intent.
3. **Reason** — `reasoning_chain.py` per agent, constrained to cite a clause
   ID or graph edge for every claim. No claim without a citation.
4. **Act** — `decision_engine.py` picks respond / retrieve-more / use-tool /
   escalate; `response_formatter.py` renders the output.
5. **Reflect** — `outcome_evaluator.py` scores the case; `memory_updater.py`
   writes via `memory_manager.py`, gated by Compliance Officer approval for
   any long-term memory write.

## Tool Inventory
| Tool | Used by | Schema enforcement |
|------|---------|----------------------|
| MCP evidence server: business registry | Compliance Checker | input: borrower legal name + state; output: registration status, filing date |
| MCP evidence server: prior-default lookup | Compliance Checker | input: borrower/guarantor ID; output: default records list |
| MCP evidence server: credit bureau | Credit Risk Scorer | input: borrower/guarantor ID; output: credit score, trade lines, utilization |
| PDF/JSON formatter | Review Synthesizer | input: decision packet schema; output: rendered PDF + validated JSON |

## Memory Tier Assignment by Agent
| Agent | Working | Episodic | Long-Term (Vector) | Long-Term (Graph) |
|-------|---------|----------|----------------------|----------------------|
| Term Extractor | R/W | – | – | – |
| Compliance Checker | R/W | R | R | – |
| Credit Risk Scorer | R/W | R | – | R |
| Review Synthesizer | R/W | – | – | – |
| Reflection Loop | R | R/W | propose only | propose only |

No agent writes directly to Long-Term Memory. All LTM writes route through
`memory_manager.py` and require Compliance Officer approval.
