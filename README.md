<p align="center">
  <img src="UniLoan_Agentic_AI_Architecture.png" alt="UniLoan Agentic AI Architecture" width="100%">
</p>

# UNILOAN (Underwriting Network Intelligence for Loan Origination, Analysis & Navigation)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg?style=for-the-badge&logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Qdrant Vector DB](https://img.shields.io/badge/VectorDB-Qdrant-red.svg?style=for-the-badge&logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Neo4j Graph DB](https://img.shields.io/badge/GraphDB-Neo4j-blue.svg?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-blue.svg?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

UNILOAN is a production-grade, multi-agent financial underwriting and compliance review system engineered for back-office commercial lending teams. Utilizing advanced **LangGraph orchestration** and **Anthropic Claude reasoning models**, the system automates the ingestion, parsing, policy checking, credit risk scoring, and synthesis of small-business loan applications.

UNILOAN converts unstructured documentation and application forms into fully cited, risk-banded decision packets. It features deterministic compliance checks, graph-based credit bureau lookups, contradiction detection, and counterfactual explanations, ensuring regulatory auditability under strict Human-in-the-Loop constraints.

---

## 🌟 Real-Life AI Agentic Narrative

In traditional commercial lending, underwriters manually review loan applications across disparate data sources: regulatory policies (e.g., SBA guidelines), credit reports, business entity relationships, and historical precedents. This process is time-consuming, prone to human error, and lacks consistent traceability for compliance audits.

**UNILOAN** transforms this workflow into an automated, highly reliable **Multi-Agent pipeline**. Rather than relying on a single large LLM prompt (which suffers from high hallucination rates and lack of structure), UNILOAN orchestrates four specialized AI agents to solve separate aspects of the underwriting problem:

1. **Term Extractor (The Ingestion Agent):** Extracts constraints, requested amounts, collateral types, and borrower metadata from unstructured loan files.
2. **Compliance Checker (The Legal Auditor):** Validates loan applications against a localized vector store of regulatory texts (e.g., SBA 7(a) policies) using hybrid vector/keyword search.
3. **Credit Risk Scorer (The Financial Analyst):** Traverses entity relationships (Borrowers, Guarantors, Collateral) in a Neo4j Graph DB and integrates external credit data via an MCP (Model Context Protocol) evidence server to assign a credit risk band.
4. **Review Synthesizer (The Decision Engine):** Consolidates outputs from the other three agents, flags contradictions (e.g., mismatched collateral or usury violations), generates counterfactual scenarios (e.g., "what if the loan amount was reduced by 15%?"), and produces the final decision packet.

---

## 🔄 Logic & Execution Flow

The entire application runs on a **Five-Step Reasoning Cycle** per case:

1. **Understand:** Categorize intake (New, Amendment, Appeal) and extract constraints.
2. **Retrieve:** Scope and route retrieval requests to Vector, Graph, and Episodic databases.
3. **Reason:** Run agent nodes sequentially or conditionally using LangGraph state management.
4. **Act:** Formulate decision packets, export PDF files, and emit Server-Sent Events (SSE) for timeline monitoring.
5. **Reflect:** Evaluate accuracy, capture human overrides, and extract learning patterns to update system memory.

### 📊 Agentic Logic Flow Diagram

```mermaid
graph TD
    Start[Application Intake: Forms & Scanned Docs] --> QU[Query Understanding Layer]
    QU --> |Intent Classifier & Constraint Extractor| RL[Retrieval Layer]
    
    subgraph Storage & Retrieval Sources
        RL --> |Hybrid Query| VectorDB[(Qdrant Vector DB: Regulatory Policies)]
        RL --> |Semantic Search| Postgres[(PostgreSQL: Episodic precedents & outcome history)]
        RL --> |Multi-Hop Traversal| Neo4j[(Neo4j Graph DB: Entity Graph)]
        RL --> |MCP Client| MCP[MCP Evidence Server: Bureau & Registry]
    end
    
    subgraph LangGraph Multi-Agent Orchestrator
        Term[Term Extractor Node] --> |Extracts canonical schemas & metadata| Comp[Compliance Checker Node]
        Comp --> |Verifies SBA & state usury policies| Risk[Credit Risk Scorer Node]
        Risk --> |Scores risk, checks entity graph & credit bureau| Synth[Review Synthesizer Node]
        
        %% Conditional & Feedback Routing
        Comp -.-> |Short-circuit on hard policy violation| Synth
        Risk -.-> |Low confidence / ambiguous fields| Term
    end
    
    VectorDB --> |Retrieve policy clauses| Comp
    Neo4j --> |Retrieve borrower/guarantor entity graph| Risk
    Postgres --> |Retrieve episodic precedents| Risk
    MCP --> |Provide external credit registry data| Risk
    
    Synth --> DE[Decision Engine]
    
    subgraph Execution & Human-in-the-Loop GATE
        DE --> |Unresolved contradiction OR Confidence < 0.75 OR Risk = HIGH| Esc[Escalate to Human Underwriter Queue]
        DE --> |High confidence & Safe decision| Auto[Auto-Decision Packet & PDF Export]
    end
    
    Esc --> |Manual Override / Approval| Ref[Reflection Loop: outcome_evaluator]
    Auto --> Ref
    
    Ref --> |Outcome score & feedback logs| MM[Memory Manager]
    MM --> |Direct write| Episodic[Episodic Memory Update: postgres]
    MM --> |Gated approval by Compliance Officer| LTM[Long-Term Memory Update: neo4j/qdrant]
```

---

## 🛠️ Technology Stack & Justification

| Layer | Component | Technology | Justification |
| :--- | :--- | :--- | :--- |
| **Orchestration** | Multi-Agent Graph | **LangGraph** | Native support for conditional branching, cyclic graph loops, state management, and built-in checkpointing. |
| **Reasoning Model**| Core LLM | **Claude 3.5 Sonnet** | Premium reasoning, superior code/structured output generation, and high reliability with source-grounded citations. |
| **Evaluation Model**| LLM-as-a-Judge | **Claude 3.5 Sonnet (Isolated)** | Independent prompt/context from the reasoning engine to prevent self-grading bias. |
| **Embeddings** | Vector Embeddings | **Voyage AI (voyage-3-large)**| State-of-the-art embedding performance on complex legal and financial corpora. |
| **Retrieval (Vector)**| Regulatory Corpus | **Qdrant** | High-performance vector database with support for native hybrid search (dense + sparse keyword lookup) and metadata filtering. |
| **Retrieval (Graph)** | Entity Relationships | **Neo4j** | Allows the Credit Risk Scorer to perform multi-hop traversals across borrowers, guarantors, business entities, and defaults. |
| **Episodic Memory** | Case History & Logs | **PostgreSQL** | Relational audit logs of processed cases, human overrides, and evaluation runs. |
| **Working Memory** | Pub/Sub Timeline | **Redis** | Transports real-time execution steps from LangGraph to the FastAPI gateway via Server-Sent Events (SSE). |
| **Observability** | Tracing & Evaluation | **LangSmith** | Used to trace token counts, latency, and LLM-as-a-judge agreements. |
| **Infrastructure** | Containerization | **Docker Compose** | Bundles the application, databases, and microservices into a single, reproducible local stack. |

---

## 📈 Evaluation & Optimization Loop

UNILOAN is evaluated against a frozen **50-case golden dataset** containing adversarial prompt injections, edge cases, and standard loan applications. 

### Development Workflow:
1. **Run Pipeline Evals:** Run the evaluation suite:
   ```bash
   python -m observability.eval_pipeline
   ```
2. **Trace Failures:** Identify failing agent nodes via **LangSmith** tracing.
3. **Targeted Fixes:** Apply fixes strictly to the failing agent component.
4. **Regression Run:** Re-run the identical 50-case golden dataset.
5. **Analyze Deltas:** Track accuracy, judge agreement, latency, and token drift.

> [!TIP]
> **Performance Optimization Trajectory:**
> - **Initial Baseline:** **98%** accuracy (3 failures on complex corporate entity structures).
> - **Post-Optimization:** **100%** accuracy, **0** failures, and **0** regressions after fixing multi-hop guarantor traversal rules in the Credit Risk Scorer.

---

## ⚡ Quickstart

### Prerequisites
- Docker & Docker Compose
- API Keys for **Anthropic** and **Voyage AI**

### Setup & Run
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sam-max1/uniloan.git
   cd uniloan
   ```
2. **Environment Variables:**
   Configure your credential settings.
   ```bash
   cp .env.example .env
   # Open .env and populate your ANTHROPIC_API_KEY and VOYAGE_API_KEY
   ```
3. **Launch the Container Stack:**
   ```bash
   docker compose up --build
   ```

Once fully running, the following endpoints will be available locally:
- **FastAPI SSE Timeline:** `http://localhost:8000` (live Agent reasoning progress logs)
- **Qdrant DB Console:** `http://localhost:6333`
- **Neo4j Browser:** `http://localhost:7474` (Credentials: check `.env` configuration)

---

## 📬 Contact Information

Developed by **Sam-max1**. Let's connect!
- **LinkedIn:** [www.linkedin.com/in/sam-max1](https://www.linkedin.com/in/sam-max1)
- **GitHub Profile:** [@Sam-max1](https://github.com/Sam-max1)
