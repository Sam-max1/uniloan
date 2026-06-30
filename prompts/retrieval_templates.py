"""prompts/retrieval_templates.py

The five retrieval prompt patterns from UNILOAN_ARCHITECTURE_DESIGN.md Layer
2. Used by query_expander.py to construct LLM-facing instructions, and by
retrieval_router.py to select which pattern fits a given query_type before
embedding.
"""
from __future__ import annotations


def basic_template(topic: str) -> str:
    return f"Find relevant information about {topic} from the knowledge base."


def summary_template(topic: str) -> str:
    return f"What are the key points related to {topic}? Include sources."


def time_aware_template(topic: str) -> str:
    return f"Find the latest and most relevant information about {topic}."


def question_focused_template(question: str) -> str:
    return f"Retrieve information that helps answer this specific question: {question}."


def expansion_template(topic: str) -> str:
    return f"Find related concepts, synonyms, and connected entities for {topic}."


# Maps each QueryType (retrieval/schemas.py) to its primary prompt pattern,
# per the Retrieval Strategy Matrix in UNILOAN_ARCHITECTURE_DESIGN.md.
QUERY_TYPE_TO_TEMPLATE = {
    "compliance_policy_lookup": summary_template,
    "credit_risk_precedent": expansion_template,
    "term_extraction_field": question_focused_template,
    "contradiction_synthesis": question_focused_template,
    "auditor_ad_hoc": basic_template,
}


def render_for_query_type(query_type: str, text: str) -> str:
    template_fn = QUERY_TYPE_TO_TEMPLATE.get(query_type, basic_template)
    return template_fn(text)
