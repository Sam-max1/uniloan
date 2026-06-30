"""reasoning/tool_caller.py

Executes calls to the MCP evidence server (business registry, prior-default
lookup, credit bureau) with strict input/output schema enforcement. Per
AGENTS.md's tool inventory: Compliance Checker uses business_registry_lookup
and prior_default_lookup; Credit Risk Scorer uses credit_bureau_lookup.
"""
from __future__ import annotations

import os

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from reasoning.schemas import ToolCallRequest, ToolCallResult

_REQUIRED_INPUT_KEYS: dict[str, set[str]] = {
    "business_registry_lookup": {"legal_name", "state"},
    "prior_default_lookup": {"entity_id"},
    "credit_bureau_lookup": {"entity_id"},
}


class ToolInputValidationError(ValueError):
    pass


def _validate_inputs(request: ToolCallRequest) -> None:
    required = _REQUIRED_INPUT_KEYS[request.tool_name]
    missing = required - request.inputs.keys()
    if missing:
        raise ToolInputValidationError(
            f"{request.tool_name} missing required inputs: {missing}"
        )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(httpx.HTTPError),
)
def _call_mcp_evidence_server(tool_name: str, inputs: dict[str, str]) -> dict:
    base_url = os.environ["MCP_EVIDENCE_SERVER_URL"]
    token = os.environ["MCP_EVIDENCE_SERVER_TOKEN"]
    response = httpx.post(
        f"{base_url}/tools/{tool_name}",
        json={"inputs": inputs},
        headers={"Authorization": f"Bearer {token}"},
        timeout=15.0,
    )
    response.raise_for_status()
    return response.json()


def call_tool(request: ToolCallRequest) -> ToolCallResult:
    """Single entry point for all MCP evidence server calls. Validates
    inputs before the network call (cheap failure), retries on transport
    errors, and converts any failure into a ToolCallResult rather than
    raising — decision_engine.py decides what a failed tool call means for
    the case (typically: escalate, never: fabricate the missing data).
    """
    try:
        _validate_inputs(request)
    except ToolInputValidationError as exc:
        return ToolCallResult(tool_name=request.tool_name, success=False, error=str(exc))

    try:
        outputs = _call_mcp_evidence_server(request.tool_name, request.inputs)
        return ToolCallResult(tool_name=request.tool_name, success=True, outputs=outputs)
    except Exception as exc:
        return ToolCallResult(tool_name=request.tool_name, success=False, error=str(exc))


def lookup_business_registry(legal_name: str, state: str) -> ToolCallResult:
    return call_tool(
        ToolCallRequest(
            tool_name="business_registry_lookup",
            inputs={"legal_name": legal_name, "state": state},
        )
    )


def lookup_prior_defaults(entity_id: str) -> ToolCallResult:
    return call_tool(
        ToolCallRequest(tool_name="prior_default_lookup", inputs={"entity_id": entity_id})
    )


def lookup_credit_bureau(entity_id: str) -> ToolCallResult:
    return call_tool(
        ToolCallRequest(tool_name="credit_bureau_lookup", inputs={"entity_id": entity_id})
    )
