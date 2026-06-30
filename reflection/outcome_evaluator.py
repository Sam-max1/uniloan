"""reflection/outcome_evaluator.py

Scores UNILOAN's output against the original goal. Two modes:

- Offline: runs the full pipeline against the frozen golden dataset, scored
  by an independent LLM-as-judge (separate prompt, framed as an external
  auditor, never the reasoning agents' own context) plus a rule-based
  comparison against the expected decision/risk band.
- Online: compares a closed case's decision against any human override on
  record. A human override is ground truth from an accountable person in a
  regulated workflow; it is weighted above the judge score wherever both
  exist for the same case (feedback_integrator.py enforces this ordering).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from memory import episodic_memory, memory_manager
from memory.schemas import CaseState
from query_understanding.schemas import IntakeType
from reasoning.agent_runner import run_case
from reflection.schemas import EvalCaseResult, GoldenCase, JudgeVerdict

_EVAL_RUNS_DIR = Path(__file__).resolve().parent.parent / "observability" / "eval_runs"

_JUDGE_SYSTEM_PROMPT = """You are an INDEPENDENT AUDITOR evaluating a loan review system's \
output. You did not produce this decision and have no stake in it being correct. \
Compare the system's actual decision and cited evidence against the expected \
decision for this test case.

Rules:
- correct_decision is true only if the actual decision matches the expected outcome's intent.
- faithfulness_score reflects whether the system's cited evidence actually supports its decision, not whether you agree with the policy itself.
- Be skeptical. Do not give credit for a right answer reached with unsupported reasoning.
- Output ONLY valid JSON: {"correct_decision": bool, "faithfulness_score": float, "rationale": str}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_judge(golden_case: GoldenCase, actual_decision: str, actual_risk_band: str | None, cited_evidence_summary: str) -> dict:
    client = _client()
    user_content = (
        f"Expected decision: {golden_case.expected_decision}\n"
        f"Expected risk band: {golden_case.expected_risk_band}\n"
        f"Expected cited clauses: {golden_case.expected_cited_clause_ids}\n\n"
        f"Actual decision: {actual_decision}\n"
        f"Actual risk band: {actual_risk_band}\n"
        f"Actual cited evidence: {cited_evidence_summary}"
    )
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=_JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def evaluate_case(golden_case: GoldenCase) -> EvalCaseResult:
    """Runs one golden case through the full pipeline and scores it."""
    case_state = CaseState(
        case_id=golden_case.case_id,
        borrower_id=golden_case.borrower_id,
        raw_fields=golden_case.raw_fields,
    )

    try:
        final_state, packet = run_case(case_state, intake_type=IntakeType.NEW_APPLICATION)
    except Exception as exc:
        return EvalCaseResult(
            case_id=golden_case.case_id,
            category=golden_case.category,
            passed=False,
            actual_decision="pipeline_error",
            failure_reason=str(exc),
        )

    actual_decision = final_state.decision or "none"
    actual_risk_band = final_state.risk_band
    actual_cited_refs = [c.source_ref for c in packet.cited_evidence] if packet else []
    cited_summary = (
        "; ".join(f"[{c.source_ref}] {c.text}" for c in packet.cited_evidence)
        if packet
        else "(no decision packet — case was escalated)"
    )

    try:
        judge_raw = _call_judge(golden_case, actual_decision, actual_risk_band, cited_summary)
        judge_verdict = JudgeVerdict(**judge_raw)
    except Exception:
        judge_verdict = None

    rule_based_match = actual_decision == golden_case.expected_decision

    passed = rule_based_match and (judge_verdict is None or judge_verdict.correct_decision)
    failure_reason = None if passed else (
        f"Expected '{golden_case.expected_decision}', got '{actual_decision}'."
        if not rule_based_match
        else "Judge disagreed despite rule-based decision match."
    )

    return EvalCaseResult(
        case_id=golden_case.case_id,
        category=golden_case.category,
        passed=passed,
        actual_decision=actual_decision,
        actual_risk_band=actual_risk_band,
        actual_cited_refs=actual_cited_refs,
        judge_verdict=judge_verdict,
        failure_reason=failure_reason,
    )


def _load_previous_run(dataset_version: str) -> dict | None:
    if not _EVAL_RUNS_DIR.exists():
        return None
    candidates = sorted(_EVAL_RUNS_DIR.glob(f"*_{dataset_version}.json"), reverse=True)
    if not candidates:
        return None
    return json.loads(candidates[0].read_text())


def evaluate_offline(
    golden_dataset: list[GoldenCase], dataset_version: str, run_id: str
) -> tuple[list[EvalCaseResult], dict]:
    """Runs the full frozen dataset and returns per-case results plus
    aggregate metrics (accuracy, judge_agreement, drift_score,
    regression_count) computed against the prior run for the same
    dataset_version.
    """
    results = [evaluate_case(case) for case in golden_dataset]
    previous_run = _load_previous_run(dataset_version)

    accuracy = sum(r.passed for r in results) / len(results) if results else 0.0

    judged = [r for r in results if r.judge_verdict is not None]
    rule_based_passed = {r.case_id: (r.actual_decision == gc.expected_decision) for r, gc in zip(results, golden_dataset)}
    judge_agreement = (
        sum(1 for r in judged if r.judge_verdict.correct_decision == rule_based_passed[r.case_id]) / len(judged)
        if judged
        else 1.0
    )

    drift_score = 0.0
    regression_count = 0
    if previous_run:
        previous_by_case = {c["case_id"]: c for c in previous_run.get("results", [])}
        drifted = sum(
            1
            for r in results
            if r.case_id in previous_by_case and previous_by_case[r.case_id]["actual_decision"] != r.actual_decision
        )
        drift_score = drifted / len(results) if results else 0.0
        regression_count = sum(
            1
            for r in results
            if r.case_id in previous_by_case
            and previous_by_case[r.case_id]["passed"]
            and not r.passed
        )

    metrics = {
        "accuracy": accuracy,
        "judge_agreement": judge_agreement,
        "drift_score": drift_score,
        "failure_count": sum(1 for r in results if not r.passed),
        "regression_count": regression_count,
    }

    _EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (_EVAL_RUNS_DIR / f"{run_id}_{dataset_version}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "dataset_version": dataset_version,
                "results": [r.model_dump() for r in results],
                "metrics": metrics,
            },
            indent=2,
            default=str,
        )
    )

    return results, metrics


def evaluate_online(case_id: str) -> JudgeVerdict | None:
    """Compares a closed case's recorded decision against any human
    override. Returns None if no override exists — that case is simply not
    a signal yet, not a failure.
    """
    overrides = episodic_memory.episodic_read_overrides_by_case(case_id)
    if not overrides:
        return None

    summary = episodic_memory.episodic_read_by_case(case_id)
    if summary is None:
        return None

    latest_override = sorted(overrides, key=lambda o: o.timestamp)[-1]
    agreement = summary.decision == latest_override.corrected_decision
    return JudgeVerdict(
        correct_decision=agreement,
        faithfulness_score=1.0 if agreement else 0.0,
        rationale=(
            f"Human override ({latest_override.overriding_role}) "
            f"{'confirmed' if agreement else 'corrected'} the system decision. "
            f"Reason: {latest_override.reason}"
        ),
    )
