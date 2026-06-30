"""observability/eval_metrics.py

Faithfulness, context precision, context recall, and hallucination rate —
computed from a completed offline eval run — plus the target thresholds a
run must clear. eval_pipeline.py reports against these; CI (Phase 9/11)
gates merges on them.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from reflection.schemas import EvalCaseResult

# Per CLAUDE.md: current baseline is 100% accuracy, 0 failures, 0
# regressions on the frozen 50-case set. Thresholds below are the CI gate,
# deliberately set at or below that baseline rather than exactly matching
# it, so a single non-determinism blip doesn't fail the build — see
# .claude/rules/testing.md's regression bar, which is the harder, exact
# zero-regression gate enforced separately.
THRESHOLDS: dict[str, float] = {
    "accuracy": 0.96,
    "judge_agreement": 0.90,
    "faithfulness": 0.85,
    "context_precision": 0.70,
    "context_recall": 0.70,
    "hallucination_rate_max": 0.05,
}


class EvalMetricsReport(BaseModel):
    accuracy: float
    judge_agreement: float
    faithfulness: float
    context_precision: float
    context_recall: float
    hallucination_rate: float
    drift_score: float
    failure_count: int
    regression_count: int
    threshold_violations: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.threshold_violations


def compute_faithfulness(results: list[EvalCaseResult]) -> float:
    judged = [r.judge_verdict.faithfulness_score for r in results if r.judge_verdict is not None]
    return sum(judged) / len(judged) if judged else 0.0


def compute_hallucination_rate(results: list[EvalCaseResult], faithfulness_floor: float = 0.5) -> float:
    """A case counts as a hallucination instance if the independent judge's
    faithfulness score falls below faithfulness_floor — i.e. the cited
    evidence does not actually support the claim, regardless of whether the
    final decision happened to match the expected outcome.
    """
    judged = [r for r in results if r.judge_verdict is not None]
    if not judged:
        return 0.0
    flagged = sum(1 for r in judged if r.judge_verdict.faithfulness_score < faithfulness_floor)
    return flagged / len(judged)


def compute_context_precision(results: list[EvalCaseResult], expected_by_case: dict[str, list[str]]) -> float:
    """Fraction of actually-cited refs that were in the expected set, for
    cases where the golden case specifies expected clauses. A proxy
    metric — exact-match clause IDs are a coarser signal than a real
    relevance judgment, but they are auditable and reproducible, which
    matters more for a frozen regression-test dataset than precision-recall
    purity would.
    """
    precisions = []
    for r in results:
        expected = set(expected_by_case.get(r.case_id, []))
        if not expected or not r.actual_cited_refs:
            continue
        actual = set(r.actual_cited_refs)
        precisions.append(len(actual & expected) / len(actual))
    return sum(precisions) / len(precisions) if precisions else 0.0


def compute_context_recall(results: list[EvalCaseResult], expected_by_case: dict[str, list[str]]) -> float:
    recalls = []
    for r in results:
        expected = set(expected_by_case.get(r.case_id, []))
        if not expected:
            continue
        actual = set(r.actual_cited_refs)
        recalls.append(len(actual & expected) / len(expected))
    return sum(recalls) / len(recalls) if recalls else 0.0


def compute_report(
    results: list[EvalCaseResult],
    aggregate_metrics: dict,
    expected_by_case: dict[str, list[str]],
) -> EvalMetricsReport:
    faithfulness = compute_faithfulness(results)
    hallucination_rate = compute_hallucination_rate(results)
    context_precision = compute_context_precision(results, expected_by_case)
    context_recall = compute_context_recall(results, expected_by_case)

    report = EvalMetricsReport(
        accuracy=aggregate_metrics["accuracy"],
        judge_agreement=aggregate_metrics["judge_agreement"],
        faithfulness=faithfulness,
        context_precision=context_precision,
        context_recall=context_recall,
        hallucination_rate=hallucination_rate,
        drift_score=aggregate_metrics["drift_score"],
        failure_count=aggregate_metrics["failure_count"],
        regression_count=aggregate_metrics["regression_count"],
    )

    violations = []
    if report.accuracy < THRESHOLDS["accuracy"]:
        violations.append(f"accuracy {report.accuracy:.3f} < {THRESHOLDS['accuracy']}")
    if report.judge_agreement < THRESHOLDS["judge_agreement"]:
        violations.append(f"judge_agreement {report.judge_agreement:.3f} < {THRESHOLDS['judge_agreement']}")
    if report.faithfulness < THRESHOLDS["faithfulness"]:
        violations.append(f"faithfulness {report.faithfulness:.3f} < {THRESHOLDS['faithfulness']}")
    if report.context_precision < THRESHOLDS["context_precision"]:
        violations.append(f"context_precision {report.context_precision:.3f} < {THRESHOLDS['context_precision']}")
    if report.context_recall < THRESHOLDS["context_recall"]:
        violations.append(f"context_recall {report.context_recall:.3f} < {THRESHOLDS['context_recall']}")
    if report.hallucination_rate > THRESHOLDS["hallucination_rate_max"]:
        violations.append(f"hallucination_rate {report.hallucination_rate:.3f} > {THRESHOLDS['hallucination_rate_max']}")
    if report.regression_count > 0:
        violations.append(f"{report.regression_count} regression(s) against the previous run — hard gate, zero tolerance.")

    report.threshold_violations = violations
    return report
