"""observability/eval_pipeline.py

Offline batch evaluation against the frozen golden dataset. This is the
last step of CLAUDE.md's debugging loop: case fails -> LangSmith trace ->
fix one target -> re-run the identical frozen dataset -> report the delta.
This script IS the re-run step and the report step.

Usage:
    python -m observability.eval_pipeline
    python -m observability.eval_pipeline --fix-description "Fixed jurisdiction filter in compliance_checker retrieval"
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from observability.eval_metrics import compute_report
from reflection.improvement_log import record_run
from reflection.outcome_evaluator import evaluate_offline
from reflection.schemas import GoldenCase

_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
_DATASET_VERSION = "v1"


def load_golden_dataset() -> list[GoldenCase]:
    raw_cases = json.loads(_DATASET_PATH.read_text())
    return [GoldenCase(**c) for c in raw_cases]


def run(fix_description: str | None = None) -> int:
    golden_dataset = load_golden_dataset()
    run_id = f"eval_{uuid.uuid4().hex[:10]}"

    results, aggregate_metrics = evaluate_offline(golden_dataset, _DATASET_VERSION, run_id)

    expected_by_case = {c.case_id: c.expected_cited_clause_ids for c in golden_dataset}
    report = compute_report(results, aggregate_metrics, expected_by_case)

    record_run(_DATASET_VERSION, aggregate_metrics, fix_description=fix_description)

    print(f"\n=== UNILOAN Eval Run {run_id} (dataset {_DATASET_VERSION}) ===")
    print(f"Accuracy:            {report.accuracy:.1%}")
    print(f"Judge agreement:     {report.judge_agreement:.1%}")
    print(f"Faithfulness:        {report.faithfulness:.1%}")
    print(f"Context precision:   {report.context_precision:.1%}")
    print(f"Context recall:      {report.context_recall:.1%}")
    print(f"Hallucination rate:  {report.hallucination_rate:.1%}")
    print(f"Drift score:         {report.drift_score:.1%}")
    print(f"Failures:            {report.failure_count}")
    print(f"Regressions:         {report.regression_count}")

    if not report.passed:
        print("\nTHRESHOLD VIOLATIONS:")
        for v in report.threshold_violations:
            print(f"  - {v}")

    failing = [r for r in results if not r.passed]
    if failing:
        print("\nFAILING CASES:")
        for r in failing:
            print(f"  [{r.category.value}] {r.case_id}: {r.failure_reason}")

    return 0 if report.passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="UNILOAN offline golden-dataset evaluation")
    parser.add_argument("--fix-description", type=str, default=None)
    args = parser.parse_args()
    sys.exit(run(fix_description=args.fix_description))


if __name__ == "__main__":
    main()
