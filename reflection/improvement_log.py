"""reflection/improvement_log.py

Time-ordered record of what UNILOAN has learned and when. This is what makes
the debugging loop reportable: case fails -> LangSmith trace -> fix one
target -> re-run the frozen dataset -> THIS module records the delta.
"""
from __future__ import annotations

import logging
import uuid

from memory import memory_manager
from memory.schemas import EvalRunRecord
from reflection.schemas import ImprovementLogEntry

logger = logging.getLogger("uniloan.improvement_log")

_ROLE = "reflection_loop"


def record_run(
    dataset_version: str,
    metrics: dict,
    fix_description: str | None = None,
) -> ImprovementLogEntry:
    """Writes the eval run to episodic memory and returns a human-readable
    delta entry against the previous run for the same dataset_version.
    """
    previous_runs = memory_manager.read_recent_eval_runs(_ROLE, dataset_version, limit=1)
    previous = previous_runs[0] if previous_runs else None

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    eval_run = EvalRunRecord(
        run_id=run_id,
        dataset_version=dataset_version,
        accuracy=metrics["accuracy"],
        judge_agreement=metrics["judge_agreement"],
        drift_score=metrics["drift_score"],
        failure_count=metrics["failure_count"],
        regression_count=metrics["regression_count"],
    )
    memory_manager.write_eval_run(_ROLE, eval_run)

    entry = ImprovementLogEntry(
        run_id=run_id,
        dataset_version=dataset_version,
        accuracy=metrics["accuracy"],
        previous_accuracy=previous.accuracy if previous else None,
        accuracy_delta=(metrics["accuracy"] - previous.accuracy) if previous else None,
        failure_count=metrics["failure_count"],
        previous_failure_count=previous.failure_count if previous else None,
        regression_count=metrics["regression_count"],
        fix_description=fix_description,
    )

    if previous:
        logger.info(
            "Eval run %s on %s: accuracy %.2f%% -> %.2f%% (delta %+.2f%%), "
            "failures %d -> %d, regressions %d. Fix: %s",
            run_id,
            dataset_version,
            previous.accuracy * 100,
            entry.accuracy * 100,
            (entry.accuracy_delta or 0.0) * 100,
            previous.failure_count,
            entry.failure_count,
            entry.regression_count,
            fix_description or "(none — baseline run)",
        )
    else:
        logger.info(
            "Baseline eval run %s on %s: accuracy %.2f%%, %d failures.",
            run_id,
            dataset_version,
            entry.accuracy * 100,
            entry.failure_count,
        )

    if entry.regression_count > 0:
        logger.warning(
            "Run %s introduced %d regression(s) against the previous run. "
            "A fix with regressions is not a passing fix per .claude/rules/testing.md.",
            run_id,
            entry.regression_count,
        )

    return entry


def get_history(dataset_version: str, limit: int = 10) -> list[EvalRunRecord]:
    return memory_manager.read_recent_eval_runs(_ROLE, dataset_version, limit=limit)
