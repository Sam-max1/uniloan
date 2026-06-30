"""observability/online_monitor.py

Live traffic sampling for quality regression detection. Periodically pulls
recently-closed cases and compares the system's decision against any human
override on record (outcome_evaluator.evaluate_online). A rising
override-disagreement rate is the earliest signal of real-world drift —
the golden dataset is frozen and can't catch a regression that only shows
up on production traffic shapes it doesn't cover.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from memory import episodic_memory
from reflection.outcome_evaluator import evaluate_online

logger = logging.getLogger("uniloan.online_monitor")

_DISAGREEMENT_ALERT_THRESHOLD = 0.10  # alert if >10% of overridden cases disagree with the system


def sample_recent_cases(window_minutes: int = 60, limit: int = 500) -> list:
    end = datetime.utcnow()
    start = end - timedelta(minutes=window_minutes)
    return episodic_memory.episodic_read_by_time_range(start, end, limit=limit)


def check_drift(window_minutes: int = 60) -> dict:
    """Returns an aggregate drift report for the window. Cases with no
    override on record are excluded from the agreement rate — silence
    is not agreement, it's simply no signal yet.
    """
    recent_cases = sample_recent_cases(window_minutes=window_minutes)

    verdicts = []
    for case_summary in recent_cases:
        verdict = evaluate_online(case_summary.case_id)
        if verdict is not None:
            verdicts.append(verdict)

    if not verdicts:
        return {
            "window_minutes": window_minutes,
            "cases_sampled": len(recent_cases),
            "cases_with_override": 0,
            "agreement_rate": None,
            "alert": False,
        }

    agreement_rate = sum(v.correct_decision for v in verdicts) / len(verdicts)
    disagreement_rate = 1 - agreement_rate
    alert = disagreement_rate > _DISAGREEMENT_ALERT_THRESHOLD

    report = {
        "window_minutes": window_minutes,
        "cases_sampled": len(recent_cases),
        "cases_with_override": len(verdicts),
        "agreement_rate": agreement_rate,
        "disagreement_rate": disagreement_rate,
        "alert": alert,
    }

    if alert:
        logger.warning(
            "Online drift alert: %.1f%% override disagreement over the last %d cases "
            "(threshold %.1f%%). Recommend pulling recent override reasons for pattern review.",
            disagreement_rate * 100,
            len(verdicts),
            _DISAGREEMENT_ALERT_THRESHOLD * 100,
        )
    else:
        logger.info(
            "Online monitor: %d cases sampled, %d with override, %.1f%% agreement.",
            len(recent_cases),
            len(verdicts),
            agreement_rate * 100,
        )

    return report


def run_monitor_loop(window_minutes: int = 60, poll_interval_seconds: int = 900) -> None:
    """Long-running loop for a sidecar process or scheduled job. Not
    invoked by the request path — this is observability infrastructure,
    not part of any case's critical path.
    """
    import time

    logger.info("Starting online monitor: window=%dmin, poll=%ds.", window_minutes, poll_interval_seconds)
    while True:
        try:
            check_drift(window_minutes=window_minutes)
        except Exception:
            logger.error("Online monitor poll failed.", exc_info=True)
        time.sleep(poll_interval_seconds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_monitor_loop()
