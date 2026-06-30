"""memory/episodic_memory.py

Postgres-backed episodic memory: case summaries, human override records,
and eval run results. Per memory-policy.md, raw OCR text and LLM
chain-of-thought never land here — those live in LangSmith under its own
retention policy. Only the compressed, structured record is written.
"""
from __future__ import annotations

import os
from datetime import datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session

from memory.schemas import EpisodicCaseSummary, EvalRunRecord, LearningRecord, OverrideRecord


class Base(DeclarativeBase):
    pass


class CaseSummaryORM(Base):
    __tablename__ = "cases"

    case_id = Column(String, primary_key=True)
    borrower_id = Column(String, index=True, nullable=False)
    decision = Column(String, nullable=False)
    risk_band = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    compliance_flag_count = Column(Integer, nullable=False)
    contradiction_count = Column(Integer, nullable=False)
    judge_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class OverrideORM(Base):
    __tablename__ = "overrides"

    override_id = Column(String, primary_key=True)
    case_id = Column(String, index=True, nullable=False)
    overriding_role = Column(String, nullable=False)
    original_decision = Column(String, nullable=False)
    corrected_decision = Column(String, nullable=False)
    reason = Column(String, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)


class EvalRunORM(Base):
    __tablename__ = "eval_runs"

    run_id = Column(String, primary_key=True)
    dataset_version = Column(String, nullable=False)
    accuracy = Column(Float, nullable=False)
    judge_agreement = Column(Float, nullable=False)
    drift_score = Column(Float, nullable=False)
    failure_count = Column(Integer, nullable=False)
    regression_count = Column(Integer, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)


class LearningORM(Base):
    __tablename__ = "learnings"

    learning_id = Column(String, primary_key=True)
    case_id = Column(String, index=True, nullable=False)
    source = Column(String, nullable=False)
    description = Column(String, nullable=False)
    target_tier = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


def _engine():
    return create_engine(os.environ["POSTGRES_DSN"], pool_pre_ping=True)


def episodic_init_schema() -> None:
    """Run once at deploy time, or via migrate.py (Phase 9). Idempotent."""
    Base.metadata.create_all(_engine())


def episodic_write_case(summary: EpisodicCaseSummary) -> None:
    with Session(_engine()) as session:
        session.merge(
            CaseSummaryORM(
                case_id=summary.case_id,
                borrower_id=summary.borrower_id,
                decision=summary.decision,
                risk_band=summary.risk_band,
                confidence=summary.confidence,
                compliance_flag_count=summary.compliance_flag_count,
                contradiction_count=summary.contradiction_count,
                judge_score=summary.judge_score,
                created_at=summary.created_at,
            )
        )
        session.commit()


def episodic_write_override(record: OverrideRecord) -> None:
    with Session(_engine()) as session:
        session.add(
            OverrideORM(
                override_id=record.override_id,
                case_id=record.case_id,
                overriding_role=record.overriding_role,
                original_decision=record.original_decision,
                corrected_decision=record.corrected_decision,
                reason=record.reason,
                timestamp=record.timestamp,
            )
        )
        session.commit()


def episodic_write_eval_run(record: EvalRunRecord) -> None:
    with Session(_engine()) as session:
        session.add(
            EvalRunORM(
                run_id=record.run_id,
                dataset_version=record.dataset_version,
                accuracy=record.accuracy,
                judge_agreement=record.judge_agreement,
                drift_score=record.drift_score,
                failure_count=record.failure_count,
                regression_count=record.regression_count,
                timestamp=record.timestamp,
            )
        )
        session.commit()


def episodic_read_by_borrower(borrower_id: str, limit: int = 50) -> list[EpisodicCaseSummary]:
    with Session(_engine()) as session:
        rows = (
            session.query(CaseSummaryORM)
            .filter(CaseSummaryORM.borrower_id == borrower_id)
            .order_by(CaseSummaryORM.created_at.desc())
            .limit(limit)
            .all()
        )
        return [_orm_to_summary(r) for r in rows]


def episodic_read_by_case(case_id: str) -> EpisodicCaseSummary | None:
    with Session(_engine()) as session:
        row = session.query(CaseSummaryORM).filter(CaseSummaryORM.case_id == case_id).first()
        return _orm_to_summary(row) if row else None


def episodic_read_by_time_range(
    start: datetime, end: datetime, limit: int = 500
) -> list[EpisodicCaseSummary]:
    with Session(_engine()) as session:
        rows = (
            session.query(CaseSummaryORM)
            .filter(CaseSummaryORM.created_at >= start, CaseSummaryORM.created_at <= end)
            .order_by(CaseSummaryORM.created_at.desc())
            .limit(limit)
            .all()
        )
        return [_orm_to_summary(r) for r in rows]


def episodic_read_by_risk_band(risk_band: str, limit: int = 200) -> list[EpisodicCaseSummary]:
    with Session(_engine()) as session:
        rows = (
            session.query(CaseSummaryORM)
            .filter(CaseSummaryORM.risk_band == risk_band)
            .order_by(CaseSummaryORM.created_at.desc())
            .limit(limit)
            .all()
        )
        return [_orm_to_summary(r) for r in rows]


def episodic_read_overrides_by_case(case_id: str) -> list[OverrideRecord]:
    with Session(_engine()) as session:
        rows = session.query(OverrideORM).filter(OverrideORM.case_id == case_id).all()
        return [
            OverrideRecord(
                override_id=r.override_id,
                case_id=r.case_id,
                overriding_role=r.overriding_role,
                original_decision=r.original_decision,
                corrected_decision=r.corrected_decision,
                reason=r.reason,
                timestamp=r.timestamp,
            )
            for r in rows
        ]


def episodic_write_learning(learning: LearningRecord) -> None:
    with Session(_engine()) as session:
        session.add(
            LearningORM(
                learning_id=learning.learning_id,
                case_id=learning.case_id,
                source=learning.source,
                description=learning.description,
                target_tier=learning.target_tier,
                confidence=learning.confidence,
                created_at=learning.created_at,
            )
        )
        session.commit()


def episodic_read_learnings_by_case(case_id: str) -> list[LearningRecord]:
    with Session(_engine()) as session:
        rows = session.query(LearningORM).filter(LearningORM.case_id == case_id).all()
        return [
            LearningRecord(
                learning_id=r.learning_id,
                case_id=r.case_id,
                source=r.source,
                description=r.description,
                target_tier=r.target_tier,
                confidence=r.confidence,
                created_at=r.created_at,
            )
            for r in rows
        ]


def episodic_read_recent_eval_runs(dataset_version: str, limit: int = 5) -> list[EvalRunRecord]:
    with Session(_engine()) as session:
        rows = (
            session.query(EvalRunORM)
            .filter(EvalRunORM.dataset_version == dataset_version)
            .order_by(EvalRunORM.timestamp.desc())
            .limit(limit)
            .all()
        )
        return [
            EvalRunRecord(
                run_id=r.run_id,
                dataset_version=r.dataset_version,
                accuracy=r.accuracy,
                judge_agreement=r.judge_agreement,
                drift_score=r.drift_score,
                failure_count=r.failure_count,
                regression_count=r.regression_count,
                timestamp=r.timestamp,
            )
            for r in rows
        ]


def _orm_to_summary(row: CaseSummaryORM) -> EpisodicCaseSummary:
    return EpisodicCaseSummary(
        case_id=row.case_id,
        borrower_id=row.borrower_id,
        decision=row.decision,
        risk_band=row.risk_band,
        confidence=row.confidence,
        compliance_flag_count=row.compliance_flag_count,
        contradiction_count=row.contradiction_count,
        judge_score=row.judge_score,
        created_at=row.created_at,
    )
