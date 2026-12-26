"""Database models and session management (PostgreSQL / SQLite)."""
from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

from uba.config import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


class AlertRecord(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    pseudo_user = Column(String(32), index=True, nullable=False)
    real_user = Column(String(64), nullable=False)
    role = Column(String(64), nullable=False)
    day = Column(String(32), index=True, nullable=False)
    score = Column(Float, index=True, nullable=False)
    model_name = Column(String(64), nullable=False)
    summary = Column(Text, nullable=False)
    top_features = Column(JSON, nullable=False)
    baseline_comparison = Column(JSON, nullable=False)
    mitre_techniques = Column(JSON, nullable=False)
    timeline = Column(JSON, nullable=False)
    status = Column(String(32), default="open", nullable=False)


class AnalystFeedback(Base):
    __tablename__ = "analyst_feedback"

    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(Integer, index=True, nullable=False)
    analyst = Column(String(64), nullable=False)
    verdict = Column(String(32), nullable=False)  # true_alarm | false_alarm
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, index=True)
    actor = Column(String(64), nullable=False)
    actor_role = Column(String(32), nullable=False)
    action = Column(String(64), nullable=False)
    target = Column(String(128), nullable=False)
    details = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
