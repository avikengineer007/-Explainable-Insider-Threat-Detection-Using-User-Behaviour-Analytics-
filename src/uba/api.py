"""Phase 6: FastAPI backend with RBAC, pseudonymisation, feedback, and audit log."""
from __future__ import annotations

import json
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from uba.config import settings
from uba.db import SessionLocal, init_db, AlertRecord, AnalystFeedback, AuditLog
from uba.security import create_access_token, get_current_user, require_roles

app = FastAPI(
    title="Explainable Insider Threat Detection (UBA)",
    description="Investigation leads only — never automated enforcement. Synthetic CERT r4.2 data.",
    version="0.1.0",
)


@app.on_event("startup")
def on_startup():
    init_db()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class TokenRequest(BaseModel):
    username: str
    role: str = "analyst"  # analyst | lead_investigator | admin


class FeedbackRequest(BaseModel):
    verdict: str  # true_alarm | false_alarm
    notes: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "synthetic_data_notice": True}


@app.post("/auth/token")
def issue_token(req: TokenRequest):
    if req.role not in {"analyst", "lead_investigator", "admin"}:
        raise HTTPException(status_code=400, detail="Invalid role")
    token = create_access_token(req.username, req.role)
    return {"access_token": token, "token_type": "bearer", "role": req.role}


@app.get("/alerts")
def list_alerts(
    limit: int = 25,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    rows = db.query(AlertRecord).order_by(AlertRecord.score.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "pseudo_user": r.pseudo_user,
            "role": r.role,
            "day": r.day,
            "score": r.score,
            "model_name": r.model_name,
            "status": r.status,
            "summary": r.summary,
        }
        for r in rows
    ]


@app.get("/alerts/{alert_id}")
def get_alert_detail(
    alert_id: int,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    r = db.query(AlertRecord).filter(AlertRecord.id == alert_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {
        "id": r.id,
        "pseudo_user": r.pseudo_user,
        "role": r.role,
        "day": r.day,
        "score": r.score,
        "model_name": r.model_name,
        "status": r.status,
        "summary": r.summary,
        "top_features": r.top_features,
        "baseline_comparison": r.baseline_comparison,
        "mitre_techniques": r.mitre_techniques,
        "timeline": r.timeline,
    }


@app.post("/alerts/{alert_id}/feedback")
def submit_feedback(
    alert_id: int,
    req: FeedbackRequest,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    if req.verdict not in {"true_alarm", "false_alarm"}:
        raise HTTPException(status_code=400, detail="verdict must be true_alarm or false_alarm")
    r = db.query(AlertRecord).filter(AlertRecord.id == alert_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Alert not found")

    r.status = req.verdict
    db.add(AnalystFeedback(alert_id=alert_id, analyst=user["username"], verdict=req.verdict, notes=req.notes))
    db.add(
        AuditLog(
            actor=user["username"],
            actor_role=user["role"],
            action="submit_feedback",
            target=f"alert:{alert_id}",
            details=f"verdict={req.verdict}",
        )
    )
    db.commit()
    return {"status": "recorded", "alert_id": alert_id, "verdict": req.verdict}


@app.post("/alerts/{alert_id}/unmask")
def unmask_user(
    alert_id: int,
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("lead_investigator", "admin")),
):
    r = db.query(AlertRecord).filter(AlertRecord.id == alert_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Alert not found")

    db.add(
        AuditLog(
            actor=user["username"],
            actor_role=user["role"],
            action="unmask_user",
            target=f"alert:{alert_id} ({r.pseudo_user})",
            details=f"Unmasked real_user={r.real_user}",
        )
    )
    db.commit()
    return {"alert_id": alert_id, "pseudo_user": r.pseudo_user, "real_user": r.real_user}


@app.get("/audit-logs")
def get_audit_logs(
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("lead_investigator", "admin")),
):
    logs = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(100).all()
    return [
        {
            "id": l.id,
            "actor": l.actor,
            "actor_role": l.actor_role,
            "action": l.action,
            "target": l.target,
            "details": l.details,
            "created_at": l.created_at.isoformat() if l.created_at else None,
        }
        for l in logs
    ]


@app.get("/metrics")
def get_metrics(user: dict = Depends(get_current_user)):
    report_path = Path(settings.artifacts_dir) / "evaluation_report.json"
    if not report_path.exists():
        return {"detail": "Evaluation report not generated yet."}
    return json.loads(report_path.read_text(encoding="utf-8"))
