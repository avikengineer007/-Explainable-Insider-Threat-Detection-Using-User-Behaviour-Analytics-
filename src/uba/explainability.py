"""Phase 5: Explainability, SHAP, Autoencoder attribution, perturbation check, and MITRE ATT&CK."""
from __future__ import annotations

import numpy as np
import shap

from uba.features import BASE_FEATURE_COLS


MITRE_MAPPING = {
    "after_hours_logons": {"technique_id": "T1078", "name": "Valid Accounts (After-Hours Access)"},
    "unusual_pcs": {"technique_id": "T1021", "name": "Remote Services / Unusual Workstation"},
    "usb_connects": {"technique_id": "T1052.001", "name": "Exfiltration over USB"},
    "file_copies": {"technique_id": "T1005", "name": "Data from Local System"},
    "external_emails": {"technique_id": "T1048", "name": "Exfiltration Over Alternative Protocol (Email)"},
    "external_attachments": {"technique_id": "T1048", "name": "Exfiltration Over Alternative Protocol (Attachments)"},
    "risky_web_visits": {"technique_id": "T1567", "name": "Exfiltration Over Web Service"},
}

FEATURE_LABELS = {
    "after_hours_logons": "after-hours logons",
    "total_logons": "total logons",
    "unusual_pcs": "logons on unusual PCs",
    "usb_connects": "USB device connections",
    "file_copies": "file copy events",
    "external_emails": "external emails",
    "external_attachments": "external email attachments",
    "risky_web_visits": "risky web category visits",
}


def explain_autoencoder_row(ae_model, x_row: np.ndarray, top_k: int = 3) -> list[dict]:
    """Return top-k contributing features by per-feature reconstruction error."""
    errs = ae_model.per_feature_error(x_row.reshape(1, -1))[0]
    order = np.argsort(errs)[::-1][:top_k]
    return [
        {"feature": BASE_FEATURE_COLS[i], "contribution": round(float(errs[i]), 4)}
        for i in order
    ]


def explain_lgbm_row(lgbm_model, x_row: np.ndarray, top_k: int = 3) -> list[dict]:
    """Return top-k contributing features using SHAP TreeExplainer."""
    explainer = shap.TreeExplainer(lgbm_model.model)
    sv = explainer.shap_values(x_row.reshape(1, -1))
    if isinstance(sv, list):
        vals = sv[1][0] if len(sv) > 1 else sv[0][0]
    else:
        vals = sv[0]
    order = np.argsort(np.abs(vals))[::-1][:top_k]
    return [
        {"feature": BASE_FEATURE_COLS[i], "contribution": round(float(vals[i]), 4)}
        for i in order
    ]


def verify_perturbation_lowers_score(
    score_fn,
    x_row: np.ndarray,
    baseline_row: np.ndarray,
    top_features: list[str],
) -> bool:
    """Verify that replacing the top named features with baseline values lowers the anomaly score."""
    orig_score = float(score_fn(x_row.reshape(1, -1))[0])
    perturbed = x_row.copy()
    for feat in top_features:
        if feat in BASE_FEATURE_COLS:
            idx = BASE_FEATURE_COLS.index(feat)
            perturbed[idx] = baseline_row[idx]
    new_score = float(score_fn(perturbed.reshape(1, -1))[0])
    return new_score < orig_score


def map_mitre_techniques(top_features: list[dict]) -> list[dict]:
    """Map contributing behaviours to MITRE ATT&CK techniques where they genuinely fit."""
    mapped = []
    seen = set()
    for item in top_features:
        feat = item["feature"]
        if feat in MITRE_MAPPING:
            m = MITRE_MAPPING[feat]
            if m["technique_id"] not in seen:
                seen.add(m["technique_id"])
                mapped.append(m)
    return mapped


def build_plain_language_summary(
    pseudo_user: str,
    role: str,
    day: str,
    row_dict: dict,
    top_features: list[dict],
) -> str:
    """Generate a template-based plain-language summary using only real observed evidence."""
    parts = []
    for item in top_features:
        feat = item["feature"]
        val = row_dict.get(feat, 0)
        u_mean = row_dict.get(f"user_mean_{feat}", 0.0)
        p_mean = row_dict.get(f"peer_mean_{feat}", 0.0)
        label = FEATURE_LABELS.get(feat, feat)
        parts.append(
            f"{label}: {val} (user 14d avg: {u_mean:.2f}, {role} peer avg: {p_mean:.2f})"
        )
    evidence_str = "; ".join(parts)
    return (
        f"Investigation lead for {pseudo_user} ({role}) on {day}. "
        f"Observed elevated activity compared to personal history and peers: {evidence_str}. "
        f"Note: This alert is a lead for analyst review, not proof of wrongdoing."
    )
