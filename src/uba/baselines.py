"""Phase 3: Rule-based and Z-score anomaly baselines."""
from __future__ import annotations

import numpy as np
import polars as pl
from uba.features import BASE_FEATURE_COLS


def rule_based_score(df: pl.DataFrame) -> np.ndarray:
    """Weighted heuristic score over suspicious daily behaviours."""
    score = (
        2.0 * df["after_hours_logons"].to_numpy().astype(np.float64)
        + 3.0 * df["unusual_pcs"].to_numpy().astype(np.float64)
        + 1.5 * df["usb_connects"].to_numpy().astype(np.float64)
        + 0.5 * df["file_copies"].to_numpy().astype(np.float64)
        + 2.0 * df["external_emails"].to_numpy().astype(np.float64)
        + 1.0 * df["external_attachments"].to_numpy().astype(np.float64)
        + 3.0 * df["risky_web_visits"].to_numpy().astype(np.float64)
    )
    return score.astype(np.float64)


def zscore_anomaly_score(df: pl.DataFrame) -> np.ndarray:
    """Combined positive z-score against user's own past baseline and peer-role baseline."""
    z_sq = np.zeros(df.height, dtype=np.float64)
    for col in BASE_FEATURE_COLS:
        val = df[col].to_numpy().astype(np.float64)
        u_mean = df[f"user_mean_{col}"].to_numpy().astype(np.float64)
        u_std = np.maximum(df[f"user_std_{col}"].to_numpy().astype(np.float64), 1e-3)
        p_mean = df[f"peer_mean_{col}"].to_numpy().astype(np.float64)
        p_std = np.maximum(df[f"peer_std_{col}"].to_numpy().astype(np.float64), 1e-3)

        z_user = np.maximum(0.0, (val - u_mean) / u_std)
        z_peer = np.maximum(0.0, (val - p_mean) / p_std)
        z_sq += 0.5 * (z_user ** 2) + 0.5 * (z_peer ** 2)

    return np.sqrt(z_sq)
