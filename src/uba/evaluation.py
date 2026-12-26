"""Phase 3: Evaluation harness for rare insider threats (no accuracy)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score


def attach_ground_truth(df: pl.DataFrame, insiders_csv: Path) -> pl.DataFrame:
    """Attach ground-truth labels (label, scenario) ONLY for evaluation."""
    ins = pl.read_csv(insiders_csv)
    ins = ins.filter(pl.col("dataset") == "r4.2").with_columns([
        pl.col("start").str.strptime(pl.Datetime, "%m/%d/%Y %H:%M:%S").cast(pl.Date).alias("start_day"),
        pl.col("end").str.strptime(pl.Datetime, "%m/%d/%Y %H:%M:%S").cast(pl.Date).alias("end_day"),
    ])

    joined = df.join(
        ins.select(["user", "scenario", "start_day", "end_day"]),
        on="user",
        how="left",
    ).with_columns([
        pl.when(
            (pl.col("day") >= pl.col("start_day")) & (pl.col("day") <= pl.col("end_day"))
        ).then(1).otherwise(0).alias("label"),
        pl.when(
            (pl.col("day") >= pl.col("start_day")) & (pl.col("day") <= pl.col("end_day"))
        ).then(pl.col("scenario")).otherwise(0).alias("scenario"),
    ]).drop(["start_day", "end_day"])
    return joined


def evaluate_scores(
    df_eval: pl.DataFrame,
    scores: np.ndarray,
    daily_budget: int = 5,
) -> dict:
    """Compute PR-AUC, precision/recall/FP at daily alert budget, detection delay, and per-scenario recall."""
    y_true = df_eval["label"].to_numpy()
    scenarios = df_eval["scenario"].to_numpy()
    days = df_eval["day"].to_numpy()
    users = df_eval["user"].to_numpy()

    pr_auc = float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0

    # Rank top-k alerts per day
    flagged = np.zeros(len(y_true), dtype=bool)
    for d in np.unique(days):
        idx = np.where(days == d)[0]
        top_idx = idx[np.argsort(scores[idx])[::-1][:daily_budget]]
        flagged[top_idx] = True

    tp = int(np.sum(flagged & (y_true == 1)))
    fp = int(np.sum(flagged & (y_true == 0)))
    fn = int(np.sum((~flagged) & (y_true == 1)))

    precision_k = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_k = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    # Recall per scenario
    recall_per_scenario: dict[str, float] = {}
    for sc in sorted(set(scenarios) - {0}):
        sc_mask = scenarios == sc
        sc_tp = int(np.sum(flagged & sc_mask))
        sc_tot = int(np.sum(sc_mask))
        recall_per_scenario[f"scenario_{int(sc)}"] = float(sc_tp / sc_tot) if sc_tot > 0 else 0.0

    # Detection delay (days from first positive day to first flagged positive day per insider)
    delays = []
    pos_users = np.unique(users[y_true == 1])
    for u in pos_users:
        u_pos = np.where((users == u) & (y_true == 1))[0]
        first_pos_day = np.min(days[u_pos])
        u_flagged_pos = np.where((users == u) & (y_true == 1) & flagged)[0]
        if len(u_flagged_pos) > 0:
            first_det_day = np.min(days[u_flagged_pos])
            delay = (first_det_day - first_pos_day).astype("timedelta64[D]").astype(int)
            delays.append(float(delay))

    mean_delay = float(np.mean(delays)) if delays else None

    return {
        "pr_auc": round(pr_auc, 4),
        "daily_budget": daily_budget,
        "precision_at_budget": round(precision_k, 4),
        "recall_at_budget": round(recall_k, 4),
        "false_positives": fp,
        "true_positives": tp,
        "detection_delay_days": round(mean_delay, 2) if mean_delay is not None else None,
        "recall_per_scenario": {k: round(v, 4) for k, v in recall_per_scenario.items()},
    }
