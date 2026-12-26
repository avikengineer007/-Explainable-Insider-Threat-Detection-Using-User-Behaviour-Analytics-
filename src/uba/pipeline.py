"""End-to-end UBA pipeline: features -> models -> evaluation -> explanations -> DB."""
from __future__ import annotations

import json
from pathlib import Path
import duckdb
import numpy as np
import polars as pl

from uba.config import settings
from uba.features import BASE_FEATURE_COLS, build_daily_features
from uba.evaluation import attach_ground_truth, evaluate_scores
from uba.baselines import rule_based_score, zscore_anomaly_score
from uba.models import (
    get_feature_matrix,
    split_time_and_unseen_users,
    IsolationForestDetector,
    AutoencoderDetector,
    LSTMSequenceDetector,
    LightGBMComparison,
)
from uba.explainability import (
    explain_autoencoder_row,
    map_mitre_techniques,
    build_plain_language_summary,
)
from uba.security import pseudonymise_user
from uba.db import init_db, SessionLocal, AlertRecord


def _fetch_user_day_timeline(data_dir: Path, user_id: str, day_str: str, limit: int = 15) -> list[dict]:
    """Fetch real event timeline for a user on a given day using DuckDB."""
    con = duckdb.connect(database=":memory:")
    def p(name: str) -> str:
        return str((data_dir / name).resolve()).replace("\\", "/")

    query = f"""
        SELECT 'logon' AS source, date, pc, activity AS detail
        FROM read_csv_auto('{p("logon.csv")}', header=true, ignore_errors=true)
        WHERE user = '{user_id}' AND CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE)::VARCHAR = '{day_str}'
        UNION ALL
        SELECT 'device' AS source, date, pc, activity AS detail
        FROM read_csv_auto('{p("device.csv")}', header=true, ignore_errors=true)
        WHERE user = '{user_id}' AND CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE)::VARCHAR = '{day_str}'
        UNION ALL
        SELECT 'file' AS source, date, pc, filename AS detail
        FROM read_csv_auto('{p("file.csv")}', header=true, ignore_errors=true)
        WHERE user = '{user_id}' AND CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE)::VARCHAR = '{day_str}'
        UNION ALL
        SELECT 'email' AS source, date, pc, ("to" || ' (att:' || COALESCE(attachments::VARCHAR, '0') || ')') AS detail
        FROM read_csv_auto('{p("email.csv")}', header=true, ignore_errors=true)
        WHERE user = '{user_id}' AND CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE)::VARCHAR = '{day_str}'
        UNION ALL
        SELECT 'http' AS source, date, pc, url AS detail
        FROM read_csv_auto('{p("http.csv")}', header=true, ignore_errors=true)
        WHERE user = '{user_id}' AND CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE)::VARCHAR = '{day_str}'
        ORDER BY date
        LIMIT {limit}
    """
    rows = con.sql(query).fetchall()
    return [{"source": r[0], "timestamp": r[1], "pc": r[2], "detail": r[3]} for r in rows]


def run_pipeline(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    top_alerts_to_store: int = 50,
) -> dict:
    data_dir = data_dir or settings.cert_data_dir
    artifacts_dir = artifacts_dir or settings.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = settings.processed_data_dir / "daily_features.parquet"
    df = build_daily_features(data_dir, parquet_path)
    df_eval = attach_ground_truth(df, data_dir / "answers" / "insiders.csv")

    train_df, test_time_df, test_unseen_df = split_time_and_unseen_users(df_eval)
    X_train = get_feature_matrix(train_df)
    X_time = get_feature_matrix(test_time_df)
    X_unseen = get_feature_matrix(test_unseen_df)

    # Fit models
    iforest = IsolationForestDetector().fit(X_train)
    ae = AutoencoderDetector(in_dim=X_train.shape[1], epochs=20).fit(X_train)
    lstm = LSTMSequenceDetector(in_dim=X_train.shape[1], epochs=10).fit(train_df)

    results = {
        "dataset_notice": "SYNTHETIC DATA: CMU SEI CERT r4.2 schema. Alerts are investigation leads only.",
        "time_split": {
            "rules": evaluate_scores(test_time_df, rule_based_score(test_time_df)),
            "zscore": evaluate_scores(test_time_df, zscore_anomaly_score(test_time_df)),
            "isolation_forest": evaluate_scores(test_time_df, iforest.score(X_time)),
            "autoencoder": evaluate_scores(test_time_df, ae.score(X_time)),
            "lstm": evaluate_scores(test_time_df, lstm.score(test_time_df)),
        },
        "unseen_users_split": {
            "rules": evaluate_scores(test_unseen_df, rule_based_score(test_unseen_df)),
            "zscore": evaluate_scores(test_unseen_df, zscore_anomaly_score(test_unseen_df)),
            "isolation_forest": evaluate_scores(test_unseen_df, iforest.score(X_unseen)),
            "autoencoder": evaluate_scores(test_unseen_df, ae.score(X_unseen)),
            "lstm": evaluate_scores(test_unseen_df, lstm.score(test_unseen_df)),
        },
    }

    if train_df["label"].sum() > 0:
        lgbm = LightGBMComparison().fit(X_train, train_df["label"].to_numpy())
        results["time_split"]["lightgbm_comparison"] = evaluate_scores(test_time_df, lgbm.score(X_time))
        results["unseen_users_split"]["lightgbm_comparison"] = evaluate_scores(test_unseen_df, lgbm.score(X_unseen))

    with open(artifacts_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Populate DB with top ranked alerts from Autoencoder on combined test set
    test_all = pl.concat([test_time_df, test_unseen_df])
    X_all = get_feature_matrix(test_all)
    scores_all = ae.score(X_all)
    top_indices = np.argsort(scores_all)[::-1][:top_alerts_to_store]

    init_db()
    db = SessionLocal()
    try:
        db.query(AlertRecord).delete()
        rows_dicts = test_all.to_dicts()
        for idx in top_indices:
            r = rows_dicts[int(idx)]
            x_row = X_all[int(idx)]
            top_feats = explain_autoencoder_row(ae, x_row, top_k=3)
            mitre = map_mitre_techniques(top_feats)
            pseudo = pseudonymise_user(r["user"])
            day_str = str(r["day"])
            summary = build_plain_language_summary(pseudo, r["role"], day_str, r, top_feats)
            baseline_comp = {
                f["feature"]: {
                    "observed": float(r[f["feature"]]),
                    "user_14d_avg": round(float(r[f"user_mean_{f['feature']}"]), 2),
                    "peer_14d_avg": round(float(r[f"peer_mean_{f['feature']}"]), 2),
                }
                for f in top_feats
            }
            timeline = _fetch_user_day_timeline(data_dir, r["user"], day_str)
            db.add(
                AlertRecord(
                    pseudo_user=pseudo,
                    real_user=r["user"],
                    role=r["role"],
                    day=day_str,
                    score=round(float(scores_all[int(idx)]), 4),
                    model_name="Autoencoder",
                    summary=summary,
                    top_features=top_feats,
                    baseline_comparison=baseline_comp,
                    mitre_techniques=mitre,
                    timeline=timeline,
                    status="open",
                )
            )
        db.commit()
    finally:
        db.close()

    return results


if __name__ == "__main__":
    out = run_pipeline()
    print(json.dumps(out, indent=2))
