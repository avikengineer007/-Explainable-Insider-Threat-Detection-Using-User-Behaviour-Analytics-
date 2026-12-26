from pathlib import Path
from uba.synthetic_cert import generate_synthetic_cert_r42
from uba.features import build_daily_features
from uba.evaluation import attach_ground_truth, evaluate_scores
from uba.baselines import rule_based_score, zscore_anomaly_score


def test_baselines_and_evaluation(tmp_path: Path):
    data_dir = tmp_path / "cert"
    generate_synthetic_cert_r42(data_dir, n_users=40, n_days=60, seed=42)
    df = build_daily_features(data_dir, tmp_path / "daily.parquet")
    df_eval = attach_ground_truth(df, data_dir / "answers" / "insiders.csv")

    r_scores = rule_based_score(df_eval)
    z_scores = zscore_anomaly_score(df_eval)

    r_metrics = evaluate_scores(df_eval, r_scores, daily_budget=3)
    z_metrics = evaluate_scores(df_eval, z_scores, daily_budget=3)

    assert r_metrics["pr_auc"] > 0.1
    assert z_metrics["pr_auc"] > 0.1
    assert "scenario_1" in r_metrics["recall_per_scenario"]
