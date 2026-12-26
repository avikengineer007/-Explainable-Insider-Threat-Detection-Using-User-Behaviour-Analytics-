from pathlib import Path
from uba.synthetic_cert import generate_synthetic_cert_r42
from uba.features import build_daily_features
from uba.evaluation import attach_ground_truth, evaluate_scores
from uba.models import (
    get_feature_matrix,
    split_time_and_unseen_users,
    IsolationForestDetector,
    AutoencoderDetector,
    LSTMSequenceDetector,
    LightGBMComparison,
)


def test_models_time_and_unseen_splits(tmp_path: Path):
    data_dir = tmp_path / "cert"
    generate_synthetic_cert_r42(data_dir, n_users=50, n_days=60, seed=42)
    df = build_daily_features(data_dir, tmp_path / "daily.parquet")
    df_eval = attach_ground_truth(df, data_dir / "answers" / "insiders.csv")

    train_df, test_time_df, test_unseen_df = split_time_and_unseen_users(df_eval)
    X_train = get_feature_matrix(train_df)
    X_time = get_feature_matrix(test_time_df)
    X_unseen = get_feature_matrix(test_unseen_df)

    iforest = IsolationForestDetector().fit(X_train)
    ae = AutoencoderDetector(in_dim=X_train.shape[1], epochs=10).fit(X_train)
    lstm = LSTMSequenceDetector(in_dim=X_train.shape[1], epochs=5).fit(train_df)

    assert len(iforest.score(X_time)) == test_time_df.height
    assert len(ae.score(X_unseen)) == test_unseen_df.height
    assert len(lstm.score(test_time_df)) == test_time_df.height

    if train_df["label"].sum() > 0:
        lgbm = LightGBMComparison().fit(X_train, train_df["label"].to_numpy())
        m = evaluate_scores(test_time_df, lgbm.score(X_time), daily_budget=3)
        assert "pr_auc" in m
