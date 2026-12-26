from pathlib import Path
from uba.synthetic_cert import generate_synthetic_cert_r42
from uba.features import build_daily_features, BASE_FEATURE_COLS


def test_build_daily_features_past_only(tmp_path: Path):
    data_dir = tmp_path / "cert"
    generate_synthetic_cert_r42(data_dir, n_users=15, n_days=10, seed=7)
    out_pq = tmp_path / "daily.parquet"
    df = build_daily_features(data_dir, out_pq)
    assert out_pq.exists()
    assert df.height > 0
    for col in BASE_FEATURE_COLS:
        assert col in df.columns
        assert f"user_mean_{col}" in df.columns
        assert f"peer_mean_{col}" in df.columns
    # First day must have 0.0 user_mean (no future leakage)
    first_day = df["day"].min()
    first_rows = df.filter(df["day"] == first_day)
    assert (first_rows["user_mean_usb_connects"] == 0.0).all()
