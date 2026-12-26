import numpy as np
from uba.models import AutoencoderDetector
from uba.explainability import (
    explain_autoencoder_row,
    verify_perturbation_lowers_score,
    map_mitre_techniques,
    build_plain_language_summary,
)


def test_explainability_and_perturbation():
    rng = np.random.default_rng(42)
    X_normal = rng.normal(loc=0.5, scale=0.2, size=(100, 8)).astype(np.float32)
    ae = AutoencoderDetector(in_dim=8, epochs=25, seed=42).fit(X_normal)

    x_anom = X_normal[0].copy()
    x_anom[0] = 8.0  # after_hours_logons spike
    x_anom[3] = 9.0  # usb_connects spike

    top = explain_autoencoder_row(ae, x_anom, top_k=2)
    top_names = [t["feature"] for t in top]
    assert "after_hours_logons" in top_names or "usb_connects" in top_names

    lowered = verify_perturbation_lowers_score(ae.score, x_anom, X_normal.mean(axis=0), top_names)
    assert lowered is True

    mitre = map_mitre_techniques(top)
    assert len(mitre) >= 1

    summary = build_plain_language_summary(
        "USR-AB12CD34",
        "ITAdmin",
        "2010-02-15",
        {"after_hours_logons": 8, "usb_connects": 9, "user_mean_after_hours_logons": 0.2, "peer_mean_after_hours_logons": 0.3},
        top,
    )
    assert "lead for analyst review" in summary
