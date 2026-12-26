from pathlib import Path
from uba.synthetic_cert import generate_synthetic_cert_r42
from uba.data_audit import audit_cert_directory


def test_synthetic_cert_and_audit(tmp_path: Path):
    res = generate_synthetic_cert_r42(tmp_path, n_users=20, n_days=10, seed=1)
    assert res["users"] == 20
    report = audit_cert_directory(tmp_path)
    assert report["ldap_users"] == 20
    assert all(t["exists"] and t["schema_valid"] and t["row_count"] > 0 for t in report["tables"])
