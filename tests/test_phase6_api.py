from fastapi.testclient import TestClient
from uba.api import app
from uba.db import init_db, SessionLocal, AlertRecord


def test_api_rbac_and_feedback():
    init_db()
    db = SessionLocal()
    db.query(AlertRecord).delete()
    db.add(
        AlertRecord(
            pseudo_user="USR-TEST0001",
            real_user="USER0005",
            role="ITAdmin",
            day="2010-02-10",
            score=4.5,
            model_name="Autoencoder",
            summary="Test lead",
            top_features=[{"feature": "usb_connects", "contribution": 3.2}],
            baseline_comparison={"usb_connects": {"observed": 4, "user_14d_avg": 0.1, "peer_14d_avg": 0.2}},
            mitre_techniques=[{"technique_id": "T1052.001", "name": "Exfiltration over USB"}],
            timeline=[{"source": "device", "timestamp": "02/10/2010 22:00:00", "pc": "PC-0005", "detail": "Connect"}],
            status="open",
        )
    )
    db.commit()
    alert_id = db.query(AlertRecord).first().id
    db.close()

    client = TestClient(app)
    t_analyst = client.post("/auth/token", json={"username": "a1", "role": "analyst"}).json()["access_token"]
    t_lead = client.post("/auth/token", json={"username": "l1", "role": "lead_investigator"}).json()["access_token"]

    # Analyst can list alerts and submit feedback, but CANNOT unmask
    r_list = client.get("/alerts", headers={"Authorization": f"Bearer {t_analyst}"})
    assert r_list.status_code == 200
    assert r_list.json()[0]["pseudo_user"] == "USR-TEST0001"

    r_unmask_denied = client.post(f"/alerts/{alert_id}/unmask", headers={"Authorization": f"Bearer {t_analyst}"})
    assert r_unmask_denied.status_code == 403

    r_fb = client.post(
        f"/alerts/{alert_id}/feedback",
        headers={"Authorization": f"Bearer {t_analyst}"},
        json={"verdict": "true_alarm", "notes": "Confirmed USB spike"},
    )
    assert r_fb.status_code == 200

    # Lead investigator CAN unmask and view audit logs
    r_unmask_ok = client.post(f"/alerts/{alert_id}/unmask", headers={"Authorization": f"Bearer {t_lead}"})
    assert r_unmask_ok.status_code == 200
    assert r_unmask_ok.json()["real_user"] == "USER0005"

    r_audit = client.get("/audit-logs", headers={"Authorization": f"Bearer {t_lead}"})
    assert r_audit.status_code == 200
    assert len(r_audit.json()) >= 2
