"""Phase 6: Streamlit Analyst Dashboard."""
from __future__ import annotations

import os
import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Explainable Insider Threat UBA", layout="wide")
st.title("Explainable Insider Threat Detection (UBA)")
st.warning(
    "SYNTHETIC DATA (CMU SEI CERT r4.2 schema). "
    "All alerts are leads for analyst investigation only — never proof of wrongdoing or automated action."
)

# Sidebar auth
st.sidebar.header("Analyst Session")
username = st.sidebar.text_input("Username", value="analyst_1")
role = st.sidebar.selectbox("Role", ["analyst", "lead_investigator", "admin"])

if st.sidebar.button("Sign In / Refresh Token") or "token" not in st.session_state:
    try:
        resp = httpx.post(f"{API_URL}/auth/token", json={"username": username, "role": role}, timeout=5.0)
        if resp.status_code == 200:
            st.session_state["token"] = resp.json()["access_token"]
            st.session_state["role"] = role
    except Exception as exc:
        st.sidebar.error(f"API unavailable: {exc}")

headers = {"Authorization": f"Bearer {st.session_state.get('token', '')}"}

tab_queue, tab_metrics, tab_audit = st.tabs(["Ranked Alert Queue", "Model Evaluation", "Audit Log (RBAC)"])

with tab_queue:
    try:
        alerts = httpx.get(f"{API_URL}/alerts?limit=25", headers=headers, timeout=5.0).json()
        if isinstance(alerts, list) and alerts:
            selected_id = st.selectbox(
                "Select Alert",
                options=[a["id"] for a in alerts],
                format_func=lambda aid: next(
                    f"#{a['id']} | {a['pseudo_user']} ({a['role']}) | {a['day']} | Score: {a['score']} | [{a['status']}]"
                    for a in alerts if a["id"] == aid
                ),
            )
            detail = httpx.get(f"{API_URL}/alerts/{selected_id}", headers=headers, timeout=5.0).json()
            st.subheader(f"Alert #{detail['id']} — {detail['pseudo_user']} ({detail['role']})")
            st.info(detail["summary"])

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Top Contributing Behaviours**")
                st.json(detail["top_features"])
                st.markdown("**MITRE ATT&CK Mapping**")
                st.json(detail["mitre_techniques"])
            with col2:
                st.markdown("**User Baseline vs. Peer-Role Comparison**")
                st.json(detail["baseline_comparison"])

            st.markdown("**Event Timeline**")
            st.dataframe(detail["timeline"], use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                verdict = st.radio("Analyst Verdict", ["true_alarm", "false_alarm"], horizontal=True)
                notes = st.text_input("Investigation Notes")
                if st.button("Submit Feedback"):
                    r = httpx.post(
                        f"{API_URL}/alerts/{selected_id}/feedback",
                        headers=headers,
                        json={"verdict": verdict, "notes": notes},
                        timeout=5.0,
                    )
                    st.success(r.json())
            with c2:
                if st.button("Unmask Real User ID (Lead/Admin Only)"):
                    r = httpx.post(f"{API_URL}/alerts/{selected_id}/unmask", headers=headers, timeout=5.0)
                    if r.status_code == 200:
                        st.warning(f"Unmasked: {r.json()['real_user']}")
                    else:
                        st.error(r.json().get("detail", "Forbidden"))
        else:
            st.info("No alerts found. Run the pipeline first.")
    except Exception as exc:
        st.error(f"Failed to load alerts: {exc}")

with tab_metrics:
    try:
        m = httpx.get(f"{API_URL}/metrics", headers=headers, timeout=5.0).json()
        st.json(m)
    except Exception as exc:
        st.error(f"Failed to load metrics: {exc}")

with tab_audit:
    try:
        r = httpx.get(f"{API_URL}/audit-logs", headers=headers, timeout=5.0)
        if r.status_code == 200:
            st.dataframe(r.json(), use_container_width=True)
        else:
            st.warning("Audit log requires lead_investigator or admin role.")
    except Exception as exc:
        st.error(f"Failed to load audit logs: {exc}")
