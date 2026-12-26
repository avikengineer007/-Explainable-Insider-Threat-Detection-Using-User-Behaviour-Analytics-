# Explainable Insider Threat Detection Using User Behaviour Analytics

> **Important Notice**: All data used and reported by this system is **synthetic** (CMU SEI CERT Insider Threat Test Dataset r4.2 schema, CC BY 4.0). Alerts are **leads for analyst investigation only**, never proof of wrongdoing, and no automated action is ever taken against users.

## Quick Start

1. **Configure environment** (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
2. **Generate synthetic CERT r4.2 dataset** (or place extracted `r4.2.tar.bz2` in `./data/cert_r4.2`):
   ```bash
   PYTHONPATH=src python -m uba.synthetic_cert
   ```
3. **Run Data Audit & End-to-End Pipeline**:
   ```bash
   PYTHONPATH=src python -m uba.data_audit ./data/cert_r4.2
   PYTHONPATH=src python -m uba.pipeline
   ```
4. **Run Tests**:
   ```bash
   PYTHONPATH=src pytest -v
   ```
5. **Run API & Dashboard (Docker Compose)**:
   ```bash
   docker compose up --build
   ```
   - API: `http://localhost:8000/docs`
   - Dashboard: `http://localhost:8501`
