"""Phase 1: Data Audit for CMU SEI CERT r4.2 dataset."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
import duckdb


EXPECTED_TABLES = {
    "logon.csv": ["id", "date", "user", "pc", "activity"],
    "device.csv": ["id", "date", "user", "pc", "activity"],
    "file.csv": ["id", "date", "user", "pc", "filename", "content"],
    "email.csv": ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"],
    "http.csv": ["id", "date", "user", "pc", "url", "content"],
}


@dataclass
class TableAudit:
    filename: str
    exists: bool
    row_count: int
    columns: list[str]
    schema_valid: bool
    min_date: str | None
    max_date: str | None


def audit_cert_directory(data_dir: Path) -> dict:
    """Audit CERT r4.2 CSV files using DuckDB streaming without loading into RAM."""
    con = duckdb.connect(database=":memory:")
    tables: list[dict] = []

    for fname, expected_cols in EXPECTED_TABLES.items():
        fpath = data_dir / fname
        if not fpath.exists():
            tables.append(asdict(TableAudit(fname, False, 0, [], False, None, None)))
            continue

        path_str = str(fpath.resolve()).replace("\\", "/")
        rel = con.sql(f"SELECT * FROM read_csv_auto('{path_str}', header=true, ignore_errors=true)")
        cols = rel.columns
        schema_valid = all(c in cols for c in expected_cols)
        stats = con.sql(
            f"SELECT COUNT(*) AS cnt, MIN(date)::VARCHAR AS min_d, MAX(date)::VARCHAR AS max_d "
            f"FROM read_csv_auto('{path_str}', header=true, ignore_errors=true)"
        ).fetchall()[0]
        tables.append(
            asdict(
                TableAudit(
                    filename=fname,
                    exists=True,
                    row_count=int(stats[0]),
                    columns=cols,
                    schema_valid=schema_valid,
                    min_date=stats[1],
                    max_date=stats[2],
                )
            )
        )

    ldap_files = list((data_dir / "LDAP").glob("*.csv")) if (data_dir / "LDAP").exists() else []
    ldap_count = 0
    if ldap_files:
        ldap_path = str(ldap_files[0].resolve()).replace("\\", "/")
        ldap_count = int(con.sql(f"SELECT COUNT(*) FROM read_csv_auto('{ldap_path}', header=true)").fetchall()[0][0])

    return {
        "data_dir": str(data_dir),
        "dataset_notice": "SYNTHETIC DATA: CMU SEI CERT Insider Threat Test Dataset (r4.2 schema, CC BY 4.0).",
        "tables": tables,
        "ldap_files": len(ldap_files),
        "ldap_users": ldap_count,
    }


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./data/cert_r4.2")
    report = audit_cert_directory(target)
    print(json.dumps(report, indent=2))
