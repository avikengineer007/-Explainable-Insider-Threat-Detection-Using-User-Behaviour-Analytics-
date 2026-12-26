"""Phase 2: Chunked DuckDB feature engineering with strictly past-only baselines."""
from __future__ import annotations

from pathlib import Path
import duckdb
import polars as pl


BASE_FEATURE_COLS = [
    "after_hours_logons",
    "total_logons",
    "unusual_pcs",
    "usb_connects",
    "file_copies",
    "external_emails",
    "external_attachments",
    "risky_web_visits",
]


def build_daily_features(data_dir: Path, out_parquet: Path) -> pl.DataFrame:
    """Aggregate raw CERT r4.2 CSVs into daily per-user features using DuckDB.

    All user-history and peer-role baselines use strictly past data (< current day).
    Ground-truth labels are never touched here.
    """
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")

    def p(name: str) -> str:
        return str((data_dir / name).resolve()).replace("\\", "/")

    ldap_glob = str((data_dir / "LDAP" / "*.csv").resolve()).replace("\\", "/")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ldap_users AS
        SELECT DISTINCT user_id AS user, role
        FROM read_csv_auto('{ldap_glob}', header=true, ignore_errors=true);
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE logon_daily AS
        WITH parsed AS (
            SELECT
                user,
                pc,
                strptime(date, '%m/%d/%Y %H:%M:%S') AS ts,
                activity
            FROM read_csv_auto('{p("logon.csv")}', header=true, ignore_errors=true)
            WHERE activity = 'Logon'
        ),
        primary_pc AS (
            SELECT user, MODE(pc) AS home_pc
            FROM parsed
            GROUP BY user
        )
        SELECT
            l.user,
            CAST(l.ts AS DATE) AS day,
            COUNT(*) AS total_logons,
            SUM(CASE WHEN EXTRACT(HOUR FROM l.ts) < 7 OR EXTRACT(HOUR FROM l.ts) >= 19 THEN 1 ELSE 0 END) AS after_hours_logons,
            COUNT(DISTINCT CASE WHEN l.pc != pp.home_pc THEN l.pc END) AS unusual_pcs
        FROM parsed l
        LEFT JOIN primary_pc pp ON l.user = pp.user
        GROUP BY l.user, CAST(l.ts AS DATE);
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE device_daily AS
        SELECT
            user,
            CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE) AS day,
            COUNT(*) AS usb_connects
        FROM read_csv_auto('{p("device.csv")}', header=true, ignore_errors=true)
        WHERE activity = 'Connect'
        GROUP BY user, CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE);
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE file_daily AS
        SELECT
            user,
            CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE) AS day,
            COUNT(*) AS file_copies
        FROM read_csv_auto('{p("file.csv")}', header=true, ignore_errors=true)
        GROUP BY user, CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE);
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE email_daily AS
        SELECT
            "from" AS from_addr,
            user,
            CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE) AS day,
            CASE WHEN lower("to") NOT LIKE '%@dtaa.com%' THEN 1 ELSE 0 END AS is_ext,
            COALESCE(TRY_CAST(attachments AS INTEGER), 0) AS att
        FROM read_csv_auto('{p("email.csv")}', header=true, ignore_errors=true);

        CREATE OR REPLACE TEMP TABLE email_agg AS
        SELECT
            user,
            day,
            SUM(is_ext) AS external_emails,
            SUM(CASE WHEN is_ext = 1 THEN att ELSE 0 END) AS external_attachments
        FROM email_daily
        GROUP BY user, day;
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE http_daily AS
        SELECT
            user,
            CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE) AS day,
            SUM(
                CASE WHEN lower(url) SIMILAR TO '.*(wikileaks|dropbox|jobsearch|competitor|keylogger|mega\\.nz|pastebin).*'
                THEN 1 ELSE 0 END
            ) AS risky_web_visits
        FROM read_csv_auto('{p("http.csv")}', header=true, ignore_errors=true)
        GROUP BY user, CAST(strptime(date, '%m/%d/%Y %H:%M:%S') AS DATE);
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE daily_base AS
        SELECT
            l.user,
            COALESCE(u.role, 'Unknown') AS role,
            l.day,
            l.after_hours_logons,
            l.total_logons,
            l.unusual_pcs,
            COALESCE(d.usb_connects, 0) AS usb_connects,
            COALESCE(f.file_copies, 0) AS file_copies,
            COALESCE(e.external_emails, 0) AS external_emails,
            COALESCE(e.external_attachments, 0) AS external_attachments,
            COALESCE(h.risky_web_visits, 0) AS risky_web_visits
        FROM logon_daily l
        LEFT JOIN ldap_users u ON l.user = u.user
        LEFT JOIN device_daily d ON l.user = d.user AND l.day = d.day
        LEFT JOIN file_daily f ON l.user = f.user AND l.day = f.day
        LEFT JOIN email_agg e ON l.user = e.user AND l.day = e.day
        LEFT JOIN http_daily h ON l.user = h.user AND l.day = h.day;
    """)

    # Strictly past-only rolling user baselines (14 prior days) and peer-role baselines
    user_win_exprs = []
    peer_win_exprs = []
    for col in BASE_FEATURE_COLS:
        user_win_exprs.append(
            f"COALESCE(AVG({col}) OVER (PARTITION BY user ORDER BY day ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING), 0.0) AS user_mean_{col}"
        )
        user_win_exprs.append(
            f"COALESCE(STDDEV_POP({col}) OVER (PARTITION BY user ORDER BY day ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING), 0.0) AS user_std_{col}"
        )
        peer_win_exprs.append(
            f"COALESCE(AVG({col}) OVER (PARTITION BY role ORDER BY day RANGE BETWEEN INTERVAL '14' DAY PRECEDING AND INTERVAL '1' DAY PRECEDING), 0.0) AS peer_mean_{col}"
        )
        peer_win_exprs.append(
            f"COALESCE(STDDEV_POP({col}) OVER (PARTITION BY role ORDER BY day RANGE BETWEEN INTERVAL '14' DAY PRECEDING AND INTERVAL '1' DAY PRECEDING), 0.0) AS peer_std_{col}"
        )

    query = f"""
        SELECT
            user,
            role,
            day,
            {", ".join(BASE_FEATURE_COLS)},
            {", ".join(user_win_exprs)},
            {", ".join(peer_win_exprs)}
        FROM daily_base
        ORDER BY day, user
    """
    df = con.sql(query).pl()
    df.write_parquet(out_parquet)
    return df


if __name__ == "__main__":
    df = build_daily_features(Path("./data/cert_r4.2"), Path("./data/processed/daily_features.parquet"))
    print(f"Built daily_features: shape={df.shape}")
