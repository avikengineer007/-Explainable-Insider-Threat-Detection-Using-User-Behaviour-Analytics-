"""Generate an exact-schema synthetic CERT r4.2 dataset for fast local testing & CI.

Matches CMU SEI CERT r4.2 schemas:
  logon.csv, device.csv, file.csv, email.csv, http.csv, LDAP/2010-01.csv, answers/insiders.csv
Includes synthetic insider scenarios 1, 2, and 3.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np


ROLES = ["SoftwareEngineer", "Salesman", "ITAdmin", "Accountant", "Manager"]
RISKY_URLS = [
    "http://wikileaks.org/upload",
    "http://dropbox.com/share",
    "http://jobsearch-competitor.com/apply",
    "http://keylogger-download.net/pkg",
]
NORMAL_URLS = [
    "http://intranet.corp.local/home",
    "http://docs.corp.local/wiki",
    "http://news.example.com/tech",
    "http://stackoverflow.com/questions",
]


def generate_synthetic_cert_r42(
    out_dir: Path,
    n_users: int = 120,
    n_days: int = 60,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LDAP").mkdir(parents=True, exist_ok=True)
    (out_dir / "answers").mkdir(parents=True, exist_ok=True)

    start_date = datetime(2010, 1, 4, 8, 0, 0)
    users = []
    for i in range(n_users):
        uid = f"USER{i:04d}"
        role = ROLES[i % len(ROLES)]
        pc = f"PC-{i:04d}"
        users.append({"user_id": uid, "role": role, "pc": pc, "email": f"{uid.lower()}@dtaa.com"})

    # Write LDAP
    with open(out_dir / "LDAP" / "2010-01.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["employee_name", "user_id", "email", "role", "projects", "business_unit", "functional_unit", "department", "team", "supervisor"])
        for u in users:
            w.writerow([u["user_id"], u["user_id"], u["email"], u["role"], "ProjA", "BU1", "FU1", u["role"], "Team1", "SUP0001"])

    # Pick 6 insiders (2 per scenario 1, 2, 3) active in the second half (days 35..55)
    insiders = {
        "USER0005": (1, 36, 42),
        "USER0017": (1, 44, 50),
        "USER0023": (2, 38, 46),
        "USER0041": (2, 48, 55),
        "USER0052": (3, 40, 44),
        "USER0078": (3, 50, 54),
    }

    with open(out_dir / "answers" / "insiders.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "scenario", "details", "user", "start", "end"])
        for uid, (scen, d_start, d_end) in insiders.items():
            s_dt = (start_date + timedelta(days=d_start)).strftime("%m/%d/%Y %H:%M:%S")
            e_dt = (start_date + timedelta(days=d_end, hours=23)).strftime("%m/%d/%Y %H:%M:%S")
            w.writerow(["r4.2", scen, f"synthetic_scen_{scen}", uid, s_dt, e_dt])

    f_logon = open(out_dir / "logon.csv", "w", newline="", encoding="utf-8")
    f_device = open(out_dir / "device.csv", "w", newline="", encoding="utf-8")
    f_file = open(out_dir / "file.csv", "w", newline="", encoding="utf-8")
    f_email = open(out_dir / "email.csv", "w", newline="", encoding="utf-8")
    f_http = open(out_dir / "http.csv", "w", newline="", encoding="utf-8")

    w_logon = csv.writer(f_logon)
    w_device = csv.writer(f_device)
    w_file = csv.writer(f_file)
    w_email = csv.writer(f_email)
    w_http = csv.writer(f_http)

    w_logon.writerow(["id", "date", "user", "pc", "activity"])
    w_device.writerow(["id", "date", "user", "pc", "activity"])
    w_file.writerow(["id", "date", "user", "pc", "filename", "content"])
    w_email.writerow(["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"])
    w_http.writerow(["id", "date", "user", "pc", "url", "content"])

    eid = 0
    for day in range(n_days):
        cur_day = start_date + timedelta(days=day)
        for u in users:
            uid, pc, email = u["user_id"], u["pc"], u["email"]
            is_insider_day = False
            scen = 0
            if uid in insiders:
                sc, ds, de = insiders[uid]
                if ds <= day <= de:
                    is_insider_day = True
                    scen = sc

            # Normal logon (8-10 AM)
            h = int(rng.integers(8, 10))
            dt_str = cur_day.replace(hour=h, minute=int(rng.integers(0, 59))).strftime("%m/%d/%Y %H:%M:%S")
            eid += 1
            w_logon.writerow([f"L{eid}", dt_str, uid, pc, "Logon"])

            # Normal web & email
            for _ in range(int(rng.integers(2, 6))):
                eid += 1
                url = NORMAL_URLS[int(rng.integers(0, len(NORMAL_URLS)))]
                w_http.writerow([f"H{eid}", dt_str, uid, pc, url, "normal browsing"])

            for _ in range(int(rng.integers(1, 4))):
                eid += 1
                w_email.writerow([f"E{eid}", dt_str, uid, pc, "colleague@dtaa.com", "", "", email, 1024, 0, "work update"])

            # Occasional normal USB/file
            if rng.random() < 0.1:
                eid += 1
                w_device.writerow([f"D{eid}", dt_str, uid, pc, "Connect"])
                eid += 1
                w_file.writerow([f"F{eid}", dt_str, uid, pc, "report.docx", "quarterly report"])

            # Insider anomalies
            if is_insider_day:
                after_dt = cur_day.replace(hour=int(rng.integers(21, 23)), minute=int(rng.integers(0, 59))).strftime("%m/%d/%Y %H:%M:%S")
                if scen == 1:
                    # After-hours logon + USB + wikileaks upload
                    eid += 1
                    w_logon.writerow([f"L{eid}", after_dt, uid, pc, "Logon"])
                    for _ in range(4):
                        eid += 1
                        w_device.writerow([f"D{eid}", after_dt, uid, pc, "Connect"])
                        eid += 1
                        w_file.writerow([f"F{eid}", after_dt, uid, pc, "secret_data.zip", "confidential"])
                    eid += 1
                    w_http.writerow([f"H{eid}", after_dt, uid, pc, RISKY_URLS[0], "upload"])
                elif scen == 2:
                    # Job search + high USB + external email
                    for _ in range(5):
                        eid += 1
                        w_http.writerow([f"H{eid}", dt_str, uid, pc, RISKY_URLS[2], "job application"])
                        eid += 1
                        w_device.writerow([f"D{eid}", dt_str, uid, pc, "Connect"])
                    eid += 1
                    w_email.writerow([f"E{eid}", dt_str, uid, pc, "recruiter@competitor.com", "", "", email, 500000, 3, "resume and portfolio"])
                elif scen == 3:
                    # Unusual PC + keylogger + mass external email
                    other_pc = "PC-0001" if pc != "PC-0001" else "PC-0002"
                    eid += 1
                    w_logon.writerow([f"L{eid}", after_dt, uid, other_pc, "Logon"])
                    eid += 1
                    w_http.writerow([f"H{eid}", after_dt, uid, pc, RISKY_URLS[3], "keylogger"])
                    eid += 1
                    w_device.writerow([f"D{eid}", after_dt, uid, other_pc, "Connect"])
                    for _ in range(3):
                        eid += 1
                        w_email.writerow([f"E{eid}", after_dt, uid, other_pc, "all@external-news.com", "", "", email, 20000, 1, "urgent notice"])

    for fh in (f_logon, f_device, f_file, f_email, f_http):
        fh.close()

    return {"users": n_users, "days": n_days, "insiders": len(insiders), "out_dir": str(out_dir)}


if __name__ == "__main__":
    res = generate_synthetic_cert_r42(Path("./data/cert_r4.2"))
    print(res)
