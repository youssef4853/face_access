import os
import sqlite3
from datetime import datetime

DB_PATH = "logs/access.db"


def init():
    os.makedirs("logs", exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        """CREATE TABLE IF NOT EXISTS access_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            identity TEXT NOT NULL,
            score REAL NOT NULL,
            decision TEXT NOT NULL
        )"""
    )
    con.commit()
    con.close()


def log_attempt(identity, score, granted):
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO access_log (timestamp, identity, score, decision) VALUES (?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), identity, round(float(score), 4),
         "GRANTED" if granted else "DENIED"),
    )
    con.commit()
    con.close()


def show_last(n=20):
    init()
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT timestamp, identity, score, decision FROM access_log ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    con.close()
    print(f"{'timestamp':20s} {'identity':25s} {'score':>7s}  decision")
    for ts, ident, score, dec in rows:
        print(f"{ts:20s} {ident:25s} {score:7.3f}  {dec}")


if __name__ == "__main__":
    show_last()
