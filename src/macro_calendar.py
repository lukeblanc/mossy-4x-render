"""Optional ALGO research. Fixed public GETs, private snapshots, no execution path."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from src import macro_au, macro_gb, macro_us, macro_notices

UTC = timezone.utc
PERTH = ZoneInfo("Australia/Perth")
CALENDARS = (macro_au, macro_gb, macro_us)
HOSTS = {"www.rba.gov.au", "www.abs.gov.au", "www.ons.gov.uk", "www.bankofengland.co.uk",
         "www.federalreserve.gov", "www.newyorkfed.org"}
CODES = {"CPI", "JOBS", "RATE_DECISION", "MINUTES"}
NOTICE_CODES = {"RATE_RELEASE", "MINUTES_RELEASE", "BANK_NOTICE"}
WINDOW = timedelta(minutes=30)
FRESH = timedelta(hours=7)
MAX_BYTES = 2 * 1024 * 1024


def _download(client, url):
    address = httpx.URL(url)
    if address.scheme != "https" or address.host not in HOSTS or address.userinfo or address.port:
        raise ValueError("invalid-source")
    data = bytearray()
    started = time.monotonic()
    with client.stream("GET", address, follow_redirects=False) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            if len(data) + len(chunk) > MAX_BYTES or time.monotonic() - started > 12:
                raise ValueError("response-budget")
            data.extend(chunk)
    return bytes(data)


def collect(adapters, now, *, transport=None):
    """Never send account context, cookies from a prior site or a broker header."""
    events, health = set(), {}
    for adapter in adapters:
        for key, url in adapter.sources(now).items():
            try:
                with httpx.Client(timeout=5, trust_env=False, transport=transport,
                                  headers={"User-Agent": "Mossy4X-Calendar/1.0",
                                           "Accept-Encoding": "identity"}) as client:
                    body = _download(client, url)
                codes = NOTICE_CODES if adapter is macro_notices else CODES
                rows = set()
                for stamp, label in adapter.parse(key, body, now):
                    if label not in codes or stamp.utcoffset() is None:
                        raise ValueError("bad-release")
                    if now - timedelta(days=120) <= stamp <= now + timedelta(days=400):
                        rows.add((stamp.astimezone(UTC).isoformat(), key[:2].upper(), label))
                if len(rows) > 512:
                    raise ValueError("source-budget")
                events.update(rows)
                health[key] = len(rows) if rows else "NO_DATES"
                if key.startswith("us_nyfed_") and rows and {r[2] for r in rows} != {"CPI", "JOBS"}:
                    health[key] = "PARTIAL_DATES"
            except httpx.HTTPStatusError as exc:
                health[key] = "HTTP_" + str(exc.response.status_code)
            except httpx.HTTPError:
                health[key] = "UNAVAILABLE"
            except Exception:
                health[key] = "INVALID"
    return {"sources": health, "events": sorted(events)}


def save_calendar(db, snapshot, observed):
    # This instant is AFTER response parsing. Earlier entries cannot see a later
    # schedule, even if a release was postponed or the last pull failed.
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS calendars "
                   "(observed_utc TEXT PRIMARY KEY, snapshot TEXT NOT NULL)")
        db.execute("INSERT INTO calendars VALUES (?, ?)",
                   (observed.isoformat(), json.dumps(snapshot)))
        db.execute("DELETE FROM calendars WHERE observed_utc < ?",
                   ((observed - timedelta(days=100)).isoformat(),))


def describe(snapshot, now, *, notices=False):
    rows = []
    for stamp, country, label in snapshot["events"]:
        event = datetime.fromisoformat(stamp)
        if notices and not now - timedelta(hours=24) <= event <= now:
            continue
        if not notices and event < now - WINDOW:
            continue
        rows.append({"country": country, "type": label,
                     "perth": event.astimezone(PERTH).isoformat(), "utc": stamp})
    if notices:
        return {"notice_sources": snapshot["sources"], "published_24h": rows[-8:]}
    upcoming = [e for e in rows if datetime.fromisoformat(e["utc"]) > now]
    active = [e for e in rows if datetime.fromisoformat(e["utc"]) <= now + WINDOW]
    available = all(type(count) is int and count > 0 for count in snapshot["sources"].values())
    status = "SOURCES_RESPONDING" if available else "PARTIAL"
    return {"calendar_status": status if snapshot["events"] else "UNAVAILABLE",
            "calendar_sources": snapshot["sources"], "window_minutes_each_side": 30,
            "near_release": active, "next": upcoming[:4]}


def _log(label, fields):
    print(f"[ALGO-MACRO{label}] " + json.dumps(
        dict(fields, paper_only=True, execution_enabled=False), sort_keys=True, allow_nan=False
    ), flush=True)


def monitor(data_dir):
    """Independent, serial work on one daemon. No trading-loop sleeps or callbacks."""
    from src.macro_replay import publish_if_ready
    root = Path(data_dir) / "memory" / "research" / "macro"
    due_calendar = due_notices = 0
    last_ledger = None
    calendar = notices = None
    while os.getenv("MODE") == "demo" and os.getenv("OANDA_ENV") == "practice":
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            with closing(sqlite3.connect(root / "calendar.sqlite", timeout=1)) as db:
                if calendar is None or time.monotonic() >= due_calendar:
                    calendar = collect(CALENDARS, datetime.now(UTC))
                    observed = datetime.now(UTC)
                    save_calendar(db, calendar, observed)
                    due_calendar = time.monotonic() + 6 * 3600
                    last_ledger = None
                if notices is None or time.monotonic() >= due_notices:
                    notices = collect((macro_notices,), datetime.now(UTC))
                    notice_time = datetime.now(UTC)
                    due_notices = time.monotonic() + 30 * 60
                now = datetime.now(UTC)
                # Schedules and already-published notices stay separate.
                _log("", {"observed_utc": observed.isoformat(),
                          "notices_observed_utc": notice_time.isoformat(), **describe(calendar, now),
                          **describe(notices, now, notices=True)})
                last_ledger = publish_if_ready(db, data_dir, now, last_ledger)
        except Exception:
            _log("", {"status": "UNAVAILABLE"})
        threading.Event().wait(300)
