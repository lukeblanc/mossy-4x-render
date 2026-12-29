"""Private aggregate paper comparison. No orders, position changes or learner feedback."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from bisect import bisect_right
from contextlib import closing
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from src.account_reconciliation import number, timestamp, time_key
from src.macro_calendar import FRESH, WINDOW, _log

PAIRS = {"AUD_USD": "AU", "GBP_USD": "GB"}
ET = ZoneInfo("America/New_York")


def _near(events, country, at):
    return any(c in ("US", country) and abs(at - t) <= WINDOW for t, c, _ in events)


def _covered(snapshot, country, at):
    # No inference of a quiet period from a failed or empty schedule. A listed
    # event is positive evidence even if a different source was unavailable.
    required = {"us_fomc", "au_rba", "au_cpi", "au_jobs"} if country == "AU" else {
        "us_fomc", "gb_boe", "gb_cpi", "gb_jobs"}
    for edge in (at - WINDOW, at + WINDOW):
        month = edge.astimezone(ET).strftime("%Y%m")
        required.update(("us_fed_" + month, "us_nyfed_" + month))
    sources = snapshot["sources"]
    return all(type(sources.get(k)) is int and sources[k] > 0 for k in required)


def _stats(values):
    total = sum(values, Decimal(0))
    return {"trades": len(values), "wins": sum(x > 0 for x in values),
            "losses": sum(x < 0 for x in values), "net_aud": str(total)}


def compare(db, trades, as_of):
    """Compare only actual, matched MINI_RUN closes. No simulated replacements."""
    versions = []
    for stamp, raw in db.execute("SELECT observed_utc,snapshot FROM calendars ORDER BY observed_utc"):
        observed = timestamp(stamp)
        if observed > as_of:
            continue
        snap = json.loads(raw)
        snap["events"] = [(timestamp(t), c, label) for t, c, label in snap["events"]]
        versions.append((observed, snap))
    if not versions or as_of - versions[-1][0] > FRESH or not versions[-1][1]["events"]:
        raise ValueError("calendar-unavailable")
    stamps = [v[0] for v in versions]
    results = {}
    seen = set()
    buckets = {p: {"near": [], "outside": [], "unknown": [], "retrospective": []} for p in PAIRS}
    for trade in trades:
        pair = trade["instrument"]
        ctx = trade.get("journal_context") or {}
        if (pair not in PAIRS or ctx.get("run_tag") != "MINI_RUN"
                or not trade.get("close_timestamp_utc")):
            continue
        entry = timestamp(trade["entry_timestamp_utc"])
        if entry < as_of - timedelta(days=90):
            continue
        if trade["trade_id"] in seen or not entry <= timestamp(trade["close_timestamp_utc"]) <= as_of:
            raise ValueError("invalid-ledger-row")
        seen.add(trade["trade_id"])
        net = number(trade["closed_net_pl"])
        if net != (number(trade["gross_pl"]) + number(trade["financing"])
                   - number(trade["commission"]) - number(trade["guaranteed_fee"])):
            raise ValueError("cost-mismatch")
        country = PAIRS[pair]
        groups = buckets[pair]
        # Backfill can identify historical overlaps, never advance knowledge.
        if entry < stamps[0] and _near(versions[-1][1]["events"], country, entry):
            groups["retrospective"].append(net)
        flags = ctx.get("gating_flags")
        sent = flags.get("submitted_at_utc") if isinstance(flags, dict) else None
        try:
            at = timestamp(sent)
            if not 0 <= time_key(trade["entry_timestamp_utc"]) - time_key(sent) <= 30:
                raise ValueError("submission-time")
        except ValueError:
            groups["unknown"].append(net)
            continue
        # Use the schedule on file before the start of this entry's +/-30m window.
        # A disappearing listing just after release must not erase the event.
        index = bisect_right(stamps, at - WINDOW) - 1
        bucket = "unknown"
        if index >= 0 and at - stamps[index] <= FRESH:
            snap = versions[index][1]
            if _near(snap["events"], country, at):
                bucket = "near"
            elif snap["events"] and _covered(snap, country, at):
                bucket = "outside"
        groups[bucket].append(net)
    for pair, groups in buckets.items():
        skipped = groups["near"]
        retained = groups["outside"] + groups["unknown"]
        results[pair] = {
            "actual": _stats(retained + skipped), "near": _stats(skipped),
            "no_listed_match": _stats(groups["outside"]), "unknown": len(groups["unknown"]),
            "paper_net_if_skipped_aud": str(sum(retained, Decimal(0))),
            "loss_avoided_aud": str(-sum((x for x in skipped if x < 0), Decimal(0))),
            "missed_wins_aud": str(sum((x for x in skipped if x > 0), Decimal(0))),
            "backfill_matches_only": _stats(groups["retrospective"]),
        }
    return results


def publish_if_ready(calendar_db, data_dir, now, previous):
    """Never use unverified, stale, mismatched or failed broker history."""
    try:
        account = os.getenv("OANDA_ACCOUNT_ID") or os.getenv("ACCOUNT_ID")
        if not account or os.getenv("MODE") != "demo" or os.getenv("OANDA_ENV") != "practice":
            return None
        key = hashlib.sha256(account.encode()).hexdigest()[:16]
        root = Path(data_dir) / "memory" / "oanda-practice" / key / "enriched"
        status = json.loads((root / "status.json").read_text())
        stamp = status["last_success_utc"]
        if status.get("status") != "VERIFIED" or not 0 <= (now-timestamp(stamp)).total_seconds() <= 4500:
            raise ValueError("history-unavailable")
        if stamp == previous:
            return previous
        uri = (root / "history.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            db.execute("BEGIN")
            review = json.loads(db.execute("SELECT value FROM state WHERE key='review'").fetchone()[0])
            if (review["ledger_status"] != "VERIFIED" or review["currency"] != "AUD"
                    or review["account_fingerprint"] != key or review["generated_at_utc"] != stamp
                    or review["last_transaction_id"] != status["last_transaction_id"]):
                raise ValueError("snapshot-mismatch")
            rows = [json.loads(row[0]) for row in db.execute("SELECT record_json FROM trade_review")]
        matched = sum(row.get("journal_context") is not None for row in rows)
        if (len(rows) != review["closed"]["trades"] + review["open_trade_count"]
                or matched != review["journal_context_matches"] or (rows and not matched)):
            raise ValueError("incomplete-history")
        # The ledger may predate the first calendar by up to an hour. Each
        # simulated choice still requires a snapshot strictly before submission.
        comparison = compare(calendar_db, rows, now)
        _log("-REPLAY", {"status": "DESCRIPTIVE_ONLY", "ledger_utc": stamp, "days": 90,
                         "journal_matched": matched, "ledger_rows": len(rows),
                         "promotion_allowed": False, "pairs": comparison})
        return stamp
    except Exception:
        _log("-REPLAY", {"status": "UNAVAILABLE", "promotion_allowed": False})
        return None
