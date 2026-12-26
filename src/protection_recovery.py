"""Explicit, incident-bound demo halt recovery before any worker threads start.

No broker writes, journal repairs, risk resets, or automatic clean-poll recovery.
An operator request expires and matches the persisted incident's modification
time. Archiving that exact marker makes the request unusable for future halts.
"""
from __future__ import annotations

import json
import hashlib
import os
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from app.broker import PRACTICE
from app.config import settings
from app.trade_transactions import read_full_close
from src.account_reconciliation import number, time_key, timestamp
from src.cash_risk import configured_cash_risk_limit

REASON = "protective-stop-audit-unavailable"


class RecoveryBlocked(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise RecoveryBlocked(reason)


def _id(value):
    text = str(value)
    require(text.isascii() and text.isdigit() and int(text) > 0, "invalid-request-id")
    return text


def _get(client, account, suffix):
    response = client.get(f"/v3/accounts/{account}/{suffix}")
    require(response.status_code == 200, "broker-read-unavailable")
    payload = response.json()
    require(isinstance(payload, dict), "invalid-broker-response")
    return payload


def _flat(client, account):
    payload = _get(client, account, "summary")
    summary = payload.get("account", {})
    require(isinstance(summary, dict) and summary.get("id") == account
            and summary.get("currency") == "AUD", "account-unverified")
    require(all(type(summary.get(k)) is int and summary[k] == 0 for k in
                ("openTradeCount", "openPositionCount", "pendingOrderCount")), "account-not-flat")
    cursor = _id(payload.get("lastTransactionID"))
    require(str(summary.get("lastTransactionID", cursor)) == cursor, "cursor-conflict")
    for suffix, key in (("openTrades", "trades"), ("openPositions", "positions"),
                        ("pendingOrders", "orders")):
        detail = _get(client, account, suffix)
        require(detail.get(key) == [] and str(detail.get("lastTransactionID")) == cursor,
                "exposure-or-cursor-changed")
    return cursor


def _verify_delayed_close(client, account, marker_ns, cursor, closed, order, now):
    """A late closure needs positive evidence of the original stop through the fill."""
    closing = closed["_close_evidence"]["closing"]
    fill_id = _id(closing["id"])
    stop_id = _id(order["id"])
    require(int(closed["id"]) < int(stop_id) < int(fill_id)
            and len(closing["tradesClosed"]) == 1
            and not closing.get("tradeOpened") and not closing.get("tradeReduced"),
            "delayed-fill-mismatch")
    marker_time = Decimal(marker_ns) / 1_000_000_000
    end = time_key(closing["time"])
    require(time_key(closed["openTime"]) <= time_key(order["createTime"]) <= marker_time
            and 120 < end - marker_time <= 96 * 3600 and end <= time_key(now.isoformat()),
            "delayed-timeline-mismatch")
    require(not order.get("replacesOrderID") and not order.get("replacedByOrderID"),
            "delayed-stop-replaced")
    if order["state"] == "FILLED":
        require(_id(order.get("fillingTransactionID")) == fill_id
                and _id(closing.get("orderID")) == stop_id
                and closing.get("reason") == order["type"] + "_ORDER"
                and time_key(order["filledTime"]) == end
                and not order.get("cancellingTransactionID") and not order.get("cancelledTime"),
                "delayed-stop-fill-mismatch")
        return
    cancel_id = _id(order.get("cancellingTransactionID"))
    require(int(fill_id) < int(cancel_id) <= int(cursor)
            and _id(closing.get("orderID")) != stop_id
            and not order.get("fillingTransactionID") and not order.get("filledTime")
            and time_key(order["cancelledTime"]) == end, "delayed-stop-cancel-mismatch")
    payload = _get(client, account, f"transactions/{cancel_id}")
    cancel = payload.get("transaction", {})
    require(str(payload.get("lastTransactionID")) == cursor
            and cancel.get("accountID") == account and _id(cancel.get("id")) == cancel_id
            and cancel.get("type") == "ORDER_CANCEL" and _id(cancel.get("orderID")) == stop_id
            and cancel.get("reason") == "LINKED_TRADE_CLOSED"
            and _id(cancel.get("batchID")) == _id(closing.get("batchID"))
            and time_key(cancel["time"]) == end, "delayed-stop-cancellation-unverified")


def _check_incident(broker, journal_path, raw_request, now, *, review_only):
    """Shared read-only verification. Only the recovery caller can archive a marker."""
    request = json.loads(raw_request)
    require(isinstance(request, dict), "invalid-request")
    require(("marker_mtime_ns" in request) == review_only, "wrong-request-mode")
    trade_id, stop_id = _id(request.get("trade_id")), _id(request.get("stop_order_id"))
    incident = timestamp(request.get("incident_at_utc"))
    expiry = timestamp(request.get("expires_at_utc"))
    require(incident < now < expiry and (expiry - now).total_seconds() <= 3600,
            "request-expired-or-invalid")
    require(broker.mode == "demo" and settings.OANDA_ENV == "practice"
            and broker.base_url == PRACTICE, "demo-practice-required")
    require(0 < configured_cash_risk_limit() <= .20
            and 0 < number(os.getenv("HARD_MAX_LOSS_CCY")) <= Decimal(".20"),
            "approved-cash-limits-required")
    require(os.getenv("MAX_CONCURRENT_POSITIONS") == "1"
            and os.getenv("MAX_OPEN_TRADES") == "1", "single-position-required")
    marker = broker._entry_halt_path
    require(not marker.is_symlink(), "invalid-halt-marker")
    original = marker.read_bytes()
    stat = marker.stat()
    require(original.decode().strip() == REASON and broker.entry_halt_reason == REASON,
            "different-halt-reason")
    require(abs(stat.st_mtime - incident.timestamp()) <= 10, "different-halt-incident")
    if review_only:
        require(request["marker_mtime_ns"] == str(stat.st_mtime_ns)
                and "reviewed_delayed_close" not in request, "review-incident-mismatch")
    archive = marker.with_name(f"broker_entry_halt.recovered-{stat.st_mtime_ns}.txt")
    request_key = hashlib.sha256(f"{trade_id}:{stop_id}:{incident.isoformat()}".encode()).hexdigest()[:24]
    receipt = marker.with_name(f"broker_entry_halt.recovery-{request_key}.json")
    require(not archive.exists() and not receipt.exists(), "request-already-consumed")

    with broker._client() as client:
        before = _flat(client, broker.account)
        closed = read_full_close(client, broker.account, trade_id, expected_cursor=before)
        require(isinstance(closed, dict) and closed.get("state") == "CLOSED",
                "exact-close-unverified")
        evidence = closed["_close_evidence"]
        closing_id = _id(evidence["closing"]["id"])
        require(int(closing_id) <= int(before), "close-cursor-conflict")
        delayed = review_only or "reviewed_delayed_close" in request
        if not delayed:
            require(abs((timestamp(closed["closeTime"]) - incident).total_seconds()) <= 120,
                    "close-does-not-match-incident")
        order_detail = _get(client, broker.account, f"orders/{stop_id}")
        order = order_detail.get("order")
        require(isinstance(order, dict) and str(order.get("id")) == stop_id
                and str(order.get("tradeID")) == trade_id
                and order.get("type") in {"STOP_LOSS", "GUARANTEED_STOP_LOSS"}
                and order.get("state") in {"CANCELLED", "FILLED"}, "historical-stop-unverified")
        require(number(order.get("price")) > 0, "invalid-stop-price")
        if delayed:
            require(str(order_detail.get("lastTransactionID")) == before, "stop-cursor-conflict")
            if not review_only:
                review = request["reviewed_delayed_close"]
                require(isinstance(review, dict) and review.get("marker_mtime_ns") == str(stat.st_mtime_ns)
                        and review.get("account_cursor") == before, "delayed-incident-mismatch")
                require(review.get("closing_transaction_id") == closing_id
                        and review.get("close_time_utc") == closed["closeTime"], "delayed-fill-mismatch")
            _verify_delayed_close(client, broker.account, stat.st_mtime_ns, before, closed, order, now)
        # Read-only DB connection: recovery cannot manufacture reconciliation.
        with sqlite3.connect(Path(journal_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
            rows = db.execute("SELECT instrument, units, entry_price, stop_loss_price, "
                             "exit_timestamp_utc, exit_price, realized_pnl_ccy, broker_confirmed, side "
                             "FROM trades WHERE trade_id=? LIMIT 2", (trade_id,)).fetchall()
        require(len(rows) == 1, "journal-close-unverified")
        row = rows[0]
        require(row[0] == closed["instrument"] and row[7] == 1,
                "journal-close-unverified")
        require(row[8] == ("BUY" if number(closed["initialUnits"]) > 0 else "SELL"),
                "journal-direction-mismatch")
        require(number(row[1]) == abs(number(closed["initialUnits"])), "journal-units-mismatch")
        for actual, expected in ((row[2], closed["price"]), (row[3], order["price"])):
            require(abs(number(actual) - number(expected)) <= Decimal("0.000000001"),
                    "journal-detail-mismatch")
        # The normal profit guard records a confirmed close with no exit
        # price; exact transaction evidence supplies it without rewriting DB.
        if row[5] is not None:
            require(abs(number(row[5]) - number(closed["averageClosePrice"])) <= Decimal("0.000000001"),
                    "journal-exit-price-mismatch")
        require(abs(number(row[6]) - number(closed["realizedPL"])) <= Decimal(".01")
                and abs((timestamp(row[4]) - timestamp(closed["closeTime"])).total_seconds()) <= 5,
                "journal-close-mismatch")
        require(_flat(client, broker.account) == before, "account-changed-during-recovery")

    require((marker.stat().st_ino, marker.stat().st_mtime_ns, marker.read_bytes())
            == (stat.st_ino, stat.st_mtime_ns, original), "halt-changed-during-recovery")
    result = {"status": "verified", "trade_id": trade_id, "stop_order_id": stop_id,
              "closing_transaction_id": closing_id, "last_transaction_id": before,
              "incident_at_utc": incident.isoformat(), "verified_at_utc": now.isoformat(),
              "journal_reconciled": True, "journal_exit_price_present": row[5] is not None,
              "flat_verified": True, "reviewed_delayed_close": delayed}
    if delayed:
        reason = evidence["closing"].get("reason")
        result.update(marker_mtime_ns=str(stat.st_mtime_ns), close_time_utc=closed["closeTime"],
                      stop_state=order["state"], stop_verified=True,
                      close_reason=reason if reason in {"TAKE_PROFIT_ORDER", "STOP_LOSS_ORDER",
                          "GUARANTEED_STOP_LOSS_ORDER", "MARKET_ORDER_TRADE_CLOSE"} else "other")
    return result, receipt, marker, archive


def _blocked(exc):
    # Never publish raw error text, broker responses, URLs or account identifiers.
    return {"status": "blocked", "reason": str(exc) if isinstance(exc, RecoveryBlocked)
            else "evidence-or-storage-unavailable"}


def review_delayed_incident(broker, journal_path, raw_request, *, now=None):
    """Read evidence for operator review. No receipt, marker change or permission to trade."""
    if not raw_request:
        return {"status": "not-requested"}
    try:
        result, *_ = _check_incident(broker, journal_path, raw_request,
                                     now or datetime.now(timezone.utc), review_only=True)
        result.update(status="review-only", reviewed_delayed_close=False)
    except Exception as exc:
        result = _blocked(exc)
    print("[BROKER][PROTECTION-REVIEW] " + json.dumps(result, sort_keys=True), flush=True)
    return result


def recover_reviewed_incident(broker, journal_path, raw_request, *, now=None):
    """Run only in the single-threaded boot path with an explicit operator request."""
    if not raw_request:
        return {"status": "not-requested"}
    try:
        result, receipt, marker, archive = _check_incident(
            broker, journal_path, raw_request, now or datetime.now(timezone.utc), review_only=False)
        # Durable receipt first. An interrupted attempt remains blocked for review.
        with receipt.open("x", encoding="utf-8") as out:
            json.dump(result, out, sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
        marker.rename(archive)
        broker._entry_halted_reason = None
        broker._invalidate_demo_trade_evidence()
        result["status"] = "recovered"
    except Exception as exc:
        result = _blocked(exc)
    print("[BROKER][RECOVERY] " + json.dumps(result, sort_keys=True), flush=True)
    return result
