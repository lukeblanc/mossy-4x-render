"""Recovery must prove this incident closed and never weaken later safeguards."""
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.broker import Broker, PRACTICE
from app.config import settings
from src.protection_recovery import REASON, recover_reviewed_incident, review_delayed_incident


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    now = datetime(2026, 11, 17, 12, tzinfo=timezone.utc)
    incident = now - timedelta(days=1)
    monkeypatch.setattr(settings, "MODE", "demo")
    monkeypatch.setattr(settings, "OANDA_ENV", "practice")
    monkeypatch.setattr(settings, "OANDA_ACCOUNT_ID", "private-account")
    for key, value in {"MOSSY_STATE_PATH": str(tmp_path), "MAX_RISK_PER_TRADE_CCY": ".20",
                       "HARD_MAX_LOSS_CCY": ".20", "MAX_CONCURRENT_POSITIONS": "1",
                       "MAX_OPEN_TRADES": "1"}.items():
        monkeypatch.setenv(key, value)
    broker = Broker()
    broker._latch_entry_halt(REASON)
    os.utime(broker._entry_halt_path, (incident.timestamp(), incident.timestamp()))
    request = {"trade_id": "100", "stop_order_id": "102", "incident_at_utc": incident.isoformat(),
               "expires_at_utc": (now + timedelta(minutes=30)).isoformat()}
    opened = (incident - timedelta(minutes=2)).isoformat()
    closed = (incident + timedelta(seconds=1)).isoformat()
    opening = {"id": "100", "type": "ORDER_FILL", "accountID": broker.account,
               "instrument": "GBP_USD", "time": opened,
               "tradeOpened": {"tradeID": "100", "units": "-437", "price": "1.32053"}}
    closing = {"id": "105", "type": "ORDER_FILL", "accountID": broker.account,
               "instrument": "GBP_USD", "time": closed, "tradesClosed": [
                   {"tradeID": "100", "units": "437", "price": "1.32045", "realizedPL": "0.05"}]}
    payloads = {
        "summary": {"account": {"id": broker.account, "currency": "AUD", "openTradeCount": 0,
                                "openPositionCount": 0, "pendingOrderCount": 0}},
        "openTrades": {"trades": []}, "openPositions": {"positions": []},
        "pendingOrders": {"orders": []},
        "transactions/100": {"transaction": opening},
        "transactions/idrange": {"transactions": [opening, closing]},
        "orders/102": {"order": {"id": "102", "type": "STOP_LOSS", "state": "CANCELLED",
                                  "tradeID": "100", "price": "1.32083"}},
    }
    for payload in payloads.values():
        payload["lastTransactionID"] = "107"
    calls = []
    def handle(req):
        calls.append(req)
        assert req.method == "GET"  # Recovery can never create or close an order.
        assert req.url.host == "api-fxpractice.oanda.com"
        suffix = req.url.path.split(f"/accounts/{broker.account}/", 1)[1]
        payload = payloads[suffix]
        if suffix == "transactions/idrange" and payload["transactions"]:
            lo, hi = (int(req.url.params[k]) for k in ("from", "to"))
            assert dict(req.url.params) == {"from": str(lo), "to": str(hi)}
            entries = {int(tx["id"]): tx for tx in payload["transactions"]}
            entries[102] = {"id": "102", "type": "STOP_LOSS_ORDER", "tradeID": "100",
                            "accountID": broker.account, "price": "1.32083"}
            for key, value in payloads.items():
                if key.startswith("transactions/") and key != "transactions/100" and "transaction" in value:
                    entries[int(value["transaction"]["id"])] = value["transaction"]
            payload = dict(payload, transactions=[
                entries.get(n, {"id": str(n), "type": "ORDER_CANCEL", "accountID": broker.account})
                for n in range(lo, hi + 1)])
        return httpx.Response(200, json=payload)
    monkeypatch.setattr(broker, "_client", lambda: httpx.Client(base_url=PRACTICE,
                        transport=httpx.MockTransport(handle)))
    dbpath = tmp_path / "journal.db"
    with sqlite3.connect(dbpath) as db:
        db.execute("CREATE TABLE trades (trade_id TEXT, instrument TEXT, units REAL, entry_price REAL, "
                   "stop_loss_price REAL, exit_timestamp_utc TEXT, exit_price REAL, realized_pnl_ccy REAL, "
                   "broker_confirmed INTEGER, side TEXT)")
        db.execute("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?)",
                   ("100", "GBP_USD", 437, 1.32053, 1.32083, closed, 1.32045, .05, 1, "SELL"))
    risk = tmp_path / "risk_state.json"
    risk.write_text('{"daily_loss":0.1,"max_drawdown_halt":true}')
    return broker, dbpath, request, now, payloads, calls, risk


def run(fixture):
    broker, db, request, now, *_ = fixture
    return recover_reviewed_incident(broker, db, json.dumps(request), now=now)


@pytest.fixture
def late(recovery):
    broker, db, request, now, payloads, *_ = recovery
    closing = payloads["transactions/idrange"]["transactions"][1]
    end = (now - timedelta(minutes=30)).isoformat()
    closing.update(time=end, batchID="104", orderID="104", reason="TAKE_PROFIT_ORDER")
    with sqlite3.connect(db) as journal:
        journal.execute("UPDATE trades SET exit_timestamp_utc=?", (end,))
    order = payloads["orders/102"]["order"]
    order.update(createTime=payloads["transactions/100"]["transaction"]["time"],
                 cancellingTransactionID="106", cancelledTime=end)
    payloads["transactions/106"] = {"lastTransactionID": "107", "transaction": {
        "accountID": broker.account, "type": "ORDER_CANCEL", "orderID": "102",
        "id": "106", "batchID": "104", "time": end, "reason": "LINKED_TRADE_CLOSED"}}
    request["reviewed_delayed_close"] = {
        "marker_mtime_ns": str(broker._entry_halt_path.stat().st_mtime_ns),
        "account_cursor": "107", "closing_transaction_id": "105", "close_time_utc": end}
    return recovery


def as_stop_fill(late):
    payloads = late[4]
    order = payloads["orders/102"]["order"]
    order.pop("cancellingTransactionID")
    order.update(state="FILLED", filledTime=order.pop("cancelledTime"), fillingTransactionID="105")
    closing = payloads["transactions/idrange"]["transactions"][1]
    closing.update(orderID="102", reason="STOP_LOSS_ORDER")
    closing["tradesClosed"][0].update(price="1.32085", realizedPL="-0.19")
    with sqlite3.connect(late[1]) as journal:
        journal.execute("UPDATE trades SET exit_price=1.32085, realized_pnl_ccy=-0.19")


@pytest.mark.parametrize("filled", [False, True])
def test_late_close_requires_explicit_review_and_exact_terminal_stop(late, filled):
    broker, db, request, _, _, calls, risk = late
    if filled:
        as_stop_fill(late)
    original = db.read_bytes(), risk.read_bytes()
    review = request.pop("reviewed_delayed_close")
    assert run(late)["reason"] == "close-does-not-match-incident"
    assert broker.entry_halt_reason == REASON
    request["reviewed_delayed_close"] = review
    result = run(late)
    assert result["status"] == "recovered" and result["reviewed_delayed_close"]
    assert all(call.method == "GET" for call in calls)
    assert not broker._entry_halt_path.exists()
    assert (db.read_bytes(), risk.read_bytes()) == original
    assert run(late)["status"] == "blocked"


@pytest.mark.parametrize("change", [
    "marker_mtime_ns", "account_cursor", "closing_transaction_id", "close_time_utc",
    "null", "too-old", "future", "open", "wrong-order", "replaced", "after-halt",
    "user-cancel", "other-batch", "other-account", "wrong-cancel", "premature",
    "duplicate", "wrong-stop-fill", "different-fill-order", "different-cursor",
    "unbound", "stale", "contradictory", "wrong-time", "other-trade",
])
def test_invalid_late_recovery_keeps_halt_and_no_receipt(late, change):
    broker, db, request, now, payloads, *_ = late
    order = payloads["orders/102"]["order"]
    cancel = payloads["transactions/106"]["transaction"]
    closing = payloads["transactions/idrange"]["transactions"][1]
    review = request["reviewed_delayed_close"]
    if change in review: review[change] = "1"
    if change == "null": request["reviewed_delayed_close"] = None
    if change == "too-old":
        then = now - timedelta(days=5)
        os.utime(broker._entry_halt_path, (then.timestamp(), then.timestamp()))
        review["marker_mtime_ns"] = str(broker._entry_halt_path.stat().st_mtime_ns)
        request["incident_at_utc"] = then.isoformat()
        payloads["transactions/100"]["transaction"]["time"] = order["createTime"] = then.isoformat()
    if change == "future":
        late = (*late[:3], now - timedelta(hours=1), *late[4:])
        request["expires_at_utc"] = (now - timedelta(minutes=50)).isoformat()
    if change == "open": payloads["openTrades"]["trades"] = [{"id": "999"}]
    if change == "wrong-order": cancel["orderID"] = "103"
    if change == "replaced": order["replacedByOrderID"] = "103"
    if change == "after-halt": order["createTime"] = closing["time"]
    if change == "user-cancel": cancel["reason"] = "CLIENT_REQUEST"
    if change == "other-batch": cancel["batchID"] = "103"
    if change == "other-account": cancel["accountID"] = "other"
    if change == "wrong-cancel": cancel["id"] = "107"
    if change == "premature": order["cancelledTime"] = order["createTime"]
    if change == "duplicate":
        with sqlite3.connect(db) as journal:
            journal.execute("INSERT INTO trades SELECT * FROM trades")
    if change == "wrong-stop-fill":
        as_stop_fill(late)
        order["fillingTransactionID"] = "104"
    if change == "different-fill-order":
        as_stop_fill(late)
        closing["orderID"] = "103"
    if change == "different-cursor": payloads["orders/102"]["lastTransactionID"] = "108"
    if change == "unbound": closing.pop("batchID")
    if change == "stale": payloads["transactions/106"]["lastTransactionID"] = "106"
    if change == "contradictory": order["fillingTransactionID"] = "105"
    if change == "wrong-time": cancel["time"] = now.isoformat()
    if change == "other-trade": order["tradeID"] = "101"
    assert run(late)["status"] == "blocked"
    assert broker.entry_halt_reason == REASON and broker._entry_halt_path.exists()
    assert not list(db.parent.glob("broker_entry_halt.recover*"))


def test_reviewed_recovery_archives_exact_incident_and_preserves_risk_and_journal(recovery):
    broker, db, request, now, payloads, calls, risk = recovery
    original_db, original_risk = db.read_bytes(), risk.read_bytes()
    assert run(recovery)["status"] == "recovered"
    assert broker.entry_halt_reason is None
    assert not broker._entry_halt_path.exists()
    assert list(db.parent.glob("broker_entry_halt.recovered-*.txt"))[0].read_text().strip() == REASON
    assert db.read_bytes() == original_db and risk.read_bytes() == original_risk
    assert len(calls) == 11
    # A retained environment request must never release a future incident.
    broker._latch_entry_halt(REASON)
    assert run(recovery)["reason"] == "different-halt-incident"
    assert broker.entry_halt_reason == REASON
    # Even a subsequent incident inside the timestamp tolerance cannot replay it.
    incident = datetime.fromisoformat(request["incident_at_utc"]).timestamp()
    os.utime(broker._entry_halt_path, (incident + 1, incident + 1))
    assert run(recovery)["reason"] == "request-already-consumed"


@pytest.mark.parametrize("suffix,key,value", [
    ("openTrades", "trades", [{"id": "200"}]),
    ("openPositions", "positions", [{"instrument": "AUD_USD"}]),
    ("pendingOrders", "orders", [{"id": "201"}]),
    ("openTrades", "lastTransactionID", "108"),
    ("transactions/idrange", "transactions", []),
    ("orders/102", "order", {"id": "102", "state": "PENDING"}),
])
def test_incomplete_or_conflicting_broker_evidence_preserves_halt(recovery, suffix, key, value):
    recovery[4][suffix][key] = value
    assert run(recovery)["status"] == "blocked"
    assert recovery[0]._entry_halt_path.read_text().strip() == REASON
    assert recovery[0].entry_halt_reason == REASON


@pytest.mark.parametrize("field,value", [("broker_confirmed", 0), ("side", "BUY"),
                                        ("units", 438), ("realized_pnl_ccy", 10),
                                        ("stop_loss_price", 1.32), ("exit_timestamp_utc", "invalid")])
def test_journal_mismatch_prevents_recovery(recovery, field, value):
    with sqlite3.connect(recovery[1]) as db:
        db.execute(f"UPDATE trades SET {field}=?", (value,))
    assert run(recovery)["status"] == "blocked"
    assert recovery[0].entry_halt_reason == REASON


@pytest.mark.parametrize("change", ["expired", "other-incident", "live", "cash-cap", "multiple", "other-reason"])
def test_request_and_configuration_guards_block_before_broker_access(recovery, monkeypatch, change):
    broker, _, request, now, _, calls, _ = recovery
    if change == "expired": request["expires_at_utc"] = now.isoformat()
    if change == "other-incident": request["incident_at_utc"] = (now - timedelta(hours=2)).isoformat()
    if change == "live": broker.base_url = "https://api-fxtrade.oanda.com"
    if change == "cash-cap": monkeypatch.setenv("MAX_RISK_PER_TRADE_CCY", ".50")
    if change == "multiple": monkeypatch.setenv("MAX_OPEN_TRADES", "2")
    if change == "other-reason": broker._latch_entry_halt("unprotected-open-trade")
    assert run(recovery)["status"] == "blocked"
    assert not calls
    assert broker._entry_halt_path.exists()


def test_no_request_cannot_touch_halt_or_broker(recovery):
    broker, db, *_ = recovery
    assert recover_reviewed_incident(broker, db, "")["status"] == "not-requested"
    assert recovery[5] == [] and broker.entry_halt_reason == REASON


def test_profit_guard_optional_exit_price_uses_exact_transaction_evidence(recovery):
    with sqlite3.connect(recovery[1]) as db:
        db.execute("UPDATE trades SET exit_price=NULL")
    result = run(recovery)
    assert result["status"] == "recovered" and not result["journal_exit_price_present"]


def test_halt_modified_during_checks_is_never_released(recovery, monkeypatch):
    import src.protection_recovery as module
    original = module._flat
    def mutate(client, account):
        result = original(client, account)
        recovery[0]._latch_entry_halt(REASON)
        return result
    monkeypatch.setattr(module, "_flat", mutate)
    assert run(recovery)["reason"] == "halt-changed-during-recovery"
    assert recovery[0]._entry_halt_path.exists()


def test_errors_cannot_leak_response_secrets(recovery, monkeypatch, capsys):
    def broken(): raise RuntimeError("Bearer private-key private-account")
    monkeypatch.setattr(recovery[0], "_client", broken)
    assert run(recovery)["status"] == "blocked"
    output = capsys.readouterr().out
    assert "private-key" not in output and "private-account" not in output


def review_request(fixture):
    raw = fixture[2].copy()
    raw["marker_mtime_ns"] = raw.pop("reviewed_delayed_close")["marker_mtime_ns"]
    return json.dumps(raw)


def test_long_gap_review_then_separate_verified_release(late, capsys):
    broker, db, request, now, payloads, calls, risk = late
    original = db.read_bytes(), risk.read_bytes(), broker._entry_halt_path.stat().st_mtime_ns
    for payload in payloads.values():
        payload["lastTransactionID"] = "1449"
    closing = payloads["transactions/idrange"]["transactions"][1]
    closing.update(id="1448", batchID="1447")
    cancel = payloads.pop("transactions/106")
    cancel["transaction"].update(id="1449", batchID="1447")
    payloads["transactions/1449"] = cancel
    payloads["orders/102"]["order"].update(cancellingTransactionID="1449")
    preview = review_request(late)
    result = review_delayed_incident(broker, db, preview, now=now)
    assert result["status"] == "review-only" and result["reviewed_delayed_close"] is False
    assert result["closing_transaction_id"] == "1448" and result["last_transaction_id"] == "1449"
    assert result["close_time_utc"] == closing["time"] and result["close_reason"] == "TAKE_PROFIT_ORDER"
    assert result["stop_verified"] and result["stop_state"] == "CANCELLED"
    assert result["flat_verified"] and result["journal_reconciled"]
    assert broker.account not in capsys.readouterr().out
    assert broker.entry_halt_reason == REASON and not list(db.parent.glob("broker_entry_halt.recover*"))
    assert (db.read_bytes(), risk.read_bytes(), broker._entry_halt_path.stat().st_mtime_ns) == original
    assert recover_reviewed_incident(broker, db, preview, now=now)["status"] == "blocked"
    assert run(late)["status"] == "blocked"  # Original approval points at a different fill.
    assert broker.entry_halt_reason == REASON
    request["reviewed_delayed_close"].update(account_cursor="1449", closing_transaction_id="1448")
    assert run(late)["status"] == "recovered"
    assert all(call.method == "GET" for call in calls)
    assert len([call for call in calls if call.url.path.endswith("/idrange")]) == 6
    assert (db.read_bytes(), risk.read_bytes()) == original[:2]
    assert run(late)["status"] == "blocked"


@pytest.mark.parametrize("change", ["missing-marker", "marker", "expired", "cursor", "journal",
                                    "stop", "unlinked", "open", "mixed-request", "live"])
def test_review_failures_leave_halt_intact(late, change, capsys):
    broker, db, request, now, payloads, calls, _ = late
    raw = json.loads(review_request(late))
    if change == "missing-marker": raw.pop("marker_mtime_ns")
    if change == "marker": raw["marker_mtime_ns"] = str(int(raw["marker_mtime_ns"]) + 1)
    if change == "expired": raw["expires_at_utc"] = now.isoformat()
    if change == "cursor": payloads["transactions/idrange"]["lastTransactionID"] = "108"
    if change == "journal":
        with sqlite3.connect(db) as journal:
            journal.execute("UPDATE trades SET broker_confirmed=0")
    if change == "stop": payloads["orders/102"]["order"]["state"] = "PENDING"
    if change == "unlinked": payloads["transactions/106"]["transaction"]["reason"] = "CLIENT_REQUEST"
    if change == "open": payloads["pendingOrders"]["orders"] = [{"id": "private-order"}]
    if change == "mixed-request": raw.update(request)
    if change == "live": broker.mode = "live"
    result = review_delayed_incident(broker, db, json.dumps(raw), now=now)
    assert result["status"] == "blocked" and "close_time_utc" not in result
    assert broker.entry_halt_reason == REASON and broker._entry_halt_path.exists()
    assert not list(db.parent.glob("broker_entry_halt.recover*"))
    assert "private-" not in capsys.readouterr().out
    if change in {"missing-marker", "marker", "expired", "mixed-request", "live"}:
        assert calls == []
