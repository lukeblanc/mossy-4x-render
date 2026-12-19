"""Replay the demo time stop through the real exit guard and broker, entirely offline."""

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.broker import Broker
from app.config import settings
from src.smart_exit_guard import SmartExitGuard


OPENED = datetime(2026, 1, 9, 21, 40, tzinfo=timezone.utc)
FIRST_CHECK = OPENED + timedelta(minutes=91)
REOPEN = datetime(2026, 1, 11, 22, 10, tzinfo=timezone.utc)
POSITION = "/v3/accounts/test/positions/AUD_USD"
TRADE = {
    "id": "101", "instrument": "AUD_USD", "state": "OPEN",
    "openTime": OPENED.isoformat(), "currentUnits": "-100", "price": "0.70000",
    "stopLossOrderID": "102",
}


class PracticeHTTP:
    """A protected short stays open until a matching fill, even on HTTP 200."""

    def __init__(self):
        self.tradeable = False
        self.cancel = False
        self.filled = False
        self.puts = []
        self.now = FIRST_CHECK

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def get(self, path, params=None):
        if path.endswith("/summary"):
            return httpx.Response(200, json={"account": {"currency": "AUD"}})
        if path.endswith("/pricing"):
            return httpx.Response(200, json={
                "homeConversions": [{"currency": "USD", "accountLoss": "1.43"}],
                "prices": [{
                    "instrument": "AUD_USD", "time": self.now.isoformat(),
                    "tradeable": self.tradeable,
                    "status": "tradeable" if self.tradeable else "non-tradeable",
                    "bids": [{"price": "0.69999"}], "asks": [{"price": "0.70001"}],
                }],
            })
        if path.endswith("/openTrades"):
            return httpx.Response(200, json={"trades": [] if self.filled else [TRADE]})
        if path.endswith("/trades/101"):
            detail = dict(TRADE, stopLossOrder={
                "id": "102", "state": "PENDING", "type": "STOP_LOSS",
                "tradeID": "101", "price": "0.70040",
            })
            if self.filled:
                detail.update(state="CLOSED", currentUnits="0", averageClosePrice="0.70001",
                              realizedPL="-0.0014", closeTime=self.now.isoformat())
            return httpx.Response(200, json={"trade": detail})
        if path == POSITION:
            return httpx.Response(200, json={"position": {
                "instrument": "AUD_USD", "unrealizedPL": "-0.0014",
                "long": {"units": "0"},
                "short": {"units": "0" if self.filled else "-100", "tradeIDs": ["101"]},
            }})
        pytest.fail(f"Unexpected GET {path}")

    def put(self, path, json):
        self.puts.append((path, json))
        if self.cancel or not self.tradeable:
            return httpx.Response(200, json={
                "shortOrderCreateTransaction": {"id": "103", "type": "MARKET_ORDER"},
                "shortOrderCancelTransaction": {
                    "id": "104", "type": "ORDER_CANCEL", "orderID": "103",
                    "reason": "MARKET_HALTED",
                },
            })
        self.filled = True
        return httpx.Response(200, json={"shortOrderFillTransaction": {
            "id": "106", "type": "ORDER_FILL", "instrument": "AUD_USD",
            "price": "0.70001", "pl": "-0.0014", "time": self.now.isoformat(),
            "units": "100", "reason": "MARKET_ORDER_POSITION_CLOSEOUT",
            "tradesClosed": [{"tradeID": "101", "units": "100", "price": "0.70001",
                              "realizedPL": "-0.0014"}],
        }})


@pytest.fixture
def weekend(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MODE", "demo")
    monkeypatch.setattr(settings, "OANDA_ENV", "practice")
    monkeypatch.setattr(settings, "OANDA_ACCOUNT_ID", "test")
    monkeypatch.setattr(settings, "OANDA_API_KEY", "stub")
    monkeypatch.setenv("MOSSY_STATE_PATH", str(tmp_path))
    monkeypatch.setenv("MAX_RISK_PER_TRADE_CCY", "0.20")
    http = PracticeHTTP()
    monkeypatch.setattr(Broker, "_client", lambda self: http)
    return http, SmartExitGuard(Broker(), time_stop_minutes=90, time_stop_min_pips=2)


def _still_open(http, guard, now):
    http.now = now
    snapshot = guard.broker.list_open_trades()
    assert snapshot == [TRADE]
    assert guard.process_open_trades(snapshot, now_utc=now) == []
    assert snapshot == [TRADE]
    assert guard.snapshot()["101"].open_time == OPENED
    assert not guard._is_locally_closed("101", "AUD_USD")
    assert not guard._close_fills


def test_time_stop_waits_for_tradable_quote_then_closes_once(weekend, capsys):
    http, guard = weekend
    for minute in range(720):
        _still_open(http, guard, FIRST_CHECK + timedelta(minutes=minute))
    assert http.puts == []
    assert "Broker confirmed close" not in capsys.readouterr().out

    http.tradeable = True
    http.now = REOPEN
    snapshot = guard.broker.list_open_trades()
    assert guard.process_open_trades(snapshot, now_utc=REOPEN) == ["101"]
    assert snapshot == []
    assert guard.process_open_trades(guard.broker.list_open_trades(),
                                     now_utc=REOPEN + timedelta(minutes=1)) == []
    assert http.puts == [(POSITION + "/close", {"shortUnits": "ALL"})]


def test_http_200_cancel_does_not_close_or_retry_while_market_shut(weekend, capsys):
    http, guard = weekend
    http.tradeable = True
    http.cancel = True
    _still_open(http, guard, FIRST_CHECK)
    assert http.puts == [(POSITION + "/close", {"shortUnits": "ALL"})]

    http.tradeable = False
    for minutes in (1, 5, 60, 720):
        _still_open(http, guard, FIRST_CHECK + timedelta(minutes=minutes))
    assert len(http.puts) == 1
    output = capsys.readouterr().out
    assert "Broker confirmed close" not in output
    assert "[TRADE-SUMMARY]" not in output
    assert "[TRADE_CLOSED]" not in output


@pytest.mark.parametrize("change", [
    {"instrument": "GBP_USD"}, {"type": "ORDER_CANCEL"}, {"units": "-100"},
    {"tradeReduced": {"tradeID": "101"}}, {"price": "nan"}, {"pl": "inf"},
    {"time": "2026-01-01"}, {"tradesClosed": []},
    {"tradesClosed": [{"tradeID": "101", "units": "25"}]},
    {"tradesClosed": [{"tradeID": "102", "units": "100"}]},
    {"tradesClosed": [{"tradeID": "101", "units": "100", "realizedPL": "1.5"}]},
    {"tradesClosed": [{"tradeID": "101", "units": "100", "price": "0.71"}]},
    {"tradesClosed": [{"tradeID": "101", "units": "90"}, {"tradeID": "102", "units": "10"}]},
])
def test_bad_fill_never_changes_local_state(weekend, change, monkeypatch, capsys):
    http, guard = weekend
    http.tradeable = True

    def incorrect_fill(path, json):
        body = PracticeHTTP.put(http, path, json).json()
        http.filled = False
        body["shortOrderFillTransaction"].update(change)
        return httpx.Response(200, json=body)

    monkeypatch.setattr(http, "put", incorrect_fill)
    _still_open(http, guard, FIRST_CHECK)
    _still_open(http, guard, FIRST_CHECK + timedelta(seconds=5))
    assert len(http.puts) == 1
    assert "Broker confirmed close" not in capsys.readouterr().out


def test_halted_then_unknown_does_not_unlock_a_time_stop(weekend, monkeypatch):
    http, guard = weekend
    http.tradeable = True
    http.cancel = True
    _still_open(http, guard, FIRST_CHECK)
    monkeypatch.setattr(http, "tradeable", None)
    original = http.get

    def unavailable(path, params=None):
        if path.endswith("/pricing") and "includeHomeConversions" not in (params or {}):
            return httpx.Response(503)
        return original(path, params)

    monkeypatch.setattr(http, "get", unavailable)
    _still_open(http, guard, FIRST_CHECK + timedelta(minutes=4))
    assert len(http.puts) == 1


def test_overlap_with_cash_exit_does_not_double_submit(weekend, monkeypatch):
    http, guard = weekend
    http.tradeable = True
    http.cancel = True
    monkeypatch.setattr(guard.broker, "get_unrealized_profit", lambda instrument: -0.6)
    _still_open(http, guard, FIRST_CHECK)
    assert len(http.puts) == 1


def test_halt_despite_tradeable_quote_has_bounded_retries(weekend):
    http, guard = weekend
    http.tradeable = True
    http.cancel = True
    for minute in range(15):
        _still_open(http, guard, FIRST_CHECK + timedelta(minutes=minute))
    assert len(http.puts) == 1
    http.cancel = False
    http.now = FIRST_CHECK + timedelta(minutes=15)
    assert guard.process_open_trades(guard.broker.list_open_trades(), now_utc=http.now) == ["101"]
    assert len(http.puts) == 2


def test_ordinary_backoff_does_not_suppress_hard_loss(weekend, monkeypatch):
    http, guard = weekend
    http.tradeable = True
    http.cancel = True
    _still_open(http, guard, FIRST_CHECK)
    http.cancel = False
    http.now = FIRST_CHECK + timedelta(minutes=1)
    monkeypatch.setattr(guard.broker, "get_unrealized_profit", lambda instrument: -0.6)
    assert guard.process_open_trades(guard.broker.list_open_trades(), now_utc=http.now) == ["101"]
    assert len(http.puts) == 2


@pytest.mark.parametrize("ids", [["102"], ["101", "102"], []])
def test_no_side_close_for_ambiguous_or_replaced_position(weekend, monkeypatch, ids):
    http, guard = weekend
    http.tradeable = True
    monkeypatch.setattr(guard.broker, "position_snapshot", lambda instrument: {
        "instrument": instrument, "long": {"units": "0"},
        "short": {"units": "-100", "tradeIDs": ids},
    })
    _still_open(http, guard, FIRST_CHECK)
    assert not http.puts


def test_acknowledged_then_cancelled_never_populates_fill_cache(weekend, monkeypatch):
    http, guard = weekend
    http.tradeable = True
    monkeypatch.setattr(guard.broker, "close_position_side", lambda *args: {
        "status": "CLOSED", "response": {
            "shortOrderFillTransaction": {
                "id": "106", "type": "ORDER_FILL", "instrument": "AUD_USD", "units": "100",
                "price": "0.7", "pl": "0.0", "time": FIRST_CHECK.isoformat(),
                "tradesClosed": [{"tradeID": "101", "units": "100"}],
            },
            "shortOrderCancelTransaction": {"reason": "MARKET_HALTED"},
        },
    })
    _still_open(http, guard, FIRST_CHECK)
