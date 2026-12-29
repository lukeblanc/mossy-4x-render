"""Offline integration tests for the private, reporting-only ALGO monitor."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest

from src import macro_calendar as calendar, macro_replay as replay

NOW = datetime(2027, 3, 19, 18, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def test_public_gets_bounded_and_isolated(monkeypatch):
    monkeypatch.setenv("OANDA_API_KEY", "private-token")
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "GET" and not request.content
        assert "authorization" not in request.headers and "cookie" not in request.headers
        if request.url.path == "/ok":
            return httpx.Response(200, content=b"fixture", headers={"Set-Cookie": "x=y"})
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "https://example.invalid/private"})
        if request.url.path == "/large":
            return httpx.Response(200, content=b"x" * (calendar.MAX_BYTES + 1))
        return httpx.Response(503, content=b"private-token")

    urls = {"us_" + key: "https://www.federalreserve.gov/" + key
            for key in ("ok", "redirect", "large", "other")}
    urls["us_bad"] = "https://example.invalid"
    adapter = SimpleNamespace(sources=lambda _: urls, parse=lambda k, b, t: [(t, "CPI")] * 2)
    result = calendar.collect((adapter,), NOW, transport=httpx.MockTransport(handler))
    assert len(calls) == 4 and result["events"] == [(NOW.isoformat(), "US", "CPI")]
    assert result["sources"] == {"us_ok": 1, "us_redirect": "HTTP_302", "us_bad": "INVALID",
                                 "us_large": "INVALID", "us_other": "HTTP_503"}
    assert "private-token" not in json.dumps(result)


@pytest.mark.parametrize("rows", [[], [(NOW, "untrusted-title")], [(NOW.replace(tzinfo=None), "CPI")]])
def test_missing_invalid_or_untimed_data_is_never_a_clear_calendar(rows):
    fake = SimpleNamespace(sources=lambda now: {"au_cpi": "https://www.abs.gov.au/"},
                           parse=lambda *a: rows)
    result = calendar.collect((fake,), NOW, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    assert result["sources"]["au_cpi"] in ("NO_DATES", "INVALID") and result["events"] == []


def snapshot(*events):
    return {"sources": {key: 2 for key in ("us_fomc", "us_fed_202703", "us_nyfed_202703",
                                            "gb_jobs", "gb_cpi", "gb_boe", "au_cpi", "au_jobs", "au_rba")},
            "events": [(dt.isoformat(), c, "CPI") for dt, c in events]}


def test_perth_clock_boundary_and_distinct_past_notices():
    s = snapshot((NOW - calendar.WINDOW, "US"), (NOW + calendar.WINDOW, "AU"), (NOW + HOUR, "GB"))
    report = calendar.describe(s, NOW)
    assert [x["country"] for x in report["near_release"]] == ["US", "AU"]
    assert report["next"][0]["perth"] == "2027-03-20T02:30:00+08:00"
    assert [x["country"] for x in calendar.describe(s, NOW, notices=True)["published_24h"]] == ["US"]


def trade(key="1", pair="AUD_USD", pnl="-0.20", at=NOW):
    return {"trade_id": key, "instrument": pair, "entry_timestamp_utc": at.isoformat(),
            "close_timestamp_utc": (at + HOUR / 10).isoformat(), "gross_pl": pnl,
            "commission": "0.02", "financing": "0", "guaranteed_fee": "0",
            "closed_net_pl": str(replay.number(pnl) - replay.number(".02")),
            "journal_context": {"run_tag": "MINI_RUN", "gating_flags": {"submitted_at_utc": at.isoformat()}}}


@pytest.fixture
def db():
    with sqlite3.connect(":memory:") as connection:
        yield connection
    connection.close()


def test_before_event_snapshot_cannot_be_rewritten_by_later_schedule(db):
    calendar.save_calendar(db, snapshot((NOW + calendar.WINDOW, "AU")), NOW - HOUR)
    calendar.save_calendar(db, snapshot((NOW, "GB")), NOW + HOUR / 8)
    rows = [trade(), trade("2", "GBP_USD"), trade("3", pnl="0.15")]
    result = replay.compare(db, rows, NOW + HOUR)
    aud = result["AUD_USD"]
    assert aud["near"] == {"trades": 2, "wins": 1, "losses": 1, "net_aud": "-0.09"}
    assert aud["paper_net_if_skipped_aud"] == "0"
    assert aud["loss_avoided_aud"] == "0.22" and aud["missed_wins_aud"] == "0.13"
    assert result["GBP_USD"]["no_listed_match"]["trades"] == 1


def test_unknowns_and_backfill_never_improve_paper_results(db):
    calendar.save_calendar(db, snapshot((NOW, "US")), NOW + HOUR / 3)
    for e in replay.compare(db, [trade(), trade("2", "GBP_USD")], NOW + HOUR).values():
        assert e["backfill_matches_only"]["trades"] == 1 and e["unknown"] == 1
        assert e["paper_net_if_skipped_aud"] == e["actual"]["net_aud"] == "-0.22"


def test_partial_source_unknown_and_us_event_applies_to_both(db):
    s = snapshot((NOW + HOUR, "US"))
    s["sources"]["au_cpi"] = "HTTP_503"
    calendar.save_calendar(db, s, NOW - HOUR)
    rows = [trade(), trade("2", "GBP_USD")]
    first = replay.compare(db, rows, NOW + HOUR)
    assert first["AUD_USD"]["unknown"] == 1 and first["GBP_USD"]["no_listed_match"]["trades"] == 1
    calendar.save_calendar(db, snapshot((NOW + HOUR, "US")), NOW)
    later = [trade(at=NOW + HOUR), trade("2", "GBP_USD", at=NOW + HOUR)]
    assert all(r["near"]["trades"] == 1 for r in replay.compare(db, later, NOW + 2*HOUR).values())


def test_bad_ledger_rows_open_trades_and_stale_dates(db):
    calendar.save_calendar(db, snapshot((NOW, "US")), NOW - HOUR)
    missing = trade()
    missing["journal_context"]["gating_flags"] = {}
    assert replay.compare(db, [missing], NOW + HOUR)["AUD_USD"]["unknown"] == 1
    assert replay.compare(db, [dict(trade(), close_timestamp_utc=None)], NOW + HOUR)["AUD_USD"]["actual"]["trades"] == 0
    with pytest.raises(ValueError):
        replay.compare(db, [trade(), trade()], NOW + HOUR)
    with pytest.raises(ValueError):
        replay.compare(db, [dict(trade(), closed_net_pl="99")], NOW + HOUR)
    with pytest.raises(ValueError):
        replay.compare(db, [trade()], NOW + 8 * HOUR)


def test_snapshot_is_read_only_same_account_and_private(tmp_path, db, monkeypatch, capsys):
    for key, value in (("MODE", "demo"), ("OANDA_ENV", "practice"), ("OANDA_ACCOUNT_ID", "test-account")):
        monkeypatch.setenv(key, value)
    calendar.save_calendar(db, snapshot((NOW, "US")), NOW - HOUR)
    key = hashlib.sha256(b"test-account").hexdigest()[:16]
    root = tmp_path / "memory" / "oanda-practice" / key / "enriched"
    root.mkdir(parents=True)
    now = NOW + HOUR
    stamp = now.isoformat()
    status = {"status": "VERIFIED", "last_success_utc": stamp, "last_transaction_id": "123"}
    review = dict(currency="AUD", account_fingerprint=key, ledger_status="VERIFIED", generated_at_utc=stamp,
                  last_transaction_id="123", closed={"trades": 1}, open_trade_count=0, journal_context_matches=1)
    path = root / "history.sqlite"
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE state(key, value)")
        c.execute("INSERT INTO state VALUES('review', ?)", (json.dumps(review),))
        c.execute("CREATE TABLE trade_review(record_json)")
        c.execute("INSERT INTO trade_review VALUES(?)", (json.dumps(trade("private-ticket")),))
    c.close()
    (root / "status.json").write_text(json.dumps(status))
    before = path.read_bytes()
    assert replay.publish_if_ready(db, tmp_path, now, None) == stamp
    out = capsys.readouterr().out
    assert "DESCRIPTIVE_ONLY" in out and "private-ticket" not in out and "test-account" not in out
    assert replay.publish_if_ready(db, tmp_path, now, stamp) == stamp
    assert not capsys.readouterr().out
    for change in ({"last_transaction_id": "124"}, {"status": "UNVERIFIED"}):
        (root / "status.json").write_text(json.dumps(dict(status, **change)))
        assert replay.publish_if_ready(db, tmp_path, now, None) is None
        assert "UNAVAILABLE" in capsys.readouterr().out
    assert before == path.read_bytes()
    (root / "status.json").write_text(json.dumps(status))
    with sqlite3.connect(path) as c:
        c.execute("UPDATE state SET value=?", (json.dumps(dict(review, journal_context_matches=0)),))
        c.execute("UPDATE trade_review SET record_json=?", (json.dumps(dict(trade(), journal_context=None)),))
    c.close()
    assert replay.publish_if_ready(db, tmp_path, now, None) is None
    assert "UNAVAILABLE" in capsys.readouterr().out


@pytest.mark.parametrize("mode,env", [("live", "practice"), ("demo", "live"), ("simulation", "practice")])
def test_monitor_stays_off_outside_demo_practice(mode, env, tmp_path, monkeypatch):
    monkeypatch.setenv("MODE", mode)
    monkeypatch.setenv("OANDA_ENV", env)
    calendar.monitor(tmp_path)
    assert not list(tmp_path.iterdir())


def test_single_indicator_does_not_make_a_month_complete(db):
    key = "us_nyfed_202703"
    adapter = SimpleNamespace(sources=lambda now: {key: "https://www.newyorkfed.org/"},
                              parse=lambda *a: [(NOW, "JOBS")])
    s = calendar.collect((adapter,), NOW, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    assert s["sources"][key] == "PARTIAL_DATES"
    assert calendar.describe(s, NOW)["calendar_status"] == "PARTIAL"
    s["sources"] = {**snapshot()["sources"], **s["sources"]}
    calendar.save_calendar(db, s, NOW - HOUR)
    aud = replay.compare(db, [trade(), trade("2", at=NOW+HOUR)], NOW + 2*HOUR)["AUD_USD"]
    assert aud["near"]["trades"] == 1 and aud["unknown"] == 1
    assert aud["no_listed_match"]["trades"] == 0


def test_no_schedule_no_comparison(db):
    s = {"sources": {"gb_boe": "NO_DATES"}, "events": []}
    assert calendar.describe(s, NOW)["calendar_status"] == "UNAVAILABLE"
    calendar.save_calendar(db, s, NOW - HOUR)
    with pytest.raises(ValueError, match="calendar-unavailable"):
        replay.compare(db, [trade()], NOW)


def test_demo_monitor_reports_independent_observations(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MODE", "demo")
    monkeypatch.setenv("OANDA_ENV", "practice")
    monkeypatch.delenv("ACCOUNT_ID", raising=False)
    monkeypatch.delenv("OANDA_ACCOUNT_ID", raising=False)
    def collect(adapters, now):
        if adapters == (calendar.macro_notices,):
            return {"sources": {"us_notices": "HTTP_503"}, "events": []}
        return snapshot((now, "US"))
    monkeypatch.setattr(calendar, "collect", collect)
    monkeypatch.setattr(calendar, "threading", SimpleNamespace(
        Event=lambda: SimpleNamespace(wait=lambda _: monkeypatch.setenv("MODE", "simulation"))))
    calendar.monitor(tmp_path)
    fields = json.loads(capsys.readouterr().out.removeprefix("[ALGO-MACRO] "))
    assert fields["paper_only"] and not fields["execution_enabled"]
    assert fields["observed_utc"] <= fields["notices_observed_utc"]
    assert fields["near_release"] and fields["notice_sources"]["us_notices"] == "HTTP_503"
    assert (tmp_path / "memory/research/macro/calendar.sqlite").is_file()
