from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from src import paper_lab as lab
from src.decision_observer import DecisionObservationDraft, DecisionObservationLedger
from src.gold_quote_history import database


MONDAY = datetime(2026, 12, 14, 8, tzinfo=timezone.utc)
MULTIPLES = {pair: (1.2, 1.0) for pair in lab.PAIRS}


def checkpoint_fixture(path):
    # A delayed writer finalizer can otherwise checkpoint the fixture during a
    # read-only snapshot. Flush it before taking the byte-for-byte baseline.
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)


def quote(seconds, bid):
    stamp = MONDAY + timedelta(seconds=seconds)
    return stamp, stamp, bid, bid + 0.0001


def test_same_entry_simulated_exits_and_reentry_pay_spread():
    quotes = [quote(s, p) for s, p in [
        (-1, 0.55), (0, 0.6600), (5, 0.6603), (10, 0.6612), (15, 0.6618), (20, 0.6612)
    ]]
    state, arms = lab.replay(quotes, MONDAY, quotes[-1][1], "BUY", 0.0012, 0.001)
    assert state == "paired"
    assert arms == pytest.approx({"reference": 11, "target_150": 17, "trail": 11, "confirm": 14})


def test_short_exit_uses_ask_and_does_not_assume_stop_fill():
    quotes = [quote(0, 0.66), quote(5, 0.6613)]
    state, arms = lab.replay(quotes, MONDAY, quotes[-1][1], "SELL", 0.0012, 0.001)
    assert state == "paired"
    assert arms.pop("confirm") is None
    assert list(arms.values()) == pytest.approx([-14] * 3)


def test_excludes_spread_wider_than_protection():
    assert lab.replay([quote(0, 0.66)], MONDAY, MONDAY, "BUY", 0.00005, 0.001) == (
        "spread_at_stop", {})


@pytest.mark.parametrize("seconds,now,state", [
    ([], 29, "pending"), ([], 31, "gap"), ([31, 36], 36, "gap"),
    ([0, 5], 12, "pending"), ([0, 5], 36, "gap"), ([0, 31], 31, "gap"),
])
def test_never_scores_missing_or_incomplete_paths(seconds, now, state):
    assert lab.replay([quote(t, 0.66) for t in seconds], MONDAY,
                      MONDAY + timedelta(seconds=now), "BUY", 0.001, 0.001) == (state, {})


def test_timeout_and_skip_include_spread_and_stress():
    quotes = [quote(t, 0.66) for t in range(0, 1801, 15)]
    _, arms = lab.replay(quotes, MONDAY, quotes[-1][1], "BUY", 0.0012, 0.001)
    assert arms["confirm"] is None
    assert arms["trail"] == pytest.approx(-1)
    assert lab._metrics([arms["confirm"], arms["trail"]]) == {
        "fills": 1, "wins": 0, "pips": -1.0, "stress_pips": -1.5}


def record(at=MONDAY, revision="rev", stage="risk", atr=0.001, signal="BUY", lag=0):
    draft = DecisionObservationDraft(
        instrument="AUD_USD", timeframe="M5",
        completed_bar_open_utc=at - timedelta(minutes=5), completed_bar_close_utc=at,
        observed_at_utc=at + timedelta(seconds=lag),
        runtime_signal="BUY", runtime_signal_reason="test", market_active=True,
        observer_signal=signal, observer_signal_reason="test", completed_diagnostics={"atr": atr},
        runtime_revision=revision, config_fingerprint="a"*64,
    )
    draft.set_session(mode="SOFT", name="london")
    return draft.finalize(outcome="blocked", gate_stage=stage, gate_reason="max-drawdown")


def test_replays_drawdown_blocked_bar_once_without_lookahead_or_mutations(tmp_path):
    observations, prices = tmp_path / "ledger.db", tmp_path / "quotes.db"
    ledger = DecisionObservationLedger(observations)
    for row in (record(), record(lag=60), record(revision="old"),
                record(MONDAY - timedelta(minutes=5), stage="session"),
                record(MONDAY - timedelta(minutes=10), signal="HOLD"),
                record(MONDAY - timedelta(minutes=15), atr=None)):
        assert ledger.append(row)
    db = database(prices)
    with db:
        for t, price in [(25, 0.57), (30, 0.66), (35, 0.6587), (40, 0.67)]:
            at, seen, bid, ask = quote(t, price)
            db.execute("INSERT INTO practice_quotes VALUES (?,?,?,?,?)",
                       ("AUD_USD", at.isoformat(timespec="microseconds"), seen.isoformat(), bid, ask))
    db.close()
    args = observations, prices, "rev", "a"*64, MULTIPLES
    checkpoint_fixture(observations)
    before = prices.read_bytes(), observations.read_bytes()
    pending = lab.snapshot(*args, MONDAY + timedelta(seconds=32))
    assert pending["AUD_USD"]["status"] == {"invalid": 1, "pending": 1}
    report = lab.snapshot(*args, MONDAY + timedelta(seconds=75))
    assert not report["auto_apply"] and report["paper_only"]
    assert report["AUD_USD"]["status"] == {"invalid": 1, "paired": 1}
    assert report["AUD_USD"]["arms"]["reference"]["pips"] == -14
    assert report["GBP_USD"]["signals"] == 0
    assert before == (prices.read_bytes(), observations.read_bytes())


def test_missing_sources_never_created(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        lab.snapshot(tmp_path / "obs", tmp_path / "quotes", "rev", "a"*64, MULTIPLES, MONDAY)
    assert not list(tmp_path.iterdir())


def test_weekend_and_stale_bars_are_not_entries(tmp_path):
    observations, prices = tmp_path / "ledger.db", tmp_path / "quotes.db"
    ledger = DecisionObservationLedger(observations)
    assert ledger.append(record(MONDAY - timedelta(hours=10)))
    assert ledger.append(record(MONDAY - timedelta(minutes=10), lag=310))
    database(prices).close()
    result = lab.snapshot(observations, prices, "rev", "a"*64, MULTIPLES, MONDAY)
    assert result["AUD_USD"]["status"] == {"weekend": 1, "invalid": 1}
    assert result["AUD_USD"]["arms"]["reference"]["fills"] == 0


@pytest.mark.parametrize("lag", [0.000001, 1, 60])
@pytest.mark.parametrize("previously_session_blocked", [False, True])
def test_historical_snapshot_ignores_later_observations(
    tmp_path, lag, previously_session_blocked
):
    observations, prices = tmp_path / "ledger.db", tmp_path / "quotes.db"
    ledger = DecisionObservationLedger(observations)
    # Establish the schema without adding a qualifying signal.
    assert ledger.append(record(MONDAY - timedelta(minutes=5), signal="HOLD"))
    if previously_session_blocked:
        assert ledger.append(record(stage="session"))
    database(prices).close()
    args = observations, prices, "rev", "a"*64, MULTIPLES
    original = lab.snapshot(*args, MONDAY)
    assert original["AUD_USD"]["signals"] == 0

    assert ledger.append(record(lag=lag))
    checkpoint_fixture(observations)
    before = observations.read_bytes(), prices.read_bytes()
    # A future eligible event must be absent, not counted as an invalid signal.
    assert lab.snapshot(*args, MONDAY) == original
    assert before == (observations.read_bytes(), prices.read_bytes())

    observed = MONDAY + timedelta(seconds=lag)
    current = lab.snapshot(*args, observed)
    assert current["AUD_USD"]["signals"] == 1
    assert current["AUD_USD"]["status"] == {"pending": 1}


@pytest.mark.parametrize("lag", [0, 1.000001])
def test_historical_snapshot_includes_observation_exactly_at_cutoff(tmp_path, lag):
    observations, prices = tmp_path / "ledger.db", tmp_path / "quotes.db"
    ledger = DecisionObservationLedger(observations)
    assert ledger.append(record(lag=lag))
    database(prices).close()
    report = lab.snapshot(
        observations, prices, "rev", "a"*64, MULTIPLES,
        MONDAY + timedelta(seconds=lag),
    )
    assert report["AUD_USD"]["signals"] == 1
    assert report["AUD_USD"]["status"] == {"pending": 1}


@pytest.mark.parametrize("times,cutoff,state,reason,seconds", [
    ([], -1, "pending", "waiting_for_delay", 1),
    ([], 30, "pending", "no_entry_quote", 30),
    ([], 31, "gap", "no_entry_quote", 31),
    ([31], 31, "gap", "late_entry_quote", 31),
    ([0, 5], 35, "pending", "no_next_quote", 30),
    ([0, 5], 36, "gap", "no_next_quote", 31),
    ([0, 5, 36], 36, "gap", "path_gap", 31),
])
def test_audit_explains_first_missing_interval_without_scoring(times, cutoff, state, reason, seconds):
    quotes = [quote(t, 0.66) for t in times]
    args = quotes, MONDAY, MONDAY + timedelta(seconds=cutoff), "BUY", 0.0012, 0.001
    trace = {}
    assert lab.replay(*args, trace=trace) == lab.replay(*args) == (state, {})
    assert trace["reason"] == reason
    assert trace["interval_seconds"] == seconds
    assert "pips" not in trace


def test_receipt_order_exclusion_keeps_first_bad_interval():
    first = quote(0, 0.66)
    later = quote(1, 0.66)
    quotes = [(first[0], later[1], *first[2:]), later]
    trace = {}
    assert lab.replay(quotes, MONDAY, later[1], "BUY", 0.0012, 0.001, trace=trace) == ("gap", {})
    assert trace["reason"] == "receipt_order"
    assert trace["from_utc"] == trace["to_utc"] == later[1].isoformat()


def test_offline_audit_matches_default_snapshot_and_deduplicates_replays(tmp_path):
    observations, prices = tmp_path / "ledger.db", tmp_path / "quotes.db"
    ledger = DecisionObservationLedger(observations)
    row = record()
    assert ledger.append(row)
    assert ledger.append(record(lag=60))
    assert ledger.append(record(MONDAY - timedelta(minutes=10), atr=None))
    db = database(prices)
    with db:
        for t, price in [(30, 0.66), (35, 0.6587)]:
            at, seen, bid, ask = quote(t, price)
            db.execute("INSERT INTO practice_quotes VALUES (?,?,?,?,?)",
                       ("AUD_USD", at.isoformat(timespec="microseconds"), seen.isoformat(), bid, ask))
    db.close()
    args = observations, prices, "rev", "a"*64, MULTIPLES
    checkpoint_fixture(observations)
    before = observations.read_bytes(), prices.read_bytes()
    early = lab.snapshot(*args, MONDAY + timedelta(seconds=34), audit=True)
    cutoff = MONDAY + timedelta(seconds=75)
    current = lab.snapshot(*args, cutoff, audit=True)
    audit = current.pop("audit")
    assert current == lab.snapshot(*args, cutoff)
    assert audit["config"] == "a"*64 and audit["revision"] == "rev"
    invalid, paired = audit["rows"]
    assert invalid["status"] == "invalid" and "pips" not in invalid
    pending = early["audit"]["rows"][1]
    assert pending["opportunity_id"] == paired["opportunity_id"] == row.opportunity_id
    assert pending["status"] == "pending" and "pips" not in pending
    assert paired["status"] == "paired"
    assert paired["observed_at_utc"] == MONDAY.isoformat()
    assert paired["resolved_at_utc"] == quote(35, 0.6587)[1].isoformat()
    assert paired["pips"]["confirm"] is None
    for arm in ("reference", "target_150", "trail"):
        assert paired["pips"][arm] == pytest.approx(-14)
    assert before == (observations.read_bytes(), prices.read_bytes())


def test_monitor_counts_gap_causes_without_exposing_observations(tmp_path):
    observations, prices = tmp_path / "obs", tmp_path / "prices"
    ledger = DecisionObservationLedger(observations)
    assert ledger.append(record())
    database(prices).close()
    report = lab.snapshot(observations, prices, "rev", "a"*64, MULTIPLES,
                          MONDAY + timedelta(minutes=2))
    assert report["AUD_USD"]["gap_reasons"] == {"no_entry_quote": 1}
    assert report["AUD_USD"]["status"] == {"gap": 1}
    assert "audit" not in report
