"""Private fixture snapshots and the demo observer boundary."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from src import paper_lab as lab
from src import paper_stop_study as study
from src.decision_observer import DecisionObservationDraft, DecisionObservationLedger
from src.gold_quote_history import database


AT = datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc)
BUILD, PRIOR, CONFIG = "a" * 40, "b" * 40, "c" * 64
MULTIPLES = {pair: (1.2, 1.0) for pair in lab.PAIRS}


def record(ledger, at=AT, lag=0, rev=BUILD, config=CONFIG, atr=0.001, stage="risk"):
    draft = DecisionObservationDraft(
        instrument="AUD_USD", timeframe="M5", completed_bar_open_utc=at - timedelta(minutes=5),
        completed_bar_close_utc=at, observed_at_utc=at + timedelta(seconds=lag),
        runtime_signal="BUY", runtime_signal_reason="fixture", market_active=True,
        observer_signal="BUY", observer_signal_reason="fixture", completed_diagnostics={"atr": atr},
        runtime_revision=rev, config_fingerprint=config,
    )
    draft.set_session(mode="SOFT", name="london")
    row = draft.finalize(outcome="blocked", gate_stage=stage, gate_reason="fixture")
    assert ledger.append(row)
    return row.opportunity_id


def sample(db, seconds, bid, lag=0):
    at = AT + timedelta(seconds=seconds)
    db.execute("INSERT INTO practice_quotes VALUES (?,?,?,?,?)",
               ("AUD_USD", at.isoformat(timespec="microseconds"),
                (at + timedelta(seconds=lag)).isoformat(), bid, bid + 0.0001))


def test_report_buckets_by_bar_open_across_midnight_and_never_merges_revisions(tmp_path):
    obs, px = tmp_path / "events.db", tmp_path / "quotes.db"
    ledger = DecisionObservationLedger(obs)
    private_id = record(ledger)
    record(ledger, lag=60)
    record(ledger, at=AT + timedelta(minutes=5))
    record(ledger, rev=PRIOR)
    record(ledger, rev="d"*40, config="e"*64)
    record(ledger, rev="unsafe-source")
    record(ledger, at=AT - timedelta(minutes=20), stage="session")
    record(ledger, at=AT - timedelta(minutes=15), atr=None)
    record(ledger, at=AT - timedelta(minutes=10), lag=300)
    with closing(database(px)) as db, db:
        sample(db, 29, 0.59)
        sample(db, 30, 0.66)
        sample(db, 31, 0.6580, lag=16)  # too stale
        sample(db, 35, 0.6591)
        sample(db, 40, 0.6612, lag=5)
        sample(db, 330, 0.66)
        sample(db, 335, 0.6587)
    for path in (obs, px):
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    before = obs.read_bytes(), px.read_bytes()
    args = obs, px, BUILD, CONFIG, MULTIPLES
    # The broker timestamp alone does not make the recovery visible.
    early = study.snapshots(*args, AT + timedelta(seconds=42))
    assert len(early) == 3
    old = next(r for r in early if r["prior_revision"])
    assert old["AUD_USD"]["status"] == {"pending": 1}
    assert old["AUD_USD"]["tighter"]["fills"] == 0
    assert old["revision"] == PRIOR[:12]
    now = AT + timedelta(minutes=6)
    reports = study.snapshots(*args, now)
    assert reports == study.snapshots(*args, now)
    assert len(reports) == 3
    assert all(r["paper_only"] and not r["auto_apply"] for r in reports)
    assert all(r["GBP_USD"]["signals"] == 0 for r in reports)
    assert private_id not in json.dumps(reports)
    assert "unsafe-source" not in json.dumps(reports)
    days = {r["bar_date_utc"]: r["AUD_USD"] for r in reports if not r["prior_revision"]}
    yesterday, today = days["2026-12-29"], days["2026-12-30"]
    assert yesterday["status"] == {"paired": 1, "invalid": 2}
    assert yesterday["wins_lost"] == 1 and yesterday["delta_pips"] == -21
    assert today["status"] == {"paired": 1}
    assert today["reference"]["pips"] == today["tighter"]["pips"] == -14
    assert study.snapshots(*args, now, previous=False) == [reports[0]]
    assert before == (obs.read_bytes(), px.read_bytes())


def test_no_access_outside_development_no_missing_file_creation(tmp_path):
    args = tmp_path / "obs", tmp_path / "px", BUILD, CONFIG, MULTIPLES
    for now in (study.START - timedelta(seconds=1), study.END, study.END + timedelta(days=40)):
        assert study.snapshots(*args, now) == []
    with pytest.raises(ValueError):
        study.snapshots(*args, AT.replace(tzinfo=None))
    with pytest.raises(ValueError):
        study.snapshots(*args[:2], "unknown", CONFIG, MULTIPLES, AT)
    with pytest.raises(sqlite3.OperationalError):
        study.snapshots(*args, AT)
    assert not list(tmp_path.iterdir())


def test_monitor_failures_do_not_change_v1_or_leak_details(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("sensitive fixture")

    monkeypatch.setattr(lab, "snapshot", lambda *args: {"version": 1})
    monkeypatch.setattr(study, "snapshots", fail)
    monkeypatch.setattr(lab.time, "sleep", fail)
    with pytest.raises(RuntimeError):
        lab.monitor(None, None, BUILD, CONFIG, MULTIPLES)
    assert capsys.readouterr().out.splitlines() == [
        '[PAPER-LAB] {"version":1}', "[PAPER-STOP] unavailable error=RuntimeError"]
