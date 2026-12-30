"""Exercise the learning bridge against the actual private digest publisher."""

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from src import practice_history, research_digest
from src.learning_cohort import load_clean_outcomes
from src.learning_review import build_learning_review, validate_learning_review
from src.trade_journal import TradeJournal


def publish_test_costs(root, journal, now, monkeypatch, *, tag="MINI_RUN",
                       start="2026-07-13T12:47:00+00:00", revision="abc1234", charges=None):
    """Publish a synthetic, same-account snapshot without contacting a broker."""
    account = "private-practice-fixture"
    for key, value in {
        "MODE": "demo", "OANDA_ENV": "practice", "OANDA_ACCOUNT_ID": account,
        "RENDER_GIT_COMMIT": revision, "ADAPTIVE_RUN_TAG": tag,
        "ADAPTIVE_WINDOW_START_UTC": start, "SHADOW_LEARNING_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, value)
    fingerprint = hashlib.sha256(account.encode()).hexdigest()[:16]
    folder = root / "memory" / "oanda-practice" / fingerprint / "enriched"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for outcome in load_clean_outcomes(journal, run_tag=tag, entry_start_utc=start, as_of_utc=now):
        fees = (charges or {}).get(outcome.trade_id, {})
        gross = Decimal(str(outcome.realized_pnl_ccy))
        commission = Decimal(fees.get("commission", "0"))
        financing = Decimal(fees.get("financing", "0"))
        guarantee = Decimal(fees.get("guaranteed_fee", "0"))
        rows.append({
            "trade_id": outcome.trade_id, "instrument": outcome.instrument, "side": outcome.side,
            "entry_timestamp_utc": outcome.entry_timestamp_utc,
            "close_timestamp_utc": outcome.exit_timestamp_utc, "journal_context": {"run_tag": tag},
            "commission_allocation": "BROKER_DIRECT", "gross_pl": str(gross),
            "financing": str(financing), "commission": str(commission), "guaranteed_fee": str(guarantee),
            "closed_net_pl": str(gross + financing - commission - guarantee),
            "spread_cost": "0.03",  # Diagnostic only. The fills already include spread.
        })
    stamp = now.isoformat()
    cursor = str(len(rows) * 2 + 1)
    review = {
        "schema": practice_history.SCHEMA, "ledger_status": "VERIFIED", "currency": "AUD",
        "account_fingerprint": fingerprint, "generated_at_utc": stamp, "last_transaction_id": cursor,
        "closed": {"trades": len(rows)}, "open_trade_count": 0, "journal_context_matches": len(rows),
    }
    with sqlite3.connect(folder / "history.sqlite") as db:
        db.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
        db.executemany("INSERT INTO state VALUES (?,?)",
                       [("review", json.dumps(review)), ("last_transaction_id", cursor)])
        db.execute("CREATE TABLE trade_review (trade_id TEXT PRIMARY KEY, record_json TEXT)")
        db.executemany("INSERT INTO trade_review VALUES (?,?)",
                       [(row["trade_id"], json.dumps(row)) for row in rows])
    (folder / "review.json").write_text(json.dumps(review))
    (folder / "status.json").write_text(json.dumps({
        "status": "VERIFIED", "last_success_utc": stamp, "last_transaction_id": cursor,
        "schema": practice_history.SCHEMA,
    }))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    with monkeypatch.context() as clock:
        clock.setattr(research_digest, "datetime", Clock)
        report = research_digest.publish_digest(root, journal, review)
    assert report["comparison"]["status"] == "COMPLETE_JOIN"
    return folder


@pytest.fixture
def cost_snapshot(tmp_path, monkeypatch):
    from test_learning_review import _closed_trade

    now = datetime.now(timezone.utc)
    journal = TradeJournal(tmp_path / "trade_journal.db")
    # Six GBP wins and a flat after fees in training. The last three closes
    # gross +0.40 but net +0.30, -0.40, -0.20 after all signed charges.
    charges = {str(i): {"commission": "0.10"} for i in range(1, 9)}
    charges["7"] = {"commission": "0.05"}
    charges["9"] = {"commission": "0.45", "financing": "-0.04", "guaranteed_fee": "0.01"}
    charges["10"] = {"commission": "0.15", "financing": "0.05"}
    for i, gross in enumerate([0.20] * 6 + [0.05, 0.40, 0.10, -0.10], start=1):
        _closed_trade(journal, str(i), instrument="AUD_USD" if 7 <= i <= 9 else "GBP_USD",
                      pnl=gross, exit_at=now - timedelta(minutes=11 - i))
    folder = publish_test_costs(tmp_path, journal.path, now, monkeypatch, charges=charges)
    return journal.path, now, folder


def test_net_pair_and_shadow_signs_factor_and_drawdown(cost_snapshot):
    journal, now, _ = cost_snapshot
    review = build_learning_review(journal, source_revision="abc1234",
                                   observed_at=now + timedelta(seconds=5))
    assert validate_learning_review(review)
    aud, gbp = review["pair_performance"]
    assert (aud["sample_count"], aud["wins"], aud["losses"], aud["flat"]) == (3, 1, 1, 1)
    assert aud["closed_net_pnl_aud"] == pytest.approx(-0.1)
    assert aud["profit_factor"] == pytest.approx(0.75)
    assert aud["max_drawdown_aud"] == pytest.approx(0.4)
    assert gbp["closed_net_pnl_aud"] == pytest.approx(0.4)
    analysis = review["challenger_review"]
    assert datetime.fromisoformat(analysis["evidence_generated_at_utc"]) == now.replace(microsecond=0)
    baseline = analysis["baseline_validation"]
    assert baseline["trades"] == 3
    assert baseline["closed_net_pnl_aud"] == pytest.approx(-0.3)
    assert baseline["expectancy_aud"] == pytest.approx(-0.1)
    assert baseline["profit_factor"] == pytest.approx(0.5)
    assert baseline["max_drawdown_aud"] == pytest.approx(0.6)
    by_name = {item["candidate_id"]: item for item in analysis["candidates"]}
    assert "momentum_50" not in by_name  # RSI is unknown in this deliberately sparse journal.
    aud_only = by_name["aud_only"]
    assert aud_only["train"]["closed_net_pnl_aud"] == 0
    assert aud_only["validation"]["trades"] == 2
    assert aud_only["validation"]["closed_net_pnl_aud"] == pytest.approx(-0.1)
    assert aud_only["validation"]["profit_factor"] == pytest.approx(0.75)
    assert aud_only["validation"]["max_drawdown_aud"] == pytest.approx(0.4)
    assert not analysis["readiness"]["auto_promotion_permitted"]
    assert "private-practice-fixture" not in json.dumps(review)


@pytest.mark.parametrize("fault", [
    "missing-status", "failed-history", "missing-digest", "failed-digest", "changed-digest",
    "missing-marker", "incomplete-join",
    "wrong-cursor", "stale", "future", "other-account", "other-revision", "other-tag",
    "other-start", "live",
])
def test_no_gross_fallback_for_invalid_cost_evidence(cost_snapshot, monkeypatch, fault):
    journal, now, folder = cost_snapshot
    research = journal.parent / "memory" / "research"
    status = folder / "status.json"
    revision = "abc1234"
    observed = now + timedelta(seconds=5)
    if fault == "missing-status":
        status.unlink()
    elif fault == "failed-history":
        status.write_text(json.dumps({"ledger_status": "UNVERIFIED"}))
    elif fault == "missing-digest":
        (research / "digest.json").unlink()
    elif fault == "failed-digest":
        (research / "digest-status.json").write_text(json.dumps({"status": "UNAVAILABLE"}))
    elif fault == "changed-digest":
        path = research / "digest.json"
        payload = json.loads(path.read_text())
        payload["comparison"]["recent_by_pair"]["AUD_USD"].update(net_pl_aud="0.55", cost_drag_aud="0")
        path.write_text(json.dumps(payload))
    elif fault == "missing-marker":
        path = research / "digest-status.json"
        marker = json.loads(path.read_text())
        del marker["learning_snapshot_id"]
        path.write_text(json.dumps(marker))
    elif fault == "incomplete-join":
        # Publish a correctly stamped digest for which one gross result no
        # longer agrees with the ledger. A valid stamp alone must not suffice.
        with sqlite3.connect(journal) as db:
            db.execute("UPDATE trades SET realized_pnl_ccy=99 WHERE trade_id='9'")
        report = research_digest.publish_digest(journal.parent, journal,
                                                json.loads((folder / "review.json").read_text()))
        assert report["comparison"]["status"] == "INCOMPLETE_JOIN"
        observed = datetime.now(timezone.utc) + timedelta(seconds=5)
    elif fault == "wrong-cursor":
        status.write_text(json.dumps({**json.loads(status.read_text()), "last_transaction_id": "999"}))
    elif fault == "stale":
        observed = now + timedelta(seconds=4501)
    elif fault == "future":
        observed = now - timedelta(seconds=1)
    elif fault == "other-account":
        monkeypatch.setenv("OANDA_ACCOUNT_ID", "different-fixture")
    elif fault == "other-revision":
        revision = "def5678"
    elif fault == "other-tag":
        monkeypatch.setenv("ADAPTIVE_RUN_TAG", "OTHER")
    elif fault == "other-start":
        monkeypatch.setenv("ADAPTIVE_WINDOW_START_UTC", "2026-07-14T00:00:00Z")
    elif fault == "live":
        monkeypatch.setenv("OANDA_ENV", "live")
    review = build_learning_review(journal, source_revision=revision, observed_at=observed)
    assert validate_learning_review(review)
    assert all(pair["closed_net_pnl_aud"] is None for pair in review["pair_performance"])
    comparison = review["challenger_review"]
    assert comparison["baseline_validation"]["closed_net_pnl_aud"] is None
    assert not comparison["candidates"]
    assert comparison["readiness"]["state"] == "unavailable"


def test_pairs_keep_verified_cutoff_even_with_shadow_disabled(cost_snapshot):
    journal, now, _ = cost_snapshot
    review = build_learning_review(journal, source_revision="abc1234",
                                   observed_at=now + timedelta(seconds=5), shadow_enabled=False)
    assert validate_learning_review(review)
    assert review["pair_performance"][0]["closed_net_pnl_aud"] == pytest.approx(-0.1)
    challenger = review["challenger_review"]
    assert challenger["evidence_revision"] == "abc1234"
    assert datetime.fromisoformat(challenger["evidence_generated_at_utc"]) == now.replace(microsecond=0)
    assert challenger["candidates"] == []
    assert review["learning_status"]["shadow_learning"]["state"] == "disabled"


def test_matching_legacy_shadow_totals_cannot_override_verified_costs(cost_snapshot):
    journal, now, _ = cost_snapshot
    legacy = journal.parent / "shadow_learning_report.json"
    legacy.write_text(json.dumps({
        "generated_utc": now.isoformat(), "evidence_revision": "abc1234",
        "baseline": {"validation": {"trades": 3, "net_profit": 0.4}},
    }))
    review = build_learning_review(journal, shadow_report_path=legacy, source_revision="abc1234",
                                   observed_at=now + timedelta(seconds=5))
    assert review["challenger_review"]["baseline_validation"]["closed_net_pnl_aud"] == pytest.approx(-0.3)
