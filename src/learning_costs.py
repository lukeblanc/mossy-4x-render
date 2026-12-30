"""Read-only source for the learning bridge's after-cost AUD metrics.

Use the same verified join as the research digest. No journal-only fallback,
broker calls or changes to the adaptive tuner, shadow learner or risk engine.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from src.account_reconciliation import number, timestamp
from src.research_digest import PAIRS, PAIR_WINDOW_SIZE, SCHEMA, learning_snapshot_id


def _read(path: Path) -> dict:
    if path.stat().st_size > 2_000_000:
        raise ValueError("oversize-summary")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invalid-summary")
    return data


def _metrics(row: dict) -> dict:
    """Translate one net digest block to the existing review gate inputs."""
    n, wins, losses = row["trades"], row["wins"], row["losses"]
    if not all(type(x) is int and x >= 0 for x in (n, wins, losses)) or wins + losses > n:
        raise ValueError("invalid-counts")
    net = number(row["net_pl_aud"])
    if net != number(row["gross_pl_aud"]) - number(row["cost_drag_aud"]):
        raise ValueError("invalid-net")
    return dict(trades=n, wins=wins, losses=losses, win_rate=wins / n if n else None,
                net_pl_aud=str(net), expectancy=str(net / n) if n else None,
                profit_factor=row["profit_factor"], max_drawdown=row["closed_trade_drawdown_aud"])


def _to_report(digest: dict, tag: str, start: str) -> dict:
    comp = digest["comparison"]
    total = comp["matched_trades"]
    early, later = comp["early"]["trades"], comp["later"]["trades"]
    if (comp["status"] != "COMPLETE_JOIN" or comp["omitted_trades"] != 0
            or not 0 < total == comp["eligible_trades"] == comp["full"]["trades"] == early + later
            or total > digest["archive_closed_trades"]):
        raise ValueError("incomplete-cohort")
    pairs = {pair: _metrics(comp["recent_by_pair"][pair]) for pair in PAIRS}
    if any(row["trades"] > min(total, PAIR_WINDOW_SIZE) for row in pairs.values()):
        raise ValueError("invalid-pair-window")
    # These are descriptive broker-close 70/30 results. Never transplant the
    # independently timed journal-only shadow report's counts or recommendations.
    candidates = []
    for item in comp["candidates"]:
        if item["status"] != "HISTORICAL_ONLY" or item["missing_features"]:
            continue
        train, validation = _metrics(item["early"]), _metrics(item["later"])
        if train["trades"] > early or validation["trades"] > later:
            raise ValueError("invalid-candidate-counts")
        candidates.append(dict(name=item["name"], train=train, validation=validation,
                               validation_coverage=validation["trades"] / later if later else 0.0))
    return dict(generated_utc=digest["history_generated_at_utc"],
                evidence_revision=digest["worker_revision"], cohort_start_utc=start,
                cohort_run_tag=tag, instruments=PAIRS, total_clean_trades=total,
                train_trades=early, validation_trades=later, pairs=pairs,
                baseline={"validation": _metrics(comp["later"])}, candidates=candidates)


def read_learning_costs(journal: Path, now: datetime, tag: str, start: str) -> dict | None:
    """Read a single current, complete practice snapshot or withhold money."""
    account = os.getenv("OANDA_ACCOUNT_ID") or os.getenv("ACCOUNT_ID")
    if not account or os.getenv("MODE") != "demo" or os.getenv("OANDA_ENV") != "practice":
        return None
    fingerprint = hashlib.sha256(account.encode()).hexdigest()[:16]
    memory = journal.parent / "memory"
    history_path = memory / "oanda-practice" / fingerprint / "enriched" / "status.json"
    status_path = memory / "research" / "digest-status.json"
    try:
        history, status = _read(history_path), _read(status_path)
        if history.get("status") != "VERIFIED" or status.get("status") != "AVAILABLE":
            return None
        digest = _read(status_path.with_name("digest.json"))
        cutoff = history["last_success_utc"]
        if (digest["schema"] != SCHEMA or digest["status"] != "RESEARCH_ONLY"
                or digest["account_currency"] != "AUD" or digest["execution_enabled"] is not False
                or digest["promotion_allowed"] is not False
                or digest["generated_at_utc"] != status["generated_at_utc"]
                or digest["history_generated_at_utc"] != cutoff
                or not timestamp(cutoff) <= timestamp(digest["generated_at_utc"]) <= now
                or (now - timestamp(cutoff)).total_seconds() > 4500):
            return None
        marker = learning_snapshot_id(digest, fingerprint, history["last_transaction_id"], tag, start)
        if marker != status["learning_snapshot_id"]:
            return None
        report = _to_report(digest, tag, start)
        # A failed sync can leave the previous successful files in place.
        if _read(history_path) != history or _read(status_path) != status:
            return None
        return report
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        return None
