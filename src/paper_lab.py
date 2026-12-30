"""Practice signal study. Reads only local SQLite snapshots; cannot route orders."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import math
import sqlite3
import time


PAIRS = ("AUD_USD", "GBP_USD")
PIP = 0.0001
MAX_GAP = timedelta(seconds=30)
DELAY = timedelta(seconds=30)
HORIZON = timedelta(minutes=30)
ARMS = ("reference", "target_150", "trail", "confirm")


def _read(path, query, params):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                 uri=True, timeout=0.05)) as db:
        return db.execute(query, params).fetchall()


def _quotes(path, pair, start, now):
    # The recorder stores UTC microseconds, keyed by (instrument, broker_at).
    rows = _read(path, """
        SELECT broker_at, received_at, bid, ask FROM practice_quotes
        WHERE instrument=? AND broker_at>=? AND broker_at<=?
        ORDER BY broker_at
    """, (pair, start.isoformat(timespec="microseconds"), now.isoformat(timespec="microseconds")))
    quotes = []
    for stamp, received, bid, ask in rows:
        at, seen = datetime.fromisoformat(stamp), datetime.fromisoformat(received)
        if (seen <= now and 0 <= (seen - at).total_seconds() <= 15
                and 0 < bid <= ask and math.isfinite(ask)):
            quotes.append((at, seen, bid, ask))
    return quotes


def _trace_gap(trace, reason, start, end):
    if trace is not None:
        trace.update(reason=reason, from_utc=start.isoformat(), to_utc=end.isoformat(),
                     interval_seconds=(end - start).total_seconds())


def replay(quotes, ready, now, side, stop, target, *, trace=None):
    """End a paired sample only when all four alternatives resolve on valid quotes."""
    direction = 1 if side == "BUY" else -1
    first = bisect_left(quotes, (ready,))
    if first == len(quotes):
        if now < ready:
            _trace_gap(trace, "waiting_for_delay", now, ready)
        else:
            _trace_gap(trace, "no_entry_quote", ready, now)
        return ("gap" if now - ready > MAX_GAP else "pending"), {}
    _, entered, bid, ask = quotes[first]
    if entered - ready > MAX_GAP:
        _trace_gap(trace, "late_entry_quote", ready, entered)
        return "gap", {}
    if ask - bid >= stop:
        return "spread_at_stop", {}
    if trace is not None:
        trace["entered_at_utc"] = entered.isoformat()
    price = ask if direction == 1 else bid
    previous = entered
    trail_stop = -stop
    confirmed = None
    results = {}
    for index in range(first + 1, len(quotes)):
        _, seen, bid, ask = quotes[index]
        if not previous < seen <= previous + MAX_GAP:
            _trace_gap(trace, "receipt_order" if seen <= previous else "path_gap", previous, seen)
            return "gap", {}
        previous = seen
        elapsed = seen - entered
        close = bid if direction == 1 else ask
        move = direction * (close - price)
        expired = elapsed >= HORIZON
        # Use the observed liquidation price, not a perfect fill at the stop.
        if move <= -stop or move >= target or expired:
            results.setdefault("reference", move / PIP)
        if move <= -stop or move >= 1.5 * target or expired:
            results.setdefault("target_150", move / PIP)
        if move >= target:
            trail_stop = max(trail_stop, move - 0.5 * target)
        if move <= trail_stop or expired:
            results.setdefault("trail", move / PIP)

        if "confirm" not in results:
            if confirmed is not None:
                changed = direction * (close - confirmed)
                if changed <= -stop or changed >= target or expired:
                    results["confirm"] = changed / PIP
            elif elapsed > timedelta(minutes=1) or move <= -stop:
                results["confirm"] = None  # skipped signal, zero return, not a win
            elif move > 0 and ask - bid < stop:
                confirmed = ask if direction == 1 else bid
        if len(results) == len(ARMS):
            if trace is not None:
                trace["resolved_at_utc"] = seen.isoformat()
                trace["pips"] = results.copy()
            return "paired", results
    _trace_gap(trace, "no_next_quote", previous, now)
    return ("gap" if now - previous > MAX_GAP else "pending"), {}


def _signals(path, revision, fingerprint, start, now):
    # One completed bar can have many one-minute decision events. Keep the first
    # observation that cleared session gating, even when drawdown blocked entry.
    # Later observations must not change a snapshot taken at an earlier cutoff.
    return _read(path, """
        SELECT o.instrument, o.observer_signal, o.features_json,
               o.completed_bar_close_utc, MIN(e.observed_at_utc),
               o.opportunity_id, o.completed_bar_open_utc
        FROM learning_opportunities AS o
        CROSS JOIN runtime_decision_events AS e ON e.opportunity_id=o.opportunity_id
        WHERE o.completed_bar_open_utc>=? AND o.completed_bar_open_utc<?
          AND e.observed_at_utc<=?
          AND o.runtime_revision=? AND o.config_fingerprint=?
          AND o.instrument IN ('AUD_USD','GBP_USD')
          AND o.observer_signal IN ('BUY','SELL') AND e.market_active=1
          AND e.gate_stage NOT IN ('session','cycle','weekend')
          AND e.session_name NOT IN ('UNKNOWN','')
        GROUP BY o.opportunity_id ORDER BY o.completed_bar_open_utc
    """, (start.isoformat(), now.isoformat(), now.isoformat(), revision, fingerprint))


def _metrics(values):
    filled = [v for v in values if v is not None]
    return {
        "fills": len(filled), "wins": sum(v > 0 for v in filled),
        "pips": round(sum(filled), 3),
        "stress_pips": round(sum(filled) - 0.5 * len(filled), 3),
    }


def snapshot(observations, prices, revision, fingerprint, multiples, now, *, audit=False):
    """Rolling, reproducible cohort, not incremental trade counts or account P&L."""
    now = now.astimezone(timezone.utc)
    start = now - timedelta(hours=24)
    rows = _signals(observations, revision, fingerprint, start, now)
    report = {
        "version": 1, "paper_only": True, "auto_apply": False,
        "revision": revision[:12], "config": fingerprint[:12],
        "as_of": now.isoformat(), "hours": 24, "atr_multiples": multiples,
    }
    # Opt in only on offline copies. Never emit individual rows in monitor().
    if audit:
        report["audit"] = {"revision": revision, "config": fingerprint, "rows": []}
    for pair in PAIRS:
        quotes = _quotes(prices, pair, start, now)
        counts = Counter()
        gaps = Counter()
        samples = {name: [] for name in ARMS}
        for instrument, side, features, closed, observed, opportunity_id, opened in rows:
            if instrument != pair:
                continue
            trace = {}
            if audit:
                trace = {
                    "opportunity_id": opportunity_id, "instrument": pair, "side": side,
                    "bar_open_utc": opened, "observed_at_utc": observed,
                }
                report["audit"]["rows"].append(trace)
            try:
                seen = datetime.fromisoformat(observed)
                close = datetime.fromisoformat(closed)
                atr = float(json.loads(features)["atr"])
                stop, target = (atr * value for value in multiples[pair])
                if not (math.isfinite(stop) and math.isfinite(target) and min(stop, target) > 0):
                    raise ValueError("distances")
                if not (close <= seen <= now and seen - close < timedelta(minutes=5)):
                    raise ValueError("stale bar")
            except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
                state, outcomes = "invalid", {}
            else:
                if seen.weekday() >= 5:
                    state, outcomes = "weekend", {}
                else:
                    state, outcomes = replay(quotes, seen + DELAY, now, side, stop, target,
                                             trace=trace)
            if state == "gap":
                gaps[trace["reason"]] += 1
            if audit:
                trace["status"] = state
            counts[state] += 1
            for name, value in outcomes.items():
                samples[name].append(value)
        report[pair] = {
            "quotes": len(quotes), "signals": sum(counts.values()), "status": dict(counts),
            "gap_reasons": dict(gaps),
            "arms": {name: _metrics(values) for name, values in samples.items()},
        }
    return report


def monitor(observations, prices, revision, fingerprint, multiples):
    first_stop_report = True
    while True:
        cutoff = datetime.now(timezone.utc)
        try:
            report = snapshot(observations, prices, revision, fingerprint, multiples,
                              cutoff)
            print("[PAPER-LAB] " + json.dumps(report, separators=(",", ":"), allow_nan=False),
                  flush=True)
        except Exception as exc:
            # Newly provisioned databases can be absent until the first write.
            print(f"[PAPER-LAB] unavailable error={type(exc).__name__}", flush=True)
        # Independent development report, isolated even if its module cannot load.
        try:
            from src.paper_stop_study import snapshots
            reports = snapshots(observations, prices, revision, fingerprint, multiples, cutoff,
                                previous=first_stop_report or cutoff.hour < 2)
            for item in reports:
                print("[PAPER-STOP] " + json.dumps(item, separators=(",", ":"), allow_nan=False),
                      flush=True)
            first_stop_report = False
        except Exception as exc:
            print(f"[PAPER-STOP] unavailable error={type(exc).__name__}", flush=True)
        time.sleep(300)
