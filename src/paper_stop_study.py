"""Development-only matched stop comparison. No orders, network or database writes."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import math
import re

from src import paper_lab as lab


START = datetime(2026, 12, 14, tzinfo=timezone.utc)
END = datetime(2027, 1, 11, tzinfo=timezone.utc)
DAY = timedelta(days=1)
FRACTION = 0.75


def compare(quotes, ready, now, side, stop, target):
    """Compare two stops on one as-of filtered path, through reference resolution."""
    first = bisect_left(quotes, (ready,))
    if first == len(quotes):
        return ("no_entry_quote" if now - ready > lab.MAX_GAP else "pending"), None
    _, entered, bid, ask = quotes[first]
    if entered - ready > lab.MAX_GAP:
        return "late_entry_quote", None
    # Round sub-tick subtraction noise so an exact touch counts as a hit.
    tighter = round(stop * FRACTION, 12)
    if round(ask - bid, 12) >= tighter:
        return "spread_at_stop", None
    long = side == "BUY"
    price = ask if long else bid
    previous = entered
    early = None
    stop, target = round(stop, 12), round(target, 12)
    for index in range(first + 1, len(quotes)):
        _, seen, bid, ask = quotes[index]
        if seen <= previous:
            return "receipt_order", None
        if seen - previous > lab.MAX_GAP:
            return "path_gap", None
        previous = seen
        move = round(bid - price if long else price - ask, 12)
        if early is None and move <= -tighter:
            early = move
        if move <= -stop or move >= target or seen - entered >= lab.HORIZON:
            return "paired", (move / lab.PIP, (move if early is None else early) / lab.PIP)
    return ("no_next_quote" if now - previous > lab.MAX_GAP else "pending"), None


def _arm(values):
    losses = [v for v in values if v < 0]
    return {
        **lab._metrics(values), "losses": len(losses),
        "mean_loss_pips": round(sum(losses) / len(losses), 3) if losses else None,
    }


def summary(pairs):
    """Count the entire reversal from a winner to a loss as harm."""
    saved = [b - a for a, b in pairs if a < 0 and b > a]
    winners = [a - b for a, b in pairs if a > 0 and b <= 0]
    return {
        "reference": _arm([a for a, _ in pairs]),
        "tighter": _arm([b for _, b in pairs]),
        "losses_cut": len(saved), "saved_pips": round(sum(saved), 3),
        "wins_lost": len(winners), "winner_damage_pips": round(sum(winners), 3),
        "other_damage_pips": round(sum(a - b for a, b in pairs if b < a <= 0), 3),
        "delta_pips": round(sum(b - a for a, b in pairs), 3),
    }


def _score(row, quotes, now, multiples):
    pair, side, features, closed, observed, _, _ = row
    try:
        seen, close = datetime.fromisoformat(observed), datetime.fromisoformat(closed)
        atr = float(json.loads(features)["atr"])
        stop, target = (atr * value for value in multiples[pair])
        if not (math.isfinite(stop) and math.isfinite(target) and min(stop, target) > 0
                and close <= seen <= now and seen - close < timedelta(minutes=5)):
            return "invalid", None
    except (AttributeError, KeyError, TypeError, OverflowError, ValueError):
        return "invalid", None
    if seen.weekday() >= 5:
        return "weekend", None
    return compare(quotes, seen + lab.DELAY, now, side, stop, target)


def _by_pair(rows, quotes, now, multiples):
    counts, pairs = Counter(), []
    for row in rows:
        status, result = _score(row, quotes, now, multiples)
        counts[status] += 1
        if result is not None:
            pairs.append(result)
    return {"signals": sum(counts.values()), "status": dict(counts), **summary(pairs)}


def snapshots(observations, prices, revision, fingerprint, multiples, now, *, previous=True):
    """One aggregate per UTC bar date and full revision, never pool restarts."""
    if now.utcoffset() is None:
        raise ValueError("aware cutoff required")
    now = now.astimezone(timezone.utc)
    if not START <= now < END:
        return []
    if not (re.fullmatch("[0-9a-f]{40}", revision) and re.fullmatch("[0-9a-f]{64}", fingerprint)):
        raise ValueError("unknown source")
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = max(START, today - DAY) if previous else today
    # Also score earlier builds with the exact same config as retrospective
    # diagnostics. Only the reporting build is a new collection cohort.
    builds = lab._read(observations, """
        SELECT DISTINCT runtime_revision FROM learning_opportunities
        WHERE completed_bar_open_utc >= ? AND completed_bar_open_utc < ?
          AND config_fingerprint = ? AND instrument IN ('AUD_USD', 'GBP_USD')
    """, (start.isoformat(), now.isoformat(), fingerprint))
    revisions = {v for (v,) in builds if re.fullmatch("[0-9a-f]{40}", v)} | {revision}
    groups = {(revision, today): []}
    for build in sorted(revisions):
        for row in lab._signals(observations, build, fingerprint, start, now):
            day = datetime.fromisoformat(row[-1]).astimezone(timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0)
            groups.setdefault((build, day), []).append(row)
    reports = {}
    for build, day in groups:
        reports[build, day] = {
            "version": 1, "paper_only": True, "auto_apply": False,
            "bar_date_utc": day.date().isoformat(), "as_of": now.isoformat(),
            "revision": build[:12], "config": fingerprint[:12],
            "reporter": revision[:12], "prior_revision": build != revision,
            "atr_multiples": multiples, "stop_fraction": FRACTION,
        }
    for pair in lab.PAIRS:
        quotes = lab._quotes(prices, pair, start, now)
        for key, rows in groups.items():
            reports[key][pair] = _by_pair((r for r in rows if r[0] == pair), quotes, now, multiples)
    return list(reports.values())
