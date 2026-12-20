"""Read-only, fixed-entry cost study. No broker, order, settings or tuner interface."""
from bisect import bisect_left
from collections import Counter
from decimal import Decimal
from statistics import median

from src.account_reconciliation import identifier, number, time_key
from src.cohort_scoreboard import _positive, _ticket


ZERO = Decimal(0)
PAIRS = ("AUD_USD", "GBP_USD")
# Half-open entry windows: four weeks each starting Monday midnight Perth.
WINDOWS = (
    ("development", "2026-12-20T16:00:00Z", "2027-01-17T16:00:00Z"),
    ("validation", "2027-01-17T16:00:00Z", "2027-02-14T16:00:00Z"),
    ("forward", "2027-02-14T16:00:00Z", "2027-03-14T16:00:00Z"),
)


def _metrics(values):
    wins = [x for x in values if x > 0]
    losses = [x for x in values if x < 0]
    balance = peak = drawdown = ZERO
    streaks = Counter()
    streak = 0
    for x in values:
        balance += x
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
        if x < 0:
            streak += 1
        elif streak:
            streaks[streak] += 1
            streak = 0
    if streak:
        streaks[streak] += 1
    mean_win = sum(wins) / len(wins) if wins else None
    mean_loss = sum(losses) / len(losses) if losses else None
    return dict(n=len(values), wins=len(wins), losses=len(losses),
                flat=len(values)-len(wins)-len(losses), net_aud=balance,
                win_rate=Decimal(len(wins))/len(values) if values else None,
                mean_win=mean_win, mean_loss=mean_loss,
                median_win=median(wins) if wins else None, median_loss=median(losses) if losses else None,
                payoff=mean_win/-mean_loss if wins and losses else None,
                profit_factor=sum(wins, ZERO)/-sum(losses) if losses else None,
                expectancy_aud=balance/len(values) if values else None,
                max_drawdown_aud=drawdown, loss_streaks=dict(streaks))


def _adverse_pips(t):
    """Only attribute slippage to the actual stop order that closed the trade."""
    order_id, fill_id = _ticket(t.get("exit_order_id")), _ticket(t.get("exit_transaction_id"))
    if (not order_id or not fill_id or int(order_id) >= int(fill_id)
            or t["partial_reductions"] or t["side"] not in ("BUY", "SELL")):
        return None
    matches = [o for o in t["protection_order_history"] if _ticket(o.get("id")) == order_id]
    if len(matches) != 1 or matches[0].get("type") != "STOP_LOSS_ORDER":
        return None
    stop, fill = _positive(matches[0].get("price")), _positive(t.get("exit_price"))
    if stop and fill:
        return (stop-fill) * (10000 if t["side"] == "BUY" else -10000)
    return None


def _economics(rows):
    stats = _metrics([t["closed_net_pl"] for t in rows])
    stops = [t for t in rows if t["exit_reason"] == "STOP_LOSS_ORDER"]
    slips = [p for t in stops if (p := _adverse_pips(t)) is not None]
    gross = sum((t["gross_pl"] for t in rows), ZERO)
    stats.update(
        gross_aud=gross, cost_drag_aud=gross-stats["net_aud"],
        commission_aud=sum((t["commission"] for t in rows), ZERO),
        financing_aud=sum((t["financing"] for t in rows), ZERO),
        guaranteed_fee_aud=sum((t["guaranteed_fee"] for t in rows), ZERO),
        allocated=sum(t["commission_allocation"] != "BROKER_DIRECT" for t in rows),
        gross_wins_lost_to_costs=sum(t["gross_pl"] > 0 >= t["closed_net_pl"] for t in rows),
        stops=len(stops), stops_net_aud=sum((t["closed_net_pl"] for t in stops), ZERO),
        over_20c_net=sum(t["closed_net_pl"] < Decimal("-0.20") for t in stops),
        stop_price_matched=len(slips), adverse_stop_fills=sum(p > 0 for p in slips),
        median_signed_slip_pips=median(slips) if slips else None,
        worst_adverse_pips=max([ZERO, *slips]) if slips else None,
    )
    return stats


def _history(rows):
    # Called only with same-pair outcomes sorted by exact broker close time.
    times, rates = [], []
    for t in rows:
        if t["partial_reductions"] or t["commission_allocation"] != "BROKER_DIRECT":
            continue
        units = number(t["initial_units"])
        if units <= 0 or t["commission"] < 0 or t["guaranteed_fee"] < 0:
            raise ValueError("bad-cost-input")
        debit = t["commission"] + t["guaranteed_fee"] + max(ZERO, -t["financing"])
        times.append(time_key(t["close_timestamp_utc"]))
        rates.append(debit / units)
    return times, rates


def _decision(t, history):
    # No current fill price, P/L, fees, exit metadata or post-fill risk as predictors.
    flags = t["journal_context"].get("gating_flags")
    target = t.get("requested_target_on_fill")
    if not isinstance(flags, dict) or not isinstance(target, dict) or "distance" in target:
        return "no_plan"
    price = _positive(flags.get("signal_price"))
    factor = _positive(flags.get("pre_order_loss_factor"))
    take_profit = _positive(target.get("price"))
    if not (price and factor and take_profit and t["side"] in ("BUY", "SELL")):
        return "no_plan"
    # Loss-side conversion is a sizing proxy, not a promised proceeds rate.
    reward = (take_profit - price) * (1 if t["side"] == "BUY" else -1) * factor
    try:
        sent = time_key(flags.get("submitted_at_utc"))
    except ValueError:
        return "no_plan"
    if reward <= 0 or not 0 <= time_key(t["entry_timestamp_utc"]) - sent <= 30:
        return "no_plan"
    times, rates = history
    end = bisect_left(times, sent)
    if end < 20:
        return "cold_start"
    return "skip" if median(rates[end-20:end]) * 4 >= reward else "keep"


def _compare(rows, histories):
    counts = Counter()
    baseline, replay = [], []
    avoided = missed = ZERO
    for t in rows:
        decision = _decision(t, histories[t["instrument"]])
        counts[decision] += 1
        pnl = t["closed_net_pl"]
        baseline.append(pnl)
        if decision == "skip":
            avoided += max(-pnl, ZERO)
            missed += max(pnl, ZERO)
            replay.append(ZERO)
        else:
            # Unscored entries stay at Champion P/L, not a retrospectively chosen subset.
            replay.append(pnl)
    scored = counts["skip"] + counts["keep"]
    enough = scored >= 200 and 10 * scored >= 9 * len(rows) and counts["skip"] >= 20
    return dict(decisions=dict(counts), scored=scored, sample_floor_met=enough,
                loss_avoided_aud=avoided, winner_cost_aud=missed, delta_aud=avoided-missed,
                champion=_metrics(baseline), paper_per_original_entry=_metrics(replay))


def cost_reports(trades, as_of):
    """Aggregate only verified, journal-matched practice history; never feed execution."""
    now = time_key(as_of)
    matched = [t for t in trades if t["instrument"] in PAIRS
               and (t.get("journal_context") or {}).get("run_tag") == "MINI_RUN"
               and time_key(t["entry_timestamp_utc"]) <= now]
    if len({identifier(t["trade_id"]) for t in matched}) != len(matched):
        raise ValueError("duplicate-trade")
    closed = []
    for t in matched:
        if not t["close_timestamp_utc"] or time_key(t["close_timestamp_utc"]) > now:
            continue
        if (time_key(t["close_timestamp_utc"]) < time_key(t["entry_timestamp_utc"])
                or t["closed_net_pl"] != t["gross_pl"] + t["financing"] - t["commission"] - t["guaranteed_fee"]):
            raise ValueError("invalid-close")
        closed.append(t)
    closed.sort(key=lambda t: (time_key(t["close_timestamp_utc"]), identifier(t["trade_id"])))
    base = dict(schema="cost-replay.v1", as_of_utc=as_of, status="RESEARCH_ONLY",
                scope="MINI_RUN:AUD_USD+GBP_USD", currency="AUD")
    histories = {pair: _history([t for t in closed if t["instrument"] == pair]) for pair in PAIRS}
    recent = closed[-80:]
    reports = [dict(base, window="last80", group="combined", **_economics(recent))]
    for pair in PAIRS:
        rows = [t for t in recent if t["instrument"] == pair]
        if rows:
            reports.append(dict(base, window="last80", group=pair, **_economics(rows)))
    for label, start, end in WINDOWS:
        lower, upper = time_key(start), time_key(end)
        if now < lower:
            continue
        entries = {t["trade_id"] for t in matched if lower <= time_key(t["entry_timestamp_utc"]) < upper}
        rows = [t for t in closed if t["trade_id"] in entries]
        window = dict(base, window=label, entries=len(entries), closed=len(rows),
                      complete=now >= upper and len(rows) == len(entries))
        if label != "development" and not window["complete"]:
            reports.append(dict(window, comparison="WITHHELD"))
            continue
        reports.append(dict(window, group="combined", **_compare(rows, histories)))
        for pair in PAIRS:
            subset = [t for t in rows if t["instrument"] == pair]
            if subset:
                reports.append(dict(window, group=pair, **_compare(subset, histories)))
    return reports
