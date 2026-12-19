"""Research only: compare the tuner's exact journal cohort with verified practice closes."""
import os
from collections import Counter, defaultdict
from decimal import Decimal

from src.account_reconciliation import number, timestamp
from src.learning_cohort import DEFAULT_LEARNING_COHORT_START_UTC, load_clean_outcomes


def _stats(rows):
    net = [t["closed_net_pl"] for t in rows]
    wins, losses = [x for x in net if x > 0], [x for x in net if x < 0]
    gross = sum((t["gross_pl"] for t in rows), Decimal(0))
    total = sum(net, Decimal(0))
    return dict(wins=len(wins), losses=len(losses), flat=net.count(0),
                gross_aud=gross, net_aud=total, cost_drag_aud=gross-total,
                mean_win_aud=sum(wins)/len(wins) if wins else None,
                mean_loss_aud=sum(losses)/len(losses) if losses else None,
                allocated_commission_trades=sum(t["commission_allocation"] == "ALLOCATED_BY_UNITS"
                                                for t in rows))


def _positive(value):
    try:
        amount = number(value)
        return amount if amount > 0 else None
    except ValueError:
        return None


def _ticket(value):
    token = str(value)
    return token if token.isascii() and token.isdigit() and not token.startswith("0") else None


def _price_r(t):
    # This worker submits a stop distance, not an absolute stop price. Measure
    # price movement relative to the original request, never a replacement stop.
    if t.get("partial_reductions") != 0 or t.get("side") not in {"BUY", "SELL"}:
        return None
    stop = t.get("requested_stop_on_fill")
    entry, exit_price = _positive(t.get("entry_price")), _positive(t.get("exit_price"))
    if not isinstance(stop, dict) or entry is None or exit_price is None:
        return None
    sign = 1 if t["side"] == "BUY" else -1
    price = _positive(stop.get("price"))
    distance = _positive(stop.get("distance"))
    if ("price" in stop and price is None) or ("distance" in stop and distance is None):
        return None
    if price is not None:
        implied = sign * (entry - price)
        if distance is not None and distance != implied:
            return None
        distance = implied
    if distance and distance > 0 and entry - sign * distance > 0:
        return sign * (exit_price - entry) / distance
    return None


def _planned_risk(t):
    # Missing historical verification stays unknown. The current cash limit is
    # neither the original sizing decision nor a guaranteed after-cost loss.
    flags = (t.get("journal_context") or {}).get("gating_flags")
    if isinstance(flags, dict) and t.get("partial_reductions") == 0:
        return _positive(flags.get("verified_stop_risk_aud"))
    return None


def _stop_audit(rows):
    """Verified AUD ledger only. One compact, allowlisted worst-loss example."""
    plans = [(t, plan) for t in rows if (plan := _planned_risk(t)) is not None]
    report = dict(
        planned_risk_covered=len(plans),
        gross_over_plan=sum(-t["gross_pl"] > plan for t, plan in plans),
        net_over_plan=sum(-t["closed_net_pl"] > plan for t, plan in plans),
        # Fixed descriptive benchmark, independent of worker/environment settings.
        gross_loss_over_20c=sum(t["gross_pl"] < Decimal("-0.20") for t in rows),
        net_loss_over_20c=sum(t["closed_net_pl"] < Decimal("-0.20") for t in rows),
    )
    worst = min(rows, key=lambda t: t["closed_net_pl"])
    if worst["closed_net_pl"] >= 0:
        return report
    # Bind to the specific broker order that filled. A requested distance
    # cannot establish a broker trigger price or the intervening quote path.
    order_id = _ticket(worst.get("exit_order_id"))
    fill_id = _ticket(worst.get("exit_transaction_id"))
    orders = [order for order in worst.get("protection_order_history", ())
              if order_id and fill_id and int(order_id) < int(fill_id)
              and _ticket(order.get("id")) == order_id
              and order.get("type") == "STOP_LOSS_ORDER"]
    quality = worst.get("exit_execution_quality") or {}
    report["worst_net_stop"] = dict(
        trade_id=_ticket(worst["trade_id"]), fill_id=fill_id,
        closed_utc=timestamp(worst["close_timestamp_utc"]).isoformat() if worst.get("close_timestamp_utc") else None,
        planned_aud=_planned_risk(worst), gross_aud=worst["gross_pl"],
        net_aud=worst["closed_net_pl"], cost_drag_aud=worst["gross_pl"] - worst["closed_net_pl"],
        commission_aud=worst.get("commission"), financing_aud=worst.get("financing"),
        guaranteed_fee_aud=worst.get("guaranteed_fee"),
        allocated=worst["commission_allocation"] == "ALLOCATED_BY_UNITS",
        partial_reductions=worst.get("partial_reductions"),
        entry=_positive(worst.get("entry_price")), stop=_positive(orders[0].get("price")) if len(orders) == 1 else None,
        fill=_positive(worst.get("exit_price")), requested_price_r=_price_r(worst),
        spread_pips_at_fill=quality.get("spread_pips_at_fill"),
        depth_impact_pips=quality.get("depth_impact_pips"),
    )
    return report


def summarize(outcomes, trades):
    ids = [o.trade_id for o in outcomes]
    by_id = {t["trade_id"]: t for t in trades}
    counts = Counter(t["trade_id"] for t in trades)
    matched = []
    for o in outcomes:
        t = by_id.get(o.trade_id)
        if (counts[o.trade_id] == 1 and t["closed_net_pl"] is not None
                and t["instrument"] == o.instrument and t["side"] == o.side
                and (t["journal_context"] or {}).get("run_tag") == o.run_tag):
            # journal_context was attached by the verified ledger's ID/instrument/time join.
            matched.append(t)
    report = dict(selected=len(ids), matched=len(matched),
                  journal_wins=sum(o.realized_pnl_ccy > 0 for o in outcomes),
                  journal_losses=sum(o.realized_pnl_ccy < 0 for o in outcomes))
    if not ids or len(set(ids)) != len(ids) or len(matched) != len(ids):
        return dict(report, status="INCOMPLETE")
    groups = defaultdict(list)
    for t in matched:
        reason = t["exit_reason"]
        # Only known broker labels travel to logs; a market close doesn't identify intent.
        if reason not in {"STOP_LOSS_ORDER", "TRAILING_STOP_LOSS_ORDER", "TAKE_PROFIT_ORDER",
                          "GUARANTEED_STOP_LOSS_ORDER", "MARKET_ORDER_TRADE_CLOSE",
                          "MARKET_ORDER", "MARKET_ORDER_POSITION_CLOSE", "MARGIN_CLOSEOUT"}:
            reason = "OTHER_OR_UNKNOWN"
        groups[reason].append(t)
    splits = {}
    for reason, rows in groups.items():
        rs = [v for t in rows if (v := _price_r(t)) is not None]
        splits[reason] = dict(_stats(rows), price_r_covered=len(rs),
                              mean_price_r=sum(rs)/len(rs) if rs else None)
    if "STOP_LOSS_ORDER" in groups:
        splits["STOP_LOSS_ORDER"].update(_stop_audit(groups["STOP_LOSS_ORDER"]))
    return dict(report, status="MATCHED", broker=_stats(matched), by_final_exit=splits)


def build_scoreboard(journal_path, trades, as_of):
    outcomes = load_clean_outcomes(
        journal_path, run_tag=os.getenv("ADAPTIVE_RUN_TAG", "").strip() or "MINI_RUN",
        entry_start_utc=os.getenv("ADAPTIVE_WINDOW_START_UTC", "").strip() or DEFAULT_LEARNING_COHORT_START_UTC,
        limit=max(10, int(os.getenv("ADAPTIVE_LOOKBACK", "40"))),
        as_of_utc=as_of, descending=True)
    return dict(summarize(outcomes, trades), as_of_utc=as_of)
