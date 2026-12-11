"""Research only: compare the tuner's exact journal cohort with verified practice closes."""
import os
from collections import Counter, defaultdict
from decimal import Decimal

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


def _price_r(t):
    # Price move relative to the originally requested stop, not net AUD risk.
    # A final exit price cannot represent partial exits; never guess their weights.
    try:
        if t["partial_reductions"] or t["side"] not in {"BUY", "SELL"}:
            return None
        e, s, x = (Decimal(str(v)) for v in (
            t["entry_price"], t["requested_stop_on_fill"]["price"], t["exit_price"]))
        if not all(v.is_finite() and v > 0 for v in (e, s, x)):
            return None
        if (e-s if t["side"] == "BUY" else s-e) > 0:
            return (x-e)/(e-s)
    except (ArithmeticError, KeyError, TypeError, ValueError):
        pass
    return None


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
    return dict(report, status="MATCHED", broker=_stats(matched), by_final_exit=splits)


def build_scoreboard(journal_path, trades, as_of):
    outcomes = load_clean_outcomes(
        journal_path, run_tag=os.getenv("ADAPTIVE_RUN_TAG", "").strip() or "MINI_RUN",
        entry_start_utc=os.getenv("ADAPTIVE_WINDOW_START_UTC", "").strip() or DEFAULT_LEARNING_COHORT_START_UTC,
        limit=max(10, int(os.getenv("ADAPTIVE_LOOKBACK", "40"))),
        as_of_utc=as_of, descending=True)
    return dict(summarize(outcomes, trades), as_of_utc=as_of)
