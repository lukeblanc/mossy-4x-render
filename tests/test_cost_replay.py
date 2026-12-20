"""Synthetic AUD ledger only; no account or order calls."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import json

import pytest

from src.cost_replay import cost_reports

START = datetime(2026, 12, 20, 16, tzinfo=timezone.utc)


def trade(i, *, gross=".10", commission=".03", side="BUY", pair="AUD_USD", start=START):
    entry = start + timedelta(minutes=i)
    return dict(trade_id=str(1000+i), instrument=pair, side=side,
                entry_timestamp_utc=entry.isoformat(),
                close_timestamp_utc=(entry + timedelta(seconds=30)).isoformat(),
                gross_pl=D(gross), commission=D(commission), financing=D("0"), guaranteed_fee=D("0"),
                closed_net_pl=D(gross)-D(commission), initial_units=D("1000"),
                partial_reductions=0, commission_allocation="BROKER_DIRECT",
                exit_reason="TAKE_PROFIT_ORDER", spread_cost=D("999"),
                requested_target_on_fill={"price": ".65008" if side == "BUY" else ".64992"},
                journal_context={"run_tag": "MINI_RUN", "gating_flags": {
                    "signal_price": ".65", "pre_order_loss_factor": "1.5",
                    "submitted_at_utc": (entry-timedelta(seconds=1)).isoformat(),
                    "secret": "never-print"}})


def development(rows):
    return next(r for r in cost_reports(rows, (START+timedelta(days=4)).isoformat())
                if r["window"] == "development" and r["group"] == "combined")


def prior():
    return [trade(i) for i in range(-20, 0)]


def test_same_original_entries_include_missed_winners_and_uncertain_plans():
    rows = prior() + [trade(0, gross="-.20"), trade(1, side="SELL"), trade(2, gross=".13")]
    rows[-1]["journal_context"]["gating_flags"] = None
    original = deepcopy(rows)
    report = development(rows[::-1])
    assert report["decisions"] == {"skip": 2, "no_plan": 1}
    assert report["loss_avoided_aud"] == D(".23")
    assert report["winner_cost_aud"] == D(".07")
    assert report["delta_aud"] == D(".16")
    assert report["champion"]["net_aud"] == D("-.06")
    assert report["paper_per_original_entry"]["net_aud"] == D(".10")
    assert report["paper_per_original_entry"]["n"] == 3
    assert not report["sample_floor_met"]
    assert rows == original
    assert "never-print" not in json.dumps(report, default=str)


@pytest.mark.parametrize("problem", ["same_time", "later", "other_pair", "other_run", "allocated", "partial"])
def test_only_direct_same_pair_closes_strictly_before_order_count(problem):
    rows = prior() + [trade(0)]
    t = rows[-2]
    if problem == "same_time": t["close_timestamp_utc"] = rows[-1]["journal_context"]["gating_flags"]["submitted_at_utc"]
    if problem == "later": t["close_timestamp_utc"] = rows[-1]["entry_timestamp_utc"]
    if problem == "other_pair": t["instrument"] = "GBP_USD"
    if problem == "other_run": t["journal_context"]["run_tag"] = "other"
    if problem == "allocated": t["commission_allocation"] = "ALLOCATED_BY_UNITS"
    if problem == "partial": t["partial_reductions"] = 1
    assert development(rows)["decisions"] == {"cold_start": 1}


def test_no_current_or_future_costs_fill_or_result_leakage_and_threshold():
    cheap = [trade(i, commission=".02999") for i in range(-20, 0)]
    t = trade(0, gross="-8", commission="2")
    t["entry_price"] = "2"
    t["partial_reductions"] = 1
    t["commission_allocation"] = "ALLOCATED_BY_UNITS"
    later = [trade(i, commission="1") for i in range(1, 31)]
    assert development(cheap + [t])["decisions"] == {"keep": 1}
    assert development(prior() + [t])["decisions"] == {"skip": 1}
    # Current entry plus ten later ones. The next median already includes
    # one expensive central observation, even though only half are expensive.
    assert development(cheap + [t] + later)["decisions"] == {"keep": 11, "skip": 20}


def test_historical_cost_is_scaled_by_units_not_ticket_count():
    rows = prior()
    for t in rows:
        t["initial_units"] = D(2000)
    assert development(rows+[trade(0)])["decisions"] == {"keep": 1}
    for t in rows:
        t["financing"] = D("-.03")
        t["closed_net_pl"] -= D(".03")
    assert development(rows+[trade(0)])["decisions"] == {"skip": 1}


@pytest.mark.parametrize("problem", ["time", "factor", "invalid", "wrong_side", "ambiguous", "target"])
def test_incomplete_entry_data_not_reconstructed_from_fill_or_cap(problem):
    t = trade(0)
    flags = t["journal_context"]["gating_flags"]
    if problem == "time": flags["submitted_at_utc"] = t["close_timestamp_utc"]
    if problem == "factor": flags.pop("pre_order_loss_factor")
    if problem == "invalid": flags["signal_price"] = "NaN"
    if problem == "wrong_side": t["side"] = "SELL"
    if problem == "ambiguous": t["requested_target_on_fill"]["distance"] = ".00008"
    if problem == "target": t.pop("requested_target_on_fill")
    report = development(prior() + [t])
    assert report["scored"] == 0
    assert report["paper_per_original_entry"] == report["champion"]


def test_slip_and_debits_reconcile_without_subtracting_spread_twice():
    t = trade(0, gross="-.60", commission=".05", side="SELL")
    t.update(financing=D("-.02"), closed_net_pl=D("-.67"), exit_reason="STOP_LOSS_ORDER",
             exit_order_id="1002", exit_transaction_id="1004", exit_price=".65045",
             protection_order_history=[{"id": "1003", "type": "STOP_LOSS_ORDER", "price": "1"},
                                       {"id": "1002", "type": "STOP_LOSS_ORDER", "price": ".65010"}])
    report = cost_reports([t], (START + timedelta(days=1)).isoformat())[0]
    assert report["net_aud"] == D("-.67")
    assert report["cost_drag_aud"] == D(".07")
    assert report["over_20c_net"] == report["adverse_stop_fills"] == 1
    assert report["worst_adverse_pips"] == D("3.5")
    t["protection_order_history"].append(dict(t["protection_order_history"][1]))
    assert cost_reports([t], (START+timedelta(days=1)).isoformat())[0]["stop_price_matched"] == 0


@pytest.mark.parametrize("days,window", [(28, "validation"), (56, "forward")])
def test_reserved_windows_hide_comparison_until_complete_with_no_open_entries(days, window):
    start = START + timedelta(days=days)
    rows = [trade(i, start=start) for i in range(-20, 200)]
    def get(at):
        return next(r for r in cost_reports(rows, at.isoformat()) if r["window"] == window)
    assert get(start + timedelta(days=27))["comparison"] == "WITHHELD"
    end = start + timedelta(days=28)
    report = get(end)
    assert report["scored"] == 200 and report["sample_floor_met"] and report["complete"]
    rows[-1]["close_timestamp_utc"] = None
    rows[-1]["closed_net_pl"] = None
    assert get(end)["comparison"] == "WITHHELD"


def test_refuse_duplicate_or_inconsistent_ledger():
    t = trade(0)
    with pytest.raises(ValueError, match="duplicate"):
        development([t, t])
    t["closed_net_pl"] = D("2")
    with pytest.raises(ValueError, match="invalid-close"):
        development([t])
