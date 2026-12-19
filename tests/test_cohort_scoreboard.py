from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from src.cohort_scoreboard import summarize, _price_r


def pair(i, gross, net):
    o = SimpleNamespace(trade_id=str(i), instrument="AUD_USD", side="BUY",
                        run_tag="MINI_RUN", realized_pnl_ccy=float(gross))
    t = dict(trade_id=o.trade_id, instrument=o.instrument, side=o.side,
             journal_context={"run_tag": o.run_tag}, gross_pl=D(gross), closed_net_pl=D(net),
             commission_allocation="BROKER_DIRECT", partial_reductions=0, entry_price="0.70",
             requested_stop_on_fill={"price":"0.69"}, exit_price="0.68", exit_reason="STOP_LOSS_ORDER")
    return o, t


def test_exact_cohort_after_cost_flip_and_final_exit_groups():
    a, b, outside = pair(1,"0.1","0.08"), pair(2,"0.02","-0.03"), pair(3,"99","99")
    b[1]["partial_reductions"] = 1
    r = summarize([a[0], b[0]], [outside[1], b[1], a[1]])
    assert r["status"] == "MATCHED" and r["journal_wins"] == 2
    assert r["broker"]["wins"] == r["broker"]["losses"] == 1
    assert r["broker"]["mean_loss_aud"] == D("-0.03")
    assert r["broker"]["net_aud"] == D("0.05") and r["broker"]["cost_drag_aud"] == D("0.07")
    g = r["by_final_exit"]["STOP_LOSS_ORDER"]
    assert g["price_r_covered"] == 1 and g["mean_price_r"] == -2


@pytest.mark.parametrize("problem", ["missing","duplicate","ambiguous_journal","open","tag","side","context"])
def test_incomplete_never_displays_partial_profit(problem):
    o,t = pair(1,"1","1")
    obs, rows = [o], [t]
    if problem == "missing": rows = []
    if problem == "duplicate": rows *= 2
    if problem == "ambiguous_journal": obs *= 2
    if problem == "open": t["closed_net_pl"] = None
    if problem == "tag": t["journal_context"]["run_tag"] = "other"
    if problem == "side": t["side"] = "SELL"
    if problem == "context": t["journal_context"] = None
    r = summarize(obs, rows)
    assert r["status"] == "INCOMPLETE" and "broker" not in r


def test_sell_price_r_and_missing_stop():
    _, t = pair(1, "0", "0")
    t.update(side="SELL", requested_stop_on_fill={"price":"0.71"})
    assert _price_r(t) == 2
    t["requested_stop_on_fill"] = None
    assert _price_r(t) is None


@pytest.mark.parametrize("side,exit_price,expected", [
    ("BUY", "0.6997", D("-1.5")), ("SELL", "0.7003", D("-1.5")),
    ("BUY", "0.7004", D("2")), ("SELL", "0.6996", D("2")),
])
def test_original_distance_stop_price_r(side, exit_price, expected):
    _, t = pair(1, "0", "0")
    t.update(side=side, exit_price=exit_price, requested_stop_on_fill={"distance": "0.0002"})
    assert _price_r(t) == expected


@pytest.mark.parametrize("request_stop", [
    {"distance": "0"}, {"distance": "-1"}, {"distance": "NaN"},
    {"distance": "inf"}, {"distance": "0.001", "price": "0.69"}, {"distance": "0.71"},
])
def test_bad_or_contradictory_stop_requests_are_not_price_evidence(request_stop):
    _, t = pair(1, "0", "0")
    t["requested_stop_on_fill"] = request_stop
    assert _price_r(t) is None


def test_stop_audit_distinguishes_cost_only_crossing_from_price_loss_and_unknown_plan():
    pairs = [pair(1, "-0.19", "-0.23"), pair(2, "-0.28", "-0.31"), pair(3, "-0.20", "-0.20")]
    for o, t in pairs[:2]:
        t["journal_context"]["gating_flags"] = {"verified_stop_risk_aud": "0.195"}
    pairs[-1][1]["journal_context"]["gating_flags"] = {"verified_stop_risk_aud": "NaN"}
    rows = [t for _, t in pairs]
    result = summarize([o for o, _ in pairs], rows)["by_final_exit"]["STOP_LOSS_ORDER"]
    assert result["planned_risk_covered"] == 2
    assert result["gross_over_plan"] == result["gross_loss_over_20c"] == 1
    assert result["net_over_plan"] == result["net_loss_over_20c"] == 2
    assert result["worst_net_stop"]["trade_id"] == "2"
    assert result["worst_net_stop"]["cost_drag_aud"] == D("0.03")
    assert result["worst_net_stop"]["stop"] is None


def test_missing_stop_verification_never_uses_current_settings_or_unrelated_order(monkeypatch):
    monkeypatch.setenv("MAX_RISK_PER_TRADE_CCY", "0.20")
    o, t = pair(1, "-0.30", "-0.31")
    t.update(exit_order_id="9", exit_transaction_id="10", protection_order_history=[
        {"id": "8", "type": "STOP_LOSS_ORDER", "price": "0.69"},
        {"id": "9", "type": "TAKE_PROFIT_ORDER", "price": "0.71"}])
    result = summarize([o], [t])["by_final_exit"]["STOP_LOSS_ORDER"]
    assert result["planned_risk_covered"] == 0
    assert result["worst_net_stop"]["planned_aud"] is None
    assert result["worst_net_stop"]["stop"] is None
