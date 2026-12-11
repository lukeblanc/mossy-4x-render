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
