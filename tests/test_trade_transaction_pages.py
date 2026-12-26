"""Only incident reviews may read a bounded, contiguous transaction snapshot."""
from copy import deepcopy

import pytest

from app.trade_transactions import read_full_close
from test_trade_detail_fallback import client_for
from test_transaction_close_evidence import evidence


def history(latest=1450, close_id=105):
    opening, closing = evidence()
    opening["time"] = "2026-07-10T20:55:00Z"  # Friday open, Monday close.
    closing["id"] = str(close_id)
    fills = {101: deepcopy(opening), close_id: closing}
    responses = [(200, {"transaction": opening, "lastTransactionID": str(latest)})]
    for start in range(101, latest + 1, 1000):
        rows = [fills.get(i, {"id": str(i), "accountID": "account", "type": "ORDER_CANCEL"})
                for i in range(start, min(start + 1000, latest + 1))]
        responses.append((200, {"lastTransactionID": str(latest), "transactions": rows}))
    return responses


def lookup(responses, cursor="1450"):
    requests = []
    with client_for(responses, requests) as client:
        result = read_full_close(client, "account", "101", expected_cursor=cursor)
    assert all(r.method == "GET" for r in requests)
    assert requests[0].url.path == "/v3/accounts/account/transactions/101"
    assert all(r.url.path == "/v3/accounts/account/transactions/idrange" for r in requests[1:])
    return result, [dict(r.url.params) for r in requests[1:]]


@pytest.mark.parametrize("close_id,latest", [(1100, 1100), (1101, 1101), (1449, 1450), (8100, 8100)])
def test_weekend_close_through_eight_complete_windows(close_id, latest):
    responses = history(latest, close_id)
    result, ranges = lookup(responses, str(latest))
    assert ranges == [{"from": str(i), "to": str(min(i + 999, latest))}
                      for i in range(101, latest + 1, 1000)]
    proof = result["_close_evidence"]
    assert (proof["range_from"], proof["range_to"]) == ("101", str(latest))
    assert proof["opening"] == responses[0][1]["transaction"]
    assert proof["closing"]["id"] == str(close_id)
    assert result["realizedPL"] == "-0.75" and result["state"] == "CLOSED"


def test_over_budget_declined_before_first_page():
    result, ranges = lookup(history(8101)[:1], "8101")
    assert result is None and ranges == []


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("cursor", [None, "1449", "1451"])
def test_missing_or_changed_cursor_invalidates_snapshot(index, cursor):
    responses = history()
    if cursor is None:
        responses[index][1].pop("lastTransactionID")
    else:
        responses[index][1]["lastTransactionID"] = cursor
    assert lookup(responses)[0] is None


def test_first_page_must_match_opening_read():
    responses = history()
    responses[1][1]["transactions"][0]["tradeOpened"]["price"] = "0.65"
    assert lookup(responses)[0] is None


def test_early_match_is_valid_after_an_unrelated_late_fill():
    responses = history()
    responses[2][1]["transactions"][0].update(type="ORDER_FILL", instrument="GBP_USD")
    result, ranges = lookup(responses)
    assert len(ranges) == 2 and result["_close_evidence"]["closing"]["id"] == "105"


@pytest.mark.parametrize("change", [
    "invalid-page", "invalid-row", "invalid-id", "before-page", "after-page", "duplicate-id",
    "gap", "wrong-account", "partial", "invalid-close-list", "second-close",
    "missing-type", "non-fill-close", "missing-reduced-id", "missing-closed-id",
])
def test_later_conflict_invalidates_early_match(change, capsys):
    responses = history()
    payload = responses[2][1]
    rows = payload["transactions"]
    if change == "invalid-page":
        payload["transactions"] = None
    elif change == "invalid-row":
        rows[0] = None
    elif change == "invalid-id":
        rows[0]["id"] = "invalid"
    elif change == "before-page":
        rows[0]["id"] = "1099"
    elif change == "after-page":
        rows[0]["id"] = "1451"
    elif change == "duplicate-id":
        rows[0] = rows[1]
    elif change == "gap":
        rows.pop(10)
    elif change == "wrong-account":
        rows[0]["accountID"] = "different"
    elif change == "partial":
        rows[0].update(type="ORDER_FILL", tradeReduced={"tradeID": "101", "units": "10"})
    elif change == "invalid-close-list":
        rows[0].update(type="ORDER_FILL", tradesClosed="invalid")
    elif change == "missing-type":
        rows[0].pop("type")
    elif change == "non-fill-close":
        rows[0]["tradesClosed"] = [{"tradeID": "101"}]
    elif change == "missing-reduced-id":
        rows[0].update(type="ORDER_FILL", tradeReduced={"units": "10"})
    elif change == "missing-closed-id":
        rows[0].update(type="ORDER_FILL", tradesClosed=[{}])
    elif change == "second-close":
        rows[0] = dict(evidence()[1], id="1101")
    assert lookup(responses)[0] is None
    assert "state=CLOSED" not in capsys.readouterr().out


def test_later_http_error_defers_even_an_early_match(capsys):
    responses = history()
    responses[2] = 503, {"errorMessage": "private-details"}
    with pytest.raises(RuntimeError, match="503") as error:
        lookup(responses)
    logs = capsys.readouterr()
    assert "state=CLOSED" not in logs.out
    assert "private-details" not in str(error.value) + logs.out + logs.err
