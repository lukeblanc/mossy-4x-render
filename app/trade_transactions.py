"""Recover a full close from exact opening/closing fills in a bounded ID range."""
from datetime import datetime
from decimal import Decimal, InvalidOperation


def _number(value):
    try:
        number = Decimal(str(value))
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def _time(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


_PAGE_SIZE = 1000
_MAX_REVIEW_PAGES = 8


def _range_fills(client, account, opening, upper, expected_cursor):
    """Require complete, cursor-stable history for a reviewed incident only."""
    start = int(opening["id"])
    if upper - start >= _PAGE_SIZE * _MAX_REVIEW_PAGES:
        return None
    fills = []
    for lower in range(start, upper + 1, _PAGE_SIZE):
        end = min(lower + _PAGE_SIZE - 1, upper)
        params = {"from": str(lower), "to": str(end)}
        if expected_cursor is None:
            # Keep ordinary broker reads on their original single, filtered request.
            params["type"] = "ORDER_FILL"
        response = client.get(f"/v3/accounts/{account}/transactions/idrange", params=params)
        if response.status_code != 200:
            raise RuntimeError(f"closing transaction range unavailable: HTTP {response.status_code}")
        payload = response.json()
        rows = payload.get("transactions") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or len(rows) > end - lower + 1:
            return None
        if expected_cursor is None:
            return rows
        if str(payload.get("lastTransactionID")) != expected_cursor or len(rows) != end - lower + 1:
            return None
        remaining = {str(n) for n in range(lower, end + 1)}
        for row in rows:
            if not isinstance(row, dict) or row.get("accountID") != account or not row.get("type"):
                return None
            tx_id = str(row.get("id"))
            if tx_id not in remaining or (tx_id == str(start) and row != opening):
                return None
            remaining.remove(tx_id)
            if row["type"] == "ORDER_FILL":
                fills.append(row)
            elif "tradeReduced" in row or "tradesClosed" in row:
                return None
    return fills


def read_full_close(client, account, ticket, *, expected_cursor=None):
    response = client.get(f"/v3/accounts/{account}/transactions/{ticket}")
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise RuntimeError(f"opening transaction unavailable: HTTP {response.status_code}")
    payload = response.json()
    opening = payload.get("transaction") if isinstance(payload, dict) else None
    if (not isinstance(opening, dict) or str(opening.get("id")) != ticket
            or opening.get("accountID") != account or opening.get("type") != "ORDER_FILL"):
        return None
    opened = opening.get("tradeOpened")
    if not isinstance(opened, dict) or str(opened.get("tradeID")) != ticket:
        return None
    units, price = _number(opened.get("units")), _number(opened.get("price"))
    opened_at = _time(opening.get("time"))
    instrument = opening.get("instrument")
    latest = str(payload.get("lastTransactionID") or "")
    if (units is None or units == 0 or price is None or price <= 0 or opened_at is None
            or not instrument or not latest.isascii() or not latest.isdigit() or int(latest) < int(ticket)):
        return None
    if expected_cursor is not None and latest != expected_cursor:
        return None
    upper = int(latest) if expected_cursor is not None else min(int(latest), int(ticket) + _PAGE_SIZE - 1)
    transactions = _range_fills(client, account, opening, upper, expected_cursor)
    if transactions is None:
        return None
    matches = []
    seen = set()
    for transaction in transactions:
        if not isinstance(transaction, dict):
            return None
        tx_id = str(transaction.get("id") or "")
        if (not tx_id.isascii() or not tx_id.isdigit() or tx_id in seen
                or not int(ticket) <= int(tx_id) <= upper or transaction.get("accountID") != account):
            return None
        seen.add(tx_id)
        reduced = transaction.get("tradeReduced")
        if expected_cursor is not None and "tradeReduced" in transaction and (
                not isinstance(reduced, dict) or not reduced.get("tradeID")):
            return None
        if isinstance(reduced, dict) and str(reduced.get("tradeID")) == ticket:
            # A partial-close history needs a separate cumulative reconciliation.
            return None
        closed = transaction.get("tradesClosed", [])
        if not isinstance(closed, list):
            return None
        for trade in closed:
            if expected_cursor is not None and (not isinstance(trade, dict) or not trade.get("tradeID")):
                return None
            if isinstance(trade, dict) and str(trade.get("tradeID")) == ticket:
                matches.append((transaction, trade))
    if len(matches) != 1:
        return None
    closing, closed = matches[0]
    closed_at = _time(closing.get("time"))
    close_units, close_price, pnl = (_number(closed.get(key)) for key in ("units", "price", "realizedPL"))
    if (closing.get("type") != "ORDER_FILL" or closing.get("instrument") != instrument
            or int(closing["id"]) <= int(ticket) or closed_at is None or closed_at < opened_at
            or close_units is None or abs(close_units) != abs(units)
            or close_price is None or close_price <= 0 or pnl is None):
        return None
    print(f"[JOURNAL][LOOKUP] trade_id={ticket} source=exact-transactions "
          f"closing_transaction={closing['id']} state=CLOSED", flush=True)
    return {"id": ticket, "instrument": instrument, "state": "CLOSED", "currentUnits": "0",
            "initialUnits": str(units), "price": str(price), "openTime": opening["time"],
            "averageClosePrice": str(close_price), "realizedPL": str(pnl), "closeTime": closing["time"],
            "_close_evidence": {"source": "exact-transactions", "account_id": account,
                "range_from": ticket, "range_to": str(upper), "opening": opening, "closing": closing}}
