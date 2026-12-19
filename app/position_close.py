"""Validate a full, single-trade OANDA position close before recording it."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import math


def position_close_fill(
    payload: object, instrument: str, long_units: float, short_units: float,
    trade_id: str | None = None,
) -> dict | None:
    """Return only an unambiguous full fill for the requested side and size.

    HTTP 200 can also carry a cancelled order. Partial reductions and aggregate
    fills go through subsequent per-trade broker reconciliation.
    """
    if not isinstance(payload, dict):
        return None
    if long_units > 0 and short_units == 0:
        side, units = "long", long_units
    elif short_units < 0 and long_units == 0:
        side, units = "short", short_units
    else:
        return None
    key = side + "OrderFillTransaction"
    if any(k != key and k.endswith(("FillTransaction", "CancelTransaction", "RejectTransaction"))
           for k in payload if isinstance(k, str)):
        return None
    fill = payload.get(key)
    if (not isinstance(fill, dict) or fill.get("instrument") != instrument
            or fill.get("type") != "ORDER_FILL" or "tradeOpened" in fill or "tradeReduced" in fill):
        return None
    closed = fill.get("tradesClosed")
    if not isinstance(closed, list) or len(closed) != 1 or not isinstance(closed[0], dict):
        return None
    item = closed[0]
    ticket = str(item.get("tradeID") or "")
    if (not ticket or not str(fill.get("id") or "").isdigit()
            or (trade_id is not None and ticket != str(trade_id))):
        return None
    try:
        expected = -Decimal(str(units))
        if (not expected.is_finite() or Decimal(str(fill["units"])) != expected
                or abs(Decimal(str(item["units"]))) != abs(expected)
                or Decimal(str(item.get("realizedPL", fill["pl"]))) != Decimal(str(fill["pl"]))):
            return None
        price = float(Decimal(str(fill["price"])))
        if "price" in item and Decimal(str(item["price"])) != Decimal(str(fill["price"])):
            return None
        pnl = float(Decimal(str(fill["pl"])))
        time = datetime.fromisoformat(str(fill["time"]).replace("Z", "+00:00"))
        if not math.isfinite(price) or price <= 0 or not math.isfinite(pnl) or time.tzinfo is None:
            return None
        return {"pnl": pnl, "exit_price": price, "closed_at": time.astimezone(timezone.utc)}
    except (InvalidOperation, ValueError, KeyError, TypeError, OverflowError):
        return None
