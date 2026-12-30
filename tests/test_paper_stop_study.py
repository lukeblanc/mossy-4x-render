"""Synthetic bid/ask paths for the separate 75% stop comparison."""
from datetime import datetime, timedelta, timezone

import pytest

from src import paper_stop_study as study


READY = datetime(2026, 12, 30, 8, tzinfo=timezone.utc)


def quote(seconds, bid=0.6600, *, lag=0, spread=0.0001):
    at = READY + timedelta(seconds=seconds)
    return at, at + timedelta(seconds=lag), bid, bid + spread


def compare(quotes, side="BUY", now_seconds=None, stop=0.0012, target=0.001):
    now = quotes[-1][1] if now_seconds is None else READY + timedelta(seconds=now_seconds)
    return study.compare(quotes, READY, now, side, stop, target)


@pytest.mark.parametrize("side,near,cut,deeper,recovery", [
    ("BUY", 0.6593, 0.6591, 0.6587, 0.6612),
    ("SELL", 0.6607, 0.6609, 0.6613, 0.6588),
])
def test_stop_saves_a_loss_but_can_sacrifice_a_winner(side, near, cut, deeper, recovery):
    # First executable move is -8 pips, then -10 through the -9 pip stop.
    path = [quote(0), quote(5, near), quote(10, cut)]
    assert compare(path, side) == ("pending", None)
    for last, expected in [(deeper, (-14, -10)), (recovery, (11, -10))]:
        state, pips = compare(path + [quote(15, last)], side)
        assert state == "paired"
        assert pips == pytest.approx(expected)


@pytest.mark.parametrize("last,expected", [(0.6587, -14), (0.6612, 11)])
def test_both_use_observed_price_and_ignore_later_gaps(last, expected):
    state, pips = compare([quote(0), quote(5, last), quote(60)])
    assert state == "paired"
    assert pips == pytest.approx((expected, expected))


@pytest.mark.parametrize("final_bid,expected", [(0.66114, 10), (0.65894, -12)])
def test_exact_stop_and_target_touches_are_inclusive(final_bid, expected):
    # The entry ask is 0.66014. Subtraction in binary can miss the exact 9 pip touch.
    path = [quote(0, 0.66004), quote(5, 0.65924), quote(10, final_bid)]
    state, pips = compare(path)
    assert state == "paired"
    assert pips == pytest.approx((expected, -9))


@pytest.mark.parametrize("spread", [0.0009, 0.0010])
def test_spread_at_or_above_tighter_stop_excludes_both_arms(spread):
    assert compare([quote(0, spread=spread)]) == ("spread_at_stop", None)


def test_tighter_stop_scales_with_reference_distance_and_preserves_target():
    path = [quote(0), quote(5, 0.6595), quote(10, 0.6606)]
    state, pips = compare(path, stop=0.0008, target=0.0005)
    assert state == "paired"
    assert pips == pytest.approx((5, -6))


def test_broker_time_selects_entry_but_receipts_measure_gaps():
    # An earlier broker timestamp remains ineligible even if received after READY.
    quotes = [quote(-1, 0.64, lag=2), quote(20, lag=10), quote(60, 0.6612)]
    state, pips = compare(quotes)
    assert state == "paired"
    assert pips == pytest.approx((11, 11))


@pytest.mark.parametrize("quotes,now,expected", [
    ([], -1, "pending"),
    ([], 30, "pending"),
    ([], 31, "no_entry_quote"),
    ([quote(25, lag=6)], 31, "late_entry_quote"),
    ([quote(0), quote(5, 0.6591)], 35, "pending"),
    ([quote(0), quote(5, 0.6591)], 36, "no_next_quote"),
    ([quote(0), quote(5, 0.6591), quote(35, 0.6587, lag=1)], 36, "path_gap"),
    ([quote(0, lag=5), quote(5, 0.6587)], 5, "receipt_order"),
    ([quote(0, lag=6), quote(5, 0.6587)], 6, "receipt_order"),
])
def test_incomplete_paths_never_score_even_after_tighter_exit(quotes, now, expected):
    assert compare(quotes, now_seconds=now) == (expected, None)


@pytest.mark.parametrize("elapsed", [1800, 1807])
def test_timeout_from_entry_receipt_uses_first_available_price(elapsed):
    path = [quote(5, lag=5)] + [quote(10 + t) for t in range(30, 1800, 30)]
    path.append(quote(1808))  # 1,798 seconds since entry receipt
    assert compare(path) == ("pending", None)
    state, pips = compare(path + [quote(10 + elapsed, 0.6599), quote(1830, 0.6612)])
    assert state == "paired"
    assert pips == pytest.approx((-2, -2))


def test_summary_counts_full_cost_of_lost_winners_and_worse_non_winners():
    report = study.summary([(-13, -10), (-19, -10), (8, -11), (7, 7),
                            (-2, -9), (0, -10), (-10, -10)])
    for name, expected in [
        ("reference", (7, 2, 4, -29, -32.5, -11)),
        ("tighter", (7, 1, 6, -53, -56.5, -10)),
    ]:
        fields = ("fills", "wins", "losses", "pips", "stress_pips", "mean_loss_pips")
        assert tuple(report[name][field] for field in fields) == pytest.approx(expected)
    assert report["losses_cut"] == 2
    assert report["saved_pips"] == 12
    assert report["wins_lost"] == 1
    assert report["winner_damage_pips"] == 19
    assert report["other_damage_pips"] == 17
    assert report["delta_pips"] == -24


@pytest.mark.parametrize("pairs", [[], [(0, 0), (4, 4)]])
def test_no_losses_means_no_loss_average(pairs):
    report = study.summary(pairs)
    for name in ("reference", "tighter"):
        assert report[name]["fills"] == len(pairs)
        assert report[name]["losses"] == 0
        assert report[name]["mean_loss_pips"] is None
