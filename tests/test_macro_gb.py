from datetime import datetime, timezone

import pytest

from src.macro_gb import parse, sources

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc)


def _feed(slug, stamp):
    item = f"<item><link>https://www.ons.gov.uk/releases/{slug}</link><pubDate>{stamp}</pubDate></item>"
    return f"<rss><channel>{item}{item}</channel></rss>".encode()


def test_ons_exact_series_and_explicit_time():
    body = _feed("uklabourmarketapril2027", "Tue, 20 Apr 2027 06:00:00 +0000")
    assert parse("gb_jobs", body, NOW) == [(datetime(2027, 4, 20, 6, tzinfo=timezone.utc), "JOBS")]
    assert parse("gb_cpi", body, NOW) == []
    body = _feed("consumerpriceinflationukdecember2026", "Wed, 20 Jan 2027 07:00:00 +0000")
    assert parse("gb_cpi", body, NOW) == [(datetime(2027, 1, 20, 7, tzinfo=timezone.utc), "CPI")]
    assert parse("gb_cpi", body.replace(b"2026</link>", b"2026timeseries</link>"), NOW) == []


@pytest.mark.parametrize("stamp", ["", "Wed, 20 Jan 2027 00:00:00 +0000", "Wed, 20 Jan 2027 07:00:00"])
def test_ons_unknown_times_fail(stamp):
    with pytest.raises(ValueError):
        parse("gb_cpi", _feed("consumerpriceinflationukdecember2026", stamp), NOW)


def test_mpc_confirmed_only_with_british_summer_time():
    page = b"""
    <h2>2027 confirmed dates</h2><table>
        <tr><td>Thursday&nbsp;4 February</td><td><a>February MPC Summary and minutes</a></td></tr>
        <tr><td>Thursday 17 June</td><td>June MPC Summary and minutes</td></tr>
    </table>
    <h2>2028 provisional dates</h2><table>
        <tr><td>Thursday 3 February</td><td>February MPC Summary and minutes</td></tr>
    </table>"""
    assert parse("gb_boe", page, NOW) == [
        (datetime(2027, 2, 4, 12, tzinfo=timezone.utc), "RATE_DECISION"),
        (datetime(2027, 6, 17, 11, tzinfo=timezone.utc), "RATE_DECISION"),
    ]
    with pytest.raises(ValueError):
        parse("gb_boe", page.replace(b"4 February", b"5 February"), NOW)


def test_uk_bad_source_and_corrupt_feed():
    assert set(sources(NOW)) == {"gb_cpi", "gb_jobs", "gb_boe"}
    for source, body in (("unknown", b""), ("gb_cpi", b"<!DOCTYPE rss>"), ("gb_jobs", b"<rss>")):
        with pytest.raises(ValueError):
            parse(source, body, NOW)
