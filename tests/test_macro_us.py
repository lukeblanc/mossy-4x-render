"""Synthetic US calendars only. No network access."""
from datetime import datetime, timezone

import pytest

from src.macro_us import parse, sources


def utc(month, day, hour, minute=0, year=2026):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_monthly_urls_roll_in_eastern_time():
    calendars = sources(utc(1, 1, 2, year=2027))
    assert calendars["us_fed_202612"].endswith("/2026-december.htm")
    assert calendars["us_nyfed_202701"].endswith("/i-jan27.html")
    assert "us_fed_202702" not in calendars
    with pytest.raises(ValueError):
        parse("us_untrusted", b"", utc(12, 1, 22))


def test_regular_meeting_end_day_only_and_dst():
    def row(month, dates):
        return (f'<div class="fomc-meeting__month"><strong>{month}</strong></div>'
                f'<div class="fomc-meeting__date">{dates}</div>')
    data = ('<a>2026 FOMC Meetings</a>' + row("November", "3-4*") +
            row("February", "2 (unscheduled)") + row("Jun/Jul", "30-1") +
            '<a>2027 FOMC Meetings</a>' + row("March", "16-17"))
    assert parse("us_fomc", data.encode(), utc(5, 1, 13)) == [
        (utc(7, 1, 18), "RATE_DECISION"), (utc(11, 4, 19), "RATE_DECISION"),
        (utc(3, 17, 18, year=2027), "RATE_DECISION"),
    ]


def test_minutes_use_publication_day_and_explicit_time_only():
    row = ('<div class="panel-body"><div class="col-xs-2"><p>2:00 p.m.</p></div>'
           '<div class="col-xs-7"><p>FOMC Minutes</p><p>Meeting of December 1-2</p></div>'
           '<div class="col-xs-3"><p>23</p></div></div>')
    data = ('<h4 class="text-center">December 2026</h4>' + row +
            row.replace("FOMC Minutes", "FOMC Meeting").replace("23", "9") +
            row.replace("2:00 p.m.", "TBA").replace("23", "11")).encode()
    now = utc(12, 1, 15)
    assert parse("us_fed_202612", data, now) == [(utc(12, 23, 19), "MINUTES")]
    assert parse("us_fed_202701", data, now) == []


def test_ny_fed_isolates_calendar_day_and_indicator():
    data = (b'All releases (all Eastern Time)<div align="center">July 2026</div>'
            b'<td><div>02<br/><a>Employment Situation</a><br/>(08:30)</div></td>'
            b'<td><div>05<br/><a>Consumer Price Index</a><br/>(TBA)</div></td>'
            b'<td><div>08<br/><a>Producer Price Index</a><br/>(08:30)</div></td>'
            b'<td><div>15<br/><a>Consumer Price Index</a><br/>(09:00)</div></td>')
    now = utc(7, 1, 18)
    assert parse("us_nyfed_202607", data, now) == [
        (utc(7, 2, 12, 30), "JOBS"), (utc(7, 15, 13), "CPI")]
    assert parse("us_nyfed_202608", data, now) == []
    assert parse("us_nyfed_202607", data.replace(b"Eastern", b"Pacific"), now) == []
    with pytest.raises(ValueError):
        parse("us_nyfed_202607", data.replace(b">15<br", b">35<br"), now)
