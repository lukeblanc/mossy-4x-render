"""Offline fixtures for official Australian schedules."""
from datetime import datetime, timezone

import pytest

from src.macro_au import parse, sources


NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_rba_handles_upcoming_and_published_titles_without_press_conference():
    rows = b"""
    <article>Monetary Policy Board Meeting <time datetime="2027-02-08"></time></article>
    <article><h4>Monetary Policy Decision Statement</h4>
    <time datetime="2027-02-09T14:30+11:00"></time></article>
    <article><h4>Statement by the Monetary Policy Board: Monetary Policy Decision</h4>
    <time datetime="2027-02-09T14:30:00+11:00"></time></article>
    <article>Monetary Policy Decision <time datetime="2027-02-09T15:30+11:00"></time></article>
    <article>Minutes of the May 2027 Monetary Policy Board Meeting
    <time datetime="2027-05-18T11:30+10:00"></time></article>"""
    assert parse("au_rba", rows, NOW) == [
        (datetime(2027, 2, 9, 3, 30, tzinfo=timezone.utc), "RATE_DECISION"),
        (datetime(2027, 5, 18, 1, 30, tzinfo=timezone.utc), "MINUTES"),
    ]


def test_abs_scopes_to_series_and_uses_stated_date_with_dst():
    page = b"""
    <h2>Future releases</h2>
    <span>Consumer Price Index, Australia, December 2026</span>
    Release date <time>27/01/2027 11:30am&nbsp;AEDT</time>
    Labour Force, Australia, March 2027 Release date 22/04/2027 11:30 am AEST
    <script>Labour Force, Australia, April 2027 Release date 20/05/2027 11:30am AEST</script>"""
    assert parse("au_cpi", page, NOW) == [(datetime(2027, 1, 27, 0, 30, tzinfo=timezone.utc), "CPI")]
    assert parse("au_jobs", page, NOW) == [(datetime(2027, 4, 22, 1, 30, tzinfo=timezone.utc), "JOBS")]


@pytest.mark.parametrize("source", list(sources(NOW)))
def test_no_events_from_maintenance_notice(source):
    assert not parse(source, b"Website expected to return 4 January 2027 at 9am AEDT", NOW)


def test_no_inferred_time_or_offset():
    bad = b"Labour Force, Australia, December 2026 Release date 21/01/2027"
    assert not parse("au_jobs", bad, NOW)
    with pytest.raises(ValueError):
        parse("au_jobs", bad + b" 11:30am AEST", NOW)
    with pytest.raises(ValueError):
        parse("au_rba", b'<article>Monetary Policy Decision Statement <time datetime="2027-02-09"></time></article>', NOW)
