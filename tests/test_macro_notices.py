from datetime import datetime, timedelta, timezone

import pytest

from src.macro_notices import parse, sources

NOW = datetime(2026, 12, 29, 10, tzinfo=timezone.utc)


def _rss(title, date):
    item = f"<item><title>{title}</title><pubDate>{date}</pubDate></item>"
    return f"<rss><channel>{item}{item}</channel></rss>".encode()


def _rdf(date):
    return f"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns="http://purl.org/rss/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">
        <item><title>Statement: Monetary Policy Decision</title><dc:date>{date}</dc:date></item>
        </rdf:RDF>""".encode()


def test_rba_local_time_to_utc():
    assert parse("au_notices", _rdf("2026-12-10T15:45+10:00"), NOW) == [
        (datetime(2026, 12, 10, 5, 45, tzinfo=timezone.utc), "RATE_RELEASE")]
    with pytest.raises(ValueError):
        parse("au_notices", _rdf("2026-12-10T15:45"), NOW)


@pytest.mark.parametrize("source,title,date,code", [
    ("gb_notices", "Bank Rate reduced - Monetary Policy Summary and Minutes", "Tue, 29 Dec 2026 10:00:00 Z", "RATE_RELEASE"),
    ("gb_notices", "Minutes of the Court of Directors", "Tue, 29 Dec 2026 11:00:00 +0100", "BANK_NOTICE"),
    ("us_notices", "Federal Reserve issues FOMC statement", "Tue, 29 Dec 2026 10:00:00 GMT", "RATE_RELEASE"),
    ("us_notices", "Minutes of the Federal Open Market Committee", "Tue, 29 Dec 2026 10:00:00 GMT", "MINUTES_RELEASE"),
    ("us_notices", "Federal Reserve announces FOMC meeting schedule", "Tue, 29 Dec 2026 10:00:00 GMT", "BANK_NOTICE"),
])
def test_notice_classes_and_deduplication(source, title, date, code):
    assert parse(source, _rss(title, date), NOW) == [(NOW, code)]


@pytest.mark.parametrize("days", [1, -120, -121])
def test_publication_window(days):
    stamp = NOW + timedelta(days=days)
    data = _rss("Other", stamp.strftime("%a, %d %b %Y %H:%M:%S %z"))
    assert parse("us_notices", data, NOW) == ([(stamp, "BANK_NOTICE")] if days == -120 else [])


@pytest.mark.parametrize("body", [
    b"<rss>", b"<html/>", b"<!DOCTYPE rss [<!ENTITY a 'b'>]><rss/>",
    _rss("Test", "Tue, 29 Dec 2026 10:00:00"), _rss("Test", "Tue, 29 Dec 2026 10:00:00 -0000"),
    _rss("Test", "Wed, 29 Dec 2026 10:00:00 GMT"), _rss("", "Tue, 29 Dec 2026 10:00:00 GMT"),
])
def test_invalid_sources(body):
    assert set(sources(NOW)) == {"au_notices", "gb_notices", "us_notices"}
    with pytest.raises(ValueError):
        parse("us_notices", body, NOW)
