"""After-publication notices only. Never use these timestamps as advance warnings."""
import re
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree


def sources(now: datetime) -> dict[str, str]:
    return {
        "au_notices": "https://www.rba.gov.au/rss/rss-cb-media-releases.xml",
        "gb_notices": "https://www.bankofengland.co.uk/rss/news",
        "us_notices": "https://www.federalreserve.gov/feeds/press_monetary.xml",
    }


def _kind(source, title):
    if source == "us_notices":
        if title.startswith("federal reserve issues fomc statement"):
            return "RATE_RELEASE"
        if title.startswith("minutes of the federal open market committee"):
            return "MINUTES_RELEASE"
    elif source == "gb_notices":
        # A combined decision and minutes is one rate announcement.
        if title.startswith("bank rate ") and "monetary policy summary and minutes" in title:
            return "RATE_RELEASE"
        if title.startswith("minutes of the monetary policy committee"):
            return "MINUTES_RELEASE"
    elif source == "au_notices":
        if "monetary policy decision" in title:
            return "RATE_RELEASE"
        if title.startswith("minutes of the monetary policy"):
            return "MINUTES_RELEASE"
    return "BANK_NOTICE"


def _timestamp(s, rdf):
    if rdf:
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?(Z|[+-]\d\d:\d\d)", s) or s.endswith("-00:00"):
            raise ValueError("invalid-notice-date")
        return datetime.fromisoformat(s).astimezone(timezone.utc)
    if s.endswith("-0000"):
        raise ValueError("unknown-notice-timezone")
    stamp = datetime.strptime(s.replace(" GMT", " +0000"), "%a, %d %b %Y %H:%M:%S %z")
    if stamp.strftime("%a") != s[:3]:
        raise ValueError("invalid-notice-weekday")
    return stamp.astimezone(timezone.utc)


def parse(source: str, body: bytes, now: datetime) -> list[tuple[datetime, str]]:
    """Return distinct publication times and classifications, never raw feed text."""
    text = body.decode("utf-8-sig")
    if (source not in sources(now) or now.utcoffset() is None or "\x00" in text
            or "<!DOCTYPE" in text or "<!ENTITY" in text):
        raise ValueError("invalid-notices")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        raise ValueError("invalid-notice-feed") from None
    rdf = source == "au_notices"
    items = root.findall("./{http://purl.org/rss/1.0/}item" if rdf else "./channel/item")
    if not items:
        raise ValueError("missing-notices")
    cutoff = now.astimezone(timezone.utc)
    events = set()
    for item in items:
        title = " ".join((item.findtext("{*}title") or "").lower().split())
        field = "{http://purl.org/dc/elements/1.1/}date" if rdf else "pubDate"
        try:
            stamp = _timestamp((item.findtext(field) or "").strip(), rdf)
        except ValueError:
            raise ValueError("invalid-notice-date") from None
        if not title:
            raise ValueError("missing-notice-title")
        if cutoff - timedelta(days=120) <= stamp <= cutoff:
            events.add((stamp, _kind(source, title)))
    return sorted(events)
