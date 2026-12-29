"""Official UK calendars for offline ALGO analysis. No fetching or broker access."""
import re
from datetime import datetime, timezone
from html import unescape
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

_ONS = "https://www.ons.gov.uk/releasecalendar?rss&keywords={}&release-type=type-upcoming&limit=50"
_SERIES = {
    "gb_cpi": ("Consumer+price+inflation", "consumerpriceinflationuk", "CPI"),
    "gb_jobs": ("Labour+market", "uklabourmarket", "JOBS"),
}


def sources(now: datetime) -> dict[str, str]:
    return {
        **{key: _ONS.format(spec[0]) for key, spec in _SERIES.items()},
        "gb_boe": "https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates",
    }


def _ons(source, text):
    # The ONS RSS query also includes related regional releases and time series.
    _, slug, code = _SERIES[source]
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("unsupported-xml")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        raise ValueError("invalid-ons-feed") from None
    for item in root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        if not re.fullmatch(r"https://www\.ons\.gov\.uk/releases/" + slug + r"[a-z]+\d{4}", link):
            continue
        stamp = datetime.strptime((item.findtext("pubDate") or "").strip(), "%a, %d %b %Y %H:%M:%S %z")
        if stamp.hour == stamp.minute == stamp.second == 0:
            raise ValueError("unknown-ons-time")
        yield stamp.astimezone(timezone.utc), code


def _mpc(text):
    # https://www.bankofengland.co.uk/monetary-policy specifies noon London
    # time for the simultaneous decision and minutes. Ignore provisional tables.
    for year, table in re.findall(
        r"<h2[^>]*>\s*(\d{4}) confirmed dates\s*</h2>\s*<table[^>]*>(.*?)</table>",
        text, re.I | re.S,
    ):
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.I | re.S):
            cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.I | re.S)
            if len(cells) < 2 or "MPC Summary and minutes" not in cells[1]:
                continue
            date = " ".join(unescape(re.sub("<[^>]*>", "", cells[0])).split())
            local = datetime.strptime(f"{date} {year}", "%A %d %B %Y")
            if local.strftime("%A") != date.split()[0]:
                raise ValueError("invalid-mpc-weekday")
            stamp = local.replace(hour=12, tzinfo=ZoneInfo("Europe/London"))
            yield stamp.astimezone(timezone.utc), "RATE_DECISION"


def parse(source: str, body: bytes, now: datetime) -> list[tuple[datetime, str]]:
    if source not in sources(now):
        raise ValueError("unknown-uk-source")
    text = body.decode("utf-8")
    return sorted(set(_mpc(text) if source == "gb_boe" else _ons(source, text)))
