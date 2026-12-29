"""Official US schedules. Keep only dated, allowlisted announcements."""
from calendar import month_abbr, month_name
from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo


_ET = ZoneInfo("America/New_York")
_FED = "https://www.federalreserve.gov/"
_NYFED = "https://www.newyorkfed.org/research/calendars/"
_BLS = {"Employment Situation": "JOBS", "Consumer Price Index": "CPI"}


def sources(now: datetime) -> dict[str, str]:
    result = {"us_fomc": _FED + "monetarypolicy/fomccalendars.htm"}
    first = now.astimezone(_ET).replace(day=1)
    for month in (first, first + timedelta(days=31)):
        stamp = month.strftime("%Y%m")
        result["us_fed_" + stamp] = _FED + "newsevents/" + month.strftime("%Y-%B").lower() + ".htm"
        result["us_nyfed_" + stamp] = _NYFED + "i-" + month.strftime("%b%y").lower() + ".html"
    return result


def _utc(year, month, day, hour, minute=0):
    if int(hour) == 0 and int(minute) == 0:
        raise ValueError("unknown-release-time")
    return datetime(year, month, int(day), int(hour), int(minute), tzinfo=_ET).astimezone(timezone.utc)


def _decisions(text, now):
    # Fed statement timing for regular meetings only, never emergency meetings.
    # https://www.federalreserve.gov/newsevents/pressreleases/monetary20130313a.htm
    parts = re.split(r'>(\d{4}) FOMC Meetings</a>', text)
    for year, panel in zip(parts[1::2], parts[2::2]):
        if int(year) not in {now.year, now.year + 1}:
            continue
        for month, day in re.findall(
            r'fomc-meeting__month[^>]*><strong>([A-Za-z/]+)</strong></div>\s*'
            r'<div class="fomc-meeting__date[^>]*>\d{1,2}-(\d{1,2})\*?</div>', panel,
        ):
            final = month.split("/")[-1]
            names = list(month_abbr) if len(final) == 3 else list(month_name)
            yield _utc(int(year), names.index(final), day, 14), "RATE_DECISION"


def _minutes(text, year, month):
    if f'<h4 class="text-center">{month_name[month]} {year}</h4>' not in text:
        return
    for row in text.split('<div class="panel-body">')[1:]:
        event = re.search(
            r'<p>(\d{1,2}:\d{2}) ([ap])\.m\.</p>\s*</div>\s*<div class="col-xs-7">\s*'
            r'<p>FOMC Minutes</p>.{0,900}?</div>\s*<div class="col-xs-3">\s*<p>(\d{1,2})</p>',
            row, re.S,
        )
        if event:
            clock, half, day = event.groups()
            time = datetime.strptime(clock + half + "m", "%I:%M%p")
            yield _utc(year, month, day, time.hour, time.minute), "MINUTES"


def _indicators(text, year, month):
    # The New York Fed lists the BLS releases in Eastern Time in individual date cells.
    if "all Eastern Time" not in text or f'align="center">{month_name[month]} {year}</div>' not in text:
        return
    for cell in text.split("</td>"):
        match = re.search(r'<td\b[^>]*>\s*<div>(\d{1,2})\s*<br', cell)
        if not match:
            continue
        day, details = match[1], cell[match.end():]
        for name, hh, mm in re.findall(
            r'>(Employment Situation|Consumer Price Index)</a>\s*<br\s*/?>\s*\((\d{2}):(\d{2})\)', details,
        ):
            yield _utc(year, month, day, hh, mm), _BLS[name]


def parse(source: str, body: bytes, now: datetime) -> list[tuple[datetime, str]]:
    if source not in sources(now):
        raise ValueError("unknown-us-calendar")
    text = body.decode("utf-8")
    if source == "us_fomc":
        return sorted(set(_decisions(text, now)))
    parse_month = _minutes if source.startswith("us_fed_") else _indicators
    return sorted(set(parse_month(text, int(source[-6:-2]), int(source[-2:]))))
