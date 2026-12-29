"""Australian official schedules. Never infer a release time from a date alone."""
from datetime import datetime, timezone
from html.parser import HTMLParser
import re
from zoneinfo import ZoneInfo

_ABS = "https://www.abs.gov.au/statistics/"
_SERIES = {"au_cpi": ("Consumer Price Index, Australia", "CPI"),
           "au_jobs": ("Labour Force, Australia", "JOBS")}


def sources(now: datetime) -> dict[str, str]:
    return {
        "au_rba": "https://www.rba.gov.au/schedules-events/calendar/",
        "au_cpi": _ABS + "economy/price-indexes-and-inflation/consumer-price-index-australia",
        "au_jobs": _ABS + "labour/employment-and-unemployment/labour-force-australia",
    }


class _Schedule(HTMLParser):
    def __init__(self):
        super().__init__()
        self.words = []
        self.events = []
        self.start = None
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden = True
        if tag == "article":
            self.start = len(self.words)
            self.times = []
        if tag == "time" and self.start is not None:
            self.times.append(dict(attrs).get("datetime") or "")

    def handle_data(self, data):
        if not self.hidden:
            self.words.extend(data.split())

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = False
        if tag != "article" or self.start is None:
            return
        title = " ".join(self.words[self.start:])
        self.start = None
        if title.startswith(("Monetary Policy Decision Statement",
                             "Statement by the Monetary Policy Board: Monetary Policy Decision")):
            code = "RATE_DECISION"
        elif re.match(r"Minutes of the [A-Za-z]+ \d{4} Monetary Policy (?:Board )?Meeting\b", title):
            code = "MINUTES"
        else:
            return
        if len(self.times) != 1:
            raise ValueError("ambiguous-rba-time")
        stamp = datetime.fromisoformat(self.times[0])
        if stamp.tzinfo is None:
            raise ValueError("missing-rba-offset")
        self.events.append((stamp.astimezone(timezone.utc), code))


def parse(source: str, body: bytes, now: datetime) -> list[tuple[datetime, str]]:
    doc = _Schedule()
    doc.feed(body.decode("utf-8"))
    doc.close()
    if source == "au_rba":
        return sorted(set(doc.events))
    if source not in _SERIES:
        raise ValueError("unknown-source")
    name, code = _SERIES[source]
    pattern = (re.escape(name) + r", [A-Za-z]+ \d{4} Release date:? "
               r"(\d{1,2}/\d{1,2}/\d{4}) (\d{1,2}:\d{2}) ?([ap]m) (AE[DS]T)\b")
    events = set()
    for day, clock, half, zone in re.findall(pattern, " ".join(doc.words), re.I):
        local = datetime.strptime(f"{day} {clock}{half}", "%d/%m/%Y %I:%M%p")
        local = local.replace(tzinfo=ZoneInfo("Australia/Sydney"))
        if local.tzname() != zone.upper():
            raise ValueError("inconsistent-release-zone")
        events.add((local.astimezone(timezone.utc), code))
    return sorted(events)
