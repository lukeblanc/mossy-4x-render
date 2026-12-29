# ALGO calendar and central bank notices

The optional observer starts in the existing OANDA practice worker in demo mode.
It has no broker client, order callbacks, trading gates, tuning inputs or alert
recipients. There is no extra service, API key or market data subscription.
It uses private Render logs and the existing data volume. It runs separately
from the strategy and the frozen paper experiments.

## Reading the results

Search private worker logs for `[ALGO-MACRO]`. Every five minutes the report
shows the next four scheduled events, events within 30 minutes either way,
and up to eight bank notices published in the last 24 hours. Times are in
Perth time and UTC. A release within the next 30 minutes can appear in both
calendar lists. Published notices never supply scheduled times for the study.

The schedule refreshes on startup and every six hours. Notices refresh every
30 minutes. Check both observation timestamps and the source fields.
A number counts usable distinct entries. HTTP errors, invalid responses,
partial or empty dates and unavailable feeds signal gaps. A single US jobs
or inflation listing counts as partial for that month. An empty minutes
calendar can also mean no meeting minutes are due. Even responding sources
can be incomplete. Never treat an empty window as clearance to trade.

| Region | Scheduled releases | Published notices |
| --- | --- | --- |
| Australia | [RBA decisions and minutes](https://www.rba.gov.au/schedules-events/calendar/), [ABS CPI](https://www.abs.gov.au/statistics/economy/price-indexes-and-inflation/consumer-price-index-australia) and [labour force](https://www.abs.gov.au/statistics/labour/employment-and-unemployment/labour-force-australia) | [RBA releases](https://www.rba.gov.au/rss/rss-cb-media-releases.xml) |
| UK | [Confirmed MPC decisions](https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates) and [ONS inflation and labour market releases](https://www.ons.gov.uk/releasecalendar) | [Bank of England news](https://www.bankofengland.co.uk/rss/news) |
| US | [Regular FOMC decisions](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm), [Fed minutes](https://www.federalreserve.gov/newsevents/calendar.htm), [New York Fed calendar of CPI and employment](https://www.newyorkfed.org/research/calendars) | [Fed monetary policy releases](https://www.federalreserve.gov/feeds/press_monetary.xml) |

The observer uses the usual local announcement times for scheduled FOMC
and MPC decisions. Dates can change. US monthly pages cover the current
and following month only. This is a selected calendar. It does not measure
surprises, predict direction, capture every headline or send phone alerts.

## Paper comparison

The private schedule database at `DATA_DIR/memory/research/macro/calendar.sqlite`
retains 100 days of snapshots. Every new verified practice ledger or schedule
can produce an `[ALGO-MACRO-REPLAY]` aggregate. The history database opens
read-only. Mismatched identity, currency, totals, freshness, missing journal
evidence or an unavailable calendar prevent publication of a comparison.

The study covers closed, journal-matched MINI_RUN entries over 90 days.
Australian events apply to AUD/USD, UK events to GBP/USD and US events to
both. Each submission must precede its fill by at most 30 seconds. The study
uses the newest schedule already captured at the start of the 30-minute
lookback and at most seven hours old at submission. A listed event within
30 minutes on either side counts as near. No listed match requires responding
sources for that pair and month. Missing evidence counts as unknown.
Historical overlaps before collection began are labelled separately as
backfill and can never improve the paper result.

The hypothetical skips only near entries, keeps unknown trades and holds
all other outcomes fixed. It reports both losses avoided and wins forgone,
using broker net results including financing and costs. It assumes no
replacement trades and cannot establish causation or profitability.
There is no automatic promotion.

Run `pytest -q tests/test_macro_*.py` offline. To retire the observer, revert
the calendar change and redeploy in a separately approved flat window.
No changes to the broker journal or historical snapshots are required.
