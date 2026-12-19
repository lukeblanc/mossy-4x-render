# Practice paper lab v1 — 14 December 2026

Check both flags in the worker's HEALTH_STATUS. A broker protection halt and
a latched peak drawdown halt are independent. False for both is not a promise
of entry. A fresh practice run needs the separate owner-approved procedure in
[demo-run-reset](demo-run-reset.md); this study cannot initiate one.

PAPER-LAB is a private five-minute snapshot of **overlapping** rolling 24-hour
windows, not a trade ledger. Never sum reports. No credentials or network calls
are needed. Replay the original databases by passing the UTC as-of time, revision,
configuration fingerprint and recorded per-pair stop/target multipliers to
src.paper_lab.snapshot. Keep revisions/configurations separate. Missing inputs
are unavailable, not a zero result. The thread retries without affecting orders.

The worker reports aggregate `gap_reasons` per instrument. These counts sum to
the number of excluded gaps in the current window. Successive windows overlap.

## Offline gap audit

Use consistent, checkpointed SQLite backups of the observation and quote
databases. Pass their paths, the full revision and fingerprint, the recorded
multipliers and a timezone-aware UTC cutoff to the same replay.

```python
from src.paper_lab import snapshot

report = snapshot(observations, prices, revision, fingerprint, multiples, cutoff, audit=True)
rows = report["audit"]["rows"]
```

The worker never requests these rows. Keep them private. Compare only within
one revision, fingerprint and set of multipliers. Use the stable opportunity
ID to count each bar once across windows. An early pending result can mature
at a later cutoff. Investigate conflicting final outcomes before using them.
Only paired rows carry arm results in pips. A null confirmation means a skip.

For gaps, inspect the first failing interval and reason. A missing or late
entry quote is measured from the end of the delay. A path gap is measured
between receipts. A missing next quote is measured up to the cutoff.
Non-increasing receipt times are flagged separately. The reason describes
the usable samples and cannot identify why a price was missing. Keep all
exclusions visible and never fill gaps by interpolation.

## Frozen study design

The most recent 80 matched demo closes had 42 winners but larger average losses
than wins. Test payoff geometry before changing the entry model. These are
completed-bar signals, **not** Champion fills or proof all later filters pass.
They can overlap, including when execution is halted; do not treat pip sums as NAV.

- AUD/USD and GBP/USD only. First active, session-cleared event per completed
  BUY/SELL bar; exclude UTC weekends and observations five minutes late or older.
  Use the first recorded broker quote at least 30 seconds after the cycle stamp.
  Use ask to enter long, bid to exit; reverse for shorts. Reject a spread at or
  above stop distance. Quotes must be received within 15 seconds of broker time.
  Discard the whole comparison for a gap over 30 seconds before resolution.
- Reference: completed-bar ATR times the worker's resolved stop and target
  multiples. Larger target: same stop, 1.5 times reference target. This can
  raise the average win but could turn small winners into losses.
- Trail: same stop until the reference target is reached, then trail the best
  observed liquidation price by half the reference target, without a fixed
  take-profit. It may keep long runs but give back gains on reversals.
- Confirmation: first positive executable move within 60 seconds before the
  reference stop, pay the new spread, then use reference distances. A missed
  trade earns zero per opportunity, not a win. It could avoid false starts or
  buy too late. All arms exit by the first sample at or after 30 minutes from
  initial entry. Score the sampled price, not a perfect stop fill.
- Count only fully paired outcomes. Stress subtracts 0.5 pip per simulated
  round trip. No fees, financing, latency model beyond the delay, cash sizing,
  tick-perfect path, or portfolio constraints are inferred.

## Review only; no promotion path in this code

Use UTC bar opens: development 14 Dec–10 Jan, validation 11 Jan–7 Feb, and
untouched forward review 8 Feb–7 Mar 2027. Freeze before validation. Require
at least 200 complete paired opportunities per window, 50 per pair and at least
90% coverage of eligible signals. Inadequate evidence means no selection.
Require positive stressed development and forward expectancy, a positive
lower 95% day-block bootstrap bound for paired validation improvement, profit
factor above 1.05 and no worse than reference, no worse drawdown, and no
dependence on one pair/session. Recheck against actual broker-confirmed
Champion entries, costs and exposure limits before requesting Luke's approval.
No paper result is automatically applied.
