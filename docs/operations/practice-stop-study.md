# Does a closer stop save more than it costs?

This is a separate development comparison for the demo paper lab. It cannot
submit orders, resize trades or promote a strategy. It reads the same local
observation and practice quote databases as [the original study](practice-paper-lab.md).
The four original arms, their selection rules and their reporting are unchanged.

## One change

Move the simulated stop to **75% of the reference distance**. Keep the same
entry, side, target, nominal units and 30-minute horizon. Use the first active
session-cleared completed-bar BUY or SELL observed less than five minutes
after close. Skip weekends. Apply the same 30-second delay and use ask then
bid for a long, bid then ask for a short. Reject both entries if their spread
is at least the smaller stop. Use recorded prices, including overshoots.
Differences are rounded to 12 decimal places before barrier comparisons.

Both exits need valid samples through reference resolution. Keep the first
tighter stop hit even if the price then recovers. A missing path after the
early exit can invalidate the whole pair. Both use quotes at most 15 seconds
old at receipt, strictly increasing receipts and a 30-second maximum gap.
Do not interpolate. The larger-target, trailing and confirmation arms are
irrelevant here, so eligible counts can differ from the four-way comparison.

## Reading the private report

The existing demo-only observer emits aggregate `[PAPER-STOP]` rows during
development only (14 December 2026 to 11 January 2027 UTC, end exclusive).
It does not open validation or forward windows. Each row reports one UTC
bar-open date, revision, configuration and set of reference ATR multipliers.
A new build can replay earlier builds on the same full configuration using
the **reporter's** multipliers. Check those against the earlier report before
interpreting a comparison. Earlier builds are retrospective diagnostics.
Never pool them with new observations. A restart can cover the same market bar.

Reports repeat roughly every five minutes. Keep only the latest successful
cutoff per group. The previous UTC day is also replayed on startup and during
the first two UTC hours for entries that mature across midnight. A partial
day, missing report or unresolved path cannot establish a final outcome.
Replay privately with `src.paper_stop_study.snapshots` on consistent SQLite
copies using the full worker revision, full configuration fingerprint,
reference multipliers and a timezone-aware cutoff. Keep raw records private.

- Review signal counts, pending outcomes, excluded spreads and gap reasons
  alongside paired counts. Use paired / signals as a conservative coverage check.
- Saved pips measure smaller losses. Winner damage includes the original
  gain given up **and** the loss taken instead. Other damage includes
  break-even or losing trades that would finish worse.
- Delta equals saved pips less both kinds of damage, subject to rounding.
  Compare total and mean loss, wins and losses, and stressed pips after
  subtracting 0.5 pip per filled opportunity. Break-even is neither a win nor
  a loss. A missing mean indicates no scored losses.
- Signals can overlap and include blocked entries. Pips are neither cash
  returns nor actual broker fills. Spread is embedded. Other costs and
  portfolio constraints are not modelled.

Keep the original evidence gates, including 200 pairs of outcomes per window,
50 per instrument and 90% coverage. Check both instruments separately. No
selection on poor coverage or one instrument alone. A positive development
result would still need independent validation, forward evidence, actual
after-cost checks and owner review.
