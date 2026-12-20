# Cost comparison v1 — practice observation only

The existing Champion, adaptive learner and original frozen exit study are
unchanged. This is a separate comparison of **the same original entries**.
It can flag a fee problem, not prove that skipped orders could be replaced,
or that a different execution policy would have produced this account path.
No automatic parameter edits, promotion, tuning, risk or entry feedback.

## Population and accounting

After a successful hourly ledger sync, inspect the latest complete set of
`[COST-REPLAY]` lines for one `as_of_utc`. Do not add hourly snapshots
together. Only verified AUD practice closes with an instrument/time/ticket
journal match for MINI_RUN on AUD_USD or GBP_USD are studied. Other pairs
and unmatched journal records are outside the population; compare coverage
to the practice ledger before interpreting results. Reject duplicates or
inconsistent closes. No new broker requests or journal repairs are made.

`last80` is the latest 80 such closes combined, plus the two subsets of
that same sample. It is not necessarily the adaptive learner's window.
Net = gross + signed financing − commission − guaranteed fees. Do not
subtract spread again. Allocated commissions are estimates. Stop slippage
is measured only for non-partial closes tied to one exact broker stop
order and price. Positive means adverse. Missing evidence is not zero.
The 20-cent overrun is a descriptive comparison, not a fill guarantee.

## Frozen high-cost hypothesis

Large charges relative to the intended gain might erase the edge on
short targets. Conversely a high win rate on these same entries could
make skipping them costly. Test one cutoff, not a sweep:

1. Use the previous 20 same-pair direct-cost, non-partial closes strictly
   before the logged submission time. Calculate the median debit per
   initial unit (commission + guaranteed fee + financing debits; no credit
   assumption). No current order costs or results enter the decision.
2. Use the side-correct distance from the pre-order signal to the requested
   target, times the original loss-side AUD conversion factor, per unit.
   This is a sizing proxy, not a forecast or executable profit quote.
3. If estimated debit is at least 25% of this proxy, give that entry zero
   P/L on the paper curve. Never suppress a real order. Otherwise retain
   actual net. Preserve baseline P/L for unknown plans, missing pre-order
   data, a submission outside the 30 seconds before fill or insufficient
   prior closes. Never reconstruct a decision from an outcome.
4. Compare per original entry in broker close order. Skips count as zero
   steps for opportunity-based statistics, not as actual filled trades.
   Report winner cost and loss avoided separately; check both against
   the difference in net curves. Drawdown uses cumulative closed results
   starting at zero, not intratrade mark-to-market.

## Evaluation and rejection

Four-week entry windows start at 00:00 Perth on 21 December 2026
(development), 18 January 2027 (validation), and 15 February 2027
(forward), ending 15 March exclusive. Validation and forward comparisons
are withheld until each window ends and all its matched entries close.
The normal ledger and rolling diagnostics remain visible. Never tune on
the reserved periods; a changed rule needs a new prospective protocol.

Treat an incomplete window, fewer than 200 scored entries per window,
under 90% coverage within the matched sample, material journal gaps or
fewer than 20 proposed skips as insufficient evidence. Require positive
paper expectancy in all windows. For both held-out windows require at
least A$0.01 better net expectancy per original entry than Champion,
profit factor defined and at least max(1.05, Champion), and no worse
drawdown. Reject a result driven by a single pair, session or outlier;
check session attribution and robustness independently before review.
These are review criteria, not code that grants trading permission.
Any strategy change requires separate human review and approval.
