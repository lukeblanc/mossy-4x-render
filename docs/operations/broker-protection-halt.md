# Broker protection halt: diagnosis and review

The Singapore demo worker uses two independent signals: scheduler liveness and
permission to open trades. A live scheduler with no open positions can still have
`broker_entry_halted=true`. Read `broker_entry_halt_reason` in `/status` or the
`HEALTH_STATUS` log; observing this property does not clear the latch.
The existing `/status` route may refresh broker positions and run the protection
audit, which can emergency-close an unsafe trade. Only the halt property itself
is side-effect-free; prefer already-emitted logs for strictly read-only inspection.

## Protection evidence

Demo/practice audits share one extra GET between exact trade detail and
loss-side pricing. Only early network failures, timeouts, remote protocol
failures and HTTP 500/502/503/504 qualify (under 1.5 seconds since audit
start; 0.75-second HTTPX per-phase timeout on retry, not a wall-clock cap).
There is no extra order request, sleep, stale-cache extension, or retry for
bad credentials, rate limits or invalid protection. The retry must still
pass all normal checks. An unresolved read still latches and takes the
existing exact-ticket emergency path. A later good read does not release it.

`[BROKER][PROTECTION-AUDIT]` logs a specific `audit_reason` before emergency closure.
A missing stop, a cancelled/mismatched stop, unavailable broker evidence, and a
valid stop above the cash-risk limit are distinct conditions. Only selected
fields are logged; account IDs, credentials and raw broker responses are excluded.

The legacy `unprotected-open-trade` latch category is retained for compatibility.
It does not, by itself, prove that a stop was missing. The cash-risk diagnostic
includes stop ID, units, entry/stop prices, current loss-side conversion factor,
calculated stop exposure and the effective cash limit.

An exact-ID `CLOSED` detail with no contradictory instrument/units evidence is
logged as `trade-closed-during-audit`, without
attempting to close that trade again. It invalidates the earlier open-trade list:
the audit refreshes the list once and audits every remaining trade, including
newly observed exposure. It returns only the refreshed, audited snapshot.
A failed/malformed refresh, a closed ID still listed, or another closure during
the second pass returns unavailable and retains an entry halt. Unknown states
still fail closed. Diagnostics exclude raw state values, errors and responses.

A confirmed opening can also close before its initial stop verification. The
worker accepts that fill for normal journal and entry counting only after an
exact-ID/instrument `CLOSED` detail with zero units, a fresh AUD account summary
with zero trades/positions/pending orders and a transaction cursor beyond the
fill, an empty fresh open list, and another exact closure check. It logs
`closed-before-stop-verification` with selected fields. Failed or contradictory
evidence latches a halt and audits both the known filled trade and remaining
exposure, even when the list omits that fill. Unsafe or unknown exact details
retain emergency-close behavior; a positively closed trade needs no repeat close.
No normal audit path clears an existing halt or retries the opening order.

The opted-in ten-fill experiment's demo/practice and A$0.20 guards also apply
after completion, before its existing serialized Champion handoff. This does not
activate the experiment or change its ledger, quota, daily limits or sizing.

The October 9 trade 7610 had a verified stop at entry, followed by a later
`trade-details-unavailable` audit and a confirmed emergency close. Those logs do
not establish a benign pre-audit closure or the reason for the failed detail
read. That unavailable-audit path still fails closed and cannot justify clearing
the retained halt.

## Conversion headroom

New positions whose quote currency differs from the account currency use at most
98% of the configured cash limit for sizing. With the default A$0.50 limit, the
sizing budget is A$0.49 before units are rounded down. A smaller percentage-risk
request remains smaller, and stricter configured cash limits remain stricter.

The broker still audits against the unchanged hard maximum of A$0.50 (or the
stricter configured limit). Conversion changes exceeding the small reserve can
still trigger the guard. Headroom reduces sensitivity to small conversion moves;
it is not a guaranteed maximum realized loss or proof of profitability.

## Recovery is consequential

Normal open-trade polling, confirmation of a closed trade and startup do not
clear the persisted entry halt. A clean snapshot does not authorize recovery
of an earlier incident.

Startup `connectivity_check()` is **not read-only**: it can still attempt to
close unsafe trades, but automatic clearance of a retained halt is removed.
Restarting or redeploying preserves that halt. Do not use the method merely to
check status or delete the halt marker to bypass incident review.

Before approved recovery:

1. Read exact broker transaction/order evidence for the affected trade and stop;
   reconcile confirmed closure, current exposure and pending entry orders
2. Preserve the demo/practice environment, protective stops, cash cap, position
   limit and persisted daily/weekly/drawdown state
3. Review the specific audit reason. Missing historical diagnostic inputs mean
   the historical cause remains unverified
4. Obtain approval for the controlled deployment/restart or other recovery action
5. After recovery, verify the audit/recovery log and halt field, journal consistency,
   intended sizing and confirmed broker stop before claiming entries are healthy

### Read-only delayed close review

For an approved review, use a short-lived private `MOSSY_PROTECTION_REVIEW`
JSON object with `trade_id`, `stop_order_id`, `incident_at_utc`, `expires_at_utc`
and the exact top-level `marker_mtime_ns` string from the latest AUDIT-MARKER.
The same demo, expiry, marker, exposure, stop, journal and timeline checks
apply as for delayed recovery. A nonempty review setting takes precedence
over recovery, even when malformed or expired. The review path cannot
write a receipt, archive the marker or release the halt.

The private `[BROKER][PROTECTION-REVIEW]` log reports `review-only` with
the exact fill ID, broker time, terminal stop state and last transaction ID
only after validation. Check these against the incident before a separately
authorized recovery. Clear the review setting after use. Never publish
account details or a filled-in request.

Both review and recovery read at most eight consecutive pages of up to
1,000 IDs each from the opening fill through the initial flat-account cursor.
Every ID must be present exactly once. Missing pages, drift, excessive ranges,
partial reductions or conflicting fills keep the halt in place. Ordinary
trade-detail lookups retain their single filtered range and request budget.

### Explicit incident recovery

`MOSSY_PROTECTION_RECOVERY` is an optional operator-request JSON object containing
`trade_id`, `stop_order_id`, `incident_at_utc` and `expires_at_utc`. Do not set it
until the incident and the consequential resumption of demo entries are reviewed
and authorized. It is evaluated once before status and scheduler threads start.
It is not a general reset flag. Remove/empty it after the controlled rollout.

Recovery requires demo/practice, a cash limit and hard-loss limit of at most
A$0.20, one-position limits, the exact unavailable-audit halt, and a marker
modification time within ten seconds of the reviewed incident. The request must
expire within the next hour. Two fresh summary/open-trades/open-positions/pending-
orders checks must agree on a single transaction cursor and show a flat AUD
account. Exact opening and full-close transactions must identify the incident
trade, its historical stop must be terminal and correctly bound, and existing
journal direction, quantity, prices, closure time and realized P/L must agree.
The journal's optional exit price is verified when present; exact broker close
transactions supply that evidence when the profit guard recorded no exit price.

Only after these checks does recovery write a durable one-use receipt and archive
the unchanged halt marker. It makes no broker writes, does not alter journal or
risk state, and cannot replay against a later halt. Failed/missing/contradictory
evidence retains the halt. A successful recovery permits the existing strategy
to evaluate demo entries; it does not force a trade or certify future profits.

The original request requires closure within 120 seconds of the reviewed
incident. Do not move that timestamp to fit a later close. For a delayed
closure only, an independently authorized request can additionally include
`reviewed_delayed_close`, an object with four exact strings:
`marker_mtime_ns` (latest AUDIT-MARKER, not the first failure),
`account_cursor`, `closing_transaction_id` and `close_time_utc` (verbatim
broker timestamp). Recheck the marker after any new failure. This branch
requires closure more than 120 seconds but at most 96 hours after that
marker, with original stop creation before the marker and either a matching
stop fill or a broker cancellation explicitly tied to the closing batch,
account, order and time. Missing, replaced, conflicting or partial evidence
blocks recovery. No request is generated by the worker. Deployment approval
is not approval to populate this setting or release a halt.

Audit read failures now include an allowlisted error category and an HTTP status
when available. Raw error messages, bodies, account URLs and credentials remain
excluded. Authentication failures still fail closed without a retry or clearance.

The September 28 incident had a verified stop at entry and a later generic audit
failure. Conversion drift is a plausible explanation, not a confirmed root cause
without the failing audit payload or broker transaction evidence.

## Read-only MCP monitoring compatibility

The optional heartbeat fields are `broker_entry_halted` and a finite allowlisted
`broker_entry_halt_reason`. Unrecognized persisted reasons are reduced to `other`;
raw text is not transmitted. A new bridge treats an older worker's absent halt
state as unknown and blocks an all-clear supervisory result.

Before sending these fields, the worker checks an authenticated GET capability
response on the configured internal heartbeat URL. An older bridge's 405 response
now returns `unsupported-heartbeat-capabilities` without posting or stripping halt
fields. The legacy payload downgrade has been retired. Failed negotiation does
not update the successful-delivery throttle, so the next publish attempt can
retry immediately after an approved bridge upgrade. Consult worker logs while
monitoring is unavailable; failed publication does not alter trading behavior.
Authentication errors, malformed capability responses, and heartbeat validation
failures are not downgraded or treated as successful delivery.

No new credential or status destination is introduced. The capability endpoint
reports field support only; it cannot clear a latch or submit a trade. Both bridge
and worker changes require their own approved rollout; this patch deploys neither.

The worker publishes unchanged runtime state every ten minutes, including when
off-session or halted. Previously its four-hour idle interval exceeded the
bridge's fifteen-minute freshness limit, making a healthy transport appear stale
and preventing revision validation for learning reviews. State changes still
publish immediately; failed delivery is never marked successful. This changes
monitoring traffic only: sessions, entry halts, risk limits and evidence freshness
requirements remain unchanged. A fresh heartbeat is not clearance to trade.
