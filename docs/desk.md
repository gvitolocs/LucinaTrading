# The trading desk

The owner's surface for Lucina's proposals: a local HTTP service that reads the venues,
proposes what the gauge and the hold check support, and places an order only when the owner
has approved it and then spent a code. It lives in `crates/cli/src/desk/` (`mod.rs` for the
config, token and wiring; `api.rs` for the routes; `proposals.rs` for the proposer and the
approve → confirm → place path; `venues.rs` for Bitvavo and T212).

It never decides on its own. Nothing in it moves money between accounts, withdraws, deposits
or transfers: the routes are listed at `api.rs:44` and a test asserts none of them contains
`withdraw`, `deposit` or `transfer`. The meter's own line travels with every proposal —
"A statistical reading of past prices, not advice."

## What it does

```
lucina-trading desk \
  --policy <policy.toml> --mybook <dir> --journal <journal.db> \
  --bind 127.0.0.1:18768 --token-file <token> [--secrets-dir <dir>]
```

It binds loopback unless `--allow-non-loopback` is given, under the same rule `serve`
uses (`serve::authorize_bind`), and answers the page and the JSON API in one process. The
bound listener is handed to `axum::serve` (`api.rs:163`), which reads a request's head and its
body as one stream, so a body that arrives after the head — with `Content-Length` not the
first header line — is still read. Over every route sit the token gate, a 64 KiB body cap
(`MAX_REQUEST_BYTES`, `mod.rs:63`, applied as `DefaultBodyLimit::max`) and a 10 s request
timeout (`REQUEST_TIMEOUT`, `mod.rs:65`).

The proposer's timer (`mod.rs:559`) wakes every 15 minutes (`REFRESH_EVERY`), lets the
expired proposals go, and — only once per new daily bar — refreshes each watchlist item's
bars through the venue ingest paths and reads the meter (`proposals.rs:430`,
`proposals.rs:514`). `POST /api/proposals/refresh` runs the same pass on demand. Expiry is
also closed whenever proposals are listed, so a stale proposal never reads as open.

Placements are serialised by a per-process mutex (`proposals.rs:1210`): two confirmations
arriving together cannot become two orders.

Proposals, approvals, confirm codes, placements and the watchlist are journalled beside the
orders in `crates/storage/src/journal.rs` (tables `proposals`, `approvals`, `placements`,
`watchlist`). An existing journal keeps opening: the new tables are added in place.

## What proposes

Only two things do, and nothing else does:

| Condition | Proposal |
| --- | --- |
| meter score ≥ +0.5 (`BUY_SCORE`, `proposals.rs:48`) and nothing held | a buy |
| holding, and either the hold check says exit or stop, or the meter is ≤ −0.5 (`SELL_SCORE`) | a sell of the whole holding |

Sizes are the policy's, not the desk's: a buy is `min(maximum_position_size, 10% of
experimental_capital)` in EUR — Bitvavo as a market order by `amountQuote`, T212 as a limit
at the last close × 1.002. A sell is Bitvavo by quantity, or T212 as a limit at the last
close × 0.998.

Each proposal carries its rationale: the meter's label and score with the top three votes
that produced them, each selected strategy's signal and edge verdict, the hold check's line
for a sell, and the disclaimer. Risk is evaluated with the meter's last close as the
reference price, and the decision and its reasons are stored on the proposal.

There is at most one open proposal per (symbol, venue, side), and a proposal expires six
hours after it was made (`PROPOSAL_TTL`, `mod.rs:48`). A protective stop is never proposed
automatically — it is a separate `sell`/`stop` proposal, and only when the owner asks for it
(`POST /api/proposals/refresh` with `{"withProtectiveStop": true}`).

## Approve, confirm, place

This is the only path that sends an order.

1. `POST /api/proposals/{id}/approve` re-checks that the proposal is open and unexpired — or
   already `approved` with its code spent or missing, which it hands a fresh code for rather
   than stranding — that the venue is live, and re-evaluates risk at a fresh price. A
   proposal the risk engine now refuses answers `409` with its reasons. An approval that
   passes mints a six digit code, valid 60 seconds (`CONFIRM_TTL`, `mod.rs:50`), and moves the
   proposal to `approved`. **Nothing is sent here.**
2. `POST /api/proposals/{id}/confirm` with `{"code": "…"}` spends that code, writes the
   proposal down as `sending`, and only then places the order — exactly once. The venue's
   answer replaces `sending` with `placed`, `failed` or `unknown`. A desk killed between the
   two leaves `sending`, which nothing moves on: the owner reconciles it from the open
   orders, and the desk lists every one of them in its announce lines at startup.

The rules the path holds to:

| Rule | Where |
| --- | --- |
| the code is stored only as a salted SHA-256 digest, never plain | `proposals.rs:1183`, `code_hash` at `proposals.rs:1400` |
| codes and the plugin token are compared in constant time, lengths included | `constant_time_eq`, `mod.rs:165` |
| the proposal is marked `sending` and its code spent in one journal step *before* the order is sent, so a crash in between cannot leave it `approved` and confirmable a second time | `confirm`, `proposals.rs:1282` |
| a `sending` proposal is refused by confirm, by approve and by reject, and no expiry path touches it | `reject` at `proposals.rs:1334`, `expire` at `proposals.rs:1357`, `mark_expired` at `journal.rs:1138` |
| a second confirm sends nothing | `proposals.rs:1213` |
| a wrong or expired code sends nothing | `proposals.rs:1240`, `proposals.rs:1248` |
| `place_order` is called once; `OrderStateUnknown` becomes `unknown` and is never retried | `proposals.rs:1295` |
| at most 10 placed orders per UTC day, then `409` (`MAX_PLACED_PER_UTC_DAY`) | `proposals.rs:1267` |
| three wrong codes spend the approval: it is cleared and the proposal goes back to `open` with the error "three wrong codes: approve again" (`MAX_WRONG_CODES`, `WRONG_CODES_SPENT`) | `proposals.rs:1260`, `note_wrong_code` |
| a confirm that finds the code spent, or never written down, hands the proposal back to `open` with "the confirm code expired: approve again" instead of stranding it approved (`CODE_GONE`) | `proposals.rs:1240`, `reopen` at `proposals.rs:1380` |
| `approve` also accepts a proposal already `approved` whose code is spent or missing, and replaces that row rather than issuing a second live code — one `approvals` row per proposal id | `approve` at `proposals.rs:1090` |

## How live is switched on

Live is a property of the policy and the risk engine, not of a flag on a request. A venue is
`live` only when all three hold (`Venue::is_live`, `venues.rs:79`, which also demands a client
was built):

| Requirement | Why |
| --- | --- |
| `live_authorized = true` in the policy | the owner's authorization, read from the file |
| `LiveAuthorization::from_engine(&RiskEngine)` succeeds | every numeric limit set, `maximum_order_frequency_per_day` positive, `authorized_instruments` non-empty, and the symbol an authorized instrument |
| `[venues.bitvavo] operator_id = <int>` for Bitvavo | Bitvavo requires an operator id on every order; without one a live client would refuse every placement locally |

With credentials but without those, the venue is `paper`: reads work, proposals can be made,
and an approval answers `409 venue is not live`. With no credentials it is `off`. Credentials
come from `BITVAVO_API_KEY` / `BITVAVO_API_SECRET` and `TRADING212_API_KEY` /
`TRADING212_API_SECRET`, falling back to `$XDG_RUNTIME_DIR/lucina-secrets` and then to
`--secrets-dir`, exactly as `bitvavo-balance` does. No key, secret or signature is ever
logged.

## The token file

`--token-file` names a file that must exist, be a regular file and not a symbolic link,
carry mode `0600`, be owned by the user this process runs as, and hold at least 32 bytes.
Anything else is a refusal to start rather than a weaker rule: a world readable token on a
loopback port is a token every other account on the machine holds, and loopback is not a
secret (`Token::load`, `mod.rs:107`). The metadata is read with `symlink_metadata`, so the link
itself is what is inspected and a token cannot be moved or swapped somewhere else on the
machine.

Every route except `GET /plugin.json` and `GET /health` requires the header
`X-Lucina-Plugin-Token: <token>` to equal the file's contents; otherwise the desk answers
`401 {"error":{"code":"unauthorized",…}}`. The gate is one middleware over the whole router
(`require_token`, `api.rs:207`), and the 404 fallback asks for the token too, so an unknown
path does not tell an unasked caller what the desk serves. The comparison is in constant time,
and there is no CORS: the page is served from the same origin as the API, so nothing else needs
to be allowed.

## The routes

| Route | What it answers |
| --- | --- |
| `GET /plugin.json` | the manifest, without a token |
| `GET /health` | liveness, without a token |
| `GET /ui`, `GET /ui/` | the page (`crates/cli/assets/desk.html`), one self-contained file; any other `/ui/{asset}` is `404` |
| `GET /api/overview` | venues, modes, cash, positions, open orders, totals, policy |
| `GET`/`PUT /api/watchlist` | the watchlist; `PUT` replaces it and validates symbols and strategy ids |
| `GET /api/strategies[?symbol=S]` | the registry; `symbol` adds each rule's backtest and edge verdict |
| `GET /api/meter?symbol=S[&strategies=a,b]` | the meter reading, exactly as `lucina-trading meter --json` prints it |
| `GET /api/signals` | per watchlist item: meter, each strategy's signal, the holding and its hold check |
| `GET /api/proposals?status=open\|all` | proposals |
| `POST /api/proposals/refresh` | run the proposer now and answer what it made |
| `POST /api/proposals` | the owner's own order idea, as a proposal with risk evaluated |
| `POST /api/proposals/{id}/approve` | re-cost it, then hand back the confirm code |
| `POST /api/proposals/{id}/confirm` | spend the code and place the order, once |
| `POST /api/proposals/{id}/reject` | mark it rejected |
| `DELETE /api/orders/{venue}/{orderId}` | cancel an open order |
| `GET /api/journal?limit=N` | recent orders, fills and decisions |
| `GET /api/paper-auto` | the paper engine's bankroll, sleeve and last cycles it thought through; `{"active": false, "state": null, "recent_thoughts": []}` while it has not run |

Errors are always `{"error":{"code","message"}}`, whatever the status: an unknown path answers
`404`, a known path with the wrong method `405` and names the methods it does answer, a body
over the cap `413`, and a request the desk has not answered within `REQUEST_TIMEOUT` `408`.
The rejections axum writes for itself carry a plain-text line instead, so `contract_errors`
(`api.rs:264`) replaces any error body that is not already the contract's json.