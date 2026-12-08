# LT-C005 · Broker isolation, reconciliation completeness and the no-withdrawal guarantee

- Branch: `prop/broker-reconciliation` (base `9148065306`)
- Suite: `crates/broker/tests/prop_broker_reconciliation.rs` — 23 tests, all prefixed `prop_`
- Gate: `cargo test --workspace --locked prop_`

One singular property, verified in isolation. Nothing here tests strategy logic, price
feeds or report formatting; it tests that a paper session cannot move money, that no
code path to move money exists, that credentials stay private, and that reconciliation
between the local journal and the broker's book is complete and ordering-independent.

The suite is hermetic. Every venue it talks to is a `wiremock` server on loopback, plus
one probe aimed at a loopback port that was bound and released, so no packet leaves the
machine and no credential is needed.

## The property, as four clauses

1. **Isolation.** Neither `Trading212Client::paper`, `BitvavoClient::paper` nor
   `PaperBook` can ever submit a real-money order. `BitvavoClient::paper` refuses
   `POST`/`DELETE /order` before building any HTTP request, `Trading212Client::paper`
   never targets `live.trading212.com`, and `PaperBook` makes zero network calls.
2. **No money movement.** Zero withdrawal, deposit or transfer endpoints exist anywhere
   in `crates/broker/src/`.
3. **Credential containment.** `Trading212Credentials` and `BitvavoCredentials` never
   leak key or secret material in `Debug`, `Display` or error messages, and never
   consult repository `.env` files.
4. **Reconciliation completeness.** `reconcile_orders(local, remote)` deterministically
   classifies every transition — fills, partial fills, status drift, unknown remote
   orders, missing local working orders — regardless of input ordering.

## Clause 1 · isolation

| Test | What it pins |
| --- | --- |
| `prop_paper_constructors_never_address_a_live_venue` | `Trading212Client::paper(...).base_url()` is `PAPER_BASE_URL` (`https://demo.trading212.com/api/v0`), `endpoint(Paper)` and `endpoint(Backtest)` both resolve to demo, the two hosts differ, the paper client's `Debug` output never names the live host, and `PaperBook` claims `ExecutionMode::Paper` while holding no venue address at all. |
| `prop_bitvavo_paper_refuses_order_mutation_before_building_a_request` | The refusal is *pre-request*, proved twice: a catch-all mock that answers `500` to anything records **zero** received requests, and a second client aimed at a closed loopback port still returns `BrokerError::Refused` rather than `BrokerError::Transport` — which is only possible if no socket was attempted. Covers `place_limit_order` for both sides, `cancel_order` including a path-traversal id and a blank id, and `ExecutionMode::Backtest` (`BitvavoClient::public()`), so no mode other than `Live` reaches the order routes. |
| `prop_bitvavo_paper_reads_are_allowed_and_only_reads_happen` | Isolation is about submitting, not about being unusable: `account_summary`, `positions`, `open_orders`, `get_order`, `server_time_ms`, `ticker_book`, `candles` all succeed against the mock, and **every** recorded request is `GET`. Signed reads carry the `Bitvavo-Access-Signature` header; the refused mutations contribute nothing to the log. A `live` client built with a policy-minted token is *not* refused, which shows the gate is the mode and not a stub. |
| `prop_trading212_paper_traffic_stays_on_equity_routes` | All six `Broker` methods against a mock: six requests, every path under `/equity/`, no money-movement word, no `cash` route, no credential in any path or header. Confirms `paper()` is demo-only and that naming the live host requires `live(credentials, authorization)`. |
| `prop_live_submission_needs_a_policy_minted_authorization` | `LiveAuthorization` cannot be constructed by hand: the default policy, a revoked policy (`live_authorized: false`) and an `live_authorized: true` policy with unfilled bounds all fail, naming `live_authorized` where relevant. Only a complete, signed policy mints it, minting is stable, and the token unlocks exactly one endpoint (`LIVE_BASE_URL`). |
| `prop_paper_book_makes_no_network_call_of_any_kind` | Static half: production text of `paper_book.rs` contains no `reqwest`, `hyper`, `ureq`, `TcpStream`, `UdpSocket`, `UnixStream`, `std::net`, `tokio::net`, `wiremock`, `Method::`, `.send(`, `with_base_url`, `Credentials`, `api_key`, `http://`, `https://` or `wss://`. Dynamic half: a full session (place, fill via an externally supplied quote, cancel, expiry check, journal rebuild, sync bookkeeping) runs while a catch-all mock records **zero** requests. Also pins that the book invents no fills until a price is handed in, never fills worse than the limit, and refuses a cancel of an already-filled order. |
| `prop_no_shipped_code_reaches_a_live_venue` | Across every `crates/*/src/**/*.rs` file, production text contains no `with_base_url` aimed at `live.trading212.com`/`LIVE_BASE_URL`, and no `Client::live(` call site at all — both constructors' live paths exist only inside the adapters' own `#[cfg(test)]` modules. |

## Clause 2 · no withdrawal, deposit or transfer endpoint exists

| Test | What it pins |
| --- | --- |
| `prop_no_money_movement_route_or_function_exists_in_the_broker_crate` | Scans every route and URL literal and every `fn` name in the crate's production text. No literal or identifier may contain `withdraw`, `deposit`, `transfer`, `payout` or `remittance`, and every addressed path must sit under the small allow-list (`/equity/`, `/order`, `/ordersOpen`, `/balance`, `/ticker/`, `/time`, `/v2`, `/api/`, plus any `…/candles`). Absolute URLs are judged by their path, so a base-constant cannot smuggle a route past the list. The scan asserts it found at least six routes, so an empty parse can never pass vacuously. |
| `prop_broker_trait_exposes_no_money_movement_operation` | Parses the body of `pub trait Broker` out of the shipped source and requires it to be exactly `mode`, `account_summary`, `positions`, `open_orders`, `place_limit_order`, `cancel_order`, `get_order`. A new method — withdrawal-shaped or not — fails the equality and must be argued here before it lands. |
| `prop_the_only_mutations_the_adapters_issue_are_order_routes` | No `Method::PUT`, `Method::PATCH`, `.put(`, `.patch(` or `.post(` exists in production text. Every `Method::POST`/`Method::DELETE` occurrence is checked against the literals within its call and must name an order route; the count is pinned at exactly four — two submits and two cancels, one pair per adapter. |

`cash` is deliberately outside the money-word list: balance *fields* that report cash
are reads, and the crate's own doc-comment states the guarantee. The route-level check
in the Trading 212 wire test does forbid a `cash` path, which is where a transfer would
actually be addressed.

## Clause 3 · credentials never leak, and `.env` is never a source

| Test | What it pins |
| --- | --- |
| `prop_credentials_never_appear_in_debug_or_display` | Exact redacted renderings for both credential types (`Trading212Credentials { api_key: "[REDACTED]", api_secret: "[REDACTED]" }`, `Trading212Credentials([REDACTED])`, and the Bitvavo pair), no sentinel value in any rendering, and none in the `Debug` of a client built by `paper`/`live`/`public` for either venue, including a nested `{:?}` of a struct pair. Also checks the derived Basic header is correct base64 of `key:secret` and that the header string itself appears in no rendering — a wire artifact must not reach a log. |
| `prop_credential_errors_never_echo_secret_material` | Collects the `Display` and `Debug` of every failure the loaders and clients can raise: env-only miss, a directory holding a key with a blank secret, a nonexistent directory, half a pair in the environment, a complete pair, the Bitvavo equivalents, a transport failure, an unpriced limit order, a mode refusal and a private read without a key. None may contain a sentinel value, the base64 of a sentinel (with or without its trailing newline), or the substring `Basic `. It also confirms the unpriced-limit and unkeyed-read refusals happen *before* any request. |
| `prop_repository_dot_env_files_are_never_consulted` | A temp directory shaped like a checkout, holding `.env` and `.env.local` with both venues' credentials, offered as the explicit secrets directory: discovery fails, and neither `.env` value appears in the message. The same under `$XDG_RUNTIME_DIR/lucina-secrets`. A lookup that answers every name succeeds from the *environment*, proving the loader consults real sources rather than nothing. Then the named secret files (`trading212-api-key`, `trading212-api-secret`, `bitvavo-api-key`, `bitvavo-api-secret`) *are* read and produce a correct Basic header, while still never appearing in `Debug`/`Display`. |
| `prop_no_dotenv_reader_exists_in_the_shipped_crate` | Structural: no string literal in any broker production file contains `.env`; neither the broker manifest, the workspace manifest, the CLI manifest nor `Cargo.lock` mentions a dotenv crate; and no `.env` literal exists in any `crates/*/src` production file. This is the clause that cannot be satisfied by a loader that merely *happens* to miss the file — the path is never opened. |

## Clause 4 · reconciliation is complete and ordering-independent

`reconcile_orders` is judged against a stated transition table rather than against
itself:

```
no counterpart in local                                   -> unknown_remote_orders
remote.filled_quantity > local.filled_quantity:
    remote.state == Filled                                -> new_fills
    otherwise                                             -> partial_fills
remote.state == PartiallyFilled                           -> partial_fills
remote.state != local.state                               -> status_drift
otherwise                                                 -> no drift
local non-terminal order with no matched remote row        -> missing_remote_orders
```

| Test | What it pins |
| --- | --- |
| `prop_reconcile_orders_classifies_every_transition` | A seven-order fixture with one order per transition kind, asserting the exact ids in each of the five buckets, `drift_count() == 6`, `!is_consistent()`, and every `OrderDrift` field: both lifecycle states, both fill quantities, the symbol, and the detail string. The order matched only by client order id lands in `new_fills` under the **broker's** id, and a settled local order is not reported missing. |
| `prop_reconcile_orders_is_invariant_under_input_ordering` | All 4! x 4! = 576 orderings of a book that touches all five buckets, compared for full structural equality against one canonical report; then 500 seeded shuffles of both sides of the seven-order fixture at once, plus an explicit reversal, both-empty and one-sided cases. |
| `prop_reconcile_orders_matches_its_transition_table_on_arbitrary_books` | 500 seeded random book pairs, each remote row checked against the table for the exact bucket it must occupy (and silence when the books agree), each local row checked for the terminal/working split in `missing_remote_orders`, plus reproducibility and order-invariance for the same books. |
| `prop_reconcile_orders_buckets_are_sorted_unique_disjoint_and_exact` | 400 books: every bucket ascending by `order_id`, no repeated id inside a bucket, no id in two buckets at once, no invented drift (every reported id exists in one of the inputs), quantities inside the requested size, `drift_count()` equal to the bucket total and `is_consistent() == (drift_count() == 0)`, all five detail strings reachable. Per-bucket shape is asserted as well, so a misclassification cannot hide inside a matching total. |
| `prop_identical_books_reconcile_cleanly_in_any_order` | 200 shuffled copies of one book reconcile to `ReconciliationReport::default()`, as long as no order is partially filled. |
| `prop_a_remote_partial_fill_is_reported_even_when_the_local_book_agrees` | The one asymmetry, pinned as intended behaviour rather than glossed (see findings below). |
| `prop_reconcile_orders_matches_on_client_order_id_whatever_the_input_order` | A broker that renames orders: three rows matched purely through `client_order_id`, no `unknown_remote_orders`, no `missing_remote_orders`, stable across 200 shuffles of both sides. |
| `prop_an_order_id_match_wins_over_a_shared_client_order_id` | Two local rows sharing one client order id against one broker row: the id-matched row reconciles, the other is reported missing, and the whole report is written out literally so the tie rule is fixed by the test rather than by prose. |
| `prop_reconcile_orders_is_complete_over_the_whole_state_space` | Exhaustive 5 x 5 x 3 x 3 = 225 combinations of one local against one remote row (five lifecycle states each side, three fill levels each), each against the table, with `missing_remote_orders` and `unknown_remote_orders` required empty for a matched pair. |

## Method notes

- **Static scanning.** `production()` cuts each source at `#[cfg(test)]` (every module in
  this crate keeps its tests last, so the cut is exact), then `code_of()` strips trailing
  `//` comments while respecting string literals, so a documented URL cannot be mistaken
  for a call and a real literal cannot be hidden behind a comment. The scan is deliberately
  syntactic: it judges *which* paths and names the crate contains, which no amount of
  behavioural testing can establish for absent endpoints.
- **The pre-request proof.** Two independent witnesses: a mock that would answer anything
  and records nothing, and a closed loopback port whose only possible outcomes are
  "refused before the socket" or "transport error". Requiring `Refused` and not
  `Transport` distinguishes them definitively.
- **Determinism.** No `rand` dependency: a seeded LCG with Fisher-Yates shuffles and a
  swap-based permutation enumeration. Every sweep prints its case index, and the seeds are
  literal constants, so a failure reproduces exactly.
- **No hangs.** Async cases are `#[tokio::test]` wrapped in a 20-second
  `tokio::time::timeout`, so a future that ever waits on a connection fails the run instead
  of stalling CI.

## Findings worth recording

These are properties of the shipped code that the suite now pins rather than changes:

1. **A remote `PartiallyFilled` row is always drift.** In `crates/broker/src/lib.rs:182`,
   the second branch of the classification chain fires whenever the broker reports a
   partial fill, even if the local book agrees exactly on state and quantity. So
   "identical books reconcile clean" holds only while no order is partially filled. The
   behaviour is conservative — a partial fill can never go quietly unattended — and the
   reported quantities are equal, so nothing is miscounted. Pinned by
   `prop_a_remote_partial_fill_is_reported_even_when_the_local_book_agrees`.
2. **`with_base_url` is a public escape hatch.** It re-points an already-constructed
   client without touching `mode()`, so a caller could aim a `Paper` client at a real host
   while it still reports paper mode. Nothing in the crate's production text does so
   (`prop_no_shipped_code_reaches_a_live_venue`), and the mutation gate keeps that honest,
   but the guarantee rests on that scan rather than on the type system. The type-level
   protection is `LiveAuthorization`: the live constructors cannot be called without it.
3. **An order-id match wins over a shared client order id.** `local_by_id` is consulted
   first (`crates/broker/src/lib.rs:150`), so when two local rows carry the same client
   order id, only the id-matching row reconciles and the other is reported as a missing
   working order. That is the honest outcome — the duplicate genuinely has no broker row —
   and it is fixed by `prop_an_order_id_match_wins_over_a_shared_client_order_id`.
4. **Terminal local orders are never `missing_remote_orders`.** A filled or cancelled order
   the broker has dropped from its response is settled, not drift
   (`crates/broker/src/lib.rs:198`), which is what keeps a long journal from flooding the
   report.

## Negative verification

Because a suite can pass vacuously, each clause was attacked by mutating the production
source and re-running the suite. Sixteen mutations, all caught, all reverted afterwards
(`git status` clean except the new test file):

| Mutation | Caught by |
| --- | --- |
| `require_live("place_limit_order")` removed | `prop_bitvavo_paper_refuses_order_mutation_before_building_a_request` |
| `require_live("cancel_order")` removed | same |
| `endpoint(Paper)` returns `LIVE_BASE_URL` | `prop_paper_constructors_never_address_a_live_venue` |
| a `withdraw()` route added to `BitvavoClient` | `prop_no_money_movement_route_or_function_exists_in_the_broker_crate` |
| `api_secret` printed in `Debug` | `prop_credentials_never_appear_in_debug_or_display` |
| `api_key` echoed in a loader error | `prop_credential_errors_never_echo_secret_material` |
| `from_directory` opens `.env` | `prop_no_dotenv_reader_exists_in_the_shipped_crate` |
| bucket sort reversed | `prop_reconcile_orders_buckets_are_sorted_unique_disjoint_and_exact` |
| bucket sort and dedup dropped | `prop_reconcile_orders_is_invariant_under_input_ordering` |
| fill/partial branch collapsed (`if true`) | `prop_reconcile_orders_classifies_every_transition` |
| terminal local orders counted as missing | `prop_reconcile_orders_matches_its_transition_table_on_arbitrary_books` |
| client-order-id fallback removed | `prop_reconcile_orders_matches_on_client_order_id_whatever_the_input_order` |
| `async fn withdraw` added to `trait Broker` | `prop_broker_trait_exposes_no_money_movement_operation` |
| a `https://live.trading212.com/...` literal added to `paper_book.rs` | `prop_paper_book_makes_no_network_call_of_any_kind` |
| cancel sent as `Method::PUT` | `prop_the_only_mutations_the_adapters_issue_are_order_routes` |
| a production `with_base_url(LIVE_BASE_URL)` call inserted | `prop_no_shipped_code_reaches_a_live_venue` |

## Reproducing

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked prop_
```

All three pass at this commit. The suite needs no network, no broker account and no
environment variables; `prop_no_dotenv_reader_exists_in_the_shipped_crate` reads
`Cargo.lock` from the workspace root, and the scanning tests read `crates/*/src` through
`env!("CARGO_MANIFEST_DIR")`, so they work from any checkout location.
