# Property: Capital Policy & Immutable Risk Bounds

- **Branch:** `prop/capital-risk-bounds`
- **Change:** LT-C005/2
- **Base commit:** `9148065306`
- **Verified by:** `crates/core/tests/prop_capital_risk.rs` (40 tests), `crates/broker/tests/prop_live_authorization.rs` (8 tests)
- **CI selection:** `cargo test --workspace --locked prop_`

## The property

A single safety claim about the risk engine, in four clauses:

1. **LIVE execution is refused** if any required monetary/risk parameter is missing
   (`None`), non-positive (`<= 0.0`), non-finite (`NaN`/`inf`), if
   `allow_leverage == true`, if `live_authorized == false`, or if
   `authorized_instruments` is empty.
2. **`allow_leverage == true` is refused in every mode** — `Backtest`, `Paper` and
   `Live` alike. Leverage is not a mode-scoped permission.
3. **`evaluate_order` never approves** an order when durable storage is disconnected,
   when the total- or daily-loss ceiling is breached, when the instrument is
   unauthorized, or when position size, portfolio exposure, sector exposure, order
   frequency, minimum liquidity or maximum spread is breached — including the exact
   boundary equality and `NaN`/`inf` inputs.
4. **`LiveAuthorization` is only mintable from a validated LIVE policy.** It cannot be
   built from a `Paper` policy, nor constructed directly out of unvalidated fields.

## Method

The suites never assert against a copy of the implementation. Three spec-derived
predicates act as an oracle, written from the clause text rather than from
`policy.rs`:

| Oracle | Reads | Spec source |
| --- | --- | --- |
| `oracle_well_formed(policy)` | the nine mandatory parameters | clause 1 |
| `oracle_live_authorized(policy)` | sign-off, leverage, universe | clauses 1–2 |
| `oracle_accepts(policy, mode, …)` | each bound, from the policy document | clause 3 |

Every sweep asserts `implementation == oracle`, and additionally that a refusal is
never an empty reason list. Agreement between two independently written artifacts is
the evidence; a restatement of the code would prove nothing.

Four complementary shapes keep the sweeps honest:

- **Single defects.** All 64 entries of the defect catalogue (8 f64 limits × 7 defect
  values, plus 4 frequency, leverage, sign-off, universe and currency defects) applied
  one at a time, in all three modes.
- **All pairs, random triples, randomized full product.** `validate_for_mode` is
  checked against the oracle for all 2 016 defect pairs × 3 modes, 20 000 random triples
  and 20 000 random complete policies (seeded xorshift64\*, std only — no new dependency,
  so `Cargo.lock` is untouched and `--locked` holds). A further 5 000 rounds hammer
  `validate_for_mode` with garbage to prove it never panics and is deterministic.
- **A 2¹¹ defect cube.** Eleven independent breach bits × 3 modes = 6 144
  scenarios, asserting `approved == (no bit set)` and that each fired rule reports its
  own `RejectionCode`.
- **Approval witnesses.** A property suite that only ever sees refusals proves nothing
  about the accept path. Clean requests, positive-finite parameters and the
  just-under-boundary cases all assert `Approved`, and the sweep tallies are printed so
  a vacuous suite cannot go unnoticed.

## Clause coverage

| Clause | Cases | Test |
| --- | --- | --- |
| 1 — missing parameter | 9 params × `None`, × 5 non-positive, × 4 non-finite, × 3 modes | `prop_live_refuses_any_missing_parameter`, `prop_non_positive_parameters_are_refused_in_every_mode`, `prop_non_finite_parameters_are_refused_in_every_mode` |
| 1 — unsigned / empty universe | whole matrix + isolation of each defect | `prop_missing_live_authorization_alone_refuses_live`, `prop_empty_instrument_universe_refuses_live`, `prop_default_policy_is_inert_and_refuses_live` |
| 1 — all 64 defects | 64 × 3 modes, plus pairs and triples | `prop_live_execution_is_refused_for_every_policy_defect`, `prop_validate_matches_oracle_for_single_defects_and_pairs`, `prop_validate_matches_oracle_for_random_defect_triples` |
| 1 — full product | 20 000 random policies, plus 5 000 garbage rounds for panic-freedom and determinism | `prop_validate_matches_oracle_over_randomized_full_product`, `prop_validate_for_mode_never_panics_and_is_deterministic` |
| 2 — leverage | asserted in `Backtest`, `Paper` **and** `Live`, plus a TOML round-trip from a policy document | `prop_leverage_is_refused_in_all_modes`, `prop_leverage_from_a_policy_document_is_refused_in_all_modes` |
| 3 — archive disconnect | flag set, no breach of any other bound | `prop_durable_storage_disconnect_never_approves` |
| 3 — loss and shutdown flags | each flag alone, and with a clean book | `prop_loss_and_shutdown_flags_never_approve` |
| 3 — unauthorized instrument | case, whitespace, near-miss symbols, unknown context | `prop_unauthorized_instrument_never_approves`, `prop_blank_universe_entry_refuses_every_order_in_live` |
| 3 — six ceilings | just-above, **exact equality** and just-below at every boundary, per-instrument for sectors | `prop_position_size_boundary_is_exact`, `prop_portfolio_exposure_boundary_is_exact`, `prop_sector_exposure_boundary_is_exact_and_per_sector`, `prop_order_frequency_boundary_is_inclusive`, `prop_minimum_liquidity_boundary_is_exact`, `prop_maximum_spread_boundary_is_exact_and_unknown_spread_is_risk` |
| 3 — boundary cross-product | 2¹¹ × 3 modes | `prop_no_breached_bound_ever_approves_in_any_mode`, `prop_each_breached_bound_reports_its_own_code`, `prop_approval_implies_no_bound_is_breached` |
| 3 — `NaN`/`inf` inputs | order, quote, book and FX fields | `prop_non_finite_order_or_market_data_never_approves`, `prop_non_finite_book_data_never_approves`, `prop_untrusted_book_data_is_reported_as_an_exposure_or_long_only_refusal`, `prop_unconvertible_notional_never_approves` |
| 3 — long-only | sells beyond holdings | `prop_sell_beyond_holdings_never_approves` |
| 3 — immutability / purity | re-decision after mutating the *inputs*, and 3 000 deterministic repeats | `prop_bounds_are_immutable_once_the_engine_is_built`, `prop_decision_is_a_pure_function_of_its_inputs` |
| 4 — token soundness | 20 000 random policies; `is_ok()` must equal LIVE validation exactly | `prop_live_authorization_mints_exactly_when_live_validation_passes` |
| 4 — paper is not live | a policy that validates cleanly for `Paper` and still refuses the token | `prop_live_authorization_refuses_a_paper_only_policy` |
| 4 — no direct construction | compile-time seal + post-mint revocation | `prop_downgrading_the_policy_after_minting_never_retroactively_authorizes` |
| 4 — token reaches only live endpoints | client base URLs, refusal before any HTTP call, no policy numbers in `Debug`/`Display` | `prop_live_client_endpoints_follow_the_token_and_never_a_weaker_mode`, `prop_order_mutation_without_a_live_client_is_refused_before_any_request`, `prop_live_authorization_token_leaks_no_policy_numbers` |

### Why clause 4 lives in `crates/broker/tests`

`LiveAuthorization` is defined in `lucina-trading-broker`, which *depends on*
`lucina-trading-core`. An integration test inside `crates/core/tests` cannot name the
type, so clause 4 is verified in the crate that owns it. Still one property, one branch,
one `prop_`-prefixed CI selection.

The "never constructed directly" half of clause 4 is a compile-time guarantee: the
struct's only field is private (`_sealed: ()`), so `LiveAuthorization { .. }` outside
the crate is a hard error. `from_engine` is the sole construction site, and it funnels
through `RiskEngine::validate_for_mode(Live)`. The fact that
`crates/broker/tests/prop_live_authorization.rs` compiles while never writing a struct
literal *is* that part of the proof; the runtime tests pin the remaining behaviour.

## Findings: four fail-open holes, closed

Clause 3 as written was **false** on the base commit. Non-finite book data flowed into
plain arithmetic comparisons, and a comparison against `NaN` is `false` rather than
"unknown" — so an unknown read as *inside the limit*. Four categories of input, six
concrete cases, reproduced against `9148065306` with a fully valid, signed, LIVE-authorized
policy and a clean book:

| Input (`ExecutionMode::Live`) | Before | Now |
| --- | --- | --- |
| `spread_bps = Some(NaN)` | `Approved` | `SpreadAboveMaximum` — "spread NaN bps is not a number, cannot verify against 25 bps limit" |
| `spread_bps = Some(-inf)` | `Approved` | `SpreadAboveMaximum` — same arm |
| `Position::quantity = NaN` | `Approved` | `PortfolioExposureLimit` — "position data is not finite, exposure cannot be verified" |
| `Position::market_value = NaN` | `Approved` | `PortfolioExposureLimit` — same guard |
| sell 2.0 against `held = NaN` | `Approved` | `PortfolioExposureLimit` + `LongOnlyViolation` — "selling 2 of VWCEd_EQ but only NaN is held" |
| sell 2.0 against `held = +inf` | `Approved` | `PortfolioExposureLimit` + `LongOnlyViolation` |

The mechanism is visible in the base source: the spread match ended in `Some(_) => {}`,
so a non-number fell through as "within limit"; `req.quantity > held` is `false` for a
`NaN` holding, making the position invisible to the long-only rule; and both exposure
ceilings sum then compare, which a `NaN` term silently defeats.

The fix is in `crates/core/src/policy.rs` (+19 −1, three hunks) and is strictly
conservative: it can only ever *add* rejections, never remove one. That is why all 344
pre-existing tests still pass. The placement matters — the `measurable_book` guard sits
with the other state guards, ahead of the notional early-return, so it covers sells as
well as buys, and it reports an exposure/long-only code rather than inventing a new one,
keeping the rejection-code taxonomy stable for callers that branch on it.

This matches the fail-closed stance already in the file (unknown spread is risk, a
missing FX rate refuses). A risk engine may not treat "could not measure" as "within
bounds".

The suites are the regression test for this: reverting *only* `crates/core/src/policy.rs`
to the base version and re-running the property selection makes exactly those four tests
fail and nothing else —

```
$ git checkout 9148065306 -- crates/core/src/policy.rs && cargo test -p lucina-trading-core --locked prop_
test prop_non_finite_book_data_never_approves ... FAILED
test prop_maximum_spread_boundary_is_exact_and_unknown_spread_is_risk ... FAILED
test prop_non_finite_order_or_market_data_never_approves ... FAILED
test prop_untrusted_book_data_is_reported_as_an_exposure_or_long_only_refusal ... FAILED
test result: FAILED. 36 passed; 4 failed
```

The 58 pre-existing `core` unit tests pass identically on both versions, which is the
point: nothing in the old suite ever fed the engine a non-finite number, which is exactly
how the holes stayed open.

## Property boundaries pinned, not changed

Observed while writing the oracle. Each is now locked by a test so a future refactor
cannot silently shift it:

- **The unusable-notional early-return masks the size rules.** When the base-currency
  notional cannot be computed, `evaluate_order` returns before the position-size,
  portfolio- and sector-exposure checks. Still never approves; the exact surviving
  reason list is asserted (`prop_an_unusable_order_size_short_circuits_only_the_size_rules`).
- **Loss ceilings are trusts, not recomputations.** `state.realised_pnl` and
  `realised_pnl_today` are *not* compared against `maximum_total_loss` /
  `maximum_daily_loss`; the engine honours the caller-supplied
  `total_loss_breached` / `daily_loss_breached` booleans. Clause 3 is about those flags,
  so this is in-spec — but a caller that computes the flags wrongly is not caught here.
- **`base_currency = None` passes LIVE validation.** It is not one of the nine mandatory
  monetary parameters, and per-order currency is what the notional conversion actually
  uses. A malformed *value* (not `None`) is refused in every mode.
- **A whitespace-only `authorized_instruments` entry is non-empty.** It satisfies
  clause 1's emptiness test in LIVE yet refuses every order via
  `UnauthorizedInstrument` — fail-closed in the outcome, and asserted as such.

## Test output

```
$ cargo test --workspace --locked prop_
running 8 tests                              # crates/broker/tests/prop_live_authorization.rs
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.24s
running 40 tests                             # crates/core/tests/prop_capital_risk.rs
test result: ok. 40 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.46s
```

Sweep witnesses, printed with `--nocapture` so a vacuous suite cannot hide:

```
prop_purity sweep:          34 approved, 2966 refused
prop_validate sweep:       229 valid,  19771 refused for LIVE
prop_live_authorization sweep: 456 minted, 19544 refused
```

All three gates on the final tree:

```
$ cargo fmt --all -- --check                                  # exit 0
$ cargo clippy --workspace --all-targets -- -D warnings        # exit 0
$ cargo test --workspace --locked prop_                        # 48 passed, 0 failed
```

No regressions from the `policy.rs` change:

```
$ cargo test --workspace --locked
  broker   unit  89 ok   broker prop   8 ok
  cli      unit 118 ok   cli   integ  19 ok
  core     unit  58 ok   core   prop  40 ok
  storage  unit  28 ok   strategy 32 ok      doc-tests 0 ok
```

## Reproducing

```
git checkout prop/capital-risk-bounds
cargo test --workspace --locked prop_            # the property
cargo test --workspace --locked                  # property + regression
cargo test -p lucina-trading-core --locked -- --nocapture prop_   # sweep tallies
cargo test -p lucina-trading-broker --locked -- --nocapture prop_ # mint/refuse tally
```

To re-derive the fail-open counterexamples, restore only the base version of the engine —
checking out a single path leaves the property tests in place — and watch the four
non-finite tests fail:

```
git checkout 9148065306 -- crates/core/src/policy.rs
cargo test -p lucina-trading-core --locked prop_
git checkout HEAD -- crates/core/src/policy.rs
```
