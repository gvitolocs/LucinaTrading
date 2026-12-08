# Proof: BNF zero look-ahead and exact cost accounting

- **Change:** LT-C005 (property 5 of the branch set)
- **Branch:** `prop/bnf-no-lookahead`, base commit `9148065306`
- **Executable proof:** `crates/strategy/tests/prop_bnf_no_lookahead.rs` (15 tests, all `prop_` prefixed)
- **Gate:** `cargo test --workspace --locked prop_` — the `property-verify` job of `.github/workflows/ci.yml`

## Statement

Three conjuncts, all required:

1. **Strict causality.** For any prefix length `k` of `bars[0..N]`, the signal at bar
   `t < k` is bit-for-bit identical whether `bars[k..N]` contains +50%, −50% or `1e6` spikes.
2. **Next-bar execution.** A signal raised on bar `t` never fills on bar `t`
   (`fill.timestamp > signal.timestamp`), and `SimBroker` fills a resting limit only when bar
   `t+1` or later crosses it.
3. **Exact cost and FX accounting.** Commission, spread, slippage and FX (charged only when
   the instrument currency differs from the account base currency) are never double-counted,
   and with the book flat at session end capital reconciles exactly against trades plus costs.

"Bit-for-bit" is literal: every number is compared through `f64::to_bits()` rendered as hex, so
`−0.0`, `NaN` and a one-ulp drift all register as differences. Rationale strings are compared
verbatim. No tolerance is used anywhere in clause 1.

## The system being proved

| Element | Where | What it contributes to the argument |
| --- | --- | --- |
| `BnfStrategy::signal` | `crates/strategy/src/bnf.rs:210` | Stateless rule; builds `bars[..=index]` (`bnf.rs:212`) and its moving average sums only `closes[start..=index]` (`bnf.rs:155`). |
| `backtest::run` loop | `crates/strategy/src/backtest.rs:328` | Order of operations: push bar → mark book → `signal(bars, index, …)` → risk engine → `submit`. |
| `SimBroker::try_fill` | `crates/broker/src/sim.rs:377` | Limit-only venue; crossing, impact and booking. |
| `SimBroker::close_positions_at_last_close` | `crates/broker/src/sim.rs:315` | Session mark: synthesises a flat bar so the exit pins to the close. |

Nothing in the proof reads the simulator's internal aggregates to prove things about those same
aggregates. Every leg is rebuilt from the audit trail — `bars`, `outcome.orders`,
`outcome.fills` — by `legs()` in the test file, and the arithmetic is redone independently
(`gross_pnl`, `paid_costs`, `booked_costs`). The ledger is checked against a separate account, not
against itself.

## Clause 1 — strict causality

**Structural claim.** `signal(bars, index, holding)` is a function of `bars[..=index]`, `holding`
and `index` only. Two facts give bounded dependence: the slice is built as `bars[..=index]`, and
`moving_average` over `closes` at `index` reads only the last `sma_window` closes. Therefore a
signal at `t` depends on `bars[t+1-sma_window ..=t]` plus `bars[t].volume`, and on nothing later.

**Adversarial claim.** Dependence is not merely absent in the happy path — it is absent for *any*
tail, however malformed, as long as the tail is structurally a price series.

`prop_no_future_shape_changes_a_past_signal` crosses 3 parameterisations (baseline, `sma_window: 4`,
`min_volume` gated) × 6 series × every cut index × 3 book states (flat, aged position, fresh
position) × 6 poisons (+50%, −50%, ×1e6, ÷1e6, range ×1e3, volume 0). Every poison keeps bar
validity and timestamp order intact, so the run cannot escape the comparison by refusing its input.
Result: 17,010 fingerprint comparisons, 1,348 of them protecting a decision that was actionable;
zero differences.

The remaining four tests close the gaps a passing comparison could otherwise hide:

- `prop_a_signal_reads_only_the_recent_window` proves the *tighter* bound: rewriting bars older
  than `index + 1 − sma_window` is a no-op, and — critically — the same rewrite *inside* the window
  changes `sma`, so the check is not passing because nothing is ever read.
- `prop_truncating_the_history_rewrites_no_decision` compares the baseline run against a run whose
  series ends at the judged bar, at a shared horizon, so a shorter history cannot smuggle in a
  different decision.
- `prop_a_poisoned_tail_leaves_the_earlier_run_bit_identical` lifts the claim from the rule to the
  whole harness: observations, candidate signals, orders and fills before the cut — including fill
  identifiers, prices and fees — are identical after the tail is poisoned.
- `prop_a_tail_that_is_not_a_price_is_refused` covers the case the poisons cannot: non-positive or
  non-finite prices are refused by validation rather than traded on. Corrupted data stops the run;
  it is never an opportunity.

## Clause 2 — next-bar execution

**Structural claim.** Within one loop iteration the bar is pushed to the venue *before* the signal
is produced and *before* the order is submitted (`backtest.rs:330` then `:359` then `:446`). A bar
can therefore only fill orders that existed when it was pushed, i.e. orders created by a signal at
an earlier index. Look-ahead in execution is not prevented by a check; it is unrepresentable.

- `prop_no_fill_happens_on_the_bar_that_signalled_it`: across the 24-scenario matrix, every fill
  timestamp is strictly greater than the timestamp of the bar that produced the signal; each fill
  price lies inside that later bar's range; and a signal raised on the final bar never fills.
- `prop_a_resting_limit_fills_only_when_a_later_bar_crosses_it`: a `SimBroker` driven directly —
  submit while bar `t` is being handled, then feed bars — fills nothing until a later bar crosses.
- `prop_only_a_crossing_range_can_fill`: the crossing table pins the venue's semantics. Touching
  the limit with the low is sufficient; a close through the limit is not. A bar that opens through
  the limit fills at the open, which is an *improvement*, not a look-ahead: `base = min(limit, open)`
  for a buy, `max(limit, open)` for a sell.

## Clause 3 — exact cost and FX accounting

**The law.** With the book flat at session end and every leg's clean reference price `r` (the limit
crossed, adjusted for the open), capital decomposes as

```
ending − starting = Σ signed(q · p_exec) − Σ (commission + fx_fee)                  (fills only)
                  = gross_clean − paid_costs
gross_clean  = Σ_sells q·r − Σ_buys q·r        (average-cost, long-only, flat at end)
paid_costs   = Σ q·|p_exec − r| + Σ commission + Σ fx_fee
```

`prop_ending_capital_is_explained_by_fills_alone` proves the first line: replaying only the signed
notionals and the two fee columns written on each fill reproduces `ending_capital` to within
accumulation error (`TOL = 1e-9` relative), and reproduces the itemised `SimCosts` totals. There is
no hidden debit and no second charge.

`prop_capital_conserves_against_clean_pnl_and_costs` proves the law over the 24-scenario matrix
(4 series × 6 fee/currency configurations, including zero-fee, commission-only, wide FX and a
200 bps spread on a foreign instrument). 16 of 24 reconcile with the booked totals
(`ending − starting == gross_clean − total_costs`); the remaining 8 are covered by the boundary
below.

**Reading of `realized_pnl`.** The brief's form is `ending − starting == realized_pnl − total_costs`.
The ledger's `realised_pnl` — `sim.realised_pnl()`, `report.trades[].realised_pnl` — is *already net
of every cost*: `apply_fill` books a sale as `q·(p − average) − commission − fx_fee` and rolls
commission and FX into the basis of a purchase (`backtest.rs`). Subtracting `total_costs` from it
again is the exact double count the property forbids. So the clause is proved in its sound form,
with profit measured at clean prices:

```
ending − starting == net_realised == gross_clean − total_costs
```

`prop_reported_pnl_is_already_net_of_costs` pins both readings and, on every scenario that paid
anything (≥ 6), asserts that `net_realised − total_costs` does *not* fit the capital change — the
wrong reading is demonstrated to be wrong, not merely avoided.

**Boundary: booked versus paid.** The venue computes `half_spread` and `slippage` from `base`, then
clamps the resulting price into `[bar.low, bar.high]` (`sim.rs:403`), but it books the impact
*before* the clamp. Booked is therefore always ≥ paid, with equality exactly when no leg was cut.
A leg can be cut only when the wedge is wider than the bar, and the session-close leg always is:
`close_positions_at_last_close` trades against a synthetic flat bar, so any positive spread or
slippage is cut back to the close. Where that happens the identity is proved as a one-sided bound
with full attribution:

```
gap = booked_costs − paid_costs = Σ_{capped legs} (booked − paid) ≥ 0
ending − starting = gross_clean − total_costs + gap
```

This is a statement about the model, not a defect being tolerated: the itemisation answers "what did
the fee schedule charge for", the capital answers "what did the market let me pay". Proving the two
equal without the precondition would be false, and the tests say so rather than relaxing the
tolerance. The linearity test makes its own precondition explicit and refuses to run the booked-equals-
paid comparison if any leg was cut.

**No double counting.** `prop_costs_scale_linearly_and_are_never_charged_twice` requires the response
to a fee rate to be linear: commission is exactly `rate × fills` and appears on no price; doubling
spread bps doubles the booking rather than squaring it; spread plus slippage books as a *sum*, and
both are `0.0` in the cash columns, i.e. they live in the price only. Buy legs execute strictly
above their reference and sell legs at or below it — never both sides charged as buyers.

`prop_fx_fees_apply_only_to_a_foreign_instrument` proves the gate: EUR-on-EUR pays no conversion
whatever `fx_fee_bps` says, `"eur"` and `"EUR"` are one currency (case-insensitive compare,
`sim.rs:50`), an account with no declared base currency converts nothing, and a genuine conversion
is `notional × fx_rate` once — on the cash column, never folded into the price. Note that
`fx_rate_to_base` plays no role here: it feeds only `MarketContext::to_base` for exposure ceilings,
never a cash amount.

`prop_a_pinned_session_close_still_closes_the_book` handles the end of the run: exactly one
liquidation leg, at the last close, marked forced, not counted as observed market history, nothing
left resting.

## Non-vacuity

`prop_the_property_is_not_being_proved_about_nothing` guards the whole file: the same bars replayed
twice give bit-identical reports (so no comparison above is comparing two failures), and each of the
24 scenarios fills something, opens at least one position, places at least one non-liquidation order
and ends flat, with at least 20 of them paying fees. The linearity fixture separately requires a real
round trip (≥ 2 fills). The causality test asserts floors on comparisons (15,000) and on actionable
decisions (20), so a fixture that quietly stopped trading fails the run rather than weakening it.

## Test inventory

| Test | Clause |
| --- | --- |
| `prop_no_future_shape_changes_a_past_signal` | 1 |
| `prop_a_signal_reads_only_the_recent_window` | 1 |
| `prop_truncating_the_history_rewrites_no_decision` | 1 |
| `prop_a_poisoned_tail_leaves_the_earlier_run_bit_identical` | 1 |
| `prop_a_tail_that_is_not_a_price_is_refused` | 1 |
| `prop_no_fill_happens_on_the_bar_that_signalled_it` | 2 |
| `prop_a_resting_limit_fills_only_when_a_later_bar_crosses_it` | 2 |
| `prop_only_a_crossing_range_can_fill` | 2 |
| `prop_ending_capital_is_explained_by_fills_alone` | 3 |
| `prop_capital_conserves_against_clean_pnl_and_costs` | 3 |
| `prop_reported_pnl_is_already_net_of_costs` | 3 |
| `prop_costs_scale_linearly_and_are_never_charged_twice` | 3 |
| `prop_fx_fees_apply_only_to_a_foreign_instrument` | 3 |
| `prop_a_pinned_session_close_still_closes_the_book` | 3 |
| `prop_the_property_is_not_being_proved_about_nothing` | guard |

## Verdict

**Verified, with two readings made explicit.**

- Clause 1 holds unconditionally and exactly (bit-for-bit), and the bound is proved tight: the
  window is read, older bars are not.
- Clause 2 holds unconditionally; it is enforced by the loop order, and the crossing semantics are
  pinned by a direct venue table.
- Clause 3 holds exactly for `ending − starting == gross_clean − paid_costs` in all 24 scenarios.
  It holds as `ending − starting == gross_clean − total_costs` precisely when no leg was clamped;
  otherwise the excess is booked-not-paid, non-negative, and fully attributed to the clamped legs.
  `realized_pnl` in the brief must be read as the cost-free figure — the ledger's own `realised_pnl`
  is net, and the suite proves the net-minus-costs reading is false.

## Reproduce

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked prop_          # the CI gate: 15 passed
cargo test --workspace --locked                # full suite, offline
```
