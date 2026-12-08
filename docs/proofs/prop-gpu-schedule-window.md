# LT-C005 — Singular property proof: GPU schedule exclusivity

- **Branch:** `prop/gpu-schedule-window` (base `9148065306`)
- **Suite:** `crates/core/tests/prop_gpu_schedule.rs` — 21 tests, all `prop_` prefixed
- **Verified:** 2026-12-08, by a Prover session that did not write the implementation
- **Clock source:** `chrono` 0.4.45 / `chrono-tz` 0.10.4 (IANA tzdata 2025b)

## The property

GPU workloads are permitted **exclusively** while the `Europe/Copenhagen` wall clock reads
`[08:00:00, 23:00:00)`:

1. `is_gpu_window_open` is exactly that half-open local interval, in CET and in CEST alike.
2. `next_gpu_window_start(now)` returns `now` while the window is open, otherwise the
   **earliest** open instant at or after `now` — never an instant inside `[23:00, 08:00)` —
   and it resolves cleanly across both DST changeovers.
3. `GpuJobQueue::dequeue_ready(now)` never hands out a job outside the window, respects each
   job's `not_before`, and preserves FIFO order once the window is open.

## Method: an oracle, not an echo

Every sweep compares the implementation against a `ref_*` oracle built from the DST *rule*
rather than from the code under test: Directive 2000/84/EC puts the changeovers at 01:00 UTC
on the last Sunday of March (CET → CEST) and 01:00 UTC on the last Sunday of October
(CEST → CET), with offsets +01:00 and +02:00. The oracle does arithmetic on those two
instants only and never calls `chrono_tz`, so agreement is evidence rather than a tautology.
`ref_morning` reproduces `LocalResult::earliest` semantics by testing both candidate offsets
and keeping the ones whose offset is self-consistent, which is what makes a missing or
duplicated local 08:00 resolvable instead of assumed.

All instants are literals. Nothing reads a system clock, no randomness, no filesystem, no
network: the suite is deterministic and reorders safely under `cargo test`'s thread pool.
Resolution is one minute everywhere, with sub-second checks at the interval boundaries.

### Sweep sizes

| Clause | Sweep | Instants |
| --- | --- | --- |
| 1 | every minute of 2026 **and** 2027 vs the oracle | 1,051,200 |
| 1 | half-open boundaries in CET and CEST, incl. 2026-03-29, 2026-10-25, 2028-02-29 | 6 days × 4 boundary instants |
| 1 | every EU changeover instant 2026–2035 lies in the closed band | 20 |
| 2 | `next_gpu_window_start(now) == now` while open, every minute of 2026 | 525,600 (328,500 open) |
| 2 | never returns a closed instant: 2026 plus 7 changeover/leap/year-end weeks | 573,120 |
| 2 | spring-forward week 2026-03-27 →, fall-back week 2026-10-23 → | 10,080 + 11,520 |
| 2 | leap weeks 2027-02-26 → and 2028-02-27 → | 14,400 |
| 2 | strict minimality: forward minute scan of every closed instant in 20 weeks | 28,800 outer, ≈2.9M window evaluations |
| 2 | all 36 month ends and both year ends | 36 |
| 3 | `dequeue_ready` over 4 ranges incl. both changeover weeks and January | 72,000 |
| 3 | all six closed bands swept minute by minute, 3,240 instants × 5 queued jobs | 3,240 |
| 3 | `not_before` in 7 positions × 4 days | 40,320 |
| 3 | conservation simulation: 180 arrivals over 14 days | 20,160 |
| 3 | `next_release_at` over 5 queue shapes | ≈2,160 promises + release walks |

≈2.35 million distinct instants asserted against both the implementation and the oracle.
Debug wall clock: 2.7 s for the whole suite.

## Edge cases pinned down

- **Spring forward, 2026-03-29.** The 02:00–03:00 gap is outside the window, so the local
  boundaries do not move: the window slides from `07:00–22:00 UTC` on the 28th to
  `06:00–21:00 UTC` on the 29th, still 15 real hours (`(close - open) == 900 min`).
  `next_gpu_window_start(2026-03-29T05:59:59Z) == 2026-03-29T06:00:00Z`.
- **Fall back, 2026-10-25.** The repeated wall hour 02:30 CEST (`00:30Z`) and 02:30 CET
  (`01:30Z`) are two distinct instants, both closed, and both map to the *same* answer
  `07:00Z`, so a caller can neither skip the morning nor land in the gap between the two
  passes. The 25-hour local day yields one window, not two.
- **Leap days.** 2027-02-28 is a month end with no 29th; 2028-02-29 exists and its last
  closed instant opens on 2028-03-01. The candidate-day `succ_opt` chain is exercised at
  both, and at all 36 month ends plus 31 December → 1 January in 2026 and 2027.
- **Boundary strictness.** `07:59:59.999999999` local is closed and answers with 08:00
  sharp; `22:59:59.999999999` local is open and answers with `now`; `23:00:00` local is
  closed. Every answer is checked to be a *least* upper bound: the minute before it is
  closed, and no minute between `now` and the answer is open.
- **Queue gating.** A gate landing inside the closed band, a gate exactly at 08:00 or
  23:00 local, a gate inside the repeated fall-back hour, gates in the past, and ungated
  jobs — each is swept minute by minute, asserting the release instant equals the oracle's
  earliest legal one and that no refusal ever consumes the queue.

## Bug found and fixed: `GpuJobQueue::next_release_at`

Clauses 1–3 held against the implementation as merged — no property violation was found.
One real defect did surface in the queue's companion advisory method, and it violates the
same exclusivity invariant from the caller's side, so it is fixed here
(`crates/core/src/scheduler.rs`, `next_release_at`).

The old body took the minimum of the `not_before` values that exist and combined it with the
window start:

```rust
let earliest_not_before = self.pending.iter().filter_map(|job| job.not_before).min()
    .unwrap_or(window);
Some(window.max(earliest_not_before))
```

Two consequences, both contradicted by the method's own contract ("the next instant at or
after `now` when a queued job **can be released**"):

1. **It could promise an instant inside the closed band.** A job gated at 23:30 Copenhagen
   produced `next_release_at == 23:30 local`, and `dequeue_ready` at that instant returns
   `None` because the window is shut. Observed before the fix:
   `gate inside the closed band: next_release_at(2026-01-15 08:00:00 UTC) =
   2026-01-15 22:30:00 UTC, which reads 2026-01-15 23:30:00 CET in Copenhagen and sits
   inside the closed band`. A caller that sleeps until the promised instant and then calls
   `dequeue_ready` gets nothing, and re-arming on the same promise does not move time
   forward, so due work can sit idle for the rest of the closed band (up to nine hours)
   instead of starting at the next morning's open. The promise had to be pushed through
   `next_gpu_window_start` so a gate inside the closed band resolves to the following
   morning.
2. **It ignored ungated jobs entirely.** `filter_map` drops jobs with `not_before == None`,
   so a gated head hid a runnable job behind it:
   `gated behind a free job: next_release_at(2026-01-15 08:00:00 UTC) = 11:00:00 UTC is
   later than the real first release 08:00:00 UTC`. GPU work that could have started at
   09:00 Copenhagen was slept away for three hours.

The fix computes, per job, the first open instant at or after that job's own gate and takes
the minimum across jobs — which is exactly the set semantics `dequeue_ready` implements,
since `dequeue_ready` hands out the first *due* job rather than the head:

```rust
.map(|job| match job.not_before {
    Some(gate) => next_gpu_window_start(gate.max(window)),
    None => window,
})
.min()
```

Both unit regressions (`scheduler::tests::next_release_at_never_promises_a_closed_instant`,
`next_release_at_wakes_for_the_earliest_releasable_job`) fail on the pre-fix body and pass on
this one, as does `prop_next_release_at_names_an_instant_when_a_job_is_really_handed_out`.
`next_release_at` has no call sites outside `crates/core`, so the change cannot move any
other surface; the three named properties were not touched by it.

## Reading of the spec, stated explicitly

- **FIFO is enforced among jobs that are due.** `dequeue_ready` scans for the first job whose
  gate has passed, so an undated head does not block a runnable job behind it
  (`prop_dequeue_ready_does_not_let_an_undated_head_block_a_due_job`). Under the other
  reading — strict head-only dequeue — "respects `not_before`" and "preserves FIFO" cannot
  both hold when a gated head is queued; the chosen reading keeps GPU throughput inside the
  15-hour window and is what the tests now pin. Insertion order is the FIFO order, and it is
  asserted as such, including the closed band before the first release.
- **A closed window outranks any gate.** Even a job whose gate passed hours ago stays queued
  while the clock reads `[23:00, 08:00)`; refusals never consume or reorder the queue.
- **`enqueued_at` is metadata, not a gate.** The suite additionally asserts that no release
  happens before its own `enqueued_at`, so the point cannot regress silently.
- **Weekends are not part of this property.** The window is wall-clock only, every day of
  the week. `is_eu_market_hours` (weekday 09:00–17:30) is a separate property and is not
  asserted by this suite.

## Gates

```text
$ cargo fmt --all -- --check
(clean)

$ cargo clippy --workspace --all-targets --locked -- -D warnings
Finished `dev` profile [unoptimized + debuginfo] target(s) in 3m 15s

$ cargo test --workspace --locked prop_
running 21 tests
test prop_window_predicate_matches_the_dst_rule_every_minute_of_2026_and_2027 ... ok
test prop_window_is_half_open_at_both_boundaries_in_cet_and_cest ... ok
test prop_the_gpu_window_never_contains_a_dst_transition ... ok
test prop_window_boundaries_shift_by_exactly_one_hour_in_utc_at_each_changeover ... ok
test prop_next_window_start_returns_now_while_the_window_is_open ... ok
test prop_next_window_start_never_returns_an_instant_inside_the_closed_band ... ok
test prop_next_window_start_matches_the_rule_every_minute_of_the_spring_forward_week ... ok
test prop_next_window_start_matches_the_rule_every_minute_of_the_fall_back_week ... ok
test prop_next_window_start_matches_the_rule_across_the_leap_days ... ok
test prop_next_window_start_rolls_over_year_and_month_ends ... ok
test prop_next_window_start_is_the_earliest_open_instant ... ok
test prop_next_window_start_maps_both_repetitions_of_the_fall_back_hour_to_one_morning ... ok
test prop_next_window_start_at_the_exact_boundaries ... ok
test prop_dequeue_ready_never_yields_a_job_outside_the_copenhagen_window ... ok
test prop_dequeue_ready_preserves_fifo_order_once_the_window_opens ... ok
test prop_dequeue_ready_holds_every_job_while_the_window_is_closed ... ok
test prop_dequeue_ready_respects_not_before_across_the_window ... ok
test prop_dequeue_ready_does_not_let_an_undated_head_block_a_due_job ... ok
test prop_queue_releases_every_job_exactly_once_across_both_changeover_weeks ... ok
test prop_next_release_at_names_an_instant_when_a_job_is_really_handed_out ... ok
test prop_next_release_at_agrees_with_the_window_for_an_ungated_queue ... ok

test result: ok. 21 passed; 0 failed; 0 ignored; 0 measured; 346 filtered out

$ cargo test --workspace --locked
test result: ok. 367 passed; 0 failed; 0 ignored (all targets)
```

## Not claimed here

The proof covers the pure policy in `crates/core`. It does not cover:

- a queue that survives a process restart — `GpuJobQueue` is in-memory only;
- the call sites that feed a wall clock into these functions
  (`crates/cli/src/main.rs:224`, `crates/cli/src/serve.rs:1419`), which are exercised by
  their own crates' tests;
- a timezone whose DST gap lands on 08:00. Copenhagen has no such gap; for one,
  `next_gpu_window_start`'s three-step forward walk over candidate mornings is the only
  guard, and its tail returns `now + 24 h` **without** re-checking the window. The sweeps
  agree with the oracle's exact morning instant at every sampled closed minute, so that tail
  was never taken; it remains a dead branch that would violate clause 2 if a tz database ever
  removed three consecutive local mornings.
