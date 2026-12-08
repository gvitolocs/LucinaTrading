# LT-C005 — Storage Durability, Parquet Deduplication & MyBook Disconnect Safety

Singular property branch: `prop/storage-durability`
Base commit: `9148065306`
Suite: [`crates/storage/tests/prop_storage_durability.rs`](../../crates/storage/tests/prop_storage_durability.rs)
CI job: `property-verify` → `cargo test --workspace --locked prop_`

## The property, in one sentence

Bars merge into MyBook **idempotently**, staying **deduplicated by timestamp**,
**sorted ascending on disk** and **confined to the archive directory**; and a MyBook
that disappears is **reported as unavailable** — which pauses new orders at the risk
engine — **without ever touching the local SQLite WAL journal**, which stays durable,
**atomic per upsert** and **consistently backup-able**.

The three clauses below are the only thing this branch claims. `crates/storage` holds no
other change: the suite is black-box (public API of `lucina-trading-storage` plus the
`rusqlite`/`parquet` primitives the module itself uses), so it verifies the shipped
contract rather than the implementation detail.

## Clause 1 — `MyBook::upsert_bars` is an idempotent, sorted, path-confined merge

`upsert_bars` reads the existing Parquet file back, folds it together with the incoming
batch into a `BTreeMap` keyed by `timestamp_millis()` (incoming wins), and rewrites the
file atomically through a `NamedTempFile` in the same directory plus `sync_all` and
`persist` (`crates/storage/src/mybook.rs:223`).

| Test | Claim |
| --- | --- |
| `prop_upsert_bars_is_idempotent` | Replaying the identical batch four times, then a subset, then an empty batch, leaves the returned count, `bar_count` and the fully round-tripped `Vec<Bar>` unchanged. |
| `prop_upsert_bars_deduplicates_overlapping_and_out_of_order_batches` | A reverse-delivered batch of 10 merged with a shuffled overlapping batch of 13 yields 18 unique timestamps — no duplicates, exactly the union — and on an overlap the *incoming* bar wins for the whole row (close **and** open), never a field-by-field mixture. A descending backfill inserts 5 older bars in the right place; a same-timestamp correction replaces rather than appends. |
| `prop_upsert_bars_keeps_the_parquet_file_sorted_ascending` | After three out-of-order batches the **file itself** is strictly ascending: the assertion reads the raw Parquet columns through `ParquetRecordBatchReaderBuilder`, bypassing `load_bars`' defensive `sort_by_key`, so "sorted" is proven about the stored artefact and not only the read view. Magic bytes `PAR1`/`PAR1` confirm it is a real Parquet file, and the stored order equals the loaded order. |
| `prop_upsert_bars_rejects_symbols_that_escape_the_archive` | 27 hostile symbols — `../evil`, `..`, `VWCEd_EQ/../evil`, `/etc/passwd`, `a/b`, `a\..\b`, `..\evil`, `market-data/evil`, `%2e%2e%2f`, `evil%00`, `evil;rm`, `evil'`, `...`, `.hidden`, `-flag`, `_leading`, `""`, `"   "`, control characters, a non-ASCII homoglyph, a 65-character name and a 12-deep `../` chain — are refused by `bar_file`, `upsert_bars`, `load_bars` **and** `bar_count` with `InvalidSymbol`, and the whole MyBook tree is left byte-for-byte empty (`listing(root)` is `[]`, no traversal target appears in the parent, `stored_symbols` stays empty). Every conservative symbol (`VWCEd_EQ`, `BTC-USD`, `A.B`, `a1`, a 64-character name) is accepted, resolves to exactly one `*.parquet` file whose parent is the market-data directory, and one file per symbol. |
| `prop_upsert_bars_refuses_a_foreign_or_invalid_bar_without_losing_history` | A bar carrying another symbol, an inverted high/low, a non-finite price, a malformed currency and a negative volume are refused with `InvalidBar { index }` pointing at the offender, and the previously stored history is still readable, unchanged, as the only file on disk. |
| `prop_upsert_bars_is_atomic_and_leaves_no_temporary_files` | Six full rewrites of a 20-bar file leave exactly one entry in the tree — no temp or probe residue — and the final file comes from a single write, never a mixture of two rounds. |

## Clause 2 — a disconnected MyBook is reported, and the journal is untouched

`check_health` (`crates/storage/src/mybook.rs:128`) probes without creating anything: a
missing root, a non-directory root or a root that cannot take *and* remove a uniquely
named probe file is `available = false` with an explanatory message.
`replicate_journal_snapshot` refuses on that same probe before it touches the
filesystem. Nothing in the module opens the journal for writing — it is opened
`SQLITE_OPEN_READ_ONLY` only.

`pause_new_orders` is not a flag on `MyBookHealth`; it is the caller-side consequence of
the probe. The suite asserts the real chain: `health.available == false` →
`PortfolioState::mybook_durable_available` → `RejectionCode::StorageUnavailable` from
`RiskEngine::evaluate_order`, and the converse (a healthy root pauses nothing).

| Test | Claim |
| --- | --- |
| `prop_missing_mybook_reports_unavailable_and_leaves_the_journal_writable` | An unmounted root reports `available = false`, `writable = false` and a message, does **not** create the root or its parent, and makes `replicate_journal_snapshot` fail with `Unavailable`. New orders pause with `StorageUnavailable`. Through the outage the live journal stays `integrity_check = ok` and keeps accepting an order, a position upsert and a day log; `load_*` reads every one back; the journal directory still contains only `lucina.db*` — no archive was smuggled next to it. After a reopen (process exit) the rows are on disk. |
| `prop_mybook_root_that_is_a_file_reports_unavailable` | A regular file squatting on the mount point is unavailable (`is_directory = false`), the probe writes nothing, replication fails with `Unavailable`, a direct `upsert_bars` errors instead of panicking or falling back elsewhere, and the journal keeps taking observations. |
| `prop_read_only_mybook_reports_unavailable_without_touching_the_journal` | A `0500` root fails the write probe with the exact "not writable" message, leaves no probe residue, refuses replication twice over and refuses bar writes; `new_orders_paused` reports `StorageUnavailable`. Meanwhile `journal_mode` stays `wal`, `synchronous` stays `2`, the row counts are intact and a new fill commits. The case self-reports (`eprintln!`) and returns on an environment whose uid ignores directory modes, so no assertion is ever faked. |
| `prop_mybook_recovery_replicates_and_the_journal_keeps_every_row` | When the notebook returns, `check_health` reports fully available and cleans up its own probe, the engine pauses nothing, and replication produces an intact snapshot containing the order written *during* the outage. |

## Clause 3 — `Journal` is WAL/FULL, atomic per upsert, and snapshot-able

`Journal::open` (`crates/storage/src/journal.rs:203`) sets `PRAGMA journal_mode = WAL`
and `PRAGMA synchronous = FULL` before creating the schema. Every audit write is a
single statement: orders `ON CONFLICT(order_id) DO UPDATE` with
`rationale = COALESCE(excluded.rationale, orders.rationale)`, fills `INSERT OR REPLACE`
keyed by `fill_id`, positions `ON CONFLICT(symbol)`, `daily_logbook` keyed on
`PRIMARY KEY (day, mode)`. MyBook's snapshot uses `rusqlite::backup::Backup`.

| Test | Claim |
| --- | --- |
| `prop_journal_is_wal_with_full_synchronous` | `journal_mode() == "wal"` and `synchronous() == 2` for a freshly created nested path, mirrored in `health()`, and seen identically by a second concurrent connection. An acknowledged order survives a full close/reopen — which is what `FULL` buys. A **corruption control** proves `integrity_check` is not vacuous: a *copy* with its header overwritten reads unhealthy while the live journal stays clean. |
| `prop_journal_upserts_are_atomic_and_never_duplicate` | Three status transitions of one `order_id` occupy exactly one row, the latest state/quantity wins, a rationale survives a rationale-less refresh and is replaced by an explicit new one, and an identical replay is a no-op. Same for fills (`fill_id`), positions (`symbol`) and the day logbook (`day, mode`, with a second mode kept separate). `health()` and `counts()` agree with the loaders before and after `checkpoint()` plus a reopen. |
| `prop_journal_stays_consistent_under_concurrent_writers` | Four threads, each with its own connection, commit 25 orders and 25 fills into the same WAL journal: all 100 orders and 100 fills are present, each `order_id` appears exactly once, `integrity_check` is `ok`, and the counts survive a reopen. rusqlite sets a 5 s busy timeout on every connection, so contention resolves rather than dropping writes. |
| `prop_snapshot_backup_is_consistent_and_detached_from_the_live_journal` | A `rusqlite::backup::Backup` of the live journal yields a real `SQLite format 3\0` file that passes `integrity_check`, agrees row-for-row with the live journal across all seven audit tables, and reports the same fill count through `MyBook::fills_in`. Two live writes made *after* the backup must not reach it — the snapshot stays frozen at 2 orders / 3 fills. `MyBook::replicate_journal_snapshot` produces the same kind of copy, whose `exported_rows` equals the snapshot's total row count. |
| `prop_replication_exports_every_journal_row_and_is_repeatable` | Every journal row leaves the local disk: the two JSONL exports carry one tagged `kind` per row for all seven tables, `lines == exported_rows`, `o-0` appears in the trades export and the day note in the experience export; each artefact lands under `backups/`, `trades/`, `experience/`. A second replication is repeatable, the live journal keeps accepting commits afterwards, a non-existent journal is refused with `Unavailable` and not created as a side effect, and no export temp file survives. |

## Fixtures

All state lives in `tempfile::TempDir` sandboxes; nothing reads or writes
`$HOME/mnt/mybook`, the default root, or any real journal. Timestamps derive from a
fixed epoch (`2026-01-01T00:00:00Z`) so no case depends on the wall clock.
`populated_journal` writes a known census — 2 orders, 3 fills, 2 positions,
4 observations, 1 rejection, 1 logbook row, 1 reconciliation — through the public API
only, which is what makes the snapshot and export counts assertable as exact numbers.

## Result

Verified on `rust-toolchain.toml`'s pinned compiler (1.100.1, aarch64-linux, uid 1000):

```
cargo fmt --all -- --check                                  # clean
cargo clippy --workspace --all-targets --locked -- -D warnings   # clean, no warnings
cargo test --workspace --locked prop_                       # 15 passed; 0 failed
cargo test --workspace --locked                             # 359 passed; 0 failed
```

The suite ran green 12 consecutive times, single-threaded, and with each of the 15 tests
executed in isolation, so no case depends on ordering or on another case's leftovers.
Every sandbox lives in a `tempfile::TempDir`; no case touches the default MyBook root.

## Falsifiability

A property suite that cannot fail proves nothing. Each guard was broken in turn, on the
same commit, and the mutation was reverted afterwards (this branch changes no
`src/` file):

| Mutation to `crates/storage/src` | Caught by |
| --- | --- |
| `validate_symbol`: drop the leading-alphanumeric rule | `prop_upsert_bars_rejects_symbols_that_escape_the_archive` |
| `Journal::open`: `synchronous = FULL` → `OFF` | `prop_journal_is_wal_with_full_synchronous`, `prop_read_only_mybook_reports_unavailable_without_touching_the_journal` |
| `replicate_journal_snapshot`: bypass the `check_health` refusal | all four disconnect-safety tests |
| `upsert_bars`: let the existing bar win on a timestamp collision | `prop_upsert_bars_deduplicates_overlapping_and_out_of_order_batches`, `prop_upsert_bars_is_atomic_and_leaves_no_temporary_files` |
| `record_order` / `record_fill`: make the conflict clause a no-op, drop `OR REPLACE` | `prop_journal_upserts_are_atomic_and_never_duplicate` |

Two further controls are inside the suite rather than run by hand: `journal_mode` is read
back from a *second* connection (so WAL is proven to be a property of the file, not of one
handle), and a *copy* of the database with its header overwritten must read unhealthy —
which is what makes every `integrity_check == "ok"` assertion above meaningful.

## Observed while verifying

Not defects claimed by this branch, recorded because the suite depends on them:

- `MyBookHealth::unavailable` sets `is_directory = false` for *every* failure mode, so
  `is_directory` does not distinguish "the mount is a file" from "the mount is
  read-only" — `message` is the discriminator, and the suite asserts it verbatim for the
  read-only case.
- `upsert_bars` calls `create_dir_all` on its target directory, so it seeds a fresh root
  rather than consulting `check_health`. Disconnect safety is therefore enforced at
  `check_health` / `replicate_journal_snapshot` and by the callers (the CLI refuses to
  ingest or trade at all when the probe fails, `crates/cli/src/commands.rs`), which is
  what clause 2 claims.
- rusqlite installs a 5 s busy timeout on every new connection, which is what lets the
  concurrent-writer case resolve contention instead of losing writes.


## Explicit non-goals of this branch

- No production behaviour is changed by this branch: it adds a test suite and this
  document. A property failure here means the shipped storage code is wrong, not that a
  fix was skipped.
- The read-only-root case is mode-based (`chmod 0500`) and self-reports on an
  elevated uid rather than asserting a condition the filesystem does not enforce.
- `pause_new_orders` is verified through `PortfolioState::mybook_durable_available` and
  `RejectionCode::StorageUnavailable`, the mechanism the CLI actually uses
  (`crates/cli/src/commands.rs`), not through a `MyBookHealth` field that does not exist.
- Parquet compression settings, row-group sizing and the schema are exercised (files are
  written and read back) but not themselves claimed as properties here.
