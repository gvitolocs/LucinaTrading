//! Singular property verification for LT-C005: storage durability, Parquet
//! deduplication and MyBook disconnect safety.
//!
//! These tests drive only the public surface of `lucina-trading-storage`, so they
//! say something about the shipped contract rather than the internals. Every case
//! is prefixed `prop_` for the `property-verify` CI job.
//!
//! The property, as one sentence: bars merge into MyBook idempotently and stay
//! sorted and confined to the archive, and a MyBook that disappears is reported as
//! unavailable — pausing new orders — without ever touching the local SQLite WAL
//! journal, which stays durable, atomic and consistently backup-able.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;

use arrow_array::{Array, Float64Array, TimestampMillisecondArray};
use chrono::{DateTime, NaiveDate, Utc};
use lucina_trading_core::{
    Bar, CapitalPolicy, DailyLogEntry, ExecutionMode, Fill, MarketContext, MarketObservation,
    OrderRequest, OrderState, OrderStatus, OrderType, PortfolioState, Position, RejectionCode,
    RejectionReason, RiskEngine, Side, TimeValidity, TradeCandidate,
};
use lucina_trading_storage::{Journal, MyBook, MyBookError, MyBookHealth, MARKET_DATA_SUBDIR};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rusqlite::Connection;
use tempfile::TempDir;

/// 2026-01-01T00:00:00Z, so no case depends on the wall clock.
const EPOCH: i64 = 1_767_225_600;
const SYMBOL: &str = "VWCEd_EQ";

fn stamp(index: i64) -> DateTime<Utc> {
    DateTime::from_timestamp(EPOCH + index * 60, 0).expect("synthetic bar timestamp")
}

fn stamp_millis(millis: i64) -> DateTime<Utc> {
    DateTime::from_timestamp_millis(millis).expect("stored millisecond timestamp")
}

fn bar_for(symbol: &str, index: i64, close: f64) -> Bar {
    Bar::new(
        symbol,
        stamp(index),
        close - 0.1,
        close + 0.5,
        close - 0.5,
        close,
        10.0,
        Some("EUR"),
    )
}

fn bar(index: i64, close: f64) -> Bar {
    bar_for(SYMBOL, index, close)
}

fn day(offset: i64) -> NaiveDate {
    DateTime::from_timestamp(EPOCH + offset * 86_400, 0)
        .expect("synthetic day")
        .date_naive()
}

/// Restores a directory's write permission when dropped, so a failed assertion
/// cannot leave an unremovable tree behind in the temporary sandbox.
struct ReadOnly {
    path: PathBuf,
}

impl ReadOnly {
    fn new(path: &Path) -> Self {
        fs::set_permissions(path, fs::Permissions::from_mode(0o500)).expect("chmod read-only");
        Self {
            path: path.to_path_buf(),
        }
    }
}

impl Drop for ReadOnly {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o700));
    }
}

/// Every file below `dir` as sorted relative paths, so a stray write is visible.
fn listing(dir: &Path) -> Vec<String> {
    let mut entries = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(read) = fs::read_dir(&current) else {
            continue;
        };
        for entry in read.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(relative) = path.strip_prefix(dir) {
                entries.push(relative.display().to_string());
            } else {
                entries.push(path.display().to_string());
            }
        }
    }
    entries.sort();
    entries
}

fn bar_relative() -> String {
    PathBuf::from(MARKET_DATA_SUBDIR)
        .join(format!("{SYMBOL}.parquet"))
        .display()
        .to_string()
}

/// `(timestamp, close)` exactly as stored on disk, before `load_bars` re-sorts.
fn stored_rows(path: &Path) -> Vec<(i64, f64)> {
    let file = File::open(path).expect("bar file must be readable");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("stored file must be parquet")
        .build()
        .expect("parquet stream must be decodable");
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch.expect("parquet batch");
        let timestamps = batch
            .column_by_name("timestamp")
            .and_then(|column| column.as_any().downcast_ref::<TimestampMillisecondArray>())
            .expect("timestamp column");
        let closes = batch
            .column_by_name("close")
            .and_then(|column| column.as_any().downcast_ref::<Float64Array>())
            .expect("close column");
        assert_eq!(timestamps.len(), closes.len());
        for (timestamp, close) in timestamps.iter().zip(closes.iter()) {
            rows.push((
                timestamp.expect("stored timestamp"),
                close.expect("stored close"),
            ));
        }
    }
    rows
}

fn is_parquet(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if metadata.len() < 12 {
        return false;
    }
    let mut file = File::open(path).expect("readable parquet candidate");
    let mut head = [0u8; 4];
    file.read_exact(&mut head).expect("parquet header");
    file.seek(std::io::SeekFrom::End(-4))
        .expect("seek to the footer");
    let mut footer = [0u8; 4];
    file.read_exact(&mut footer).expect("parquet footer");
    head == *b"PAR1" && footer == *b"PAR1"
}

fn counts_of(connection: &Connection, table: &str) -> i64 {
    connection
        .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
            row.get(0)
        })
        .unwrap_or(-1)
}

fn read_only_connection(path: &Path) -> Connection {
    Connection::open_with_flags(
        path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .expect("database opens read-only")
}

fn snapshot_integrity(snapshot: &Path) -> String {
    read_only_connection(snapshot)
        .query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0))
        .unwrap_or_else(|error| error.to_string())
}

/// Order status fixture shaped like a real broker acknowledgement.
fn order(order_id: &str, state: OrderState, filled: f64) -> OrderStatus {
    OrderStatus {
        order_id: order_id.to_string(),
        client_order_id: Some(format!("cid-{order_id}")),
        symbol: SYMBOL.to_string(),
        side: Side::Buy,
        order_type: OrderType::Limit,
        time_validity: TimeValidity::Day,
        currency: "EUR".to_string(),
        requested_quantity: 4.0,
        filled_quantity: filled,
        limit_price: Some(11.0),
        average_fill_price: (filled > 0.0).then_some(10.9),
        state,
        status_message: None,
        created_at: stamp(0),
        updated_at: stamp(1),
    }
}

fn fill(fill_id: &str, order_id: &str) -> Fill {
    Fill {
        fill_id: fill_id.to_string(),
        order_id: order_id.to_string(),
        symbol: SYMBOL.to_string(),
        side: Side::Buy,
        quantity: 1.0,
        price: 10.9,
        commission: 0.5,
        fx_fee: 0.1,
        currency: "EUR".to_string(),
        timestamp: stamp(2),
    }
}

fn position(symbol: &str, quantity: f64) -> Position {
    Position {
        symbol: symbol.to_string(),
        quantity,
        average_price: 10.9,
        current_price: Some(11.2),
        market_value: quantity * 11.2,
        unrealised_pnl: quantity * 0.3,
        currency: "EUR".to_string(),
    }
}

fn observation(index: i64) -> MarketObservation {
    MarketObservation {
        symbol: SYMBOL.to_string(),
        observed_at: stamp(index),
        last_price: 11.0,
        bid: Some(10.99),
        ask: Some(11.01),
        spread_bps: Some(5.0),
        daily_volume: 100_000.0,
        sma: Some(10.8),
        divergence: Some(0.018),
        mode: ExecutionMode::Paper,
    }
}

fn rejection(index: i64) -> TradeCandidate {
    TradeCandidate {
        candidate_id: format!("c-{index}"),
        symbol: SYMBOL.to_string(),
        side: Side::Buy,
        quantity: 1.0,
        limit_price: 11.0,
        expected_notional: 11.0,
        currency: "EUR".to_string(),
        sma: 10.8,
        divergence: 0.018,
        rationale: "thin book at the sma".to_string(),
        created_at: stamp(index),
        mode: ExecutionMode::Paper,
    }
}

fn logbook(ending_capital: f64) -> DailyLogEntry {
    DailyLogEntry {
        day: day(0),
        mode: ExecutionMode::Paper,
        starting_capital: 500.0,
        ending_capital,
        realised_pnl: ending_capital - 500.0,
        unrealised_pnl: 0.4,
        commission_total: 1.5,
        fx_fee_total: 0.3,
        orders_submitted: 2,
        orders_filled: 1,
        candidates_rejected: 1,
        gpu_window_open_at_log: true,
        notes: "prop storage durability".to_string(),
    }
}

/// A journal holding exactly 2 orders, 3 fills, 2 positions, 4 observations,
/// 1 rejection, 1 logbook row and 1 reconciliation, all written through the
/// public API.
fn populated_journal(path: &Path) -> Journal {
    let journal = Journal::open(path).expect("journal opens");
    assert_eq!(journal.journal_mode().expect("journal mode"), "wal");
    for index in 0..2 {
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &order(&format!("o-{index}"), OrderState::Filled, 4.0),
                if index == 0 {
                    Some("mean reversion at the sma")
                } else {
                    None
                },
            )
            .expect("order journaled");
    }
    for index in 0..3 {
        journal
            .record_fill(ExecutionMode::Paper, &fill(&format!("f-{index}"), "o-0"))
            .expect("fill journaled");
    }
    for (index, &symbol) in [SYMBOL, "BTC-USD"].iter().enumerate() {
        journal
            .upsert_position(&position(symbol, 2.0 + index as f64), stamp(3))
            .expect("position journaled");
    }
    for index in 0..4 {
        journal
            .record_observation(&observation(index))
            .expect("observation journaled");
    }
    journal
        .record_rejected_candidate(
            &rejection(4),
            &[RejectionReason::new(
                RejectionCode::StorageUnavailable,
                "durability was missing at evaluation time",
            )],
        )
        .expect("rejection journaled");
    journal
        .record_daily_log(&logbook(499.0), stamp(5))
        .expect("day logged");
    journal
        .record_reconciliation(
            ExecutionMode::Paper,
            stamp(6),
            5,
            5,
            &serde_json::json!({"matched": true}),
        )
        .expect("reconciliation journaled");
    journal
}

/// `pause_new_orders` is the caller-side meaning of an unavailable probe: while
/// durable audit storage is missing, the risk engine must refuse every new order.
fn new_orders_paused(available: bool) -> Vec<RejectionCode> {
    let engine = RiskEngine::new(CapitalPolicy {
        authorized_instruments: vec![SYMBOL.to_string()],
        ..CapitalPolicy::default()
    });
    let state = PortfolioState {
        mybook_durable_available: available,
        ..PortfolioState::default()
    };
    engine
        .evaluate_order(
            ExecutionMode::Paper,
            &OrderRequest::limit(
                "cid-prop",
                SYMBOL,
                Side::Buy,
                1.0,
                11.0,
                TimeValidity::Day,
                "EUR",
                stamp(0),
            ),
            &state,
            &MarketContext {
                symbol: SYMBOL.to_string(),
                currency: "EUR".to_string(),
                fx_rate_to_base: None,
                daily_volume: 100_000.0,
                spread_bps: Some(5.0),
                reference_price: Some(11.0),
                as_of: stamp(0),
            },
        )
        .codes()
}

fn assert_unavailable(health: &MyBookHealth, why: &str) {
    assert!(!health.available, "{why} must report MyBook unavailable");
    assert!(!health.writable, "{why} must report MyBook unwritable");
    assert!(
        health.message.is_some(),
        "{why} must explain why durable storage is gone, since availability alone is not a reason"
    );
}

// ---------------------------------------------------------------------------
// 1. upsert_bars: idempotent, deduplicated, sorted, confined to the archive
// ---------------------------------------------------------------------------

#[test]
fn prop_upsert_bars_is_idempotent() {
    let root = TempDir::new().expect("tempdir");
    let book = MyBook::new(root.path());
    let bars: Vec<Bar> = (0..12)
        .map(|index| bar(index, 10.0 + index as f64))
        .collect();

    let first = book.upsert_bars(SYMBOL, &bars).expect("first merge");
    assert_eq!(first, 12);
    let stored = book.load_bars(SYMBOL).expect("bars load");
    assert_eq!(
        stored, bars,
        "stored ascending, so the round trip is the input"
    );

    for replay in 0..4 {
        let again = book
            .upsert_bars(SYMBOL, &bars)
            .expect("replaying an identical batch");
        assert_eq!(again, 12, "replay {replay} grew the store");
        assert_eq!(
            book.bar_count(SYMBOL).expect("bar count"),
            12,
            "replay {replay} grew the parquet row count"
        );
        assert_eq!(
            book.load_bars(SYMBOL).expect("reload after replay"),
            stored,
            "replaying a batch must not change any stored value"
        );
    }

    // Replaying a *subset* is also a no-op, and the untouched bars keep their values.
    let subset = vec![bars[3].clone(), bars[7].clone()];
    assert_eq!(
        book.upsert_bars(SYMBOL, &subset).expect("subset replay"),
        12
    );
    assert_eq!(book.load_bars(SYMBOL).expect("bars load"), stored);

    // An empty batch changes nothing either.
    assert_eq!(book.upsert_bars(SYMBOL, &[]).expect("empty batch"), 12);
    assert_eq!(book.load_bars(SYMBOL).expect("bars load"), stored);
}

#[test]
fn prop_upsert_bars_deduplicates_overlapping_and_out_of_order_batches() {
    let root = TempDir::new().expect("tempdir");
    let book = MyBook::new(root.path());

    // Batch A: minutes 0..10, delivered in reverse.
    let a: Vec<Bar> = (0..10).rev().map(|index| bar(index, 20.0)).collect();
    assert_eq!(book.upsert_bars(SYMBOL, &a).expect("batch A"), 10);

    // Batch B overlaps A on 5..10 and adds 10..18, also shuffled.
    let mut b: Vec<Bar> = (5..18).map(|index| bar(index, 30.0)).collect();
    b.swap(0, 12);
    b.reverse();
    assert_eq!(book.upsert_bars(SYMBOL, &b).expect("overlapping batch"), 18);
    assert_eq!(book.bar_count(SYMBOL).expect("bar count"), 18);

    let stored = book.load_bars(SYMBOL).expect("bars load");
    let timestamps: Vec<DateTime<Utc>> = stored.iter().map(|bar| bar.timestamp).collect();
    let unique: BTreeSet<DateTime<Utc>> = timestamps.iter().copied().collect();
    assert_eq!(
        unique.len(),
        timestamps.len(),
        "no duplicate timestamp survives"
    );
    assert_eq!(
        timestamps,
        (0..18).map(stamp).collect::<Vec<_>>(),
        "exactly the union of both batches"
    );

    // On an overlapping timestamp the incoming batch wins, wholesale.
    for row in &stored {
        let expected = if row.timestamp >= stamp(5) {
            30.0
        } else {
            20.0
        };
        assert_eq!(
            row.close, expected,
            "incoming bar must win at {}",
            row.timestamp
        );
        assert_eq!(
            row.open,
            expected - 0.1,
            "and must not be merged field by field"
        );
    }

    // A backfill of older, out-of-order rows lands in the right place.
    let backfill: Vec<Bar> = (-5..0).rev().map(|index| bar(index, 15.0)).collect();
    assert_eq!(book.upsert_bars(SYMBOL, &backfill).expect("backfill"), 23);
    assert_eq!(
        book.load_bars(SYMBOL)
            .expect("backfill loads")
            .into_iter()
            .map(|bar| bar.timestamp)
            .collect::<Vec<_>>(),
        (-5..18).map(stamp).collect::<Vec<_>>()
    );

    // A same-timestamp correction replaces the row instead of appending one.
    assert_eq!(
        book.upsert_bars(SYMBOL, &[bar(3, 99.0)])
            .expect("correction"),
        23
    );
    let corrected = book.load_bars(SYMBOL).expect("bars load");
    assert_eq!(
        corrected
            .iter()
            .filter(|row| row.timestamp == stamp(3))
            .count(),
        1
    );
    assert_eq!(
        corrected[8].close, 99.0,
        "the corrected bar sits at its sorted slot"
    );
}

#[test]
fn prop_upsert_bars_keeps_the_parquet_file_sorted_ascending() {
    let root = TempDir::new().expect("tempdir");
    let book = MyBook::new(root.path());
    let path = book.bar_file(SYMBOL).expect("valid symbol");

    // Descending batch first, then two newer bars in reverse, then one from the middle.
    let descending: Vec<Bar> = (0..9).rev().map(|index| bar(index, 40.0)).collect();
    assert_eq!(
        book.upsert_bars(SYMBOL, &descending)
            .expect("descending batch"),
        9
    );
    assert_eq!(
        book.upsert_bars(SYMBOL, &[bar(40, 41.0), bar(39, 42.0)])
            .expect("newest bars"),
        11
    );
    assert_eq!(
        book.upsert_bars(SYMBOL, &[bar(20, 43.0)])
            .expect("middle bar"),
        12
    );

    // `load_bars` sorts defensively, so assert the *file* is written sorted too.
    let on_disk: Vec<i64> = stored_rows(&path).into_iter().map(|row| row.0).collect();
    assert!(
        on_disk.windows(2).all(|pair| pair[0] < pair[1]),
        "bars must be stored strictly ascending, not merely read back ascending: {on_disk:?}"
    );
    assert_eq!(on_disk.len(), 12);
    assert!(is_parquet(&path), "the archive is a real parquet file");
    assert_eq!(
        book.load_bars(SYMBOL)
            .expect("bars load")
            .into_iter()
            .map(|bar| bar.timestamp)
            .collect::<Vec<_>>(),
        on_disk
            .iter()
            .copied()
            .map(stamp_millis)
            .collect::<Vec<_>>(),
        "the read view and the stored order agree"
    );
}

#[test]
fn prop_upsert_bars_rejects_symbols_that_escape_the_archive() {
    let sandbox = TempDir::new().expect("tempdir");
    // A book root two levels deep, so a `../` escape attempt lands *inside* the
    // sandbox and its absence can be observed rather than assumed.
    let root = sandbox.path().join("mnt/mybook");
    fs::create_dir_all(&root).expect("book root");
    let book = MyBook::new(&root);
    let market_data = book.market_data_dir();

    let mut hostile: Vec<String> = [
        "../evil",
        "..",
        ".",
        "./VWCEd_EQ",
        "../../etc/passwd",
        "VWCEd_EQ/../evil",
        "market-data/evil",
        "/tmp/evil",
        "/etc/passwd",
        "a/b",
        "a\\..\\b",
        "..\\evil",
        "",
        "   ",
        ".hidden",
        "...",
        "-flag",
        "_leading",
        "evil;rm",
        "evil$",
        "evil\x27",
        "evil%00",
        "%2e%2e%2f",
        "evil\nname",
        "évil",
    ]
    .iter()
    .map(|symbol| symbol.to_string())
    .collect();
    hostile.push("a".repeat(65));
    hostile.push("../".repeat(12));

    for name in &hostile {
        let symbol = name.as_str();
        let file_error = book
            .bar_file(symbol)
            .expect_err("a symbol naming a path must never produce a path");
        assert!(
            matches!(&file_error, MyBookError::InvalidSymbol(value) if value == symbol),
            "bar_file({symbol:?}) reported {file_error}"
        );
        let upsert_error = book
            .upsert_bars(symbol, &[bar(0, 10.0)])
            .expect_err("upsert_bars must refuse the same symbol");
        assert!(
            matches!(upsert_error, MyBookError::InvalidSymbol(_)),
            "upsert_bars({symbol:?}) reported {upsert_error}"
        );
        assert!(matches!(
            book.load_bars(symbol),
            Err(MyBookError::InvalidSymbol(_))
        ));
        assert!(matches!(
            book.bar_count(symbol),
            Err(MyBookError::InvalidSymbol(_))
        ));
    }

    // Nothing at all was written: not into the archive, not beside it, not above it.
    assert!(
        listing(&root).is_empty(),
        "refused symbols must leave the MyBook tree untouched: {:?}",
        listing(&root)
    );
    assert!(
        !market_data.exists(),
        "no data directory is created just because a symbol was refused"
    );
    for escaped in ["evil", "evil.parquet", "VWCEd_EQ.parquet"] {
        assert!(
            !sandbox.path().join(escaped).exists()
                && !sandbox.path().join("mnt").join(escaped).exists(),
            "a traversal attempt materialised {escaped} outside the archive"
        );
    }
    assert_eq!(
        book.stored_symbols().expect("no stored symbols"),
        Vec::<String>::new()
    );

    // Conservative symbols still work, and each stays inside the archive.
    let mut legal = ["VWCEd_EQ", "BTC-USD", "A.B", "a1"]
        .iter()
        .map(|symbol| symbol.to_string())
        .collect::<Vec<String>>();
    legal.push("Z".repeat(64));
    for name in &legal {
        let symbol = name.as_str();
        let path = book.bar_file(symbol).expect("conservative symbol accepted");
        assert!(
            path.starts_with(&market_data),
            "{path:?} escapes {market_data:?}"
        );
        assert_eq!(path.parent(), Some(market_data.as_path()));
        assert_eq!(
            path.extension().and_then(|ext| ext.to_str()),
            Some("parquet")
        );
        assert_eq!(
            path.file_stem().and_then(|stem| stem.to_str()),
            Some(symbol)
        );
        assert_eq!(
            book.upsert_bars(symbol, &[bar_for(symbol, 0, 12.0)])
                .expect("merge"),
            1
        );
        assert_eq!(book.bar_count(symbol).expect("count"), 1);
    }
    assert_eq!(
        listing(&root).len(),
        legal.len(),
        "each accepted symbol owns exactly one file"
    );
    let mut expected = legal.clone();
    expected.sort();
    assert_eq!(book.stored_symbols().expect("stored symbols"), expected);
}

#[test]
fn prop_upsert_bars_refuses_a_foreign_or_invalid_bar_without_losing_history() {
    let root = TempDir::new().expect("tempdir");
    let book = MyBook::new(root.path());
    let history: Vec<Bar> = (0..3).map(|index| bar(index, 10.0)).collect();
    assert_eq!(book.upsert_bars(SYMBOL, &history).expect("history"), 3);

    let mut foreign = bar(9, 10.0);
    foreign.symbol = "OTHER".to_string();
    let error = book
        .upsert_bars(SYMBOL, &[bar(8, 10.0), foreign])
        .expect_err("bars belong to the file named by their own symbol");
    assert!(
        matches!(error, MyBookError::InvalidBar { index: 1, .. }),
        "foreign bar reported as {error}"
    );

    let mut inverted = bar(9, 10.0);
    inverted.high = 9.0;
    inverted.low = 11.0;
    let error = book
        .upsert_bars(SYMBOL, &[inverted.clone(), inverted])
        .expect_err("a high below the low is not a bar");
    assert!(matches!(error, MyBookError::InvalidBar { index: 0, .. }));

    let error = book
        .upsert_bars(SYMBOL, &[bar(0, 1.0), bar(1, f64::NAN)])
        .expect_err("a non-finite price is refused");
    assert!(matches!(error, MyBookError::InvalidBar { index: 1, .. }));

    let mut corrected = bar(1, 5.0);
    corrected.currency = Some("EUROS".to_string());
    let error = book
        .upsert_bars(SYMBOL, &[corrected])
        .expect_err("a currency that is not a code is refused");
    assert!(matches!(error, MyBookError::InvalidBar { index: 0, .. }));

    let mut unsold = bar(2, 2.0);
    unsold.volume = -1.0;
    let error = book
        .upsert_bars(SYMBOL, &[bar(0, 1.0), unsold])
        .expect_err("a negative volume is refused");
    assert!(matches!(error, MyBookError::InvalidBar { index: 1, .. }));

    // Every refusal happened before the file was touched.
    assert_eq!(book.bar_count(SYMBOL).expect("count"), 3);
    assert_eq!(book.load_bars(SYMBOL).expect("history intact"), history);
    assert_eq!(listing(root.path()), vec![bar_relative()]);
}

#[test]
fn prop_upsert_bars_is_atomic_and_leaves_no_temporary_files() {
    let root = TempDir::new().expect("tempdir");
    let book = MyBook::new(root.path());
    for round in 0..6 {
        let batch: Vec<Bar> = (0..20)
            .map(|index| bar(index, 5.0 + round as f64))
            .collect();
        book.upsert_bars(SYMBOL, &batch).expect("merge");
        // The merge rewrites the whole file each time; nothing may be left behind.
        assert_eq!(
            listing(root.path()),
            vec![bar_relative()],
            "round {round} left a stray file"
        );
    }
    assert_eq!(book.bar_count(SYMBOL).expect("count"), 20);
    // The last write wins wholesale, never a mixture of two rounds.
    let stored = book.load_bars(SYMBOL).expect("bars load");
    assert!(
        stored.iter().all(|row| row.close == 10.0),
        "a merged file must come from a single write"
    );

    // An unknown symbol reads empty instead of erroring, and stores nothing.
    assert!(book
        .load_bars("NEVER_SEEN")
        .expect("unknown symbol")
        .is_empty());
    assert_eq!(book.bar_count("NEVER_SEEN").expect("unknown count"), 0);
    assert_eq!(listing(root.path()), vec![bar_relative()]);
}

// ---------------------------------------------------------------------------
// 2. MyBook disappears: unavailable is reported, the journal is untouched
// ---------------------------------------------------------------------------

#[test]
fn prop_missing_mybook_reports_unavailable_and_leaves_the_journal_writable() {
    let sandbox = TempDir::new().expect("tempdir");
    let journal_dir = sandbox.path().join("journal");
    let journal_path = journal_dir.join("lucina.db");
    let journal = populated_journal(&journal_path);
    journal.checkpoint().expect("checkpoint");
    let before = journal.counts().expect("counts");

    let book = MyBook::new(sandbox.path().join("unmounted/mybook"));
    let health = book.check_health();
    assert_unavailable(&health, "a missing root");
    assert!(
        !health.root.exists(),
        "check_health probes; it never silently creates a local fallback root"
    );
    assert!(
        !sandbox.path().join("unmounted").exists(),
        "a disconnected notebook is not recreated on the local disk"
    );

    let error = book
        .replicate_journal_snapshot(&journal_path)
        .expect_err("nothing can be replicated onto a missing mount");
    assert!(
        matches!(error, MyBookError::Unavailable(_)),
        "replication reported {error}"
    );

    // New orders pause, and only because durable audit storage is gone.
    assert_eq!(
        new_orders_paused(health.available),
        vec![RejectionCode::StorageUnavailable]
    );

    // The journal is uncorrupted and fully usable throughout the outage.
    assert!(
        journal.health().healthy,
        "journal must stay integrity-clean"
    );
    journal
        .record_order(
            ExecutionMode::Paper,
            &order("o-outage", OrderState::Pending, 0.0),
        )
        .expect("orders still journal during an outage");
    journal
        .upsert_position(&position(SYMBOL, 3.0), stamp(9))
        .expect("positions still upsert during an outage");
    journal
        .record_daily_log(&logbook(498.0), stamp(10))
        .expect("the day log still commits during an outage");
    let after = journal.counts().expect("counts after outage writes");
    assert_eq!(after.0, before.0 + 1);
    assert_eq!(after.1, before.1);
    assert_eq!(journal.load_orders().expect("orders read back").len(), 3);
    assert_eq!(journal.load_fills().expect("fills read back").len(), 3);
    assert_eq!(
        journal.load_positions().expect("positions read back").len(),
        2
    );
    assert_eq!(
        journal
            .load_observations(99)
            .expect("observations read back")
            .len(),
        4
    );
    assert_eq!(
        journal.load_daily_log().expect("logbook read back").len(),
        1
    );
    let health_now = journal.health();
    assert!(health_now.healthy, "{:?}", health_now.message);
    assert_eq!(health_now.orders, before.0 + 1);
    assert_eq!(health_now.daily_logbook, 1);

    // None of MyBook's failure paths wrote an archive next to the journal.
    assert!(
        listing(&journal_dir)
            .iter()
            .all(|name| name.starts_with("lucina.db")),
        "the journal directory holds only the journal: {:?}",
        listing(&journal_dir)
    );

    // Reopening proves the rows are on disk, not merely in a page cache.
    drop(journal);
    let reopened = Journal::open(&journal_path).expect("journal reopens");
    assert_eq!(reopened.counts().expect("counts").0, before.0 + 1);
    assert_eq!(reopened.load_fills().expect("fills").len(), 3);
    assert!(reopened
        .latest_reconciliation()
        .expect("reconciliation")
        .is_some());
    assert!(reopened.health().healthy);
    assert_eq!(reopened.journal_mode().expect("journal mode"), "wal");
}

#[test]
fn prop_mybook_root_that_is_a_file_reports_unavailable() {
    let sandbox = TempDir::new().expect("tempdir");
    let journal_path = sandbox.path().join("lucina.db");
    let journal = populated_journal(&journal_path);

    // A stale regular file sitting where the notebook mount should be.
    let impostor = sandbox.path().join("mybook");
    fs::write(&impostor, b"not a directory").expect("regular file fixture");
    let files_before = listing(sandbox.path());

    let book = MyBook::new(&impostor);
    let health = book.check_health();
    assert_unavailable(&health, "a non-directory root");
    assert!(!health.is_directory, "a file is not a directory");
    assert_eq!(
        listing(sandbox.path()),
        files_before,
        "the probe wrote nothing"
    );
    let error = book
        .replicate_journal_snapshot(&journal_path)
        .expect_err("a file cannot hold a snapshot tree");
    assert!(
        matches!(error, MyBookError::Unavailable(_)),
        "reported {error}"
    );

    // A direct write attempt fails as an error, never a panic and never a silent
    // fallback into some other directory.
    assert!(book.upsert_bars(SYMBOL, &[bar(0, 1.0)]).is_err());
    assert_eq!(
        listing(sandbox.path()),
        files_before,
        "no archive was smuggled anywhere"
    );

    assert!(journal.health().healthy);
    assert_eq!(journal.counts().expect("counts").0, 2);
    journal
        .record_observation(&observation(50))
        .expect("the journal keeps taking writes");
    assert_eq!(
        journal.load_observations(99).expect("observations").len(),
        5
    );
}

#[test]
fn prop_read_only_mybook_reports_unavailable_without_touching_the_journal() {
    let sandbox = TempDir::new().expect("tempdir");
    let journal_path = sandbox.path().join("lucina.db");
    let journal = populated_journal(&journal_path);

    let book_dir = sandbox.path().join("mybook");
    fs::create_dir_all(&book_dir).expect("root exists");
    let _read_only = ReadOnly::new(&book_dir);
    let book = MyBook::new(&book_dir);

    let health = book.check_health();
    if health.available {
        // Only an elevated uid can write into a 0500 directory. CI runs the suite
        // unprivileged; report the gap instead of asserting something untested.
        eprintln!("skipping the read-only probe: this environment ignores directory modes");
        return;
    }
    assert_unavailable(&health, "a read-only root");
    // The root really is a mounted directory; only the write probe fails. Note that
    // `MyBookHealth::unavailable` collapses `is_directory` to false for every failure
    // mode, so the message — not the flag — is what distinguishes them.
    assert!(fs::metadata(&book_dir).is_ok_and(|meta| meta.is_dir()));
    assert!(
        !health.is_directory,
        "an unavailable report clears is_directory"
    );
    assert_eq!(
        health.message.as_deref(),
        Some("root is not writable (probe file could not be created and removed)")
    );
    assert!(
        listing(&book_dir).is_empty(),
        "the failed probe left no file behind"
    );

    let error = book
        .replicate_journal_snapshot(&journal_path)
        .expect_err("a read-only notebook cannot receive the snapshot");
    assert!(
        matches!(error, MyBookError::Unavailable(_)),
        "reported {error}"
    );
    assert!(book.upsert_bars(SYMBOL, &[bar(0, 1.0)]).is_err());
    assert!(
        listing(&book_dir).is_empty(),
        "a refused write created no archive"
    );
    assert!(
        book.replicate_journal_snapshot(&journal_path).is_err(),
        "replication stays refused"
    );
    assert_eq!(
        new_orders_paused(health.available),
        vec![RejectionCode::StorageUnavailable]
    );

    // The local WAL journal is completely unaffected by the read-only archive.
    let journal_health = journal.health();
    assert!(journal_health.healthy, "{:?}", journal_health.message);
    assert_eq!(journal_health.journal_mode, "wal");
    assert_eq!(journal_health.synchronous, 2);
    assert_eq!(
        (
            journal_health.orders,
            journal_health.fills,
            journal_health.positions
        ),
        (2, 3, 2)
    );
    journal
        .record_fill(ExecutionMode::Paper, &fill("f-outage", "o-0"))
        .expect("fills still commit");
    assert_eq!(journal.counts().expect("counts").1, 4);
    assert_eq!(
        journal
            .load_fills_for_order("o-0")
            .expect("fills by order")
            .len(),
        4
    );
}

#[test]
fn prop_mybook_recovery_replicates_and_the_journal_keeps_every_row() {
    let sandbox = TempDir::new().expect("tempdir");
    let journal_path = sandbox.path().join("lucina.db");
    let journal = populated_journal(&journal_path);
    let book_dir = sandbox.path().join("mybook");
    let book = MyBook::new(&book_dir);

    // Offline: refused, reported, journal healthy and writable.
    assert!(!book.check_health().available);
    assert!(book.replicate_journal_snapshot(&journal_path).is_err());
    journal
        .record_order(
            ExecutionMode::Paper,
            &order("o-before-return", OrderState::Pending, 1.0),
        )
        .expect("write while offline");

    // The notebook is plugged back in.
    fs::create_dir_all(&book_dir).expect("mount");
    let health = book.check_health();
    assert!(
        health.available && health.is_directory && health.writable && health.message.is_none(),
        "a healthy root reports healthy: {health:?}"
    );
    assert!(
        listing(&book_dir).is_empty(),
        "the write probe cleaned up after itself"
    );
    assert_eq!(
        new_orders_paused(health.available),
        Vec::<RejectionCode>::new()
    );

    let outcome = book
        .replicate_journal_snapshot(&journal_path)
        .expect("replication succeeds once MyBook returns");
    assert!(outcome.snapshot.exists());
    assert!(outcome.snapshot.starts_with(book.backups_dir()));
    assert_eq!(
        MyBook::fills_in(&outcome.snapshot).expect("snapshot fills"),
        3
    );
    assert_eq!(journal.counts().expect("live counts"), (3, 3, 1));
    assert!(journal.health().healthy);

    // The row written during the outage is present in the replicated snapshot.
    let snapshot = read_only_connection(&outcome.snapshot);
    assert_eq!(counts_of(&snapshot, "orders"), 3);
    let rationales: i64 = snapshot
        .query_row(
            "SELECT COUNT(*) FROM orders WHERE rationale IS NOT NULL",
            [],
            |row| row.get(0),
        )
        .expect("rationale column readable");
    assert_eq!(rationales, 1, "the earned rationale replicated");
    assert_eq!(snapshot_integrity(&outcome.snapshot), "ok");
    assert_eq!(journal.load_orders().expect("live orders").len(), 3);

    // Bars archived after recovery are visible to the same book.
    assert_eq!(book.upsert_bars(SYMBOL, &[bar(0, 11.0)]).expect("bars"), 1);
    assert!(listing(&book_dir)
        .iter()
        .all(|name| !name.contains("tmp") && !name.starts_with(".lucina-write-probe")));
}

// ---------------------------------------------------------------------------
// 3. SQLite journal: WAL + FULL, atomic upserts, consistent snapshots
// ---------------------------------------------------------------------------

#[test]
fn prop_journal_is_wal_with_full_synchronous() {
    let sandbox = TempDir::new().expect("tempdir");
    let path = sandbox.path().join("deep/nested/lucina.db");
    let journal = Journal::open(&path).expect("a nested journal path is created");

    assert_eq!(journal.path(), path.as_path());
    assert_eq!(journal.journal_mode().expect("journal mode"), "wal");
    assert_eq!(journal.synchronous().expect("synchronous level"), 2);

    let health = journal.health();
    assert!(health.healthy, "{:?}", health.message);
    assert_eq!(health.journal_mode, "wal");
    assert_eq!(health.synchronous, 2);

    // WAL belongs to the file, so a second connection sees the same setting.
    let other = Journal::open(&path).expect("reopen while open");
    assert_eq!(other.journal_mode().expect("journal mode"), "wal");
    assert_eq!(other.synchronous().expect("synchronous level"), 2);

    // An acknowledged write is durable across a reopen, which is what FULL buys.
    journal
        .record_order(
            ExecutionMode::Paper,
            &order("o-durable", OrderState::Filled, 4.0),
        )
        .expect("order committed");
    drop(other);
    drop(journal);
    let reopened = Journal::open(&path).expect("journal reopens after the process exits");
    assert_eq!(reopened.journal_mode().expect("still wal"), "wal");
    assert_eq!(reopened.synchronous().expect("still full"), 2);
    let loaded = reopened.load_orders().expect("orders");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].status.order_id, "o-durable");
    assert_eq!(loaded[0].status.state, OrderState::Filled);
    assert!(reopened.health().healthy);

    // A damaged file must be detected: the integrity claim has teeth.
    let victim = sandbox.path().join("victim.db");
    fs::copy(&path, &victim).expect("copy for the corruption control");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .open(&victim)
        .expect("victim opens");
    file.write_all(b"!!!!!!!!").expect("overwrite the header");
    drop(file);
    let integrity = match Connection::open(&victim) {
        Ok(connection) => connection
            .query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0))
            .unwrap_or_else(|error| error.to_string()),
        Err(error) => error.to_string(),
    };
    assert_ne!(
        integrity, "ok",
        "corrupting a copy must not read as healthy"
    );
    assert!(
        Journal::open(&path)
            .expect("the live journal is untouched")
            .health()
            .healthy,
        "the corruption control must not touch the real journal"
    );
}

#[test]
fn prop_journal_upserts_are_atomic_and_never_duplicate() {
    let sandbox = TempDir::new().expect("tempdir");
    let path = sandbox.path().join("lucina.db");
    let journal = Journal::open(&path).expect("journal opens");

    // Orders: one row per order_id, the latest status wins, rationales are sticky.
    journal
        .record_order_with_rationale(
            ExecutionMode::Paper,
            &order("o-1", OrderState::Pending, 0.0),
            Some("first rationale"),
        )
        .expect("insert");
    journal
        .record_order(
            ExecutionMode::Paper,
            &order("o-1", OrderState::PartiallyFilled, 2.0),
        )
        .expect("refresh without a rationale");
    let orders = journal.load_orders().expect("orders");
    assert_eq!(orders.len(), 1, "an order id occupies exactly one row");
    assert_eq!(orders[0].status.state, OrderState::PartiallyFilled);
    assert_eq!(
        orders[0].rationale.as_deref(),
        Some("first rationale"),
        "a status refresh must not blank an earned rationale"
    );
    journal
        .record_order_with_rationale(
            ExecutionMode::Paper,
            &order("o-1", OrderState::Filled, 4.0),
            Some("second rationale"),
        )
        .expect("refresh with a new rationale");
    let orders = journal.load_orders().expect("orders");
    assert_eq!(orders.len(), 1);
    assert_eq!(orders[0].status.state, OrderState::Filled);
    assert_eq!(orders[0].status.filled_quantity, 4.0);
    assert_eq!(orders[0].rationale.as_deref(), Some("second rationale"));
    journal
        .record_order(ExecutionMode::Paper, &order("o-1", OrderState::Filled, 4.0))
        .expect("no-op refresh");
    assert_eq!(
        journal.load_orders().expect("orders").len(),
        1,
        "idempotent replay"
    );
    assert_eq!(journal.health().orders, 1);

    // Fills: keyed by fill_id.
    journal
        .record_fill(ExecutionMode::Paper, &fill("f-1", "o-1"))
        .expect("fill insert");
    journal
        .record_fill(ExecutionMode::Paper, &fill("f-1", "o-1"))
        .expect("fill replay");
    let mut second = fill("f-2", "o-1");
    second.quantity = 7.0;
    journal
        .record_fill(ExecutionMode::Live, &second)
        .expect("second fill insert");
    assert_eq!(journal.load_fills().expect("fills").len(), 2);
    assert_eq!(journal.fee_totals().expect("fees"), (1.0, 0.2));
    assert_eq!(
        journal
            .load_fills_for_mode(ExecutionMode::Live)
            .expect("live fills")
            .len(),
        1
    );

    // Positions: keyed by symbol, replaced in place.
    for quantity in [1.0, 2.5, 0.0] {
        journal
            .upsert_position(&position(SYMBOL, quantity), stamp(quantity as i64 + 10))
            .expect("position upsert");
    }
    let positions = journal.load_positions().expect("positions");
    assert_eq!(positions.len(), 1, "a symbol has exactly one position row");
    assert_eq!(positions[0].quantity, 0.0);
    assert!(!positions[0].is_open());

    // Daily logbook: keyed by (day, mode).
    journal
        .record_daily_log(&logbook(499.0), stamp(20))
        .expect("day logged");
    journal
        .record_daily_log(&logbook(503.0), stamp(21))
        .expect("same day rewritten");
    let mut other_mode = logbook(100.0);
    other_mode.mode = ExecutionMode::Backtest;
    journal
        .record_daily_log(&other_mode, stamp(22))
        .expect("other mode logged");
    let rows = journal.load_daily_log().expect("logbook");
    assert_eq!(rows.len(), 2, "(day, mode) is the key");
    let paper = rows
        .iter()
        .find(|entry| entry.mode == ExecutionMode::Paper)
        .expect("paper row");
    assert_eq!(paper.ending_capital, 503.0);
    assert_eq!(journal.health().daily_logbook, 2);

    // Observations and rejections accumulate with distinct ids.
    for index in 0..3 {
        journal
            .record_observation(&observation(index))
            .expect("observation");
        journal
            .record_rejected_candidate(
                &rejection(index),
                &[RejectionReason::new(
                    RejectionCode::LiquidityBelowMinimum,
                    "below the minimum notional",
                )],
            )
            .expect("rejection");
    }
    assert_eq!(
        journal.load_observations(99).expect("observations").len(),
        3
    );
    assert_eq!(
        journal
            .load_rejected_candidates(99)
            .expect("rejections")
            .len(),
        3
    );

    // health() counts agree with the loaders.
    let health = journal.health();
    assert!(health.healthy, "{:?}", health.message);
    assert_eq!((health.orders, health.fills, health.positions), (1, 2, 1));
    assert_eq!((health.observations, health.rejected_candidates), (3, 3));
    assert_eq!(health.reconciliations, 0);
    assert_eq!(journal.counts().expect("counts"), (1, 2, 3));

    // And they survive a checkpoint plus a reopen.
    journal.checkpoint().expect("checkpoint");
    drop(journal);
    let reopened = Journal::open(&path).expect("reopen");
    assert_eq!(reopened.counts().expect("counts after reopen"), (1, 2, 3));
    assert_eq!(
        reopened.load_orders().expect("orders")[0].mode,
        ExecutionMode::Paper
    );
    assert_eq!(
        reopened.load_rejected_candidates(99).expect("rejections")[0].reasons[0].code,
        RejectionCode::LiquidityBelowMinimum
    );
    assert!(reopened.health().healthy);
    assert_eq!(reopened.journal_mode().expect("wal persists"), "wal");
}

#[test]
fn prop_journal_stays_consistent_under_concurrent_writers() {
    let sandbox = TempDir::new().expect("tempdir");
    let path = sandbox.path().join("lucina.db");
    let journal =
        Journal::open(&path).expect("journal created first, so threads only contend on writes");

    const WRITERS: usize = 4;
    const PER_WRITER: usize = 25;
    let handles: Vec<_> = (0..WRITERS)
        .map(|writer| {
            let path = path.clone();
            thread::spawn(move || {
                let store = Journal::open(&path).expect("a second writer opens the same file");
                for index in 0..PER_WRITER {
                    store
                        .record_order(
                            ExecutionMode::Paper,
                            &order(
                                &format!("w{writer}-o{index}"),
                                OrderState::PartiallyFilled,
                                1.0,
                            ),
                        )
                        .expect("concurrent order commit");
                    store
                        .record_fill(
                            ExecutionMode::Paper,
                            &fill(&format!("w{writer}-f{index}"), "o-0"),
                        )
                        .expect("concurrent fill commit");
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().expect("writer thread finished without error");
    }

    let total = (WRITERS * PER_WRITER) as u64;
    let (orders, fills, _) = journal.counts().expect("counts after contention");
    assert_eq!(orders, total, "no order was lost to a busy lock");
    assert_eq!(fills, total, "no fill was lost to a busy lock");
    let health = journal.health();
    assert!(
        health.healthy,
        "concurrent writers corrupted nothing: {:?}",
        health.message
    );
    assert_eq!(health.orders, total);
    let ids: BTreeSet<String> = journal
        .load_orders()
        .expect("orders")
        .into_iter()
        .map(|entry| entry.status.order_id)
        .collect();
    assert_eq!(
        ids.len(),
        total as usize,
        "each order id appears exactly once"
    );
    assert_eq!(
        journal
            .load_orders_for_symbol(SYMBOL)
            .expect("orders by symbol")
            .len(),
        total as usize
    );
    drop(journal);
    let reopened = Journal::open(&path).expect("reopen");
    assert_eq!(reopened.counts().expect("counts after reopen").0, total);
    assert_eq!(reopened.journal_mode().expect("still wal"), "wal");
    assert!(reopened.health().healthy);
}

#[test]
fn prop_snapshot_backup_is_consistent_and_detached_from_the_live_journal() {
    let sandbox = TempDir::new().expect("tempdir");
    let journal_path = sandbox.path().join("lucina.db");
    let journal = populated_journal(&journal_path);
    journal.checkpoint().expect("checkpoint");

    // The same primitive MyBook replication uses for its audit copy.
    let snapshot = sandbox.path().join("backups/journal-snap.db");
    fs::create_dir_all(snapshot.parent().expect("backups dir")).expect("backups dir");
    {
        let source = read_only_connection(&journal_path);
        let mut target = Connection::open(&snapshot).expect("snapshot opens");
        rusqlite::backup::Backup::new(&source, &mut target)
            .expect("backup starts")
            .run_to_completion(256, std::time::Duration::ZERO, None)
            .expect("backup completes");
    }

    let bytes = fs::read(&snapshot).expect("snapshot readable");
    assert_eq!(
        &bytes[..16],
        b"SQLite format 3\0",
        "a snapshot is a real sqlite file"
    );
    assert_eq!(snapshot_integrity(&snapshot), "ok");
    let copy = read_only_connection(&snapshot);
    let live = read_only_connection(&journal_path);
    for table in [
        "orders",
        "fills",
        "positions",
        "observations",
        "rejected_candidates",
        "daily_logbook",
        "reconciliations",
    ] {
        assert_eq!(
            counts_of(&live, table),
            counts_of(&copy, table),
            "{table} disagrees between the live journal and its snapshot"
        );
        assert!(
            counts_of(&copy, table) > 0,
            "{table} is missing from the snapshot"
        );
    }
    assert_eq!(MyBook::fills_in(&snapshot).expect("fills counted"), 3);
    drop(copy);

    // The snapshot is frozen: later live writes must not reach it.
    journal
        .record_order(
            ExecutionMode::Live,
            &order("o-after", OrderState::Pending, 0.0),
        )
        .expect("live write after the backup");
    journal
        .record_fill(ExecutionMode::Live, &fill("f-after", "o-after"))
        .expect("live fill after the backup");
    let still = read_only_connection(&snapshot);
    assert_eq!(
        counts_of(&still, "orders"),
        2,
        "the snapshot must not drift"
    );
    assert_eq!(counts_of(&still, "fills"), 3);
    assert_eq!(snapshot_integrity(&snapshot), "ok");
    assert_eq!(journal.counts().expect("live counts"), (3, 4, 1));
    drop(still);

    // Replicating through MyBook produces the same kind of consistent copy.
    let book = MyBook::new(sandbox.path().join("mybook"));
    fs::create_dir_all(book.root()).expect("mounted book root");
    let outcome = book
        .replicate_journal_snapshot(&journal_path)
        .expect("replication");
    let replicated = read_only_connection(&outcome.snapshot);
    assert_eq!(counts_of(&replicated, "orders"), 3);
    assert_eq!(counts_of(&replicated, "fills"), 4);
    assert_eq!(counts_of(&replicated, "daily_logbook"), 1);
    assert_eq!(snapshot_integrity(&outcome.snapshot), "ok");
    let journaled: usize = [
        "orders",
        "fills",
        "positions",
        "observations",
        "rejected_candidates",
        "daily_logbook",
        "reconciliations",
    ]
    .iter()
    .map(|table| counts_of(&replicated, table).max(0) as usize)
    .sum();
    assert_eq!(
        outcome.exported_rows, journaled,
        "every journaled row is exported exactly once"
    );
    assert!(
        journal.health().healthy,
        "reading the live journal never damaged it"
    );
}

#[test]
fn prop_replication_exports_every_journal_row_and_is_repeatable() {
    let sandbox = TempDir::new().expect("tempdir");
    let journal_path = sandbox.path().join("lucina.db");
    let journal = populated_journal(&journal_path);
    let book = MyBook::new(sandbox.path().join("mybook"));
    fs::create_dir_all(book.root()).expect("root");

    let outcome = book
        .replicate_journal_snapshot(&journal_path)
        .expect("replication");
    assert!(outcome.snapshot.starts_with(book.backups_dir()));
    assert!(outcome.trades_export.starts_with(book.trades_dir()));
    assert!(outcome.experience_export.starts_with(book.experience_dir()));

    let mut kinds = BTreeSet::new();
    let mut lines = 0usize;
    for export in [&outcome.trades_export, &outcome.experience_export] {
        let text = fs::read_to_string(export).expect("export readable");
        for line in text.lines() {
            let value: serde_json::Value = serde_json::from_str(line).expect("jsonl line");
            kinds.insert(
                value["kind"]
                    .as_str()
                    .expect("every exported row is tagged")
                    .to_string(),
            );
            assert!(
                value.get("mode").is_some() || value.get("symbol").is_some(),
                "row without any audit identity: {line}"
            );
            lines += 1;
        }
    }
    assert_eq!(lines, outcome.exported_rows);
    assert_eq!(
        kinds,
        BTreeSet::from_iter(
            [
                "orders",
                "fills",
                "positions",
                "observations",
                "rejected_candidates",
                "daily_logbook",
                "reconciliations",
            ]
            .map(str::to_string),
        ),
        "the audit trail exports every table"
    );
    let trades = fs::read_to_string(&outcome.trades_export).expect("trades export");
    assert!(trades.contains("\"order_id\":\"o-0\""), "{trades}");
    assert!(fs::read_to_string(&outcome.experience_export)
        .expect("experience export")
        .contains("prop storage durability"));

    // A second run succeeds, and the journal is still fully usable.
    let again = book
        .replicate_journal_snapshot(&journal_path)
        .expect("replication is repeatable");
    assert_eq!(again.exported_rows, outcome.exported_rows);
    assert_eq!(
        MyBook::fills_in(&again.snapshot).expect("snapshot fills"),
        3
    );
    journal
        .record_daily_log(&logbook(497.0), stamp(30))
        .expect("the live journal keeps accepting commits");
    assert!(journal.health().healthy);

    // A journal file that does not exist is refused, never created as a side effect.
    let missing = sandbox.path().join("nowhere.db");
    let error = book
        .replicate_journal_snapshot(&missing)
        .expect_err("nothing to replicate");
    assert!(
        matches!(error, MyBookError::Unavailable(_)),
        "reported {error}"
    );
    assert!(!missing.exists(), "a missing journal is not created");
    let archived = listing(book.root());
    assert!(
        archived.iter().all(|name| !name.contains("tmp")),
        "exports are written atomically: {archived:?}"
    );
    assert_eq!(
        book.stored_symbols()
            .expect("no bars required for replication")
            .len(),
        0
    );
}
