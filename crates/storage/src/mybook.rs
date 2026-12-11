//! MyBook persistent storage: historical market data in Parquet plus the audit
//! replication that keeps a second copy of every experiment.
//!
//! MyBook is the durable, offline copy. It is allowed to disappear — a notebook
//! gets unplugged — but when it does, callers must see `available = false` and
//! stop opening new risk. Nothing in this module can corrupt the local SQLite
//! journal: the journal is never opened for writing from here, only read.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{Array, Float64Array, RecordBatch, StringArray, TimestampMillisecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use chrono::{DateTime, NaiveDate, NaiveTime, SecondsFormat, Utc};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{WriterProperties, WriterVersion};
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use lucina_trading_core::Bar;

/// Root used when the owner has not overridden it.
pub const DEFAULT_MYBOOK_ROOT: &str = "/home/nez/mnt/mybook/lucina-trading";
/// Environment variable that replaces the default root.
pub const MYBOOK_ROOT_ENV: &str = "LUCINA_MYBOOK_ROOT";
/// Subdirectory holding per-symbol Parquet bar files.
pub const MARKET_DATA_SUBDIR: &str = "market-data/equities";
/// Subdirectory holding replicated journal snapshots.
pub const BACKUPS_SUBDIR: &str = "backups";
/// Subdirectory holding trade exports.
pub const TRADES_SUBDIR: &str = "trades";
/// Subdirectory holding experiment/observation exports.
pub const EXPERIENCE_SUBDIR: &str = "experience";

/// Errors surfaced by MyBook.
#[derive(Debug, Error)]
pub enum MyBookError {
    #[error("cannot access MyBook: {0}")]
    Io(#[from] std::io::Error),
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("MyBook is unavailable: {0}")]
    Unavailable(String),
    #[error("invalid instrument symbol '{0}'")]
    InvalidSymbol(String),
    #[error("invalid bar at index {index}: {reason}")]
    InvalidBar { index: usize, reason: String },
}

pub type Result<T> = std::result::Result<T, MyBookError>;

/// Result of the MyBook availability probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MyBookHealth {
    pub root: PathBuf,
    /// True only when the root exists, is a directory and accepts writes.
    pub available: bool,
    pub is_directory: bool,
    pub writable: bool,
    pub message: Option<String>,
}

impl MyBookHealth {
    fn unavailable(root: PathBuf, message: impl Into<String>) -> Self {
        Self {
            root,
            available: false,
            is_directory: false,
            writable: false,
            message: Some(message.into()),
        }
    }
}

/// Summary of a replication run, printed by the CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicationOutcome {
    pub snapshot: PathBuf,
    pub trades_export: PathBuf,
    pub experience_export: PathBuf,
    pub exported_rows: usize,
}

/// How a daily upsert changed the archive, keyed by the bars' UTC calendar date.
///
/// `added` counts dates that were not in the archive before, `updated` counts
/// dates an incoming bar replaced, and `collapsed` counts stored same-date
/// duplicate bars removed while reading the archive back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertReport {
    pub added: usize,
    pub updated: usize,
    pub collapsed: usize,
}

/// What collapsing same-date duplicates in an existing daily archive would do.
///
/// `sample` holds up to ten collapsed dates with every timestamp that was
/// stored for them, so an operator can see the defect before it is repaired.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairReport {
    pub bars_before: usize,
    pub bars_after: usize,
    pub dates_collapsed: usize,
    pub first_date: Option<NaiveDate>,
    pub last_date: Option<NaiveDate>,
    pub sample: Vec<(NaiveDate, Vec<DateTime<Utc>>)>,
}

/// Handle to one MyBook root directory.
#[derive(Debug, Clone)]
pub struct MyBook {
    root: PathBuf,
}

impl Default for MyBook {
    fn default() -> Self {
        Self::open_default()
    }
}

impl MyBook {
    /// Explicit root, as passed by `--mybook` on the command line.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Root from `$LUCINA_MYBOOK_ROOT`, falling back to the host default.
    pub fn open_default() -> Self {
        match std::env::var(MYBOOK_ROOT_ENV) {
            Ok(value) if !value.trim().is_empty() => Self::new(value),
            _ => Self::new(DEFAULT_MYBOOK_ROOT),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Probe the root without creating anything.
    ///
    /// A missing, disconnected or read-only MyBook is reported, never panicked
    /// on, and never repaired by silently falling back to a local path.
    pub fn check_health(&self) -> MyBookHealth {
        match std::fs::metadata(&self.root) {
            Err(error) => {
                return MyBookHealth::unavailable(self.root.clone(), format!("{error}"));
            }
            Ok(metadata) if !metadata.is_dir() => {
                return MyBookHealth::unavailable(
                    self.root.clone(),
                    "root exists but is not a directory",
                );
            }
            Ok(_) => {}
        }

        let probe = self
            .root
            .join(format!(".lucina-write-probe-{}", probe_token()));
        let writable = match write_probe(&probe) {
            Ok(()) => true,
            Err(error) => {
                let _ = std::fs::remove_file(&probe);
                let _ = error;
                false
            }
        };
        let _ = std::fs::remove_file(&probe);
        if !writable {
            return MyBookHealth::unavailable(
                self.root.clone(),
                "root is not writable (probe file could not be created and removed)",
            );
        }
        MyBookHealth {
            root: self.root.clone(),
            available: true,
            is_directory: true,
            writable: true,
            message: None,
        }
    }

    fn subdir(&self, subdir: &str) -> PathBuf {
        self.root.join(subdir)
    }

    pub fn market_data_dir(&self) -> PathBuf {
        self.subdir(MARKET_DATA_SUBDIR)
    }

    pub fn backups_dir(&self) -> PathBuf {
        self.subdir(BACKUPS_SUBDIR)
    }

    pub fn trades_dir(&self) -> PathBuf {
        self.subdir(TRADES_SUBDIR)
    }

    pub fn experience_dir(&self) -> PathBuf {
        self.subdir(EXPERIENCE_SUBDIR)
    }

    /// Path of the Parquet bar file for one symbol.
    pub fn bar_file(&self, symbol: &str) -> Result<PathBuf> {
        Ok(self
            .market_data_dir()
            .join(format!("{}.parquet", validate_symbol(symbol)?)))
    }

    /// Symbols that already have stored history.
    pub fn stored_symbols(&self) -> Result<Vec<String>> {
        let dir = self.market_data_dir();
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut symbols = Vec::new();
        for entry in entries {
            let path = entry?.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("parquet") {
                if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
                    symbols.push(stem.to_string());
                }
            }
        }
        symbols.sort();
        Ok(symbols)
    }

    /// Incrementally merge bars into the symbol's Parquet file.
    ///
    /// Existing rows are read back, deduplicated by `timestamp` (incoming bars
    /// win) and re-sorted ascending. The file is written to a temporary path in
    /// the same directory and renamed, so a crash mid-write leaves the previous
    /// history intact. Returns the number of bars stored after the merge.
    pub fn upsert_bars(&self, symbol: &str, bars: &[Bar]) -> Result<usize> {
        let symbol = validate_symbol(symbol)?;
        for (index, bar) in bars.iter().enumerate() {
            bar.validate()
                .map_err(|reason| MyBookError::InvalidBar { index, reason })?;
            if bar.symbol.trim() != symbol.trim() {
                return Err(MyBookError::InvalidBar {
                    index,
                    reason: format!("bar is for '{}' but writing to '{symbol}'", bar.symbol),
                });
            }
        }

        let path = self.bar_file(&symbol)?;
        let parent = path
            .parent()
            .ok_or_else(|| MyBookError::InvalidSymbol(symbol.clone()))?;
        std::fs::create_dir_all(parent)?;

        let mut merged: BTreeMap<i64, Bar> = BTreeMap::new();
        if path.exists() {
            for bar in self.read_parquet(&path)? {
                merged.insert(bar.timestamp.timestamp_millis(), bar);
            }
        }
        for bar in bars {
            merged.insert(bar.timestamp.timestamp_millis(), bar.clone());
        }

        let bars: Vec<Bar> = merged.into_values().collect();
        let count = bars.len();
        write_bars_parquet(&path, &bars)?;
        Ok(count)
    }

    /// Merge daily bars into the archive, keyed by the bar's UTC calendar date.
    ///
    /// [`MyBook::upsert_bars`] dedupes by exact timestamp, which lets two feeds
    /// of the same day (a CSV stamped 08:00 UTC and an exchange candle stamped
    /// 00:00 UTC) both survive. A daily archive holds one bar per calendar day
    /// instead: incoming bars replace stored bars of the same date, and
    /// same-date duplicates — within one batch or already in the archive —
    /// collapse to the bar stamped exactly 00:00:00 UTC, else the later
    /// timestamp. The kept bar keeps its own timestamp. The result is sorted
    /// ascending and written atomically, the way `upsert_bars` writes.
    pub fn upsert_daily_bars(&self, symbol: &str, bars: &[Bar]) -> Result<UpsertReport> {
        let symbol = validate_incoming_bars(symbol, bars)?;
        let path = self.bar_file(&symbol)?;
        let parent = path
            .parent()
            .ok_or_else(|| MyBookError::InvalidSymbol(symbol.clone()))?;
        std::fs::create_dir_all(parent)?;

        let stored = if path.exists() {
            self.read_parquet(&path)?
        } else {
            Vec::new()
        };
        // Reading the archive back also collapses any same-date duplicates the
        // old timestamp-only upsert left behind.
        let (stored_kept, collapsed) = collapse_by_date(&stored);

        let mut merged: BTreeMap<NaiveDate, Bar> = BTreeMap::new();
        for bar in stored_kept {
            merged.insert(bar.timestamp.date_naive(), bar);
        }

        let (incoming_kept, _) = collapse_by_date(bars);
        let mut added = 0usize;
        let mut updated = 0usize;
        for bar in incoming_kept {
            let date = bar.timestamp.date_naive();
            if merged.contains_key(&date) {
                updated += 1;
            } else {
                added += 1;
            }
            merged.insert(date, bar);
        }

        let mut result: Vec<Bar> = merged.into_values().collect();
        result.sort_by_key(|bar| bar.timestamp);
        write_bars_parquet(&path, &result)?;
        Ok(UpsertReport {
            added,
            updated,
            collapsed,
        })
    }

    /// Collapse same-date duplicates already stored in a daily archive.
    ///
    /// Applies the same rule as [`MyBook::upsert_daily_bars`] to what is on
    /// disk: one bar per UTC calendar day, keeping the midnight-stamped bar, else
    /// the later timestamp. With `dry_run` the archive is left untouched and only
    /// the report is returned; otherwise the collapsed archive is written
    /// atomically. The sample lists up to ten collapsed dates with every
    /// timestamp that was stored for them.
    pub fn repair_daily(&self, symbol: &str, dry_run: bool) -> Result<RepairReport> {
        let symbol = validate_symbol(symbol)?;
        let path = self.bar_file(&symbol)?;
        let stored = if path.exists() {
            self.read_parquet(&path)?
        } else {
            Vec::new()
        };

        let bars_before = stored.len();
        let first_date = stored.iter().map(|bar| bar.timestamp.date_naive()).min();
        let last_date = stored.iter().map(|bar| bar.timestamp.date_naive()).max();

        let mut kept: BTreeMap<NaiveDate, Bar> = BTreeMap::new();
        let mut stamps: BTreeMap<NaiveDate, Vec<DateTime<Utc>>> = BTreeMap::new();
        for bar in &stored {
            let date = bar.timestamp.date_naive();
            stamps.entry(date).or_default().push(bar.timestamp);
            match kept.get_mut(&date) {
                Some(current) => {
                    if daily_bar_wins(bar, current) {
                        *current = bar.clone();
                    }
                }
                None => {
                    kept.insert(date, bar.clone());
                }
            }
        }

        let bars_after = kept.len();
        let dates_collapsed = stamps.values().filter(|group| group.len() > 1).count();
        let sample: Vec<(NaiveDate, Vec<DateTime<Utc>>)> = stamps
            .iter()
            .filter(|(_, group)| group.len() > 1)
            .take(10)
            .map(|(date, group)| (*date, group.clone()))
            .collect();

        if !dry_run && dates_collapsed > 0 {
            let mut result: Vec<Bar> = kept.into_values().collect();
            result.sort_by_key(|bar| bar.timestamp);
            write_bars_parquet(&path, &result)?;
        }

        Ok(RepairReport {
            bars_before,
            bars_after,
            dates_collapsed,
            first_date,
            last_date,
            sample,
        })
    }

    /// Load stored bars, ascending by timestamp. Empty when nothing is stored.
    pub fn load_bars(&self, symbol: &str) -> Result<Vec<Bar>> {
        let path = self.bar_file(symbol)?;
        if !path.exists() {
            return Ok(Vec::new());
        }
        self.read_parquet(&path)
    }

    fn read_parquet(&self, path: &Path) -> Result<Vec<Bar>> {
        let file = File::open(path)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let reader = builder.build()?;
        let mut bars = Vec::new();
        for batch in reader {
            bars.extend(bars_from_batch(&batch?));
        }
        bars.sort_by_key(|bar| bar.timestamp);
        Ok(bars)
    }

    /// How many bars are stored for one symbol, without materialising them.
    pub fn bar_count(&self, symbol: &str) -> Result<usize> {
        let path = self.bar_file(symbol)?;
        if !path.exists() {
            return Ok(0);
        }
        let file = File::open(&path)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        Ok(builder.metadata().file_metadata().num_rows().max(0) as usize)
    }

    /// Copy a consistent SQLite snapshot plus JSONL trade and experience exports
    /// onto MyBook.
    ///
    /// The live journal is opened read-only; every export is produced from the
    /// snapshot copy, so replication cannot block or damage the running journal.
    pub fn replicate_journal_snapshot(&self, journal_db_path: &Path) -> Result<ReplicationOutcome> {
        let health = self.check_health();
        if !health.available {
            return Err(MyBookError::Unavailable(
                health.message.unwrap_or_else(|| "probe failed".to_string()),
            ));
        }
        if !journal_db_path.exists() {
            return Err(MyBookError::Unavailable(format!(
                "journal '{}' does not exist",
                journal_db_path.display()
            )));
        }
        for dir in [self.backups_dir(), self.trades_dir(), self.experience_dir()] {
            std::fs::create_dir_all(dir)?;
        }

        let stamp = Utc::now()
            .to_rfc3339_opts(SecondsFormat::Secs, true)
            .replace(['-', ':'], "");
        let snapshot = self.backups_dir().join(format!("journal-{stamp}.db"));

        {
            let source = Connection::open_with_flags(
                journal_db_path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            let mut target = Connection::open(&snapshot)?;
            let backup = rusqlite::backup::Backup::new(&source, &mut target)?;
            backup.run_to_completion(256, std::time::Duration::ZERO, None)?;
        }

        let mut exported_rows = 0usize;
        let snapshot_for_read = Connection::open_with_flags(
            &snapshot,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let trades = select_json(
            &snapshot_for_read,
            "SELECT * FROM orders ORDER BY created_at, order_id",
        )?;
        let fills = select_json(
            &snapshot_for_read,
            "SELECT * FROM fills ORDER BY traded_at, fill_id",
        )?;
        let positions = select_json(
            &snapshot_for_read,
            "SELECT * FROM positions ORDER BY symbol",
        )?;
        let observations = select_json(
            &snapshot_for_read,
            "SELECT * FROM observations ORDER BY observed_at, id",
        )?;
        let rejections = select_json(
            &snapshot_for_read,
            "SELECT * FROM rejected_candidates ORDER BY created_at, id",
        )?;
        let logbook = select_json(
            &snapshot_for_read,
            "SELECT * FROM daily_logbook ORDER BY day, mode",
        )?;
        let reconciliations = select_json(
            &snapshot_for_read,
            "SELECT * FROM reconciliations ORDER BY run_at, id",
        )?;
        drop(snapshot_for_read);

        let trades_export = self.trades_dir().join(format!("trades-{stamp}.jsonl"));
        exported_rows += write_jsonl(
            &trades_export,
            &[
                ("orders", trades),
                ("fills", fills),
                ("positions", positions),
            ],
        )?;

        let experience_export = self
            .experience_dir()
            .join(format!("experience-{stamp}.jsonl"));
        exported_rows += write_jsonl(
            &experience_export,
            &[
                ("observations", observations),
                ("rejected_candidates", rejections),
                ("daily_logbook", logbook),
                ("reconciliations", reconciliations),
            ],
        )?;

        Ok(ReplicationOutcome {
            snapshot,
            trades_export,
            experience_export,
            exported_rows,
        })
    }

    /// Number of fills replicated, for reporting alongside an outcome.
    pub fn fills_in(snapshot: &Path) -> Result<usize> {
        let connection = Connection::open_with_flags(
            snapshot,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let count: i64 =
            connection.query_row("SELECT COUNT(*) FROM fills", [], |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }
}

fn write_probe(path: &Path) -> std::io::Result<()> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    file.write_all(b"lucina-trading write probe")?;
    file.flush()?;
    file.sync_all()?;
    drop(file);
    std::fs::remove_file(path)
}

/// Probe name that cannot collide between concurrent processes.
fn probe_token() -> String {
    let nanos = Utc::now().timestamp_nanos_opt().unwrap_or(0);
    format!("{}-{}", std::process::id(), nanos)
}

/// Symbols become file names, so keep them to a conservative character set.
fn validate_symbol(symbol: &str) -> Result<String> {
    let trimmed = symbol.trim();
    let safe = !trimmed.is_empty()
        && trimmed.len() <= 64
        && trimmed
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
        // A leading dot would let "." or ".." climb out of the data directory.
        && trimmed
            .chars()
            .next()
            .is_some_and(|first| first.is_ascii_alphanumeric());
    if !safe {
        return Err(MyBookError::InvalidSymbol(symbol.to_string()));
    }
    Ok(trimmed.to_string())
}

/// Validate a batch of incoming bars against the symbol they are written under,
/// the way `upsert_bars` does, and return the trimmed symbol.
fn validate_incoming_bars(symbol: &str, bars: &[Bar]) -> Result<String> {
    let symbol = validate_symbol(symbol)?;
    for (index, bar) in bars.iter().enumerate() {
        bar.validate()
            .map_err(|reason| MyBookError::InvalidBar { index, reason })?;
        if bar.symbol.trim() != symbol.trim() {
            return Err(MyBookError::InvalidBar {
                index,
                reason: format!("bar is for '{}' but writing to '{symbol}'", bar.symbol),
            });
        }
    }
    Ok(symbol)
}

/// True when a daily bar is stamped exactly at UTC midnight (00:00:00.000).
fn is_utc_midnight(moment: DateTime<Utc>) -> bool {
    moment.time() == NaiveTime::MIN
}

/// True when `candidate` should replace `current` for the same UTC date: the
/// midnight-stamped bar wins, otherwise the later timestamp wins.
fn daily_bar_wins(candidate: &Bar, current: &Bar) -> bool {
    let candidate_midnight = is_utc_midnight(candidate.timestamp);
    let current_midnight = is_utc_midnight(current.timestamp);
    if candidate_midnight != current_midnight {
        candidate_midnight
    } else {
        candidate.timestamp > current.timestamp
    }
}

/// Collapse bars by UTC calendar date, keeping the bar the daily rule prefers.
/// Returns the kept bars in ascending timestamp order and how many were dropped.
fn collapse_by_date(bars: &[Bar]) -> (Vec<Bar>, usize) {
    let mut kept: BTreeMap<NaiveDate, Bar> = BTreeMap::new();
    let mut dropped = 0usize;
    for bar in bars {
        let date = bar.timestamp.date_naive();
        match kept.get_mut(&date) {
            Some(current) => {
                if daily_bar_wins(bar, current) {
                    *current = bar.clone();
                }
                dropped += 1;
            }
            None => {
                kept.insert(date, bar.clone());
            }
        }
    }
    let mut result: Vec<Bar> = kept.into_values().collect();
    result.sort_by_key(|bar| bar.timestamp);
    (result, dropped)
}

fn bar_schema() -> Schema {
    Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            false,
        ),
        Field::new("open", DataType::Float64, false),
        Field::new("high", DataType::Float64, false),
        Field::new("low", DataType::Float64, false),
        Field::new("close", DataType::Float64, false),
        Field::new("volume", DataType::Float64, false),
        Field::new("currency", DataType::Utf8, true),
    ])
}

fn zstd_writer_properties() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_max_row_group_row_count(Some(100_000))
        .build()
}

fn batch_from_bars(bars: &[Bar]) -> Result<RecordBatch> {
    let schema = Arc::new(bar_schema());
    let symbols: Vec<&str> = bars.iter().map(|bar| bar.symbol.as_str()).collect();
    let timestamps: Vec<i64> = bars
        .iter()
        .map(|bar| bar.timestamp.timestamp_millis())
        .collect();
    let currency: Vec<Option<&str>> = bars.iter().map(|bar| bar.currency.as_deref()).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(symbols)),
            Arc::new(TimestampMillisecondArray::from(timestamps).with_timezone("UTC")),
            Arc::new(Float64Array::from(
                bars.iter().map(|bar| bar.open).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                bars.iter().map(|bar| bar.high).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                bars.iter().map(|bar| bar.low).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                bars.iter().map(|bar| bar.close).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                bars.iter().map(|bar| bar.volume).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(currency)),
        ],
    )?;
    Ok(batch)
}

fn bars_from_batch(batch: &RecordBatch) -> Vec<Bar> {
    let symbols = batch
        .column_by_name("symbol")
        .and_then(|column| column.as_any().downcast_ref::<StringArray>());
    let timestamps = batch
        .column_by_name("timestamp")
        .and_then(|column| column.as_any().downcast_ref::<TimestampMillisecondArray>());
    let price = |name: &str| -> Option<&Float64Array> {
        batch
            .column_by_name(name)
            .and_then(|column| column.as_any().downcast_ref::<Float64Array>())
    };
    let currencies = batch
        .column_by_name("currency")
        .and_then(|column| column.as_any().downcast_ref::<StringArray>());
    let (symbols, timestamps, currencies) = match (symbols, timestamps, currencies) {
        (Some(symbols), Some(timestamps), Some(currencies)) => (symbols, timestamps, currencies),
        _ => return Vec::new(),
    };
    let (Some(open), Some(high), Some(low), Some(close), Some(volume)) = (
        price("open"),
        price("high"),
        price("low"),
        price("close"),
        price("volume"),
    ) else {
        return Vec::new();
    };

    let mut bars = Vec::with_capacity(batch.num_rows());
    for index in 0..batch.num_rows() {
        if timestamps.is_null(index) {
            continue;
        }
        let Some(timestamp) = DateTime::from_timestamp_millis(timestamps.value(index)) else {
            continue;
        };
        bars.push(Bar {
            symbol: symbols.value(index).to_string(),
            timestamp,
            open: open.value(index),
            high: high.value(index),
            low: low.value(index),
            close: close.value(index),
            volume: volume.value(index),
            currency: if currencies.is_null(index) {
                None
            } else {
                Some(currencies.value(index).to_string())
            },
        });
    }
    bars
}

/// Write bars to `path` atomically with Zstd-compressed Parquet.
fn write_bars_parquet(path: &Path, bars: &[Bar]) -> Result<()> {
    let batch = batch_from_bars(bars)?;
    let parent = path
        .parent()
        .ok_or_else(|| MyBookError::InvalidSymbol(path.display().to_string()))?;
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer =
            ArrowWriter::try_new(&mut temp, batch.schema(), Some(zstd_writer_properties()))?;
        writer.write(&batch)?;
        writer.close()?;
    }
    temp.flush()?;
    temp.as_file_mut().sync_all()?;
    temp.persist(path)
        .map_err(|error| MyBookError::Io(error.error))?;
    Ok(())
}

/// Write labelled groups of rows as one JSON object per line.
fn write_jsonl(
    path: &Path,
    groups: &[(&str, Vec<serde_json::Map<String, serde_json::Value>>)],
) -> Result<usize> {
    let parent = path
        .parent()
        .ok_or_else(|| MyBookError::InvalidSymbol(path.display().to_string()))?;
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    let mut rows = 0usize;
    for (kind, records) in groups {
        for record in records {
            let mut envelope = serde_json::Map::new();
            envelope.insert(
                "kind".to_string(),
                serde_json::Value::String((*kind).to_string()),
            );
            for (key, value) in record {
                envelope.insert(key.clone(), value.clone());
            }
            writeln!(temp, "{}", serde_json::Value::Object(envelope))?;
            rows += 1;
        }
    }
    temp.flush()?;
    temp.as_file_mut().sync_all()?;
    temp.persist(path)
        .map_err(|error| MyBookError::Io(error.error))?;
    Ok(rows)
}

fn select_json(
    connection: &Connection,
    sql: &str,
) -> Result<Vec<serde_json::Map<String, serde_json::Value>>> {
    let mut statement = connection.prepare(sql)?;
    let names: Vec<String> = statement
        .column_names()
        .map(|name| name.to_string())
        .collect();
    let mut rows = statement.query([])?;
    let mut output = Vec::new();
    while let Some(row) = rows.next()? {
        let mut record = serde_json::Map::new();
        for (index, name) in names.iter().enumerate() {
            let value: rusqlite::types::Value = row.get(index)?;
            record.insert(name.clone(), json_value(value));
        }
        output.push(record);
    }
    Ok(output)
}

fn json_value(value: rusqlite::types::Value) -> serde_json::Value {
    use rusqlite::types::Value as SqlValue;
    match value {
        SqlValue::Null => serde_json::Value::Null,
        SqlValue::Integer(number) => serde_json::json!(number),
        SqlValue::Real(number) => serde_json::json!(number),
        SqlValue::Text(text) => serde_json::json!(text),
        SqlValue::Blob(bytes) => serde_json::json!(format!("<blob {} bytes>", bytes.len())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Datelike, TimeZone};
    use lucina_trading_core::{
        CapitalPolicy, DailyLogEntry, ExecutionMode, Fill, MarketContext, MarketObservation,
        OrderRequest, PortfolioState, RejectionCode, RiskEngine, Side, TimeValidity,
    };

    fn ts(day: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, day, 9, 0, 0).unwrap()
    }

    fn bar(symbol: &str, day: u32, close: f64) -> Bar {
        Bar::new(
            symbol,
            ts(day),
            close - 0.1,
            close + 0.5,
            close - 0.5,
            close,
            10_000.0 + f64::from(day),
            Some("EUR"),
        )
    }

    fn root() -> tempfile::TempDir {
        tempfile::tempdir().expect("tempdir")
    }

    #[test]
    fn missing_root_is_reported_unavailable_without_touching_anything() {
        let temp = root();
        let book = MyBook::new(temp.path().join("not-mounted"));
        let health = book.check_health();
        assert!(!health.available);
        assert!(!health.writable);
        assert!(health.message.is_some());
        assert!(
            !temp.path().join("not-mounted").exists(),
            "a health probe must not create the root"
        );
    }

    #[test]
    fn root_that_is_a_file_is_unavailable() {
        let temp = root();
        let path = temp.path().join("stale");
        std::fs::write(&path, b"not a directory").unwrap();
        let health = MyBook::new(&path).check_health();
        assert!(!health.available);
        assert!(health.message.unwrap().contains("not a directory"));
    }

    #[test]
    fn writable_root_is_healthy_and_leaves_no_probe_files() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let health = book.check_health();
        assert!(health.available, "{:?}", health.message);
        assert!(health.is_directory && health.writable);
        assert_eq!(book.root(), temp.path());
        let leftovers: Vec<_> = std::fs::read_dir(temp.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".lucina-write-probe")
            })
            .collect();
        assert!(leftovers.is_empty(), "probe files leaked: {leftovers:?}");
    }

    #[test]
    fn default_root_follows_the_environment_override() {
        // The host default points at a mount that may be absent; the override is
        // what makes tests and other machines deterministic.
        assert_eq!(DEFAULT_MYBOOK_ROOT, "/home/nez/mnt/mybook/lucina-trading");
        std::env::set_var(MYBOOK_ROOT_ENV, "/definitely/not/mounted/lucina");
        let book = MyBook::open_default();
        std::env::remove_var(MYBOOK_ROOT_ENV);
        assert_eq!(book.root(), Path::new("/definitely/not/mounted/lucina"));
        assert!(!book.check_health().available);
    }

    #[test]
    fn bars_round_trip_through_zstd_parquet() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let bars = vec![bar("VWCEd_EQ", 2, 11.4), bar("VWCEd_EQ", 5, 12.1)];
        assert_eq!(book.upsert_bars("VWCEd_EQ", &bars).unwrap(), 2);

        let path = temp
            .path()
            .join(MARKET_DATA_SUBDIR)
            .join("VWCEd_EQ.parquet");
        assert_eq!(book.bar_file("VWCEd_EQ").unwrap(), path);
        assert!(
            path.exists(),
            "layout must be market-data/equities/SYM.parquet"
        );
        assert_eq!(&std::fs::read(&path).unwrap()[..4], b"PAR1");

        let file = File::open(&path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let codec = builder
            .metadata()
            .column_chunk(0, 0)
            .expect("first column chunk")
            .compression();
        assert!(
            format!("{codec:?}").contains("ZSTD"),
            "history must be Zstd compressed, got {codec:?}"
        );

        let loaded = book.load_bars("VWCEd_EQ").unwrap();
        assert_eq!(loaded, bars);
        assert_eq!(loaded[0].currency.as_deref(), Some("EUR"));
        assert_eq!(book.bar_count("VWCEd_EQ").unwrap(), 2);
    }

    #[test]
    fn optional_currency_survives_the_round_trip() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let mut plain = bar("SAPd_EQ", 3, 200.0);
        plain.currency = None;
        book.upsert_bars("SAPd_EQ", &[plain.clone(), bar("SAPd_EQ", 4, 201.0)])
            .unwrap();
        let loaded = book.load_bars("SAPd_EQ").unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0], plain);
        assert_eq!(loaded[0].currency, None);
        assert_eq!(loaded[1].currency.as_deref(), Some("EUR"));
    }

    #[test]
    fn upsert_is_incremental_and_deduplicates_by_timestamp() {
        let temp = root();
        let book = MyBook::new(temp.path());
        book.upsert_bars(
            "ASMLa_EQ",
            &[bar("ASMLa_EQ", 1, 700.0), bar("ASMLa_EQ", 2, 710.0)],
        )
        .unwrap();

        // Re-ingest day 2 with a corrected close, and add day 3.
        book.upsert_bars(
            "ASMLa_EQ",
            &[bar("ASMLa_EQ", 2, 715.0), bar("ASMLa_EQ", 3, 720.0)],
        )
        .unwrap();

        let loaded = book.load_bars("ASMLa_EQ").unwrap();
        assert_eq!(
            loaded.len(),
            3,
            "overlapping timestamps merge, they do not duplicate"
        );
        assert_eq!(loaded[1].close, 715.0, "incoming bars win");
        assert_eq!(loaded[0].timestamp, ts(1));
        assert_eq!(loaded[2].timestamp, ts(3));
        assert_eq!(book.bar_count("ASMLa_EQ").unwrap(), 3);
    }

    #[test]
    fn ingested_bars_are_kept_sorted_ascending() {
        let temp = root();
        let book = MyBook::new(temp.path());
        book.upsert_bars(
            "VWCEd_EQ",
            &[
                bar("VWCEd_EQ", 9, 12.0),
                bar("VWCEd_EQ", 2, 11.0),
                bar("VWCEd_EQ", 5, 11.5),
            ],
        )
        .unwrap();
        let loaded = book.load_bars("VWCEd_EQ").unwrap();
        let days: Vec<u32> = loaded.iter().map(|bar| bar.timestamp.day()).collect();
        assert_eq!(days, vec![2, 5, 9]);
    }

    #[test]
    fn atomic_write_leaves_no_temporary_files() {
        let temp = root();
        let book = MyBook::new(temp.path());
        book.upsert_bars("VWCEd_EQ", &[bar("VWCEd_EQ", 1, 11.0)])
            .unwrap();
        book.upsert_bars("VWCEd_EQ", &[bar("VWCEd_EQ", 2, 11.5)])
            .unwrap();
        let entries: Vec<String> = std::fs::read_dir(book.market_data_dir())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            entries,
            vec!["VWCEd_EQ.parquet".to_string()],
            "got {entries:?}"
        );
        assert_eq!(book.stored_symbols().unwrap(), vec!["VWCEd_EQ".to_string()]);
    }

    #[test]
    fn invalid_bars_are_rejected_with_their_index() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let broken = Bar::new(
            "VWCEd_EQ",
            ts(1),
            10.0,
            9.0,
            11.0,
            10.0,
            100.0,
            None::<String>,
        );
        let error = book
            .upsert_bars("VWCEd_EQ", &[bar("VWCEd_EQ", 1, 11.0), broken])
            .expect_err("high below low must be refused");
        assert!(matches!(error, MyBookError::InvalidBar { index: 1, .. }));
        assert!(
            !book.market_data_dir().exists(),
            "nothing may be written on rejection"
        );
    }

    #[test]
    fn bars_written_under_another_symbol_are_refused() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let error = book
            .upsert_bars("VWCEd_EQ", &[bar("SAPd_EQ", 1, 200.0)])
            .expect_err("symbol mismatch must be refused");
        assert!(matches!(error, MyBookError::InvalidBar { index: 0, .. }));
    }

    #[test]
    fn symbols_cannot_escape_the_storage_directory() {
        let temp = root();
        let book = MyBook::new(temp.path());
        for hostile in [
            "../escape",
            "a/b",
            "..",
            "",
            "with space",
            ".hidden",
            &"x".repeat(65),
        ] {
            let error = book
                .upsert_bars(hostile, &[bar(hostile, 1, 10.0)])
                .expect_err("path traversal must be refused");
            assert!(matches!(error, MyBookError::InvalidSymbol(_)), "{hostile}");
            assert!(book.load_bars(hostile).is_err() || hostile.is_empty());
        }
        assert!(!temp.path().join("escape.parquet").exists());
        // Legitimate European tickers keep working.
        assert!(book
            .upsert_bars("Novo-B_EQ", &[bar("Novo-B_EQ", 1, 300.0)])
            .is_ok());
        assert!(book
            .upsert_bars("VWCE.DE", &[bar("VWCE.DE", 1, 11.0)])
            .is_ok());
    }

    #[test]
    fn loading_an_unknown_symbol_is_empty() {
        let temp = root();
        let book = MyBook::new(temp.path());
        assert!(book.load_bars("VWCEd_EQ").unwrap().is_empty());
        assert_eq!(book.bar_count("VWCEd_EQ").unwrap(), 0);
        assert!(book.stored_symbols().unwrap().is_empty());
    }

    #[test]
    fn journal_snapshot_replicates_with_exports() {
        let journal_dir = root();
        let book_dir = root();
        let journal_path = journal_dir.path().join("lucina.db");
        {
            let journal = crate::journal::Journal::open(&journal_path).unwrap();
            journal.record_observation(&observation()).unwrap();
            journal
                .record_fill(
                    ExecutionMode::Paper,
                    &Fill {
                        fill_id: "f-1".to_string(),
                        order_id: "o-1".to_string(),
                        symbol: "VWCEd_EQ".to_string(),
                        side: Side::Buy,
                        quantity: 2.0,
                        price: 11.0,
                        commission: 0.5,
                        fx_fee: 0.1,
                        currency: "EUR".to_string(),
                        timestamp: ts(1),
                    },
                )
                .unwrap();
            journal
                .record_daily_log(
                    &DailyLogEntry {
                        day: ts(1).date_naive(),
                        mode: ExecutionMode::Paper,
                        starting_capital: 500.0,
                        ending_capital: 499.0,
                        realised_pnl: -1.0,
                        unrealised_pnl: 0.0,
                        commission_total: 0.5,
                        fx_fee_total: 0.1,
                        orders_submitted: 1,
                        orders_filled: 1,
                        candidates_rejected: 0,
                        gpu_window_open_at_log: true,
                        notes: "replication test".to_string(),
                    },
                    ts(1),
                )
                .unwrap();
            journal.checkpoint().unwrap();
        }

        let book = MyBook::new(book_dir.path());
        let outcome = book.replicate_journal_snapshot(&journal_path).unwrap();
        assert!(outcome.snapshot.exists());
        assert!(outcome.snapshot.starts_with(book.backups_dir()));
        assert_eq!(MyBook::fills_in(&outcome.snapshot).unwrap(), 1);
        assert_eq!(
            outcome.exported_rows, 3,
            "one observation, one fill, one logbook row"
        );

        for export in [&outcome.trades_export, &outcome.experience_export] {
            assert!(export.exists(), "{} missing", export.display());
            let lines: Vec<String> = std::fs::read_to_string(export)
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect();
            assert!(!lines.is_empty());
            for line in lines {
                let value: serde_json::Value = serde_json::from_str(&line).unwrap();
                assert!(value.get("kind").is_some(), "line lacks a kind tag: {line}");
            }
        }
        let trades = std::fs::read_to_string(&outcome.trades_export).unwrap();
        assert!(trades.contains("\"fill_id\":\"f-1\""), "{trades}");
        let experience = std::fs::read_to_string(&outcome.experience_export).unwrap();
        assert!(experience.contains("replication test"));

        // The live journal is untouched and still writable.
        let journal = crate::journal::Journal::open(&journal_path).unwrap();
        assert!(journal.health().healthy);
        assert_eq!(journal.load_fills().unwrap().len(), 1);
    }

    #[test]
    fn replication_refuses_an_unavailable_book_and_marks_new_orders_paused() {
        let journal_dir = root();
        let journal_path = journal_dir.path().join("lucina.db");
        let journal = crate::journal::Journal::open(&journal_path).unwrap();
        journal
            .record_fill(
                ExecutionMode::Paper,
                &Fill {
                    fill_id: "f-1".to_string(),
                    order_id: "o-1".to_string(),
                    symbol: "VWCEd_EQ".to_string(),
                    side: Side::Buy,
                    quantity: 1.0,
                    price: 11.0,
                    commission: 0.5,
                    fx_fee: 0.0,
                    currency: "EUR".to_string(),
                    timestamp: ts(1),
                },
            )
            .unwrap();

        let book_dir = root();
        let book = MyBook::new(book_dir.path().join("unmounted"));
        let health = book.check_health();
        assert!(!health.available);
        let error = book
            .replicate_journal_snapshot(&journal_path)
            .expect_err("replication cannot succeed onto a missing mount");
        assert!(matches!(error, MyBookError::Unavailable(_)));

        // Callers react by pausing: the engine refuses orders when durability is gone.
        let state = PortfolioState {
            mybook_durable_available: health.available,
            ..PortfolioState::default()
        };
        let engine = RiskEngine::new(CapitalPolicy {
            authorized_instruments: vec!["VWCEd_EQ".to_string()],
            ..CapitalPolicy::default()
        });
        let decision = engine.evaluate_order(
            ExecutionMode::Paper,
            &OrderRequest::limit(
                "cid",
                "VWCEd_EQ",
                Side::Buy,
                1.0,
                11.0,
                TimeValidity::Day,
                "EUR",
                ts(1),
            ),
            &state,
            &MarketContext {
                symbol: "VWCEd_EQ".to_string(),
                currency: "EUR".to_string(),
                fx_rate_to_base: None,
                daily_volume: 100_000.0,
                spread_bps: Some(5.0),
                reference_price: Some(11.0),
                as_of: ts(1),
            },
        );
        assert_eq!(decision.codes(), vec![RejectionCode::StorageUnavailable]);
        // The journal itself survived the outage untouched.
        assert_eq!(journal.load_fills().unwrap().len(), 1);
        assert!(journal.health().healthy);
    }

    fn jan_day(day: u32) -> chrono::NaiveDate {
        chrono::NaiveDate::from_ymd_opt(2026, 1, day).unwrap()
    }

    /// A bar stamped at `hour` UTC on `date`, valid OHLC around `close`.
    fn bar_at(symbol: &str, date: chrono::NaiveDate, hour: u32, close: f64) -> Bar {
        Bar::new(
            symbol,
            Utc.with_ymd_and_hms(date.year(), date.month(), date.day(), hour, 0, 0)
                .unwrap(),
            close - 0.1,
            close + 0.5,
            close - 0.5,
            close,
            10_000.0,
            Some("EUR"),
        )
    }

    fn time_of(bar: &Bar) -> String {
        bar.timestamp.format("%H:%M:%S").to_string()
    }

    #[test]
    fn daily_upsert_keeps_one_bar_per_day_when_two_feeds_share_a_date() {
        // The exact defect: an older CSV feed stamped 08:00 UTC and Bitvavo daily
        // candles stamped 00:00 UTC for the same twenty days. The daily upsert
        // must end with twenty bars, the midnight ones kept.
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let days: Vec<u32> = (1..=20).collect();
        let csv: Vec<Bar> = days
            .iter()
            .map(|day| bar_at(symbol, jan_day(*day), 8, 100.0 + f64::from(*day)))
            .collect();
        let bitvavo: Vec<Bar> = days
            .iter()
            .map(|day| bar_at(symbol, jan_day(*day), 0, 200.0 + f64::from(*day)))
            .collect();

        let first = book.upsert_daily_bars(symbol, &csv).unwrap();
        assert_eq!((first.added, first.updated, first.collapsed), (20, 0, 0));
        let second = book.upsert_daily_bars(symbol, &bitvavo).unwrap();
        assert_eq!(
            (second.added, second.updated, second.collapsed),
            (0, 20, 0),
            "the exchange feed restates the same twenty days"
        );

        let loaded = book.load_bars(symbol).unwrap();
        assert_eq!(loaded.len(), 20, "one bar per calendar day, never two");
        assert!(
            loaded.iter().all(|bar| time_of(bar) == "00:00:00"),
            "the 00:00 UTC bars are the ones kept"
        );
        assert_eq!(loaded[0].close, 201.0, "the kept bar keeps its own values");
    }

    #[test]
    fn daily_upsert_replaces_the_stored_bar_of_the_same_date() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "VWCEd_EQ";
        let day = jan_day(5);
        book.upsert_daily_bars(symbol, &[bar_at(symbol, day, 8, 100.0)])
            .unwrap();

        // A corrected bar for the same day, stamped at a different hour, replaces
        // the stored one even though it is not the midnight bar.
        let report = book
            .upsert_daily_bars(symbol, &[bar_at(symbol, day, 12, 150.0)])
            .unwrap();
        assert_eq!((report.added, report.updated, report.collapsed), (0, 1, 0));

        let loaded = book.load_bars(symbol).unwrap();
        assert_eq!(loaded.len(), 1, "the same date never doubles");
        assert_eq!(loaded[0].close, 150.0, "the incoming bar wins");
        assert_eq!(
            time_of(&loaded[0]),
            "12:00:00",
            "the kept bar keeps its stamp"
        );
    }

    #[test]
    fn daily_upsert_is_idempotent_when_the_same_batch_is_reingested() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "SAPd_EQ";
        let bars: Vec<Bar> = (1..=10)
            .map(|day| bar_at(symbol, jan_day(day), 0, 10.0 + f64::from(day)))
            .collect();

        let first = book.upsert_daily_bars(symbol, &bars).unwrap();
        assert_eq!((first.added, first.updated, first.collapsed), (10, 0, 0));
        let second = book.upsert_daily_bars(symbol, &bars).unwrap();
        assert_eq!((second.added, second.updated, second.collapsed), (0, 10, 0));
        let third = book.upsert_daily_bars(symbol, &bars).unwrap();
        assert_eq!((third.added, third.updated, third.collapsed), (0, 10, 0));

        assert_eq!(book.load_bars(symbol).unwrap().len(), 10);
    }

    #[test]
    fn daily_upsert_collapses_within_one_batch_preferring_midnight() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let day = jan_day(4);
        let report = book
            .upsert_daily_bars(
                symbol,
                &[bar_at(symbol, day, 8, 100.0), bar_at(symbol, day, 0, 200.0)],
            )
            .unwrap();
        assert_eq!((report.added, report.updated), (1, 0));

        let loaded = book.load_bars(symbol).unwrap();
        assert_eq!(loaded.len(), 1, "two bars of one date collapse to one");
        assert_eq!(
            loaded[0].close, 200.0,
            "the midnight bar wins within a batch"
        );
        assert_eq!(time_of(&loaded[0]), "00:00:00");
    }

    #[test]
    fn daily_upsert_prefers_the_later_timestamp_when_neither_is_midnight() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let day = jan_day(6);
        book.upsert_daily_bars(
            symbol,
            &[
                bar_at(symbol, day, 8, 100.0),
                bar_at(symbol, day, 12, 150.0),
            ],
        )
        .unwrap();

        let loaded = book.load_bars(symbol).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].close, 150.0, "the later timestamp wins");
        assert_eq!(time_of(&loaded[0]), "12:00:00");
    }

    #[test]
    fn daily_upsert_reports_collapsed_stored_duplicates() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let day = jan_day(7);
        // Seed the archive with the defect: both feeds survive the intraday upsert.
        book.upsert_bars(symbol, &[bar_at(symbol, day, 8, 100.0)])
            .unwrap();
        book.upsert_bars(symbol, &[bar_at(symbol, day, 0, 200.0)])
            .unwrap();
        assert_eq!(book.bar_count(symbol).unwrap(), 2);

        // A daily upsert for the same day collapses the stored duplicate and lets
        // the incoming bar win.
        let report = book
            .upsert_daily_bars(symbol, &[bar_at(symbol, day, 0, 300.0)])
            .unwrap();
        assert_eq!((report.added, report.updated, report.collapsed), (0, 1, 1));

        let loaded = book.load_bars(symbol).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].close, 300.0);
    }

    #[test]
    fn repair_daily_dry_run_reports_duplicates_without_writing() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let days: Vec<u32> = (1..=20).collect();
        let csv: Vec<Bar> = days
            .iter()
            .map(|day| bar_at(symbol, jan_day(*day), 8, 100.0 + f64::from(*day)))
            .collect();
        let bitvavo: Vec<Bar> = days
            .iter()
            .map(|day| bar_at(symbol, jan_day(*day), 0, 200.0 + f64::from(*day)))
            .collect();
        book.upsert_bars(symbol, &csv).unwrap();
        book.upsert_bars(symbol, &bitvavo).unwrap();
        assert_eq!(
            book.bar_count(symbol).unwrap(),
            40,
            "the old upsert kept both"
        );

        let report = book.repair_daily(symbol, true).unwrap();
        assert_eq!(report.bars_before, 40);
        assert_eq!(report.bars_after, 20);
        assert_eq!(report.dates_collapsed, 20);
        assert_eq!(report.first_date, Some(jan_day(1)));
        assert_eq!(report.last_date, Some(jan_day(20)));
        assert_eq!(report.sample.len(), 10, "at most ten examples");
        assert_eq!(report.sample[0].0, jan_day(1));
        assert_eq!(report.sample[0].1.len(), 2, "both stamps of the date");

        // The dry run wrote nothing.
        assert_eq!(
            book.bar_count(symbol).unwrap(),
            40,
            "dry run must not rewrite"
        );
        assert_eq!(book.load_bars(symbol).unwrap().len(), 40);
    }

    #[test]
    fn repair_daily_apply_collapses_same_date_duplicates() {
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let days: Vec<u32> = (1..=20).collect();
        let csv: Vec<Bar> = days
            .iter()
            .map(|day| bar_at(symbol, jan_day(*day), 8, 100.0 + f64::from(*day)))
            .collect();
        let bitvavo: Vec<Bar> = days
            .iter()
            .map(|day| bar_at(symbol, jan_day(*day), 0, 200.0 + f64::from(*day)))
            .collect();
        book.upsert_bars(symbol, &csv).unwrap();
        book.upsert_bars(symbol, &bitvavo).unwrap();
        assert_eq!(book.bar_count(symbol).unwrap(), 40);

        let report = book.repair_daily(symbol, false).unwrap();
        assert_eq!(report.bars_before, 40);
        assert_eq!(report.bars_after, 20);
        assert_eq!(report.dates_collapsed, 20);

        let loaded = book.load_bars(symbol).unwrap();
        assert_eq!(loaded.len(), 20, "apply collapses to one bar per day");
        assert!(
            loaded.iter().all(|bar| time_of(bar) == "00:00:00"),
            "the midnight bars are kept"
        );
        assert_eq!(loaded[0].close, 201.0, "the exchange feed's values survive");
    }

    #[test]
    fn intraday_upsert_bars_still_dedupes_by_exact_timestamp() {
        // The intraday path is untouched: two different timestamps on one day both
        // survive, which is exactly the defect the daily upsert now prevents.
        let temp = root();
        let book = MyBook::new(temp.path());
        let symbol = "BTCEUR";
        let day = jan_day(3);
        book.upsert_bars(symbol, &[bar_at(symbol, day, 8, 100.0)])
            .unwrap();
        let count = book
            .upsert_bars(symbol, &[bar_at(symbol, day, 0, 200.0)])
            .unwrap();
        assert_eq!(count, 2, "upsert_bars dedupes by timestamp, not by day");
        assert_eq!(book.load_bars(symbol).unwrap().len(), 2);
    }

    fn observation() -> MarketObservation {
        MarketObservation {
            symbol: "VWCEd_EQ".to_string(),
            observed_at: ts(1),
            last_price: 11.0,
            bid: Some(10.99),
            ask: Some(11.01),
            spread_bps: Some(18.0),
            daily_volume: 250_000.0,
            sma: Some(12.0),
            divergence: Some(-0.08),
            mode: ExecutionMode::Paper,
        }
    }
}
