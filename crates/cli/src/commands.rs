//! Subcommand implementations.
//!
//! Each command orchestrates the four library crates: load what the operator
//! named on the command line, call the same code paths the unit tests exercise,
//! write the audit trail, and report. Nothing here decides risk on its own, and
//! nothing here can reach a LIVE venue — `ExecutionMode::Live` is never
//! constructed in this module, and `Trading212Client::live` additionally needs a
//! `LiveAuthorization` that only a complete owner policy can mint.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Datelike, NaiveDate, SecondsFormat, Utc};
use serde::Serialize;
use serde_json::{json, Value};

use lucina_trading_broker::bitvavo::{normalize_market, MAX_CANDLE_LIMIT};
use lucina_trading_broker::{
    reconcile_orders, BitvavoClient, BitvavoCredentials, Broker, ReconciliationReport, SimConfig,
    Trading212Client, Trading212Credentials,
};
use lucina_trading_core::{
    copenhagen, is_eu_market_hours, is_gpu_window_open, next_gpu_window_start, AccountSummary, Bar,
    CapitalPolicy, DailyLogEntry, ExecutionMode, Fill, MarketContext, MarketObservation,
    OrderRequest, OrderState, OrderStatus, PortfolioState, Position, RejectionCode,
    RejectionReason, RiskDecision, RiskEngine, Side, TimeValidity, TradeCandidate,
};
use lucina_trading_storage::{Journal, JournalHealth, MyBook, MyBookHealth, MARKET_DATA_SUBDIR};
use lucina_trading_strategy::backtest::buy_and_hold;
use lucina_trading_strategy::backtest::edge::EdgeConfig;
// `meter::read` and `registry::backtest` are aliased because this module already owns
// functions named after the subcommands that call them.
use lucina_trading_strategy::meter::read as read_meter;
use lucina_trading_strategy::registry::backtest as registry_backtest;
use lucina_trading_strategy::{
    synthetic_bars, Action, BacktestOutcome, BacktestSetup, BnfParams, BnfProfile, BnfStrategy,
    Holding, MeterConfig, Registry, RuleCosts, Signal, ATR_WINDOW, CALENDAR_DAYS_PER_YEAR,
};

use crate::csv::read_bars;
use crate::explain::{self, ReportError};
use crate::pnl;
use crate::yahoo;

/// Journal file used when neither `--journal` nor `$LUCINA_JOURNAL_PATH` is set.
pub const DEFAULT_JOURNAL_FILE: &str = "lucina-journal.db";
/// Environment override for the journal path.
pub const JOURNAL_PATH_ENV: &str = "LUCINA_JOURNAL_PATH";
/// Bars generated for `--synthetic-demo` unless another length is requested.
pub const DEFAULT_SYNTHETIC_BARS: usize = 500;
/// Seed for `--synthetic-demo`; the generator is deterministic, so runs repeat exactly.
pub const DEFAULT_SYNTHETIC_SEED: u64 = 20261207;

/// Where the operator pointed durable storage.
#[derive(Debug, Clone, Default)]
pub struct Paths {
    pub mybook: Option<PathBuf>,
    pub journal: Option<PathBuf>,
}

impl Paths {
    pub fn mybook(&self) -> MyBook {
        match &self.mybook {
            Some(root) => MyBook::new(root),
            None => MyBook::open_default(),
        }
    }

    /// The journal lives on the local machine, never on MyBook: MyBook is the
    /// audit replica, and a disconnected replica must not take the book offline.
    pub fn journal_path(&self) -> PathBuf {
        if let Some(path) = &self.journal {
            return path.clone();
        }
        if let Some(value) = std::env::var_os(JOURNAL_PATH_ENV) {
            if !value.to_string_lossy().trim().is_empty() {
                return PathBuf::from(value);
            }
        }
        PathBuf::from(DEFAULT_JOURNAL_FILE)
    }
}

/// Human lines plus a machine-readable value describing the same result.
#[derive(Debug, Clone)]
pub struct Rendered {
    pub value: Value,
    pub lines: Vec<String>,
}

impl Rendered {
    fn new(command: &str, fields: Value) -> Self {
        let mut map = match fields {
            Value::Object(map) => map,
            other => {
                let mut map = serde_json::Map::new();
                map.insert("result".to_string(), other);
                map
            }
        };
        map.insert("command".to_string(), json!(command));
        Self {
            value: Value::Object(map),
            lines: Vec::new(),
        }
    }

    fn line(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.lines.push(text);
    }

    fn set(&mut self, key: &str, value: Value) {
        if let Value::Object(map) = &mut self.value {
            map.insert(key.to_string(), value);
        }
    }

    pub fn render(&self, as_json: bool) -> String {
        if as_json {
            return serde_json::to_string_pretty(&self.value).unwrap_or_else(|_| "{}".to_string());
        }
        self.lines.join("\n")
    }
}

fn copenhagen_day(moment: DateTime<Utc>) -> NaiveDate {
    moment.with_timezone(&copenhagen()).date_naive()
}

// ---------------------------------------------------------------------------
// status
// ---------------------------------------------------------------------------

/// Report the clock, the GPU window, MyBook, the journal and the policy verdicts.
pub fn status(policy_path: Option<&Path>, paths: &Paths, now: DateTime<Utc>) -> Result<Rendered> {
    let mut out = Rendered::new("status", json!({ "now_utc": now.to_rfc3339() }));

    let open = is_gpu_window_open(now);
    let next = next_gpu_window_start(now);
    out.line(format!(
        "clock          now {}",
        now.with_timezone(&copenhagen())
            .format("%Y-%m-%d %H:%M:%S %Z")
    ));
    if open {
        out.line("gpu window     OPEN — closes 23:00 Europe/Copenhagen");
    } else {
        out.line(format!(
            "gpu window     closed — next opens {} Europe/Copenhagen",
            next.with_timezone(&copenhagen())
                .format("%Y-%m-%d %H:%M:%S")
        ));
    }
    out.line(format!(
        "eu market      {}",
        if is_eu_market_hours(now) {
            "open"
        } else {
            "closed"
        }
    ));
    out.set(
        "gpu_window",
        json!({
            "open": open,
            "window": "08:00-23:00 Europe/Copenhagen",
            "next_start_utc": next.to_rfc3339(),
            "eu_market_hours": is_eu_market_hours(now),
        }),
    );

    let book = paths.mybook();
    let health = book.check_health();
    out.line(format!(
        "mybook         {} {}",
        health.root.display(),
        describe_mybook(&health)
    ));
    out.set("mybook", serde_json::to_value(&health)?);
    if health.available {
        let mut archived = serde_json::Map::new();
        for symbol in book.stored_symbols().unwrap_or_default() {
            if let Ok(count) = book.bar_count(&symbol) {
                archived.insert(symbol, json!(count));
            }
        }
        out.line(format!(
            "market data    {}",
            if archived.is_empty() {
                "nothing archived yet".to_string()
            } else {
                archived
                    .iter()
                    .map(|(symbol, count)| format!("{symbol}:{count}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        ));
        out.set("mybook_symbols", Value::Object(archived));
    }

    let journal_path = paths.journal_path();
    if journal_path.exists() {
        match Journal::open(&journal_path) {
            Ok(journal) => {
                let journal_health = journal.health();
                out.line(format!(
                    "journal        {}",
                    describe_journal(&journal_health)
                ));
                out.set("journal", serde_json::to_value(&journal_health)?);
            }
            Err(error) => {
                out.line(format!("journal        UNREADABLE: {error}"));
                out.set(
                    "journal",
                    json!({ "path": journal_path, "healthy": false, "message": error.to_string() }),
                );
            }
        }
    } else {
        out.line(format!(
            "journal        not created yet ({})",
            journal_path.display()
        ));
        out.set(
            "journal",
            json!({ "path": journal_path, "healthy": true, "message": "not created yet" }),
        );
    }

    match policy_path {
        None => {
            out.line("policy         none supplied (pass --policy <path>)");
            out.set("policy", json!({ "supplied": false }));
        }
        Some(path) => {
            let policy = CapitalPolicy::load(path)
                .with_context(|| format!("cannot load policy {}", path.display()))?;
            let engine = RiskEngine::new(policy.clone());
            out.line(format!(
                "policy         {} (base_currency={}, {} instruments)",
                path.display(),
                policy.base_currency().unwrap_or("unset"),
                policy.authorized_instruments.len(),
            ));
            let mut modes = serde_json::Map::new();
            for mode in [
                ExecutionMode::Backtest,
                ExecutionMode::Paper,
                ExecutionMode::Live,
            ] {
                let verdict = match engine.validate_for_mode(mode) {
                    Ok(()) => {
                        out.line(format!("  {:<8} accepted", mode.as_str()));
                        json!({ "accepted": true })
                    }
                    Err(errors) => {
                        out.line(format!(
                            "  {:<8} refused: {}",
                            mode.as_str(),
                            errors.join("; ")
                        ));
                        json!({ "accepted": false, "errors": errors })
                    }
                };
                modes.insert(mode.as_str().to_string(), verdict);
            }
            let fields: serde_json::Map<String, Value> = policy
                .numeric_limits()
                .into_iter()
                .map(|(name, value)| (name.to_string(), json!(value)))
                .collect();
            out.set(
                "policy",
                json!({
                    "supplied": true,
                    "path": path,
                    "base_currency": policy.base_currency(),
                    "limits": fields,
                    "authorized_instruments": policy.authorized_instruments,
                    "allow_leverage": policy.allow_leverage,
                    "live_authorized": policy.live_authorized,
                    "shutdown_policy": policy.shutdown_policy.as_str(),
                    "modes": modes,
                }),
            );
        }
    }

    Ok(out)
}

fn describe_mybook(health: &MyBookHealth) -> String {
    let state = if health.available {
        "available"
    } else {
        "UNAVAILABLE"
    };
    match &health.message {
        Some(message) => format!("({state}: {message})"),
        None => format!("({state}, writable)"),
    }
}

fn describe_journal(health: &JournalHealth) -> String {
    let state = if health.healthy {
        "healthy"
    } else {
        "UNHEALTHY"
    };
    format!(
        "{} ({state}, mode={}, synchronous={}, orders={} fills={} observations={} rejections={} days={} reconciliations={})",
        health.path.display(),
        health.journal_mode,
        health.synchronous,
        health.orders,
        health.fills,
        health.observations,
        health.rejected_candidates,
        health.daily_logbook,
        health.reconciliations,
    )
}

// ---------------------------------------------------------------------------
// ingest-csv
// ---------------------------------------------------------------------------

/// Parse an OHLCV CSV and merge it into the MyBook Parquet archive.
///
/// `intraday` decides what one UTC calendar day may hold. Without it the archive is
/// daily: same-date duplicates collapse to one bar, the way a daily feed expects.
/// With it every timestamp the file carries is kept, so a CSV of hourly candles holds
/// its hours instead of being flattened to a single bar per day.
pub fn ingest_csv(
    symbol: &str,
    input: &Path,
    currency: Option<&str>,
    paths: &Paths,
    intraday: bool,
) -> Result<Rendered> {
    let bars = read_bars(input, symbol, currency)
        .with_context(|| format!("cannot parse {} as OHLCV", input.display()))?;
    let book = paths.mybook();
    let health = book.check_health();
    if !health.available {
        return Err(anyhow!(
            "MyBook at {} is unavailable ({}); nothing was written",
            health.root.display(),
            health
                .message
                .clone()
                .unwrap_or_else(|| "not writable".to_string())
        ));
    }

    let (added, updated, collapsed) = if intraday {
        let before = book.bar_count(symbol).unwrap_or(0);
        book.upsert_bars(symbol, &bars)
            .with_context(|| format!("cannot archive {symbol} into MyBook"))?;
        let after = book.bar_count(symbol).unwrap_or(0);
        let added = after.saturating_sub(before);
        (added, bars.len().saturating_sub(added), 0)
    } else {
        let report = book
            .upsert_daily_bars(symbol, &bars)
            .with_context(|| format!("cannot archive {symbol} into MyBook"))?;
        (report.added, report.updated, report.collapsed)
    };
    let stored = book.bar_count(symbol).unwrap_or(0);
    let target = book.bar_file(symbol)?;
    let first = bars
        .first()
        .map(|bar| bar.timestamp.to_rfc3339())
        .unwrap_or_default();
    let last = bars
        .last()
        .map(|bar| bar.timestamp.to_rfc3339())
        .unwrap_or_default();

    let mut out = Rendered::new(
        "ingest-csv",
        json!({
            "symbol": symbol,
            "input": input,
            "currency": bars.first().and_then(|bar| bar.currency.clone()),
            "rows_parsed": bars.len(),
            "intraday": intraday,
            "bars_added": added,
            "bars_updated": updated,
            "bars_collapsed": collapsed,
            "bars_now_stored": stored,
            "first_bar": first,
            "last_bar": last,
            "parquet": target,
        }),
    );
    out.line(format!(
        "parsed         {} rows from {}",
        bars.len(),
        input.display()
    ));
    out.line(format!(
        "archived       {symbol}: {} new bars, {} updated, {} collapsed, {} now stored ({})",
        added,
        updated,
        collapsed,
        stored,
        if intraday {
            "intraday, every timestamp kept"
        } else {
            "daily, one bar per UTC day"
        }
    ));
    out.line(format!("parquet        {}", target.display()));
    out.line(format!("range          {first} .. {last}"));
    Ok(out)
}

// ---------------------------------------------------------------------------
// ingest-eu
// ---------------------------------------------------------------------------

/// What one chart fetch contributed to the archive, kept so the daemon can
/// report the same numbers the `ingest-eu` command prints.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IngestSummary {
    pub ticker: String,
    pub yahoo_symbol: String,
    pub currency: String,
    pub venue: String,
    pub bars_fetched: usize,
    pub bars_skipped: usize,
    pub bars_added: usize,
    pub bars_stored: usize,
    pub first_bar: Option<String>,
    pub last_bar: Option<String>,
    /// Set when this instrument could not be refreshed; the others still land.
    pub error: Option<String>,
}

/// Refresh every named instrument's daily bars into MyBook.
///
/// One failing symbol never stops the rest: a rate limit on one listing should
/// not cost the archive a whole session of the other three. Returns the per
/// symbol rows plus the failures, in that order, and never touches the journal.
pub async fn refresh_eu_bars(
    client: &yahoo::YahooClient,
    book: &MyBook,
    instruments: &[yahoo::EuInstrument],
    range: &str,
) -> Result<(Vec<IngestSummary>, Vec<String>)> {
    let (summaries, failures, _) =
        refresh_eu_bars_with_collapsed(client, book, instruments, range).await?;
    Ok((summaries, failures))
}

/// The daily refresh that also counts how many same-date duplicates it
/// collapsed, so `ingest-eu` can report them next to added and stored.
pub async fn refresh_eu_bars_with_collapsed(
    client: &yahoo::YahooClient,
    book: &MyBook,
    instruments: &[yahoo::EuInstrument],
    range: &str,
) -> Result<(Vec<IngestSummary>, Vec<String>, usize)> {
    let mut summaries = Vec::with_capacity(instruments.len());
    let mut failures = Vec::new();
    let mut collapsed_total = 0usize;
    for instrument in instruments {
        let base = yahoo::EuInstrument::clone(instrument);
        let mut summary = IngestSummary {
            ticker: base.ticker,
            yahoo_symbol: base.yahoo_symbol,
            currency: base.currency,
            venue: base.venue,
            bars_fetched: 0,
            bars_skipped: 0,
            bars_added: 0,
            bars_stored: book.bar_count(&instrument.ticker).unwrap_or(0),
            first_bar: None,
            last_bar: None,
            error: None,
        };
        match client.fetch(instrument, range).await {
            Ok(payload) => match book.upsert_daily_bars(&instrument.ticker, &payload.bars) {
                Ok(report) => {
                    let span = payload.span();
                    summary.bars_fetched = payload.bars.len();
                    summary.bars_skipped = payload.skipped;
                    summary.bars_added = report.added;
                    summary.bars_stored = book.bar_count(&instrument.ticker).unwrap_or(0);
                    collapsed_total += report.collapsed;
                    summary.first_bar =
                        span.map(|(first, _)| first.to_rfc3339_opts(SecondsFormat::Secs, true));
                    summary.last_bar =
                        span.map(|(_, last)| last.to_rfc3339_opts(SecondsFormat::Secs, true));
                }
                Err(error) => {
                    summary.error = Some(error.to_string());
                    failures.push(format!("{}: {error}", instrument.ticker));
                }
            },
            Err(error) => {
                summary.error = Some(error.to_string());
                failures.push(format!("{}: {error}", instrument.ticker));
            }
        }
        summaries.push(summary);
    }
    Ok((summaries, failures, collapsed_total))
}

/// Fetch EU daily bars from the chart host and merge them into MyBook.
pub async fn ingest_eu(run: &IngestEuRun) -> Result<Rendered> {
    let book = run.paths.mybook();
    let health = book.check_health();
    if !health.available {
        return Err(anyhow!(
            "MyBook at {} is unavailable ({}); nothing was fetched",
            health.root.display(),
            health
                .message
                .clone()
                .unwrap_or_else(|| "not writable".to_string())
        ));
    }
    let range = run.range.trim().to_ascii_lowercase();
    if !yahoo::RANGES.contains(&range.as_str()) {
        return Err(anyhow!(
            "--range {range} is not supported; use one of {}",
            yahoo::RANGES.join(", ")
        ));
    }

    let (summaries, failures, collapsed_total) =
        refresh_eu_bars_with_collapsed(&run.client, &book, &run.instruments, &range).await?;
    let mut out = Rendered::new(
        "ingest-eu",
        json!({
            "source": run.client.base_url(),
            "range": range,
            "interval": yahoo::INTERVAL,
            "mybook": health,
            "symbols": summaries,
            "errors": failures,
        }),
    );
    out.line(format!(
        "source         {} range={range} interval={}",
        run.client.base_url(),
        yahoo::INTERVAL
    ));
    for summary in &summaries {
        match &summary.error {
            Some(error) => out.line(format!("{:<14} FAILED — {error}", summary.ticker)),
            None => out.line(format!(
                "{:<14} {} bars ({} new, {} stored), {} skipped, {} .. {}",
                summary.ticker,
                summary.bars_fetched,
                summary.bars_added,
                summary.bars_stored,
                summary.bars_skipped,
                summary
                    .first_bar
                    .as_deref()
                    .unwrap_or("no bars")
                    .get(..10)
                    .unwrap_or("no bars"),
                summary
                    .last_bar
                    .as_deref()
                    .unwrap_or("no bars")
                    .get(..10)
                    .unwrap_or("no bars"),
            )),
        }
    }
    out.line(format!(
        "collapsed      {collapsed_total} same-date duplicates"
    ));
    out.line(format!(
        "archive        {}/{}",
        health.root.display(),
        MARKET_DATA_SUBDIR
    ));
    out.set(
        "bars_fetched",
        json!(summaries.iter().map(|s| s.bars_fetched).sum::<usize>()),
    );
    out.set(
        "bars_added",
        json!(summaries.iter().map(|s| s.bars_added).sum::<usize>()),
    );
    out.set(
        "bars_skipped",
        json!(summaries.iter().map(|s| s.bars_skipped).sum::<usize>()),
    );
    out.set("bars_collapsed", json!(collapsed_total));
    out.set("failures", json!(failures.len()));

    let usable = summaries
        .iter()
        .filter(|summary| summary.error.is_none())
        .count();
    if usable == 0 {
        return Err(anyhow!(
            "no instrument could be refreshed: {}",
            failures.join("; ")
        ));
    }
    if !failures.is_empty() {
        out.line(format!(
            "partial        {usable}/{} instruments refreshed",
            summaries.len()
        ));
    }
    Ok(out)
}

/// Everything `ingest-eu` needs, assembled by `main` so the fetcher can be
/// pointed at a mock host in tests.
#[derive(Debug, Clone)]
pub struct IngestEuRun {
    pub instruments: Vec<yahoo::EuInstrument>,
    pub range: String,
    pub client: yahoo::YahooClient,
    pub paths: Paths,
}

// ---------------------------------------------------------------------------
// ingest-bitvavo
// ---------------------------------------------------------------------------

/// Bar width `ingest-bitvavo` archives: the daily candles `hold-check` judges on.
pub const BITVAVO_INTERVAL: &str = "1d";

/// Duration of a Bitvavo candle interval, or `None` for calendar-month (`1M`) or unknown.
pub fn interval_duration(interval: &str) -> Option<chrono::Duration> {
    match interval {
        "1m" => Some(chrono::Duration::minutes(1)),
        "5m" => Some(chrono::Duration::minutes(5)),
        "15m" => Some(chrono::Duration::minutes(15)),
        "30m" => Some(chrono::Duration::minutes(30)),
        "1h" => Some(chrono::Duration::hours(1)),
        "2h" => Some(chrono::Duration::hours(2)),
        "4h" => Some(chrono::Duration::hours(4)),
        "6h" => Some(chrono::Duration::hours(6)),
        "8h" => Some(chrono::Duration::hours(8)),
        "12h" => Some(chrono::Duration::hours(12)),
        "1d" => Some(chrono::Duration::days(1)),
        "1w" => Some(chrono::Duration::weeks(1)),
        _ => None,
    }
}
/// Days requested unless told otherwise, comfortably inside the exchange limit.
pub const DEFAULT_BITVAVO_DAYS: usize = 400;

/// Everything `ingest-bitvavo` needs, assembled by `main` so the client can be
/// pointed at a mock host in tests.
#[derive(Debug)]
pub struct IngestBitvavoRun {
    pub market: String,
    /// MyBook key; `None` takes the market with its dash removed (for 1d) or
    /// `<MARKET>_<INTERVAL>` (for sub-daily intervals).
    pub symbol: Option<String>,
    /// Bitvavo candle interval, e.g. `"1d"`, `"1h"`, `"15m"`.
    pub interval: String,
    pub days: usize,
    pub client: BitvavoClient,
    pub paths: Paths,
    pub now: DateTime<Utc>,
}

/// Fetch Bitvavo candles and merge them into MyBook. Read-only: the public
/// endpoint needs no key, so no credential is ever read on this path.
pub async fn ingest_bitvavo(run: &IngestBitvavoRun) -> Result<Rendered> {
    if run.days == 0 || run.days > MAX_CANDLE_LIMIT {
        return Err(anyhow!(
            "--days must be between 1 and {MAX_CANDLE_LIMIT}, got {}",
            run.days
        ));
    }
    let interval = run.interval.trim();
    if !lucina_trading_broker::bitvavo::CANDLE_INTERVALS.contains(&interval) {
        return Err(anyhow!(
            "--interval must be one of {:?}, got `{interval}`",
            lucina_trading_broker::bitvavo::CANDLE_INTERVALS
        ));
    }
    let is_daily = interval == BITVAVO_INTERVAL;
    let market = normalize_market(&run.market).map_err(|error| anyhow!("--market: {error}"))?;
    let symbol = match run.symbol.as_deref().map(str::trim) {
        Some(explicit) if !explicit.is_empty() => explicit.to_string(),
        Some(_) => {
            return Err(anyhow!(
                "--symbol must name the instrument to archive, e.g. BTCEUR"
            ))
        }
        None if is_daily => market.replace('-', ""),
        None => format!(
            "{}_{}",
            market.replace('-', ""),
            interval.to_ascii_uppercase()
        ),
    };

    let book = run.paths.mybook();
    let health = book.check_health();
    if !health.available {
        return Err(anyhow!(
            "MyBook at {} is unavailable ({}); nothing was fetched",
            health.root.display(),
            health
                .message
                .clone()
                .unwrap_or_else(|| "not writable".to_string())
        ));
    }

    let received = run
        .client
        .candles(&market, interval, run.days)
        .await
        .map_err(|error| anyhow!("bitvavo candles for {market} failed: {error}"))?;

    // Drop any still-forming candle so incomplete open bars never pollute history.
    let received_bars = received.len();
    let mut bars: Vec<Bar> = if is_daily {
        let open_day_start = run
            .now
            .date_naive()
            .and_hms_opt(0, 0, 0)
            .map(|moment| moment.and_utc())
            .ok_or_else(|| anyhow!("the current UTC day is out of range"))?;
        received
            .into_iter()
            .filter(|bar| bar.timestamp < open_day_start)
            .collect()
    } else if let Some(dur) = interval_duration(interval) {
        received
            .into_iter()
            .filter(|bar| bar.timestamp + dur <= run.now)
            .collect()
    } else {
        // Monthly (`1M`): drop candles from the current UTC year-month.
        let now_ym = (run.now.date_naive().year(), run.now.date_naive().month());
        received
            .into_iter()
            .filter(|bar| {
                let d = bar.timestamp.date_naive();
                (d.year(), d.month()) < now_ym
            })
            .collect()
    };
    let dropped = received_bars - bars.len();
    if bars.is_empty() {
        return Err(anyhow!(
            "bitvavo sent no completed {interval} candle for {market} \
             ({received_bars} received, {dropped} still open)"
        ));
    }
    // The exchange labels its bars with the market; the archive key is the symbol.
    for bar in &mut bars {
        bar.symbol = symbol.clone();
    }

    let (added, updated, collapsed) = if is_daily {
        let report = book
            .upsert_daily_bars(&symbol, &bars)
            .with_context(|| format!("cannot archive {symbol} into MyBook"))?;
        (report.added, report.updated, report.collapsed)
    } else {
        let before = book.bar_count(&symbol).unwrap_or(0);
        let after = book
            .upsert_bars(&symbol, &bars)
            .with_context(|| format!("cannot archive {symbol} into MyBook"))?;
        let added = after.saturating_sub(before);
        let updated = bars.len().saturating_sub(added);
        (added, updated, 0)
    };
    let stored = book.bar_count(&symbol).unwrap_or(0);
    let target = book.bar_file(&symbol)?;
    let stamp = |bar: &Bar| bar.timestamp.to_rfc3339_opts(SecondsFormat::Secs, true);
    let first = bars.first().map(&stamp).unwrap_or_default();
    let last = bars.last().map(&stamp).unwrap_or_default();
    let first_date = bars
        .first()
        .map(|bar| bar.timestamp.format("%Y-%m-%d").to_string())
        .unwrap_or_default();
    let last_date = bars
        .last()
        .map(|bar| bar.timestamp.format("%Y-%m-%d").to_string())
        .unwrap_or_default();

    let mut out = Rendered::new(
        "ingest-bitvavo",
        json!({
            "venue": "bitvavo",
            "mode": run.client.mode().as_str(),
            "market": market,
            "symbol": symbol,
            "interval": interval,
            "days": run.days,
            "currency": bars.first().and_then(|bar| bar.currency.clone()),
            "bars_received": received_bars,
            "bars_dropped_open": dropped,
            "bars_archived": bars.len(),
            "bars_added": added,
            "bars_updated": updated,
            "bars_collapsed": collapsed,
            "bars_stored": stored,
            "first_bar": first,
            "last_bar": last,
            "first_date": first_date,
            "last_date": last_date,
            "open_day": run.now.date_naive().to_string(),
            "parquet": target,
            "mybook": health,
        }),
    );
    out.line(format!(
        "source         bitvavo {market} interval={interval} days={} (public, read-only)",
        run.days
    ));
    out.line(format!(
        "received       {received_bars} candles, {dropped} dropped for the open period {}",
        run.now.date_naive()
    ));
    out.line(format!(
        "archived       {symbol}: {added} added, {updated} updated, {stored} now stored, {collapsed} collapsed"
    ));
    out.line(format!("range          {first} .. {last}"));
    out.line(format!("parquet        {}", target.display()));
    Ok(out)
}

// ---------------------------------------------------------------------------
// mybook-repair
// ---------------------------------------------------------------------------

/// Collapse the same-date duplicate daily bars in one symbol's archive. Without
/// `apply` it is a dry run that reports what would collapse and writes nothing;
/// with `apply` it rewrites the archive, keeping one bar per calendar day by the
/// rule `upsert_daily_bars` uses (midnight UTC wins, else the later stamp).
pub fn mybook_repair(symbol: &str, paths: &Paths, apply: bool) -> Result<Rendered> {
    let book = paths.mybook();
    let health = book.check_health();
    let report = book
        .repair_daily(symbol, !apply)
        .with_context(|| format!("cannot inspect {symbol} in MyBook"))?;
    let target = book.bar_file(symbol)?;
    let mode = if apply { "applied" } else { "dry run" };

    let mut out = Rendered::new(
        "mybook-repair",
        json!({
            "symbol": symbol,
            "mode": mode,
            "bars_before": report.bars_before,
            "bars_after": report.bars_after,
            "dates_collapsed": report.dates_collapsed,
            "first_date": report.first_date.map(|date| date.to_string()),
            "last_date": report.last_date.map(|date| date.to_string()),
            "sample": report
                .sample
                .iter()
                .map(|(date, stamps)| {
                    json!({
                        "date": date.to_string(),
                        "timestamps": stamps.iter()
                            .map(|moment| moment.to_rfc3339_opts(SecondsFormat::Secs, true))
                            .collect::<Vec<_>>(),
                    })
                })
                .collect::<Vec<_>>(),
            "parquet": target,
            "mybook": health,
        }),
    );
    out.line(format!(
        "symbol         {symbol} ({})",
        if apply {
            "apply, archive rewritten"
        } else {
            "dry run, nothing written"
        }
    ));
    out.line(format!(
        "bars           {} before, {} after",
        report.bars_before, report.bars_after
    ));
    out.line(format!(
        "collapsed      {} dates carried more than one bar",
        report.dates_collapsed
    ));
    if let (Some(first), Some(last)) = (report.first_date, report.last_date) {
        out.line(format!("range          {first} .. {last}"));
    }
    for (date, stamps) in &report.sample {
        let stamps = stamps
            .iter()
            .map(|moment| moment.format("%H:%M:%S").to_string())
            .collect::<Vec<_>>()
            .join(", ");
        out.line(format!("duplicate      {date}  {stamps}"));
    }
    out.line(format!("parquet        {}", target.display()));
    Ok(out)
}

// ---------------------------------------------------------------------------
// backtest
// ---------------------------------------------------------------------------

/// Execution-cost knobs for a simulated run. Every default is zero and is
/// labelled in the output, because Phase 1 never invents monetary values.
#[derive(Debug, Clone, Copy, Default)]
pub struct CostModel {
    pub commission_per_order: f64,
    pub spread_bps: f64,
    pub slippage_bps: f64,
    pub fx_fee_bps: f64,
    /// Venue toll on every fill, both directions, in basis points of notional.
    pub fee_bps: f64,
}

impl CostModel {
    fn frictionless(&self) -> bool {
        self.commission_per_order == 0.0
            && self.spread_bps == 0.0
            && self.slippage_bps == 0.0
            && self.fx_fee_bps == 0.0
            && self.fee_bps == 0.0
    }
}

/// Everything `backtest` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct BacktestRun {
    pub symbol: String,
    pub benchmark: Option<String>,
    pub policy_path: PathBuf,
    pub synthetic_demo: bool,
    pub bars: usize,
    pub seed: u64,
    pub costs: CostModel,
    /// Which rule set runs: the published baseline, or the crypto starting values.
    pub profile: BnfProfile,
    pub paths: Paths,
    pub now: DateTime<Utc>,
}

/// One line naming the rules a run used, so an operator reading the journal the
/// next week can tell which profile produced a decision.
fn bnf_summary(params: &BnfParams) -> String {
    let entry = match params.entry_sigma {
        Some(sigma) => format!("{sigma:.1} deviations"),
        None => format!("{:.2}%", params.entry_divergence * 100.0),
    };
    let exit = match params.exit_sigma {
        Some(sigma) => format!(
            "{:.2}% or {sigma:.1} deviations",
            params.exit_divergence * 100.0
        ),
        None => format!("{:.2}%", params.exit_divergence * 100.0),
    };
    let stop = match params.atr_stop_multiple {
        Some(multiple) => format!("{multiple:.1} x ATR({ATR_WINDOW})"),
        None => format!("-{:.2}%", params.stop_loss_pct * 100.0),
    };
    let trend = params
        .trend_sma_window
        .map_or_else(|| "none".to_string(), |window| format!("{window} bars"));
    format!(
        "sma {} bars, entry {entry}, exit {exit}, stop {stop}, trend {trend}, horizon {}",
        params.sma_window, params.max_holding_days
    )
}

/// `backtest` without an annualisation override, so the bars decide it.
#[cfg(test)]
pub fn backtest(run: &BacktestRun) -> Result<Rendered> {
    backtest_with_periods_per_year(run, None)
}

/// Run the BNF baseline over archived (or synthetic) bars and journal the result,
/// annualising with the periods the operator named or the ones the bars imply.
pub fn backtest_with_periods_per_year(
    run: &BacktestRun,
    periods_per_year: Option<f64>,
) -> Result<Rendered> {
    let policy = CapitalPolicy::load(&run.policy_path)
        .with_context(|| format!("cannot load policy {}", run.policy_path.display()))?;
    let engine = RiskEngine::new(policy.clone());
    if let Err(errors) = engine.validate_for_mode(ExecutionMode::Backtest) {
        return Err(anyhow!(
            "policy rejected for BACKTEST: {}",
            errors.join("; ")
        ));
    }
    let capital = policy.experimental_capital.ok_or_else(|| {
        anyhow!(
            "{} sets no experimental_capital; LucinaTrading never invents capital, so add \
             `experimental_capital = <amount>` before backtesting",
            run.policy_path.display()
        )
    })?;

    let book = run.paths.mybook();
    let health = book.check_health();
    let data_source = if run.synthetic_demo {
        format!("synthetic-demo(days={}, seed={})", run.bars, run.seed)
    } else {
        "mybook-parquet".to_string()
    };

    let bars: Vec<Bar> = if run.synthetic_demo {
        synthetic_bars(&run.symbol, run.bars, run.seed)
    } else {
        let loaded = book
            .load_bars(&run.symbol)
            .with_context(|| format!("cannot read archived bars for {} from MyBook", run.symbol))?;
        if loaded.is_empty() {
            return Err(anyhow!(
                "no archived bars for {symbol} — run `ingest-csv --symbol {symbol} --input <csv>` \
                 or pass --synthetic-demo",
                symbol = run.symbol
            ));
        }
        loaded
    };

    let benchmark_series = match &run.benchmark {
        None => None,
        Some(symbol) => {
            let loaded = book
                .load_bars(symbol.as_str())
                .with_context(|| format!("cannot read archived benchmark bars for {symbol}"))?;
            if loaded.is_empty() {
                return Err(anyhow!(
                    "no archived bars for benchmark {symbol}; ingest it first"
                ));
            }
            Some(loaded)
        }
    };

    let base_currency = policy.base_currency().unwrap_or("EUR").to_ascii_uppercase();
    let position_budget = policy.maximum_position_size.unwrap_or(capital).min(capital);
    let setup = BacktestSetup {
        symbol: run.symbol.clone(),
        currency: base_currency.clone(),
        starting_capital: capital,
        position_budget,
        sim: SimConfig {
            commission_per_order: run.costs.commission_per_order,
            spread_bps: run.costs.spread_bps,
            slippage_bps: run.costs.slippage_bps,
            fx_fee_bps: run.costs.fx_fee_bps,
            fee_bps: run.costs.fee_bps,
            base_currency: Some(base_currency.clone()),
            fractional_instruments: policy.fractional_instruments.clone(),
            fractional_quantity_step: policy.fractional_quantity_step,
        },
        edge: EdgeConfig::default(),
        periods_per_year,
        spread_bps: run.costs.spread_bps,
        fx_rate_to_base: None,
        mybook_durable_available: health.available,
        data_source: data_source.clone(),
    };

    let strategy = BnfStrategy::for_profile(run.profile);
    let outcome = lucina_trading_strategy::run(
        &setup,
        &policy,
        &engine,
        &strategy,
        &bars,
        benchmark_series.as_deref(),
    )
    .map_err(|error| anyhow!("backtest failed: {error}"))?;

    let journal_path = run.paths.journal_path();
    let journal = Journal::open(&journal_path)
        .with_context(|| format!("cannot open journal {}", journal_path.display()))?;
    journalise_backtest(&journal, &outcome, run.now)?;
    journal.checkpoint()?;

    let replication = if health.available {
        match book.replicate_journal_snapshot(&journal_path) {
            Ok(snapshot) => Some(format!(
                "snapshot {} ({} rows) + {}",
                snapshot.snapshot.display(),
                snapshot.exported_rows,
                snapshot.experience_export.display()
            )),
            Err(error) => Some(format!("audit replication FAILED: {error}")),
        }
    } else {
        Some("skipped: MyBook unavailable".to_string())
    };
    let journal_health = journal.health();

    let report = &outcome.report;
    let mut out = Rendered::new(
        "backtest",
        json!({
            "symbol": run.symbol,
            "benchmark": run.benchmark,
            "profile": run.profile.to_string(),
            "rules": bnf_summary(strategy.params()),
            "policy": run.policy_path,
            "data_source": data_source,
            "bars_available": bars.len(),
            "cost_model": {
                "commission_per_order": run.costs.commission_per_order,
                "spread_bps": run.costs.spread_bps,
                "slippage_bps": run.costs.slippage_bps,
                "fx_fee_bps": run.costs.fx_fee_bps,
                "fee_bps": run.costs.fee_bps,
            },
            "journal": journal_path,
            "replication": replication,
            "report": report,
        }),
    );
    out.set("journal_health", serde_json::to_value(&journal_health)?);
    out.line(report.headline());
    let annualisation = match periods_per_year {
        Some(value) => format!("{value} periods/yr (--periods-per-year)"),
        None => {
            let why = if report.periods_per_year == CALENDAR_DAYS_PER_YEAR {
                "bars trade every day"
            } else {
                "trading days"
            };
            format!("{:.0} periods/yr ({why})", report.periods_per_year)
        }
    };
    out.line(format!("annualised     {annualisation}"));
    out.line(format!(
        "profile        {} ({})",
        run.profile,
        bnf_summary(strategy.params())
    ));
    out.line(format!(
        "capital        {:.2} -> {:.2} {}",
        report.starting_capital, report.ending_capital, report.base_currency
    ));
    out.line(format!(
        "costs          {:.4} total (commission {:.4} fee {:.4} spread {:.4} slippage {:.4} fx {:.4})",
        report.total_costs,
        report.costs.commission,
        report.costs.fee,
        report.costs.spread_cost,
        report.costs.slippage_cost,
        report.costs.fx_fee,
    ));
    out.line(format!(
        "flow           {} orders submitted, {} entries filled, {} candidates rejected, {} observations, {} bars observed",
        report.orders_submitted,
        report.entries_filled,
        report.rejected_candidates,
        report.observations_recorded,
        report.bars_observed,
    ));
    out.line(format!(
        "comparison     cash {:.2}%, benchmark {:.2}%, excess over benchmark {:.2}%",
        report.cash_return * 100.0,
        report.benchmark_return * 100.0,
        report.excess_over_benchmark * 100.0,
    ));
    out.line(format!(
        "risk           max drawdown {:.2}%, Sharpe {:.2}, {} trades, {:.1}% winners{}",
        report.max_drawdown * 100.0,
        report.sharpe_ratio,
        report.trade_count,
        report.win_rate * 100.0,
        if report.session_forced_closed {
            ", positions force-closed at session end"
        } else {
            ""
        }
    ));
    if !report.trades.is_empty() {
        out.line("trades         (first 8)");
        for trade in report.trades.iter().take(8) {
            out.line(format!(
                "  {} -> {}  {:.4} @ {:.4} -> {:.4}  pnl {:+.4} {}{}",
                trade.opened_at.format("%Y-%m-%d"),
                trade.closed_at.format("%Y-%m-%d"),
                trade.quantity,
                trade.entry_price,
                trade.exit_price,
                trade.realised_pnl,
                if trade.win { "win" } else { "loss" },
                if trade.forced { "forced" } else { "" },
            ));
        }
        if report.trades.len() > 8 {
            out.line(format!("  ... {} more", report.trades.len() - 8));
        }
    }
    if !report.rejections.is_empty() {
        out.line("rejections     (first 5)");
        for rejection in report.rejections.iter().take(5) {
            out.line(format!(
                "  {} {} {:.4} @ {:.4}: {}",
                rejection.at.format("%Y-%m-%d"),
                rejection.side,
                rejection.quantity,
                rejection.limit_price,
                rejection.reasons.join("; "),
            ));
        }
        if report.rejections.len() > 5 {
            out.line(format!("  ... {} more", report.rejections.len() - 5));
        }
    }
    out.line(format!(
        "journal        {} ({} orders, {} fills, {} days)",
        journal_path.display(),
        journal_health.orders,
        journal_health.fills,
        journal_health.daily_logbook,
    ));
    if let Some(note) = &replication {
        out.line(format!("audit          {note}"));
    }
    if run.costs.frictionless() {
        out.line(
            "warning        modelled costs are zero; pass --commission-per-order, --fee-bps, \
             --spread-bps, --slippage-bps and --fx-fee-bps to charge the strategy the way a real \
             broker would",
        );
    }
    Ok(out)
}

/// Write every backtest row into the journal in a stable order.
fn journalise_backtest(
    journal: &Journal,
    outcome: &BacktestOutcome,
    logged_at: DateTime<Utc>,
) -> Result<()> {
    for observation in &outcome.observations {
        journal.record_observation(observation)?;
    }
    for (candidate, reasons) in &outcome.rejections {
        journal.record_rejected_candidate(candidate, reasons)?;
    }
    for order in &outcome.orders {
        journal.record_order(ExecutionMode::Backtest, order)?;
    }
    for fill in &outcome.fills {
        journal.record_fill(ExecutionMode::Backtest, fill)?;
    }
    for position in &outcome.report.final_positions {
        let as_of = outcome.report.last_bar.unwrap_or(logged_at);
        journal.upsert_position(position, as_of)?;
    }
    for entry in &outcome.daily_log {
        journal.record_daily_log(entry, logged_at)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// hold-check
// ---------------------------------------------------------------------------

/// Everything `hold-check` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct HoldCheckRun {
    pub symbol: String,
    pub policy_path: PathBuf,
    /// Price the position was opened at, in the instrument's listing currency.
    pub entry_price: f64,
    pub quantity: f64,
    pub entry_date: NaiveDate,
    pub profile: BnfProfile,
    pub paths: Paths,
}

/// Answer the only question an open position poses: do the rules still want it.
///
/// Read-only by construction — the archive is the only thing read here, no broker is
/// built, no candidate is assembled and the journal is never opened.
pub fn hold_check(run: &HoldCheckRun) -> Result<Rendered> {
    let policy = CapitalPolicy::load(&run.policy_path)
        .with_context(|| format!("cannot load policy {}", run.policy_path.display()))?;
    if !run.entry_price.is_finite() || run.entry_price <= 0.0 {
        return Err(anyhow!("--entry-price must be a positive finite price"));
    }
    if !run.quantity.is_finite() || run.quantity <= 0.0 {
        return Err(anyhow!(
            "--quantity must be a positive finite number of units"
        ));
    }

    let book = run.paths.mybook();
    let bars = book
        .load_bars(&run.symbol)
        .with_context(|| format!("cannot read archived bars for {} from MyBook", run.symbol))?;
    if bars.is_empty() {
        return Err(anyhow!(
            "no archived bars for {symbol} — run `ingest-csv --symbol {symbol} --input <csv>` first",
            symbol = run.symbol
        ));
    }
    let index = bars
        .iter()
        .position(|bar| bar.timestamp.date_naive() >= run.entry_date)
        .ok_or_else(|| {
            anyhow!(
                "the archive for {} ends {}, before the entry date {}",
                run.symbol,
                bars.last()
                    .map_or(String::new(), |bar| bar.timestamp.date_naive().to_string()),
                run.entry_date,
            )
        })?;
    let last = bars.len() - 1;
    let bar = &bars[last];
    let holding = Holding {
        quantity: run.quantity,
        average_price: run.entry_price,
        opened_at_index: index,
    };

    let strategy = BnfStrategy::for_profile(run.profile);
    let params = strategy.params();
    let signal = strategy
        .signal(&bars, last, Some(&holding))
        .ok_or_else(|| {
            anyhow!(
                "the {}-bar average needs {} bars and {} has {}",
                params.sma_window,
                params.sma_window,
                run.symbol,
                bars.len(),
            )
        })?;
    // `signal` only returns once both are measurable.
    let sma = signal.sma.unwrap_or(bar.close);
    let divergence = signal.divergence.unwrap_or(0.0);

    let stop = params.protective_stop(&bars[..=last], &holding);
    let stop_rule = match params.atr_stop_multiple {
        Some(multiple) => format!("{multiple:.1} x ATR({ATR_WINDOW})"),
        None => format!("-{:.2}%", params.stop_loss_pct * 100.0),
    };
    let closes: Vec<f64> = bars.iter().map(|entry| entry.close).collect();
    let trend = match params.trend_sma_window {
        None => "not used by this profile".to_string(),
        Some(window) => match params.trend_average(&closes, last) {
            None => format!("the {window}-bar average needs {window} bars"),
            Some(average) if bar.close > average => {
                format!("close above the {window}-bar average {average:.4}")
            }
            Some(average) => format!("close at or under the {window}-bar average {average:.4}"),
        },
    };
    let currency = bar
        .currency
        .as_deref()
        .or(policy.base_currency())
        .unwrap_or("EUR");
    let unrealised = (bar.close - run.entry_price) * run.quantity;
    let days_held = bar
        .timestamp
        .date_naive()
        .signed_duration_since(run.entry_date)
        .num_days();
    let authorized = policy.is_authorized_instrument(&run.symbol);
    let (verdict, reason, exit_limit) = match signal.action {
        Action::Exit {
            reason,
            limit_price,
        } => (
            format!("exit ({reason}) at {limit_price:.4}"),
            Some(reason.to_string()),
            Some(limit_price),
        ),
        _ => ("hold".to_string(), None, None),
    };

    let mut out = Rendered::new(
        "hold-check",
        json!({
            "symbol": run.symbol,
            "policy": run.policy_path,
            "profile": run.profile.to_string(),
            "rules": bnf_summary(params),
            "authorized": authorized,
            "bars_available": bars.len(),
            "entry": {
                "date": run.entry_date.to_string(),
                "price": run.entry_price,
                "quantity": run.quantity,
                "bar_index": index,
            },
            "as_of": bar.timestamp,
            "verdict": verdict,
            "action": action_name(&signal.action),
            "exit_reason": reason,
            "exit_limit_price": exit_limit,
            "close": bar.close,
            "currency": currency,
            "sma": sma,
            "divergence": divergence,
            "stop_level": stop,
            "stop_rule": stop_rule,
            "stop_breached": bar.close <= stop,
            "days_held": days_held,
            "trend_filter": trend,
            "unrealised_pnl": unrealised,
            "rationale": signal.rationale,
        }),
    );
    out.line(format!(
        "{} {} as of {}: {verdict}",
        run.symbol,
        currency,
        bar.timestamp.date_naive()
    ));
    out.line(format!(
        "profile        {} ({})",
        run.profile,
        bnf_summary(params)
    ));
    out.line(format!("close          {:.4} {}", bar.close, currency));
    out.line(format!(
        "average        {:.4} over {} bars, divergence {:.2}%",
        sma,
        params.sma_window,
        divergence * 100.0
    ));
    out.line(format!(
        "stop           {:.4} ({stop_rule}), {}",
        stop,
        if bar.close <= stop {
            "through it"
        } else {
            "intact"
        }
    ));
    out.line(format!(
        "holding        {} since {}, {} days held, entry {:.4}",
        run.quantity, run.entry_date, days_held, run.entry_price
    ));
    out.line(format!(
        "unrealised     {:+.4} {} at the last close",
        unrealised, currency
    ));
    out.line(format!("trend          {trend}"));
    out.line(format!("rationale      {}", signal.rationale));
    if !authorized {
        out.line(format!(
            "warning        {} is not in authorized_instruments of {}",
            run.symbol,
            run.policy_path.display()
        ));
    }
    out.line("note           read-only: no order placed or prepared, no network, no journal write");
    Ok(out)
}

// ---------------------------------------------------------------------------
// meter / strategies
// ---------------------------------------------------------------------------

/// Bars for one symbol from the archive the operator pointed at, with the same advice
/// whichever command asked for them.
fn archived_bars(symbol: &str, paths: &Paths) -> Result<Vec<Bar>> {
    let book = paths.mybook();
    let health = book.check_health();
    let bars = book.load_bars(symbol).with_context(|| {
        format!(
            "cannot read archived bars for {symbol} from MyBook at {}",
            health.root.display()
        )
    })?;
    if bars.is_empty() {
        return Err(anyhow!(
            "no archived bars for {symbol} — run `ingest-csv --symbol {symbol} --input <csv>` first"
        ));
    }
    Ok(bars)
}

/// One end of the window the operator asked for. `None` leaves the archive's own bound in
/// place; anything else has to be a `YYYY-MM-DD` day, because a silent misreading of a date
/// would quietly backtest the wrong history.
fn window_day(value: Option<&str>, label: &str) -> Result<Option<NaiveDate>> {
    match value {
        None => Ok(None),
        Some(text) => NaiveDate::parse_from_str(text, "%Y-%m-%d")
            .map(Some)
            .map_err(|_| anyhow!("--{label} wants a day as YYYY-MM-DD, got `{text}`")),
    }
}

/// The archived bars that fall inside the inclusive UTC day window the operator asked for.
fn windowed_bars(
    symbol: &str,
    paths: &Paths,
    from: Option<&str>,
    to: Option<&str>,
) -> Result<Vec<Bar>> {
    let from = window_day(from, "from")?;
    let to = window_day(to, "to")?;
    let archive = archived_bars(symbol, paths)?;
    let bars: Vec<Bar> = archive
        .iter()
        .filter(|bar| {
            let day = bar.timestamp.date_naive();
            from.is_none_or(|start| day >= start) && to.is_none_or(|end| day <= end)
        })
        .cloned()
        .collect();
    if bars.is_empty() {
        let start = from.map_or_else(|| "the archive's start".to_string(), |day| day.to_string());
        let end = to.map_or_else(|| "the archive's end".to_string(), |day| day.to_string());
        return Err(anyhow!(
            "no archived bars for {symbol} between {start} and {end}"
        ));
    }
    Ok(bars)
}

/// The score drawn on a scale, so the number has a shape next to the words.
fn gauge_bar(score: f64) -> String {
    const CELLS: usize = 21;
    let marker = (((score + 1.0) / 2.0) * (CELLS as f64 - 1.0))
        .round()
        .clamp(0.0, CELLS as f64 - 1.0) as usize;
    let mut bar = String::with_capacity(CELLS + 2);
    bar.push('[');
    for cell in 0..CELLS {
        bar.push(if cell == marker {
            '*'
        } else if cell == CELLS / 2 {
            '+'
        } else {
            '-'
        });
    }
    bar.push(']');
    bar
}

/// What `lucina-trading meter` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct MeterRun {
    pub symbol: String,
    /// Rule ids to consult. Empty means every rule the registry holds.
    pub strategies: Vec<String>,
    /// Friction the consensus backtests charge, in basis points.
    pub fee_bps: f64,
    pub slippage_bps: f64,
    pub paths: Paths,
}

/// What `lucina-trading strategies` needs. Without a symbol it only lists the registry.
#[derive(Debug, Clone)]
pub struct StrategiesRun {
    pub symbol: Option<String>,
    /// Inclusive UTC day window the bars are read from, `YYYY-MM-DD`. `None` on either end
    /// leaves the archive's own bound in place.
    pub from: Option<String>,
    pub to: Option<String>,
    pub fee_bps: f64,
    pub slippage_bps: f64,
    pub paths: Paths,
}

/// The cost fields both commands report, so the JSON says what it was charged.
fn costs_json(fee_bps: f64, slippage_bps: f64) -> Value {
    json!({ "fee_bps": fee_bps, "slippage_bps": slippage_bps })
}

/// Read the gauge for one symbol: the blend, its three parts and their top reasons.
pub fn meter(run: &MeterRun) -> Result<Rendered> {
    let bars = archived_bars(&run.symbol, &run.paths)?;
    let library = Registry::builtin();
    let picked = library
        .select(&run.strategies)
        .map_err(|reason| anyhow!(reason))?;
    let config = MeterConfig {
        fee_bps: run.fee_bps,
        slippage_bps: run.slippage_bps,
        ..Default::default()
    };
    let reading = read_meter(&run.symbol, &bars, &picked, &config);
    let mut out = Rendered::new(
        "meter",
        json!({
            "symbol": reading.symbol,
            "as_of": reading.at,
            "score": reading.score,
            "label": reading.label.to_string(),
            "confidence": reading.confidence,
            "close": bars.last().map(|bar| bar.close),
            "bars_available": bars.len(),
            "strategies_consulted": picked.iter().map(|strategy| strategy.id()).collect::<Vec<_>>(),
            "costs": costs_json(run.fee_bps, run.slippage_bps),
            "disclaimer": reading.disclaimer,
            "components": reading.components,
        }),
    );
    out.line(format!(
        "{}  {}  {}  score {:+.3}  confidence {:.0}%",
        reading.symbol,
        reading.label,
        gauge_bar(reading.score),
        reading.score,
        reading.confidence * 100.0,
    ));
    out.line(format!(
        "as of          {}, close {:.4}, {} bars read",
        reading
            .at
            .map_or_else(|| "no bar".to_string(), |day| day.date_naive().to_string()),
        bars.last().map_or(0.0, |bar| bar.close),
        bars.len(),
    ));
    out.line(format!(
        "costs          consensus backtests charged fee {:.1} bps and slippage {:.1} bps per \
         side (--fee-bps, --slippage-bps)",
        run.fee_bps, run.slippage_bps,
    ));
    for part in &reading.components {
        let split = if part.groups.is_empty() {
            String::new()
        } else {
            format!(
                "  ({})",
                part.groups
                    .iter()
                    .map(|group| format!("{} {:+.3}", group.name, group.score))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        out.line(format!(
            "{:<17} {:+.3}  weight {:.2}{split}",
            part.name, part.score, part.weight
        ));
        for reason in part.reasons(3) {
            out.line(format!(
                "  {:<16} {:+.0}  {}",
                reason.indicator, reason.vote, reason.reason
            ));
        }
        if part.votes.iter().all(|vote| !vote.answered()) {
            out.line(format!(
                "  {:<16}      {}",
                "evidence", "nothing could be measured from this history"
            ));
        }
    }
    out.line(format!("disclaimer     {}", reading.disclaimer));
    if run.fee_bps == 0.0 && run.slippage_bps == 0.0 {
        out.line(
            "warning        the consensus backtests charge no fee and no slippage because they \
             were asked to; a rule that only works free is not a rule",
        );
    }
    out.line("note           read-only: no order placed or prepared, no network, no journal write");
    Ok(out)
}

/// List the selectable rules, and when a symbol is given, how each one would have done.
pub fn strategies(run: &StrategiesRun) -> Result<Rendered> {
    let library = Registry::builtin();
    let costs = RuleCosts {
        fee_bps: run.fee_bps,
        slippage_bps: run.slippage_bps,
    };
    let from = run.from.as_deref();
    let to = run.to.as_deref();
    // Both ends are checked whether or not a symbol was given, so a typo is rejected rather
    // than quietly ignored by the listing-only path.
    window_day(from, "from")?;
    window_day(to, "to")?;
    let bars = match &run.symbol {
        Some(symbol) => Some(windowed_bars(symbol, &run.paths, from, to)?),
        None => None,
    };
    let benchmark = bars.as_deref().map(buy_and_hold);
    let mut rows = Vec::new();
    let mut out = Rendered::new(
        "strategies",
        json!({
            "symbol": run.symbol,
            "count": library.len(),
            "ids": library.ids(),
            "from": from,
            "to": to,
            "bars_available": bars.as_ref().map(Vec::len),
            "benchmark_return": benchmark,
            "costs": costs_json(run.fee_bps, run.slippage_bps),
        }),
    );
    match (&bars, &run.symbol) {
        (Some(bars), Some(symbol)) => {
            let span = match (from, to) {
                (Some(start), Some(end)) => format!(" between {start} and {end}"),
                (Some(start), None) => format!(" from {start}"),
                (None, Some(end)) => format!(" up to {end}"),
                (None, None) => String::new(),
            };
            out.line(format!(
                "{symbol}: {} rules over {} bars{span}, fee {:.1} bps, slippage {:.1} bps",
                library.len(),
                bars.len(),
                run.fee_bps,
                run.slippage_bps,
            ));
            out.line(format!(
                "{:<20} {:>9} {:>9} {:>7} {:>7} {:>8}  {}",
                "rule", "return", "maxDD", "Sharpe", "trades", "now", "edge"
            ));
            for strategy in library.strategies() {
                let result = registry_backtest(strategy, bars, 1_000.0, &costs);
                let verdict = match &result.edge {
                    Some(edge) => edge.verdict.as_str().to_string(),
                    None => result
                        .edge_unavailable
                        .clone()
                        .unwrap_or_else(|| "not judged".to_string()),
                };
                out.line(format!(
                    "{:<20} {:>8.1}% {:>8.1}% {:>7.2} {:>7} {:>8}  {}",
                    strategy.id(),
                    result.total_return * 100.0,
                    result.max_drawdown * 100.0,
                    result.sharpe,
                    result.trades,
                    result.last_signal,
                    verdict,
                ));
                rows.push(json!({
                    "id": strategy.id(),
                    "name": strategy.name(),
                    "description": strategy.description(),
                    "params": strategy.params(),
                    "bars": result.bars,
                    "total_return": result.total_return,
                    "max_drawdown": result.max_drawdown,
                    "sharpe": result.sharpe,
                    "trades": result.trades,
                    "periods_per_year": result.periods_per_year,
                    "last_signal": result.last_signal.to_string(),
                    "edge": result.edge.as_ref().map(|edge| edge.verdict.as_str()),
                    "edge_unavailable": result.edge_unavailable,
                }));
            }
            out.line(format!(
                "{:<20} buy-and-hold over the same bars returns {:+.1}%",
                "benchmark",
                benchmark.expect("the bars were read, so there is a benchmark") * 100.0
            ));
        }
        _ => {
            out.line(format!(
                "{} selectable rules; pass --symbol to backtest each one on archived bars",
                library.len()
            ));
            for strategy in library.strategies() {
                out.line(format!(
                    "{:<20} {} — {}",
                    strategy.id(),
                    strategy.name(),
                    strategy.description()
                ));
                out.line(format!("  params         {}", strategy.params()));
                rows.push(json!({
                    "id": strategy.id(),
                    "name": strategy.name(),
                    "description": strategy.description(),
                    "params": strategy.params(),
                }));
            }
        }
    }
    out.set("rules", Value::Array(rows));
    out.line("note           read-only: no order placed or prepared, no network, no journal write");
    Ok(out)
}

// ---------------------------------------------------------------------------
// bitvavo-balance
// ---------------------------------------------------------------------------

/// Bitvavo quotes amounts as decimal strings; a row without a usable number is zero
/// held rather than a guess.
fn balance_number(row: &Value, key: &str) -> f64 {
    match row.get(key) {
        Some(Value::String(text)) => text.trim().parse().unwrap_or(0.0),
        Some(value) => value.as_f64().unwrap_or(0.0),
        None => 0.0,
    }
}

/// One `{symbol, available, inOrder}` row priced in EUR. EUR itself needs no
/// ticker: it is the account currency.
fn balance_line(row: &Value, prices: &[(String, f64)]) -> Option<Value> {
    let symbol = row
        .get("symbol")
        .or_else(|| row.get("currency"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|symbol| !symbol.is_empty())?
        .to_ascii_uppercase();
    let available = balance_number(row, "available").max(0.0);
    let in_order = balance_number(row, "inOrder").max(0.0);
    let held = available + in_order;
    let (price, unpriced) = if symbol == "EUR" {
        (1.0, false)
    } else {
        match prices
            .iter()
            .find(|(asset, _)| asset == &symbol)
            .map(|(_, price)| *price)
        {
            Some(price) => (price, false),
            None => (0.0, true),
        }
    };
    Some(json!({
        "symbol": symbol,
        "available": available,
        "in_order": in_order,
        "held": held,
        "price_eur": if unpriced { Value::Null } else { json!(price) },
        "value_eur": held * price,
    }))
}

/// Read the Bitvavo account through the adapter and print what it holds.
///
/// Paper mode only, so the client cannot place an order even if asked: `paper`
/// refuses every mutating route. Nothing is written to disk and no credential is
/// ever formatted into output — `BitvavoCredentials` redacts itself.
pub async fn bitvavo_balance(secrets_dir: Option<&Path>) -> Result<Rendered> {
    let credentials = BitvavoCredentials::load(secrets_dir)
        .map_err(|error| anyhow!("no Bitvavo credentials: {error}"))?;
    bitvavo_balance_of(&BitvavoClient::paper(credentials)).await
}

/// The two reads and their rendering, split out so a mock host can answer them.
pub async fn bitvavo_balance_of(client: &BitvavoClient) -> Result<Rendered> {
    let rows = client.balances().await.context("bitvavo /balance failed")?;
    let prices = client.euro_prices().await;
    let assets: Vec<Value> = rows
        .iter()
        .filter_map(|row| balance_line(row, &prices))
        .collect();
    let total: f64 = assets
        .iter()
        .map(|asset| asset["value_eur"].as_f64().unwrap_or(0.0))
        .sum();
    let unpriced: Vec<&str> = assets
        .iter()
        .filter(|asset| asset["price_eur"].is_null())
        .filter_map(|asset| asset["symbol"].as_str())
        .collect();
    let base = client.mode().as_str().to_ascii_uppercase();

    let mut out = Rendered::new(
        "bitvavo-balance",
        json!({
            "venue": "bitvavo",
            "mode": client.mode().as_str(),
            "base_currency": "EUR",
            "assets": assets,
            "total_value_eur": total,
            "unpriced": unpriced,
        }),
    );
    out.line(format!("bitvavo        {base} account, read-only (EUR)"));
    if assets.is_empty() {
        out.line("assets         none reported".to_string());
    }
    for asset in &assets {
        let symbol = asset["symbol"].as_str().unwrap_or("?");
        let line = match asset["price_eur"].as_f64() {
            Some(price) => format!(
                "{symbol:<12} {:>14.8} available, {:>14.8} in order, {:>14.8} @ {price:.4} = {:.4} EUR",
                asset["available"].as_f64().unwrap_or(0.0),
                asset["in_order"].as_f64().unwrap_or(0.0),
                asset["held"].as_f64().unwrap_or(0.0),
                asset["value_eur"].as_f64().unwrap_or(0.0),
            ),
            None => format!(
                "{symbol:<12} {:>14.8} available, {:>14.8} in order, no EUR price",
                asset["available"].as_f64().unwrap_or(0.0),
                asset["in_order"].as_f64().unwrap_or(0.0),
            ),
        };
        out.line(line);
    }
    out.line(format!(
        "total          {total:.4} EUR across {} assets",
        assets.len()
    ));
    if !unpriced.is_empty() {
        out.line(format!(
            "warning        no ticker price for {}, valued at 0.0000",
            unpriced.join(", ")
        ));
    }
    out.line("note           read-only: no order placed or prepared, nothing written");
    Ok(out)
}

// ---------------------------------------------------------------------------
// paper-check
// ---------------------------------------------------------------------------

/// Read the demo account and reconcile it against the local journal.
pub async fn paper_check(
    policy_path: Option<&Path>,
    secrets_dir: Option<&Path>,
    paths: &Paths,
    now: DateTime<Utc>,
) -> Result<Rendered> {
    let credentials = Trading212Credentials::load(secrets_dir)
        .map_err(|error| anyhow!("no demo credentials available: {error}"))?;
    let mut client = Trading212Client::paper(credentials);
    if let Some(path) = policy_path {
        if let Ok(policy) = CapitalPolicy::load(path) {
            if let Some(currency) = policy.base_currency() {
                client = client.with_account_currency(currency.to_ascii_uppercase());
            }
        }
    }

    let summary = client
        .account_summary()
        .await
        .context("account summary request failed")?;
    let positions = client
        .positions()
        .await
        .context("positions request failed")?;
    let remote = client
        .open_orders()
        .await
        .context("open orders request failed")?;

    let journal_path = paths.journal_path();
    let journal = Journal::open(&journal_path)
        .with_context(|| format!("cannot open journal {}", journal_path.display()))?;
    let local: Vec<OrderStatus> = journal
        .load_orders()?
        .into_iter()
        .filter(|entry| entry.mode == ExecutionMode::Paper)
        .map(|entry| entry.status)
        .collect();
    let report = reconcile_orders(&local, &remote);
    journal.record_reconciliation(
        ExecutionMode::Paper,
        now,
        local.len(),
        remote.len(),
        &serde_json::to_value(&report)?,
    )?;
    journal.checkpoint()?;

    let mut out = Rendered::new(
        "paper-check",
        json!({
            "endpoint": client.base_url(),
            "credentials": "[REDACTED]",
            "account": summary,
            "positions": positions,
            "open_orders": remote,
            "journal": journal_path,
            "reconciliation": report,
        }),
    );
    out.line(format!("endpoint       {}", client.base_url()));
    out.line(format!(
        "account        {} cash {:.2}, equities {:.2}, total {:.2}, available {:.2}, margin {:.2}",
        summary.currency,
        summary.cash,
        summary.equities,
        summary.total,
        summary.available_cash_to_trade,
        summary.margin_exposure,
    ));
    out.line(format!("positions      {}", describe_positions(&positions)));
    out.line(format!("open orders    {}", remote.len()));
    for order in &remote {
        out.line(format!(
            "  {} {} {:.4} @ {:?} -> {} ({})",
            order.order_id,
            order.side,
            order.requested_quantity,
            order.limit_price,
            order.state,
            order
                .status_message
                .clone()
                .unwrap_or_else(|| "no message".to_string())
        ));
    }
    out.line(format!(
        "reconciliation {} ({} local, {} remote)",
        if report.is_consistent() {
            "consistent".to_string()
        } else {
            format!("{} difference(s)", report.drift_count())
        },
        local.len(),
        remote.len(),
    ));
    for drift in drift_lines(&report) {
        out.line(format!("  {drift}"));
    }
    if let Some(path) = policy_path {
        let policy = CapitalPolicy::load(path)
            .with_context(|| format!("cannot load policy {}", path.display()))?;
        let engine = RiskEngine::new(policy);
        out.line(format!(
            "policy         {}",
            match engine.validate_for_mode(ExecutionMode::Paper) {
                Ok(()) => format!("{} accepted for PAPER", path.display()),
                Err(errors) => format!(
                    "{} refused for PAPER: {}",
                    path.display(),
                    errors.join("; ")
                ),
            }
        ));
    }
    Ok(out)
}

fn describe_positions(positions: &[Position]) -> String {
    if positions.is_empty() {
        return "flat".to_string();
    }
    positions
        .iter()
        .map(|position| {
            format!(
                "{} {:.4}@{:.4} (value {:.2}, pnl {:+.2})",
                position.symbol,
                position.quantity,
                position.average_price,
                position.market_value,
                position.unrealised_pnl,
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn drift_lines(report: &ReconciliationReport) -> Vec<String> {
    let mut lines = Vec::new();
    for (label, entries) in [
        ("new fills", &report.new_fills),
        ("partial fills", &report.partial_fills),
        ("status drift", &report.status_drift),
        ("unknown locally", &report.unknown_remote_orders),
        ("missing at broker", &report.missing_remote_orders),
    ] {
        for entry in entries {
            lines.push(format!(
                "{label} {} {}: local {:?} remote {:?} — {}",
                entry.order_id, entry.symbol, entry.local_state, entry.remote_state, entry.detail
            ));
        }
    }
    lines
}

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------

/// Read the demo account for the report, never failing: a missing credential
/// file or a rate-limited venue becomes an entry in `recent_errors` instead of
/// an exit code, because `/state` and `/observe` must always answer.
pub async fn read_demo_account(
    base_currency: Option<&str>,
    now: DateTime<Utc>,
) -> (Option<AccountSummary>, Vec<Position>, Vec<ReportError>) {
    let credentials = match Trading212Credentials::load(None) {
        Ok(credentials) => credentials,
        Err(error) => {
            return (
                None,
                Vec::new(),
                vec![ReportError::new(
                    "broker",
                    format!("no demo credentials available: {error}"),
                    now,
                )],
            );
        }
    };
    let mut client = Trading212Client::paper(credentials);
    if let Some(currency) = base_currency {
        client = client.with_account_currency(currency.to_ascii_uppercase());
    }
    let summary = match client.account_summary().await {
        Ok(summary) => summary,
        Err(error) => {
            return (
                None,
                Vec::new(),
                vec![ReportError::new(
                    "broker",
                    format!("account summary request failed: {error}"),
                    now,
                )],
            );
        }
    };
    let mut failures = Vec::new();
    let positions = match client.positions().await {
        Ok(positions) => positions,
        Err(error) => {
            failures.push(ReportError::new(
                "broker",
                format!("positions request failed: {error}"),
                now,
            ));
            Vec::new()
        }
    };
    (Some(summary), positions, failures)
}

/// Render an already-assembled state report.
pub fn render_report(state: &explain::TradingStateReport) -> Result<Rendered> {
    let mut out = Rendered::new("report", serde_json::to_value(state)?);
    for line in explain::observe_text(state).lines() {
        out.line(line.to_string());
    }
    Ok(out)
}

/// Assemble the current state, reading the demo account first and falling back to
/// the journaled position snapshot when the venue is dark. Never fails: whatever
/// could not be read is listed in `recent_errors` instead.
pub async fn gather_state(
    policy_path: Option<&Path>,
    paths: &Paths,
    running: bool,
    now: DateTime<Utc>,
) -> explain::TradingStateReport {
    let base_currency = policy_path.and_then(|path| {
        CapitalPolicy::load(path)
            .ok()
            .and_then(|policy| policy.base_currency().map(str::to_owned))
    });
    let (account, mut positions, mut failures) =
        read_demo_account(base_currency.as_deref(), now).await;
    let mut positions_source = "broker";
    if positions.is_empty() {
        positions = journal_positions(paths, &mut failures, now);
        positions_source = if positions.is_empty() {
            "none"
        } else {
            "journal"
        };
    }
    let mut request = explain::ReportRequest::idle(now, paths.clone());
    request.policy_path = policy_path.map(PathBuf::from);
    request.running = running;
    request.account = account;
    request.positions = positions;
    request.positions_source = positions_source;
    request.failures = failures;
    explain::build(&request)
}

/// `lucina-trading report`: the portfolio justification for Lucina to read out.
pub async fn report(
    policy_path: Option<&Path>,
    paths: &Paths,
    now: DateTime<Utc>,
) -> Result<Rendered> {
    render_report(&gather_state(policy_path, paths, false, now).await).context("report failed")
}

/// The last positions mirrored into the journal, used when the venue is dark.
fn journal_positions(
    paths: &Paths,
    failures: &mut Vec<ReportError>,
    now: DateTime<Utc>,
) -> Vec<Position> {
    let path = paths.journal_path();
    if !path.exists() {
        return Vec::new();
    }
    match Journal::open(&path).and_then(|journal| journal.load_positions()) {
        Ok(positions) => positions,
        Err(error) => {
            failures.push(ReportError::new(
                "journal",
                format!("{} positions unreadable: {error}", path.display()),
                now,
            ));
            Vec::new()
        }
    }
}

// ---------------------------------------------------------------------------
// paper-cycle
// ---------------------------------------------------------------------------

/// Everything `paper-cycle` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct PaperCycleRun {
    pub symbol: String,
    pub ticker: String,
    pub policy_path: PathBuf,
    pub dry_run: bool,
    /// Operator kill switch: activates the policy's shutdown behaviour.
    pub halt: bool,
    pub paths: Paths,
    pub now: DateTime<Utc>,
}

/// One audited cycle: read, decide, gate, log, optionally submit, reconcile.
pub async fn paper_cycle(run: &PaperCycleRun) -> Result<Rendered> {
    let policy = CapitalPolicy::load(&run.policy_path)
        .with_context(|| format!("cannot load policy {}", run.policy_path.display()))?;
    let engine = RiskEngine::new(policy.clone());
    if let Err(errors) = engine.validate_for_mode(ExecutionMode::Paper) {
        return Err(anyhow!("policy rejected for PAPER: {}", errors.join("; ")));
    }

    let book = run.paths.mybook();
    let health = book.check_health();
    let bars = book.load_bars(&run.symbol).with_context(|| {
        format!(
            "cannot read archived bars for {} from MyBook at {}",
            run.symbol,
            health.root.display()
        )
    })?;
    if bars.is_empty() {
        return Err(anyhow!(
            "no archived bars for {}; ingest market data first",
            run.symbol
        ));
    }

    let credentials = Trading212Credentials::load(None)
        .map_err(|error| anyhow!("no demo credentials available: {error}"))?;
    let base_currency = policy.base_currency().unwrap_or("EUR").to_ascii_uppercase();
    let client = Trading212Client::paper(credentials).with_account_currency(base_currency.clone());

    let summary = client
        .account_summary()
        .await
        .context("account summary request failed")?;
    let positions = client
        .positions()
        .await
        .context("positions request failed")?;
    let held = positions
        .iter()
        .find(|position| position.symbol == run.ticker || position.symbol == run.symbol)
        .cloned();

    let journal_path = run.paths.journal_path();
    let journal = Journal::open(&journal_path)
        .with_context(|| format!("cannot open journal {}", journal_path.display()))?;
    let fills = journal.load_fills()?;
    let holding = holding_for(run, &bars, held.as_ref(), &fills);

    let index = bars.len() - 1;
    let strategy = BnfStrategy::baseline();
    let signal = strategy.signal(&bars, index, holding.as_ref());
    let latest = &bars[index];

    let observation = MarketObservation {
        symbol: run.symbol.clone(),
        observed_at: run.now,
        last_price: latest.close,
        bid: None,
        ask: None,
        spread_bps: policy.maximum_spread_bps,
        daily_volume: latest.volume,
        sma: signal.as_ref().and_then(|entry| entry.sma),
        divergence: signal.as_ref().and_then(|entry| entry.divergence),
        mode: ExecutionMode::Paper,
    };
    journal.record_observation(&observation)?;

    let mut out = Rendered::new(
        "paper-cycle",
        json!({
            "symbol": run.symbol,
            "ticker": run.ticker,
            "policy": run.policy_path,
            "dry_run": run.dry_run,
            "halt": run.halt,
            "bars": bars.len(),
            "last_bar": {
                "timestamp": latest.timestamp.to_rfc3339(),
                "close": latest.close,
                "volume": latest.volume,
            },
            "gpu_window_open": is_gpu_window_open(run.now),
            "eu_market_open": is_eu_market_hours(run.now),
            "mybook": health,
            "holding": holding,
            "signal": signal,
            "account": summary,
            "positions": positions,
        }),
    );
    out.line(format!(
        "last bar       {} close {:.4} volume {:.0}",
        latest.timestamp.format("%Y-%m-%dT%H:%M:%SZ"),
        latest.close,
        latest.volume
    ));
    out.line(format!(
        "window         gpu {} · eu market {} ({} Copenhagen)",
        if is_gpu_window_open(run.now) {
            "open"
        } else {
            "closed"
        },
        if is_eu_market_hours(run.now) {
            "open"
        } else {
            "closed"
        },
        run.now
            .with_timezone(&copenhagen())
            .format("%Y-%m-%d %H:%M"),
    ));
    out.line(format!(
        "holding        {}",
        match &holding {
            None => "flat".to_string(),
            Some(entry) => format!(
                "{:.4} units @ {:.4} since bar {}",
                entry.quantity, entry.average_price, entry.opened_at_index
            ),
        }
    ));
    out.line(format!(
        "signal         {}",
        match signal.as_ref() {
            None => format!(
                "none: {} bars is shorter than the {} bar average window",
                bars.len(),
                strategy.params().sma_window
            ),
            Some(entry) => format!(
                "{} (sma {:.4}, divergence {:+.4}%): {}",
                action_name(&entry.action),
                entry.sma.unwrap_or(0.0),
                entry.divergence.unwrap_or(0.0) * 100.0,
                entry.rationale
            ),
        }
    ));
    if !health.available {
        out.line(
            "mybook         UNAVAILABLE — new orders pause while durable audit storage is missing"
                .to_string(),
        );
    }
    if run.halt {
        out.line(format!(
            "shutdown       HALTED by operator switch; policy says {}",
            policy.shutdown_policy
        ));
        if policy.shutdown_policy.cancels_open_orders() {
            match cancel_working_orders(&client, &journal, run, &mut out).await {
                Ok(count) => out.set("shutdown_orders_cancelled", json!(count)),
                Err(error) => {
                    out.line(format!("shutdown       working orders unreadable: {error}"))
                }
            }
        }
    }

    let action = match signal.clone() {
        Some(entry) if entry.action.is_actionable() => entry.action,
        _ => {
            let remote = client
                .open_orders()
                .await
                .context("open orders request failed")?;
            reconcile(&journal, &remote, run, &mut out)?;
            close_cycle(
                &mut out,
                &journal,
                &journal_path,
                &book,
                &health,
                run,
                &policy,
                &summary,
                &positions,
                &fills,
            )?;
            return Ok(out);
        }
    };

    let (side, limit_price) = match action {
        Action::Enter { limit_price } => (Side::Buy, limit_price),
        Action::Exit { limit_price, .. } => (Side::Sell, limit_price),
        Action::Nothing => unreachable!("non-actionable signals return above"),
    };

    let committed: f64 = positions
        .iter()
        .filter(|position| position.symbol == run.ticker || position.symbol == run.symbol)
        .map(|position| position.market_value)
        .sum();
    let budget = policy
        .maximum_position_size
        .unwrap_or(capital_of(&policy, &summary))
        .min(capital_of(&policy, &summary));
    let quantity = match side {
        Side::Buy => {
            policy.floor_quantity(&run.ticker, (budget - committed).max(0.0) / limit_price)
        }
        Side::Sell => held.map(|position| position.quantity).unwrap_or(0.0),
    };

    if quantity <= 0.0 {
        let reason = RejectionReason::new(
            RejectionCode::PositionSizeLimit,
            format!(
                "{budget:.2} budget less {committed:.2} already committed buys nothing at {limit_price:.4}"
            ),
        );
        let candidate = build_candidate(run, side, 0.0, limit_price, &signal, 0.0, &base_currency);
        journal.record_rejected_candidate(&candidate, std::slice::from_ref(&reason))?;
        out.line(format!("order          not built — {reason}"));
        out.set(
            "decision",
            json!({ "approved": false, "reasons": [reason] }),
        );
    } else {
        let request = OrderRequest::limit(
            format!(
                "lucina-{}-{}-{}",
                run.ticker.to_ascii_lowercase(),
                side.as_str(),
                copenhagen_day(run.now).format("%Y%m%d")
            ),
            run.ticker.clone(),
            side,
            quantity,
            limit_price,
            TimeValidity::Day,
            base_currency.clone(),
            run.now,
        );
        let state = portfolio_state(run, &policy, &positions, &fills, health.available, &journal)?;
        let ctx = MarketContext {
            symbol: run.ticker.clone(),
            currency: base_currency.clone(),
            fx_rate_to_base: None,
            daily_volume: latest.volume,
            spread_bps: policy.maximum_spread_bps,
            reference_price: Some(latest.close),
            as_of: run.now,
        };
        let decision = engine.evaluate_order(ExecutionMode::Paper, &request, &state, &ctx);
        let candidate = build_candidate(
            run,
            side,
            quantity,
            limit_price,
            &signal,
            request.gross_value().unwrap_or(0.0),
            &base_currency,
        );
        out.set(
            "decision",
            json!({
                "approved": decision.is_approved(),
                "reasons": decision.rejections(),
                "candidate": candidate,
                "request": request,
                "portfolio_state": state,
            }),
        );

        match &decision {
            RiskDecision::Approved => {
                out.line(format!(
                    "risk           APPROVED {side} {quantity:.4} @ {limit_price:.4} (gross {:.2})",
                    candidate.expected_notional
                ));
            }
            RiskDecision::Rejected(reasons) => {
                journal.record_rejected_candidate(&candidate, reasons)?;
                out.line(format!(
                    "risk           REJECTED {side} {quantity:.4} @ {limit_price:.4}"
                ));
                for reason in reasons {
                    out.line(format!("  {reason}"));
                }
            }
        }

        if decision.is_approved() && !run.dry_run {
            match client.place_limit_order(&request).await {
                Ok(status) => {
                    journal.record_order_with_rationale(
                        ExecutionMode::Paper,
                        &status,
                        Some(&candidate.rationale),
                    )?;
                    let refreshed = match client.get_order(&status.order_id).await {
                        Ok(fresh) => {
                            journal.record_order(ExecutionMode::Paper, &fresh)?;
                            fresh
                        }
                        Err(error) => {
                            out.line(format!("order refresh   FAILED: {error}"));
                            status
                        }
                    };
                    out.line(format!(
                        "submitted      {} {} {:.4} @ {:.4} -> {} filled {:.4}",
                        refreshed.order_id,
                        refreshed.side,
                        refreshed.requested_quantity,
                        refreshed.limit_price.unwrap_or(0.0),
                        refreshed.state,
                        refreshed.filled_quantity,
                    ));
                    out.set("submitted", serde_json::to_value(&refreshed)?);
                }
                Err(error) => {
                    out.line(format!("submission     FAILED — {error}"));
                    out.set("submission_error", json!(error.to_string()));
                }
            }
        } else if decision.is_approved() {
            out.line(format!(
                "submission     skipped (--dry-run): would place {side} {quantity:.4} @ {limit_price:.4}"
            ));
        } else {
            out.line("submission     skipped (risk engine refused)");
        }
    }

    let remote = client
        .open_orders()
        .await
        .context("open orders request failed")?;
    reconcile(&journal, &remote, run, &mut out)?;
    close_cycle(
        &mut out,
        &journal,
        &journal_path,
        &book,
        &health,
        run,
        &policy,
        &summary,
        &positions,
        &fills,
    )?;
    Ok(out)
}

fn capital_of(policy: &CapitalPolicy, summary: &AccountSummary) -> f64 {
    policy
        .experimental_capital
        .unwrap_or(summary.total)
        .min(summary.total)
}

fn holding_for(
    run: &PaperCycleRun,
    bars: &[Bar],
    held: Option<&Position>,
    fills: &[Fill],
) -> Option<Holding> {
    let position = held?;
    if position.quantity <= 0.0 {
        return None;
    }
    let opened_at = fills
        .iter()
        .filter(|fill| fill.symbol == run.symbol || fill.symbol == run.ticker)
        .filter(|fill| matches!(fill.side, Side::Buy))
        .map(|fill| fill.timestamp)
        .min();
    let opened_at_index = match opened_at {
        Some(moment) => bars.iter().take_while(|bar| bar.timestamp < moment).count(),
        None => bars.len().saturating_sub(1),
    };
    Some(Holding {
        quantity: position.quantity,
        average_price: position.average_price,
        opened_at_index,
    })
}

fn action_name(action: &Action) -> &'static str {
    match action {
        Action::Nothing => "nothing",
        Action::Enter { .. } => "enter",
        Action::Exit { reason, .. } => reason.as_str(),
    }
}

fn build_candidate(
    run: &PaperCycleRun,
    side: Side,
    quantity: f64,
    limit_price: f64,
    signal: &Option<Signal>,
    expected_notional: f64,
    currency: &str,
) -> TradeCandidate {
    TradeCandidate {
        candidate_id: format!(
            "pc-{}-{}",
            copenhagen_day(run.now).format("%Y%m%d"),
            side.as_str()
        ),
        symbol: run.symbol.clone(),
        side,
        quantity,
        limit_price,
        expected_notional,
        currency: currency.to_string(),
        sma: signal
            .as_ref()
            .and_then(|entry| entry.sma)
            .unwrap_or(limit_price),
        divergence: signal
            .as_ref()
            .and_then(|entry| entry.divergence)
            .unwrap_or(0.0),
        rationale: signal
            .as_ref()
            .map(|entry| entry.rationale.clone())
            .unwrap_or_else(|| "no signal".to_string()),
        created_at: run.now,
        mode: ExecutionMode::Paper,
    }
}

fn portfolio_state(
    run: &PaperCycleRun,
    policy: &CapitalPolicy,
    positions: &[Position],
    fills: &[Fill],
    mybook_available: bool,
    journal: &Journal,
) -> Result<PortfolioState> {
    let day = copenhagen_day(run.now);
    let orders_today = orders_on(journal, ExecutionMode::Paper, day);
    let realised_total = pnl::realised_pnl(fills);
    let realised_today = pnl::realised_on(fills, day);
    let breached = |ceiling: Option<f64>, realised: f64| {
        ceiling.map(|ceiling| -realised >= ceiling).unwrap_or(false)
    };
    Ok(PortfolioState {
        mybook_durable_available: mybook_available,
        total_loss_breached: breached(policy.maximum_total_loss, realised_total),
        daily_loss_breached: breached(policy.maximum_daily_loss, realised_today),
        shutdown_active: run.halt,
        orders_today,
        realised_pnl: realised_total,
        realised_pnl_today: realised_today,
        positions: positions.to_vec(),
    })
}

fn orders_on(journal: &Journal, mode: ExecutionMode, day: NaiveDate) -> u32 {
    journal
        .load_orders()
        .map(|orders| {
            orders
                .into_iter()
                .filter(|entry| entry.mode == mode)
                .filter(|entry| copenhagen_day(entry.status.created_at) == day)
                .count() as u32
        })
        .unwrap_or(0)
}

/// Working orders a shutdown must pull: everything the broker may still fill.
fn orders_to_cancel(working: &[OrderStatus]) -> Vec<&OrderStatus> {
    working
        .iter()
        .filter(|order| !order.state.is_terminal())
        .collect()
}

/// Pull every working order the broker may still fill, journal each cancellation
/// and count what actually left the book. Dry runs report without touching the
/// venue, and a refusal is logged rather than aborting the cycle.
async fn cancel_working_orders(
    client: &dyn Broker,
    journal: &Journal,
    run: &PaperCycleRun,
    out: &mut Rendered,
) -> Result<usize> {
    let working = client
        .open_orders()
        .await
        .context("working orders request failed")?;
    let mut cancelled = 0usize;
    for order in orders_to_cancel(&working) {
        if run.dry_run {
            out.line(format!(
                "shutdown       would cancel {} ({})",
                order.order_id, order.state
            ));
            continue;
        }
        match client.cancel_order(&order.order_id).await {
            Ok(()) => {
                let status = OrderStatus {
                    state: OrderState::Cancelled,
                    updated_at: run.now,
                    status_message: Some("cancelled by shutdown policy".to_string()),
                    ..order.clone()
                };
                journal.record_order(ExecutionMode::Paper, &status)?;
                cancelled += 1;
                out.line(format!("shutdown       cancelled {}", order.order_id));
            }
            Err(error) => {
                out.line(format!(
                    "shutdown       could not cancel {}: {error}",
                    order.order_id
                ));
                out.set(
                    "shutdown_cancel_error",
                    json!({ "order_id": order.order_id, "error": error.to_string() }),
                );
            }
        }
    }
    out.set("shutdown_orders_cancelled", json!(cancelled));
    Ok(cancelled)
}

fn reconcile(
    journal: &Journal,
    remote: &[OrderStatus],
    run: &PaperCycleRun,
    out: &mut Rendered,
) -> Result<()> {
    let local: Vec<OrderStatus> = journal
        .load_orders()?
        .into_iter()
        .filter(|entry| entry.mode == ExecutionMode::Paper)
        .map(|entry| entry.status)
        .collect();
    let report = reconcile_orders(&local, remote);
    journal.record_reconciliation(
        ExecutionMode::Paper,
        run.now,
        local.len(),
        remote.len(),
        &serde_json::to_value(&report)?,
    )?;
    out.line(format!(
        "reconciliation {} ({} local, {} remote)",
        if report.is_consistent() {
            "consistent".to_string()
        } else {
            format!("{} difference(s)", report.drift_count())
        },
        local.len(),
        remote.len()
    ));
    for drift in drift_lines(&report) {
        out.line(format!("  {drift}"));
    }
    out.set("reconciliation", serde_json::to_value(&report)?);
    Ok(())
}

/// Write the day row, mirror the journal to MyBook and finish the output.
#[allow(clippy::too_many_arguments)]
fn close_cycle(
    out: &mut Rendered,
    journal: &Journal,
    journal_path: &Path,
    book: &MyBook,
    health: &MyBookHealth,
    run: &PaperCycleRun,
    policy: &CapitalPolicy,
    summary: &AccountSummary,
    positions: &[Position],
    fills: &[Fill],
) -> Result<()> {
    let day = copenhagen_day(run.now);
    let (commission, fx) = journal.fee_totals()?;
    let rejected_today = journal
        .load_rejected_candidates(usize::MAX)?
        .into_iter()
        .filter(|entry| entry.candidate.mode == ExecutionMode::Paper)
        .filter(|entry| copenhagen_day(entry.candidate.created_at) == day)
        .count() as u32;
    let fills_today = fills
        .iter()
        .filter(|fill| copenhagen_day(fill.timestamp) == day)
        .count() as u32;
    let entry = DailyLogEntry {
        day,
        mode: ExecutionMode::Paper,
        starting_capital: summary.total,
        ending_capital: summary.total,
        realised_pnl: pnl::realised_on(fills, day),
        unrealised_pnl: positions
            .iter()
            .map(|position| position.unrealised_pnl)
            .sum(),
        commission_total: commission,
        fx_fee_total: fx,
        orders_submitted: orders_on(journal, ExecutionMode::Paper, day),
        orders_filled: fills_today,
        candidates_rejected: rejected_today,
        gpu_window_open_at_log: is_gpu_window_open(run.now),
        notes: format!(
            "paper cycle {} via {} ({}{})",
            run.symbol,
            run.ticker,
            policy.shutdown_policy,
            if run.halt { ", halted" } else { "" }
        ),
    };
    journal.record_daily_log(&entry, run.now)?;
    for position in positions {
        journal.upsert_position(position, run.now)?;
    }
    journal.checkpoint()?;

    if health.available {
        match book.replicate_journal_snapshot(journal_path) {
            Ok(snapshot) => {
                out.line(format!(
                    "audit          snapshot {}",
                    snapshot.snapshot.display()
                ));
                out.set("replication", serde_json::to_value(&snapshot)?);
            }
            Err(error) => {
                out.line(format!("audit          replication FAILED — {error}"));
                out.set("replication_error", json!(error.to_string()));
            }
        }
    } else {
        out.line("audit          replication skipped (MyBook unavailable)");
    }

    out.line(format!(
        "day log        {} orders={} fills={} rejected={} realised {:+.2} unrealised {:+.2}",
        day.format("%Y-%m-%d"),
        entry.orders_submitted,
        entry.orders_filled,
        entry.candidates_rejected,
        entry.realised_pnl,
        entry.unrealised_pnl,
    ));
    out.line(format!("journal        {}", journal_path.display()));
    out.set("daily_log", serde_json::to_value(&entry)?);
    Ok(())
}

/// A fixed clock for tests that must not depend on the wall clock.
#[cfg(test)]
pub fn fixed_now() -> DateTime<Utc> {
    use chrono::TimeZone;
    Utc.with_ymd_and_hms(2026, 12, 7, 9, 0, 0).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use lucina_trading_broker::BrokerError;
    use lucina_trading_core::{Fill, OrderState};

    /// A venue that reports the orders it was given, pulls the ones it accepts
    /// and remembers what it was asked to do.
    struct SpyVenue {
        working: Vec<OrderStatus>,
        refusals: Vec<String>,
        unreachable: bool,
        pulled: std::sync::Mutex<Vec<String>>,
    }

    impl SpyVenue {
        fn holding(working: Vec<OrderStatus>) -> Self {
            Self {
                working,
                refusals: Vec::new(),
                unreachable: false,
                pulled: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn pulled(&self) -> Vec<String> {
            self.pulled.lock().unwrap().clone()
        }

        fn refused(mut self, order_id: &str) -> Self {
            self.refusals.push(order_id.to_string());
            self
        }

        fn unreachable(mut self) -> Self {
            self.unreachable = true;
            self
        }
    }

    #[async_trait::async_trait]
    impl Broker for SpyVenue {
        fn mode(&self) -> ExecutionMode {
            ExecutionMode::Paper
        }

        async fn account_summary(&self) -> std::result::Result<AccountSummary, BrokerError> {
            Err(BrokerError::Refused("not part of a shutdown".into()))
        }

        async fn positions(&self) -> std::result::Result<Vec<Position>, BrokerError> {
            Err(BrokerError::Refused("not part of a shutdown".into()))
        }

        async fn open_orders(&self) -> std::result::Result<Vec<OrderStatus>, BrokerError> {
            if self.unreachable {
                return Err(BrokerError::Refused("venue unreachable".into()));
            }
            Ok(self.working.clone())
        }

        async fn place_limit_order(
            &self,
            _req: &OrderRequest,
        ) -> std::result::Result<OrderStatus, BrokerError> {
            Err(BrokerError::Refused(
                "a halted cycle must not submit".into(),
            ))
        }

        async fn cancel_order(&self, order_id: &str) -> std::result::Result<(), BrokerError> {
            if self.refusals.iter().any(|id| id == order_id) {
                return Err(BrokerError::Refused(format!(
                    "{order_id} is not cancellable"
                )));
            }
            self.pulled.lock().unwrap().push(order_id.to_string());
            Ok(())
        }

        async fn get_order(
            &self,
            _order_id: &str,
        ) -> std::result::Result<OrderStatus, BrokerError> {
            Err(BrokerError::Refused("not part of a shutdown".into()))
        }
    }

    #[tokio::test]
    async fn a_halt_pulls_working_orders_and_journals_each_cancellation() {
        let dir = tempfile::TempDir::new().unwrap();
        let run = cycle_run(dir.path(), false, true);
        let venue = SpyVenue::holding(vec![
            order_status("o-1", "SAPd_EQ", OrderState::Pending, 0.0),
            order_status("o-2", "ASMLa_EQ", OrderState::PartiallyFilled, 1.0),
            order_status("o-3", "SAPd_EQ", OrderState::Filled, 5.0),
        ]);
        let journal = Journal::open(run.paths.journal_path()).unwrap();
        let mut out = Rendered::new("paper-cycle", json!({}));

        let cancelled = cancel_working_orders(&venue, &journal, &run, &mut out)
            .await
            .unwrap();

        assert_eq!(cancelled, 2);
        assert_eq!(venue.pulled(), vec!["o-1", "o-2"]);
        assert_eq!(out.value["shutdown_orders_cancelled"], json!(2));
        let rows = journal.load_orders().unwrap();
        let modes = rows
            .iter()
            .map(|row| (row.status.order_id.as_str(), row.mode, row.status.state))
            .collect::<Vec<_>>();
        assert_eq!(
            modes,
            vec![
                ("o-1", ExecutionMode::Paper, OrderState::Cancelled),
                ("o-2", ExecutionMode::Paper, OrderState::Cancelled),
            ]
        );
        assert_eq!(rows[0].status.updated_at, run.now);
        assert!(out
            .lines
            .iter()
            .any(|line| line.contains("cancelled") && line.contains("o-2")));
    }

    #[tokio::test]
    async fn a_dry_run_reports_cancellations_without_touching_the_venue() {
        let dir = tempfile::TempDir::new().unwrap();
        let run = cycle_run(dir.path(), true, true);
        let venue = SpyVenue::holding(vec![order_status(
            "o-1",
            "SAPd_EQ",
            OrderState::Pending,
            0.0,
        )]);
        let journal = Journal::open(run.paths.journal_path()).unwrap();
        let mut out = Rendered::new("paper-cycle", json!({}));

        let cancelled = cancel_working_orders(&venue, &journal, &run, &mut out)
            .await
            .unwrap();

        assert_eq!(cancelled, 0);
        assert!(venue.pulled().is_empty());
        assert!(journal.load_orders().unwrap().is_empty());
        assert!(out.lines[0].contains("would cancel o-1 (pending)"));
    }

    #[tokio::test]
    async fn a_refused_cancellation_is_journaled_as_a_failure_not_a_cancel() {
        let dir = tempfile::TempDir::new().unwrap();
        let run = cycle_run(dir.path(), false, true);
        let venue = SpyVenue::holding(vec![
            order_status("o-1", "SAPd_EQ", OrderState::Pending, 0.0),
            order_status("o-2", "SAPd_EQ", OrderState::Pending, 0.0),
        ])
        .refused("o-1");
        let journal = Journal::open(run.paths.journal_path()).unwrap();
        let mut out = Rendered::new("paper-cycle", json!({}));

        let cancelled = cancel_working_orders(&venue, &journal, &run, &mut out)
            .await
            .unwrap();

        assert_eq!(cancelled, 1);
        assert_eq!(venue.pulled(), vec!["o-2"]);
        let ids = journal
            .load_orders()
            .unwrap()
            .into_iter()
            .map(|row| row.status.order_id)
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["o-2"]);
        assert_eq!(out.value["shutdown_cancel_error"]["order_id"], json!("o-1"));
    }

    #[tokio::test]
    async fn an_unreachable_venue_reports_the_shutdown_could_not_be_enforced() {
        let dir = tempfile::TempDir::new().unwrap();
        let run = cycle_run(dir.path(), false, true);
        let venue = SpyVenue::holding(Vec::new()).unreachable();
        let journal = Journal::open(run.paths.journal_path()).unwrap();
        let mut out = Rendered::new("paper-cycle", json!({}));

        let error = cancel_working_orders(&venue, &journal, &run, &mut out)
            .await
            .expect_err("an unreadable book is not a clean shutdown");
        assert!(error.to_string().contains("working orders request failed"));
        assert!(out.value.get("shutdown_orders_cancelled").is_none());
    }

    /// A policy with every number the commands need. Test data, not a default.
    fn funded_policy(path: &Path) {
        std::fs::write(
            path,
            r#"
base_currency = "EUR"
experimental_capital = 5000.0
maximum_position_size = 1000.0
maximum_daily_loss = 100.0
maximum_total_loss = 400.0
maximum_portfolio_exposure = 3000.0
maximum_order_frequency_per_day = 20
minimum_liquidity_daily_volume = 1000.0
maximum_spread_bps = 50.0
allow_leverage = false
live_authorized = false
authorized_instruments = ["VWCEd_EQ", "SAPd_EQ"]
shutdown_policy = "hold-existing"

[sector_map]
VWCEd_EQ = "global-equities"
"#,
        )
        .unwrap();
    }

    fn csv(days: usize, start_close: f64) -> String {
        let mut text = "date,open,high,low,close,volume\n".to_string();
        let first = Utc.with_ymd_and_hms(2026, 3, 2, 8, 0, 0).unwrap();
        for day in 0..days {
            let close = start_close + day as f64 * 0.25;
            text.push_str(&format!(
                "{date},{c:.2},{:.2},{:.2},{c:.2},250000\n",
                close + 0.6,
                (close - 0.6).max(0.01),
                date = (first + chrono::Duration::days(day as i64)).format("%Y-%m-%d"),
                c = close,
            ));
        }
        text
    }

    #[test]
    fn journal_path_prefers_the_flag_then_the_environment() {
        let explicit = Paths {
            mybook: None,
            journal: Some(PathBuf::from("/somewhere/else.db")),
        };
        assert_eq!(explicit.journal_path(), PathBuf::from("/somewhere/else.db"));

        let dir = tempfile::TempDir::new().unwrap();
        let local = dir.path().join("local.db");
        let previous = std::env::var(JOURNAL_PATH_ENV).ok();
        std::env::set_var(JOURNAL_PATH_ENV, &local);
        let from_env = Paths::default().journal_path();
        match previous {
            Some(value) => std::env::set_var(JOURNAL_PATH_ENV, value),
            None => std::env::remove_var(JOURNAL_PATH_ENV),
        }
        assert_eq!(from_env, local);
        assert_eq!(
            Paths::default().journal_path(),
            PathBuf::from(DEFAULT_JOURNAL_FILE)
        );
    }

    #[test]
    fn status_reports_every_section_and_keeps_live_refused() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("policy.toml");
        funded_policy(&policy);
        let paths = Paths {
            mybook: Some(dir.path().join("absent-mybook")),
            journal: Some(dir.path().join("journal.db")),
        };

        let out = status(Some(&policy), &paths, fixed_now()).unwrap();
        let text = out.render(false);
        for section in [
            "clock",
            "gpu window",
            "eu market",
            "mybook",
            "journal",
            "policy",
        ] {
            assert!(text.contains(section), "missing {section} in\n{text}");
        }
        assert!(text.contains("UNAVAILABLE"), "{text}");
        assert!(text.contains("live     refused"), "{text}");
        assert!(text.contains("backtest accepted"), "{text}");
        assert_eq!(
            out.value["policy"]["modes"]["live"]["accepted"],
            json!(false)
        );
        assert_eq!(
            out.value["policy"]["modes"]["backtest"]["accepted"],
            json!(true)
        );
        assert!(out.value["mybook"]["available"] == json!(false));
        assert!(out.value["gpu_window"]["open"] == json!(true));
        assert!(out.render(true).starts_with('{'));
        assert_eq!(out.value["command"], json!("status"));
    }

    #[test]
    fn status_names_the_timezone_on_both_window_edges() {
        let dir = tempfile::TempDir::new().unwrap();
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(dir.path().join("journal.db")),
        };
        let line_at = |utc: DateTime<Utc>| {
            status(None, &paths, utc)
                .unwrap()
                .render(false)
                .lines()
                .find(|line| line.starts_with("gpu window"))
                .unwrap_or_default()
                .to_string()
        };
        // 2026-12-07 06:00 UTC is 07:00 CET: closed, and opens 08:00 the same morning.
        assert_eq!(
            line_at(Utc.with_ymd_and_hms(2026, 12, 7, 6, 0, 0).unwrap()),
            "gpu window     closed — next opens 2026-12-07 08:00:00 Europe/Copenhagen"
        );
        // 2026-12-07 23:30 UTC is 00:30 CET the next morning: closed.
        assert_eq!(
            line_at(Utc.with_ymd_and_hms(2026, 12, 7, 23, 30, 0).unwrap()),
            "gpu window     closed — next opens 2026-12-08 08:00:00 Europe/Copenhagen"
        );
        // 2026-12-07 09:00 UTC is 10:00 CET: open.
        assert_eq!(
            line_at(fixed_now()),
            "gpu window     OPEN — closes 23:00 Europe/Copenhagen"
        );
    }

    #[test]
    fn status_without_a_policy_is_not_an_error() {
        let dir = tempfile::TempDir::new().unwrap();
        let paths = Paths {
            mybook: Some(dir.path().to_path_buf()),
            journal: Some(dir.path().join("journal.db")),
        };
        let out = status(None, &paths, fixed_now()).unwrap();
        assert!(out.render(false).contains("none supplied"));
        assert_eq!(out.value["policy"]["supplied"], json!(false));
    }

    #[test]
    fn ingest_needs_a_writable_archive() {
        let dir = tempfile::TempDir::new().unwrap();
        let input = dir.path().join("bars.csv");
        std::fs::write(&input, csv(20, 100.0)).unwrap();
        let paths = Paths {
            mybook: Some(dir.path().join("not-mounted")),
            journal: None,
        };
        let error = ingest_csv("VWCEd_EQ", &input, None, &paths, false).unwrap_err();
        assert!(error.to_string().contains("MyBook"), "{error}");
        assert!(error.to_string().contains("nothing was written"), "{error}");
    }

    #[test]
    fn ingest_archives_and_reingests_without_duplicates() {
        let dir = tempfile::TempDir::new().unwrap();
        let input = dir.path().join("bars.csv");
        std::fs::write(&input, csv(30, 100.0)).unwrap();
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: None,
        };
        std::fs::create_dir_all(dir.path().join("mybook")).unwrap();

        let first = ingest_csv("VWCEd_EQ", &input, Some("EUR"), &paths, false).unwrap();
        assert_eq!(first.value["rows_parsed"], json!(30));
        assert_eq!(first.value["bars_now_stored"], json!(30));
        assert_eq!(first.value["currency"], json!("EUR"));
        assert!(first.render(false).contains("VWCEd_EQ"));

        let second = ingest_csv("VWCEd_EQ", &input, Some("EUR"), &paths, false).unwrap();
        assert_eq!(
            second.value["bars_added"],
            json!(0),
            "identical rows add nothing"
        );
        assert_eq!(second.value["bars_now_stored"], json!(30));

        let longer = dir.path().join("more.csv");
        std::fs::write(&longer, csv(35, 100.0)).unwrap();
        let third = ingest_csv("VWCEd_EQ", &longer, Some("EUR"), &paths, false).unwrap();
        assert_eq!(third.value["bars_now_stored"], json!(35));

        let book = paths.mybook();
        assert_eq!(book.bar_count("VWCEd_EQ").unwrap(), 35);
        let bars = book.load_bars("VWCEd_EQ").unwrap();
        assert_eq!(bars[0].currency.as_deref(), Some("EUR"));
        assert!(bars
            .windows(2)
            .all(|pair| pair[0].timestamp <= pair[1].timestamp));
    }

    /// A CSV of intraday rows carries several bars per UTC day. The default daily
    /// path collapses them to one bar per day; `--intraday` keeps every timestamp.
    #[test]
    fn ingest_csv_keeps_every_intraday_timestamp_only_when_asked() {
        let dir = tempfile::TempDir::new().unwrap();
        let mybook = dir.path().join("mybook");
        std::fs::create_dir_all(&mybook).unwrap();
        let input = dir.path().join("hours.csv");
        // Two bars on each of three UTC days, stamped at 00:00 and 08:00.
        let mut text = "date,open,high,low,close,volume\n".to_string();
        let first = Utc.with_ymd_and_hms(2026, 3, 2, 0, 0, 0).unwrap();
        for day in 0..3 {
            for (hour, close) in [(0u32, 100.0), (8, 101.0)] {
                let moment = first + chrono::Duration::days(day as i64)
                    + chrono::Duration::hours(hour as i64);
                text.push_str(&format!(
                    "{},{:.2},{:.2},{:.2},{:.2},250000\n",
                    moment.format("%Y-%m-%dT%H:%M:%SZ"),
                    close - 0.4,
                    close + 0.6,
                    close - 0.8,
                    close,
                ));
            }
        }
        std::fs::write(&input, text).unwrap();

        let daily = Paths {
            mybook: Some(dir.path().join("daily")),
            journal: None,
        };
        std::fs::create_dir_all(daily.mybook.as_ref().unwrap()).unwrap();
        let collapsed = ingest_csv("VWCEd_EQ", &input, Some("EUR"), &daily, false).unwrap();
        assert_eq!(collapsed.value["rows_parsed"], json!(6));
        assert_eq!(collapsed.value["intraday"], json!(false));
        assert_eq!(
            collapsed.value["bars_now_stored"],
            json!(3),
            "the daily path keeps one bar per UTC day"
        );
        assert_eq!(
            collapsed.value["bars_added"],
            json!(3),
            "three of the six rows are the same UTC day as another"
        );

        let intraday = Paths {
            mybook: Some(dir.path().join("intraday")),
            journal: None,
        };
        std::fs::create_dir_all(intraday.mybook.as_ref().unwrap()).unwrap();
        let kept = ingest_csv("VWCEd_EQ", &input, Some("EUR"), &intraday, true).unwrap();
        assert_eq!(kept.value["rows_parsed"], json!(6));
        assert_eq!(kept.value["intraday"], json!(true));
        assert_eq!(
            kept.value["bars_now_stored"],
            json!(6),
            "every timestamp is stored"
        );
        assert_eq!(kept.value["bars_collapsed"], json!(0));
        assert_eq!(kept.value["bars_added"], json!(6));

        let stored = intraday.mybook().load_bars("VWCEd_EQ").unwrap();
        assert_eq!(stored.len(), 6);
        let stamps: Vec<String> = stored
            .iter()
            .map(|bar| bar.timestamp.format("%Y-%m-%dT%H:%M:%S").to_string())
            .collect();
        assert_eq!(
            stamps,
            vec![
                "2026-03-02T00:00:00",
                "2026-03-02T08:00:00",
                "2026-03-03T00:00:00",
                "2026-03-03T08:00:00",
                "2026-03-04T00:00:00",
                "2026-03-04T08:00:00",
            ]
        );

        // Re-ingesting the same hours adds nothing: the archive is keyed by timestamp.
        let again = ingest_csv("VWCEd_EQ", &input, Some("EUR"), &intraday, true).unwrap();
        assert_eq!(again.value["bars_added"], json!(0));
        assert_eq!(again.value["bars_now_stored"], json!(6));

        // Incremental batch: 1 overlapping timestamp + 2 new timestamps on the same day.
        let incremental_csv = dir.path().join("incremental.csv");
        std::fs::write(
            &incremental_csv,
            "date,open,high,low,close,volume\n             2026-03-04T08:00:00Z,100.60,101.60,100.20,101.00,250000\n             2026-03-04T16:00:00Z,101.60,102.60,101.20,102.00,250000\n             2026-03-05T00:00:00Z,102.60,103.60,102.20,103.00,250000\n",
        )
        .unwrap();
        let inc = ingest_csv("VWCEd_EQ", &incremental_csv, Some("EUR"), &intraday, true).unwrap();
        assert_eq!(inc.value["bars_added"], json!(2));
        assert_eq!(inc.value["bars_updated"], json!(1));
        assert_eq!(inc.value["bars_collapsed"], json!(0));
        assert_eq!(inc.value["bars_now_stored"], json!(8));
    }

    #[test]
    fn a_backtest_policy_must_name_its_capital() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("template.toml");
        std::fs::write(
            &policy,
            "base_currency = \"EUR\"\nallow_leverage = false\nauthorized_instruments = [\"VWCEd_EQ\"]\n",
        )
        .unwrap();
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(dir.path().join("journal.db")),
        };
        let run = BacktestRun {
            symbol: "VWCEd_EQ".to_string(),
            benchmark: None,
            policy_path: policy.clone(),
            synthetic_demo: true,
            bars: 120,
            seed: 7,
            costs: CostModel::default(),
            profile: BnfProfile::Baseline,
            paths: paths.clone(),
            now: fixed_now(),
        };
        let error = backtest(&run).unwrap_err();
        assert!(
            error.to_string().contains("experimental_capital"),
            "{error}"
        );
        assert!(
            !paths.journal_path().exists(),
            "no journal for a refused run"
        );
    }

    #[test]
    fn a_levered_policy_is_refused_before_any_work() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("levered.toml");
        std::fs::write(
            &policy,
            "base_currency = \"EUR\"\nexperimental_capital = 500.0\nallow_leverage = true\n",
        )
        .unwrap();
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(dir.path().join("journal.db")),
        };
        let run = BacktestRun {
            symbol: "VWCEd_EQ".to_string(),
            benchmark: None,
            policy_path: policy.clone(),
            synthetic_demo: true,
            bars: 60,
            seed: 7,
            costs: CostModel::default(),
            profile: BnfProfile::Baseline,
            paths: paths.clone(),
            now: fixed_now(),
        };
        let error = backtest(&run).unwrap_err();
        assert!(error.to_string().contains("allow_leverage"), "{error}");
    }

    #[test]
    fn a_synthetic_backtest_journals_and_repeats_exactly() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("policy.toml");
        funded_policy(&policy);
        let journal_path = dir.path().join("journal.db");
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(journal_path.clone()),
        };
        std::fs::create_dir_all(dir.path().join("mybook")).unwrap();
        let run = BacktestRun {
            symbol: "VWCEd_EQ".to_string(),
            benchmark: None,
            policy_path: policy.clone(),
            synthetic_demo: true,
            bars: 200,
            seed: 11,
            costs: CostModel {
                commission_per_order: 1.0,
                spread_bps: 10.0,
                slippage_bps: 5.0,
                fx_fee_bps: 0.0,
                fee_bps: 0.0,
            },
            profile: BnfProfile::Baseline,
            paths: paths.clone(),
            now: fixed_now(),
        };

        let out = backtest(&run).unwrap();
        let text = out.render(false);
        assert!(text.contains("backtest VWCEd_EQ over 200 bars"), "{text}");
        // 16 = 8 round trips: unreached DAY exits now expire and are re-placed (LTSIM-01)
        assert!(
            out.value["report"]["costs"]["commission"].as_f64() == Some(16.0),
            "{}",
            out.value["report"]["costs"]
        );
        assert!(!text.contains("modelled costs are zero"), "{text}");
        assert_eq!(out.value["bars_available"], json!(200));
        assert_eq!(
            out.value["data_source"],
            json!("synthetic-demo(days=200, seed=11)")
        );

        let journal = Journal::open(&journal_path).unwrap();
        let health = journal.health();
        assert!(health.orders > 0, "orders must be journaled");
        assert!(health.fills > 0, "fills must be journaled");
        assert!(health.observations > 0);
        assert!(health.daily_logbook > 0);
        assert_eq!(health.journal_mode.to_ascii_lowercase(), "wal");
        assert_eq!(health.synchronous, 2, "synchronous = FULL");

        let report = &out.value["report"];
        assert_eq!(report["mode"], json!("backtest"));
        assert_eq!(report["starting_capital"], json!(5000.0));
        assert!(report["ending_capital"].as_f64().unwrap().is_finite());
        assert!(report["total_costs"].as_f64().unwrap() > 0.0);

        let replay = backtest(&run).unwrap();
        assert_eq!(replay.value["report"], out.value["report"]);
    }

    #[test]
    fn a_percentage_fee_is_charged_per_fill_and_itemised() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("policy.toml");
        funded_policy(&policy);
        std::fs::create_dir_all(dir.path().join("mybook")).unwrap();
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(dir.path().join("fee.db")),
        };
        let run = BacktestRun {
            symbol: "VWCEd_EQ".to_string(),
            benchmark: None,
            policy_path: policy,
            synthetic_demo: true,
            bars: 200,
            seed: 11,
            costs: CostModel {
                commission_per_order: 0.0,
                spread_bps: 0.0,
                slippage_bps: 0.0,
                fx_fee_bps: 0.0,
                fee_bps: 250.0,
            },
            profile: BnfProfile::Baseline,
            paths,
            now: fixed_now(),
        };

        let out = backtest(&run).unwrap();
        assert_eq!(out.value["cost_model"]["fee_bps"], json!(250.0));
        let costs = &out.value["report"]["costs"];
        let fee = costs["fee"].as_f64().unwrap();
        assert!(fee > 0.0, "2.5% of every fill has to show up: {costs}");
        assert_eq!(costs["commission"], json!(0.0), "nothing else was charged");
        assert!(
            (out.value["report"]["total_costs"].as_f64().unwrap() - fee).abs() < 1e-6,
            "the toll is the whole cost of this run: {}",
            out.value["report"]["total_costs"]
        );
        assert!(
            !out.render(false).contains("modelled costs are zero"),
            "a percentage toll is not frictionless"
        );
    }

    #[test]
    fn a_disconnected_archive_pauses_every_order() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("policy.toml");
        funded_policy(&policy);
        let paths = Paths {
            mybook: Some(dir.path().join("unmounted")),
            journal: Some(dir.path().join("journal.db")),
        };
        let run = BacktestRun {
            symbol: "VWCEd_EQ".to_string(),
            benchmark: None,
            policy_path: policy.clone(),
            synthetic_demo: true,
            bars: 200,
            seed: 11,
            costs: CostModel::default(),
            profile: BnfProfile::Baseline,
            paths,
            now: fixed_now(),
        };
        let out = backtest(&run).unwrap();
        let report = &out.value["report"];
        assert_eq!(report["orders_submitted"], json!(0));
        assert!(report["rejected_candidates"].as_u64().unwrap() > 0);
        assert_eq!(
            report["ending_capital"],
            json!(5000.0),
            "nothing was traded"
        );
        assert!(out.render(false).contains("pausing all new orders"));
        assert!(
            out.render(false).contains("audit          skipped"),
            "{}",
            out.render(false)
        );
    }

    #[test]
    fn backtest_prefers_archived_bars_and_warns_when_there_are_none() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("policy.toml");
        funded_policy(&policy);
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(dir.path().join("journal.db")),
        };
        std::fs::create_dir_all(dir.path().join("mybook")).unwrap();
        let run = BacktestRun {
            symbol: "SAPd_EQ".to_string(),
            benchmark: Some("VWCEd_EQ".to_string()),
            policy_path: policy.clone(),
            synthetic_demo: false,
            bars: DEFAULT_SYNTHETIC_BARS,
            seed: DEFAULT_SYNTHETIC_SEED,
            costs: CostModel::default(),
            profile: BnfProfile::Baseline,
            paths: paths.clone(),
            now: fixed_now(),
        };
        let error = backtest(&run).unwrap_err();
        assert!(error.to_string().contains("no archived bars"), "{error}");

        let input = dir.path().join("sap.csv");
        std::fs::write(&input, csv(120, 200.0)).unwrap();
        ingest_csv("SAPd_EQ", &input, Some("EUR"), &paths, false).unwrap();
        let error = backtest(&run).unwrap_err();
        assert!(
            error.to_string().contains("benchmark VWCEd_EQ"),
            "{error} — the benchmark must be reported as missing"
        );
    }

    #[test]
    fn costs_default_to_zero_and_say_so() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy = dir.path().join("policy.toml");
        funded_policy(&policy);
        let paths = Paths {
            mybook: Some(dir.path().join("mybook")),
            journal: Some(dir.path().join("journal.db")),
        };
        let run = BacktestRun {
            symbol: "VWCEd_EQ".to_string(),
            benchmark: None,
            policy_path: policy.clone(),
            synthetic_demo: true,
            bars: 80,
            seed: 3,
            costs: CostModel::default(),
            profile: BnfProfile::Baseline,
            paths: paths.clone(),
            now: fixed_now(),
        };
        let out = backtest(&run).unwrap();
        assert!(out.render(false).contains("modelled costs are zero"));
        assert_eq!(out.value["cost_model"]["commission_per_order"], json!(0.0));
    }

    #[test]
    fn cphagen_is_used_for_the_logbook_day() {
        let late = Utc.with_ymd_and_hms(2026, 3, 30, 22, 0, 0).unwrap();
        assert_eq!(
            copenhagen_day(late),
            NaiveDate::from_ymd_opt(2026, 3, 31).unwrap(),
            "22:00 UTC is already midnight in Copenhagen"
        );
        let morning = Utc.with_ymd_and_hms(2026, 12, 7, 8, 30, 0).unwrap();
        assert_eq!(
            copenhagen_day(morning),
            NaiveDate::from_ymd_opt(2026, 12, 7).unwrap()
        );
    }

    fn position(quantity: f64) -> Position {
        Position {
            symbol: "SAPd_EQ".to_string(),
            quantity,
            average_price: 210.0,
            current_price: Some(200.0),
            market_value: quantity * 200.0,
            unrealised_pnl: -10.0 * quantity,
            currency: "EUR".to_string(),
        }
    }

    fn cycle_run(dir: &Path, dry_run: bool, halt: bool) -> PaperCycleRun {
        PaperCycleRun {
            symbol: "SAPd_EQ".to_string(),
            ticker: "SAPd_EQ".to_string(),
            policy_path: dir.join("policy.toml"),
            dry_run,
            halt,
            paths: Paths {
                mybook: Some(dir.join("mybook")),
                journal: Some(dir.join("journal.db")),
            },
            now: fixed_now(),
        }
    }

    #[test]
    fn holding_follows_the_earliest_buy_when_the_journal_knows_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let run = cycle_run(dir.path(), true, false);
        let first = Utc.with_ymd_and_hms(2026, 3, 2, 8, 0, 0).unwrap();
        let bars: Vec<Bar> = (0..40)
            .map(|index| Bar {
                symbol: "SAPd_EQ".to_string(),
                timestamp: first + chrono::Duration::days(index as i64),
                open: 200.0,
                high: 201.0,
                low: 199.0,
                close: 200.0,
                volume: 250_000.0,
                currency: Some("EUR".to_string()),
            })
            .collect();
        let fill = Fill {
            fill_id: "f-1".to_string(),
            order_id: "o-1".to_string(),
            symbol: "SAPd_EQ".to_string(),
            side: Side::Buy,
            quantity: 3.0,
            price: 210.0,
            commission: 1.0,
            fx_fee: 0.0,
            currency: "EUR".to_string(),
            timestamp: bars[4].timestamp,
        };

        let holding = holding_for(
            &run,
            &bars,
            Some(&position(3.0)),
            std::slice::from_ref(&fill),
        )
        .unwrap();
        assert_eq!(holding.opened_at_index, 4);
        assert_eq!(holding.quantity, 3.0);
        assert_eq!(holding.average_price, 210.0);

        let unknown = holding_for(&run, &bars, Some(&position(3.0)), &[]).unwrap();
        assert_eq!(unknown.opened_at_index, bars.len() - 1);
        assert!(holding_for(&run, &bars, None, &[fill]).is_none());
        assert!(holding_for(&run, &bars, Some(&position(0.0)), &[]).is_none());
    }

    #[test]
    fn portfolio_state_uses_the_journal_for_loss_breaches() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy_path = dir.path().join("policy.toml");
        funded_policy(&policy_path);
        let policy = CapitalPolicy::load(&policy_path).unwrap();
        let journal = Journal::open(dir.path().join("journal.db")).unwrap();
        let run = cycle_run(dir.path(), false, true);

        let buy = Fill {
            fill_id: "f-1".to_string(),
            order_id: "o-1".to_string(),
            symbol: "SAPd_EQ".to_string(),
            side: Side::Buy,
            quantity: 10.0,
            price: 210.0,
            commission: 0.0,
            fx_fee: 0.0,
            currency: "EUR".to_string(),
            timestamp: run.now - chrono::Duration::days(3),
        };
        let mut sell = buy.clone();
        sell.fill_id = "f-2".to_string();
        sell.side = Side::Sell;
        sell.price = 150.0;
        sell.timestamp = run.now - chrono::Duration::days(2);
        let fills = vec![buy, sell];

        let state =
            portfolio_state(&run, &policy, &[position(0.0)], &fills, true, &journal).unwrap();
        assert!(state.shutdown_active, "--halt arms the shutdown rule");
        assert!(state.total_loss_breached, "600 lost against a 400 ceiling");
        assert!(
            !state.daily_loss_breached,
            "the loss landed on an earlier day"
        );
        assert_eq!(state.realised_pnl, -600.0);
        assert_eq!(state.orders_today, 0);

        let paused = portfolio_state(&run, &policy, &[], &[], false, &journal).unwrap();
        assert!(!paused.mybook_durable_available);
    }

    #[test]
    fn capital_of_never_exceeds_the_account_or_the_policy() {
        let dir = tempfile::TempDir::new().unwrap();
        let policy_path = dir.path().join("policy.toml");
        funded_policy(&policy_path);
        let policy = CapitalPolicy::load(&policy_path).unwrap();
        let summary = AccountSummary {
            currency: "EUR".to_string(),
            cash: 400.0,
            equities: 0.0,
            total: 400.0,
            available_cash_to_trade: 400.0,
            margin_exposure: 0.0,
        };
        assert_eq!(capital_of(&policy, &summary), 400.0);

        let rich = AccountSummary {
            total: 50_000.0,
            cash: 50_000.0,
            available_cash_to_trade: 50_000.0,
            ..summary
        };
        assert_eq!(capital_of(&policy, &rich), 5_000.0);
    }

    #[test]
    fn a_candidate_carries_the_signal_rationale() {
        let dir = tempfile::TempDir::new().unwrap();
        let run = cycle_run(dir.path(), false, false);
        let signal = Signal {
            action: Action::Enter { limit_price: 190.0 },
            close: 190.0,
            sma: Some(210.0),
            divergence: Some(-0.0952),
            rationale: "buying the dip".to_string(),
        };
        let candidate = build_candidate(&run, Side::Buy, 2.0, 190.0, &Some(signal), 380.0, "EUR");
        assert_eq!(candidate.candidate_id, "pc-20261207-buy");
        assert_eq!(candidate.symbol, "SAPd_EQ");
        assert_eq!(candidate.rationale, "buying the dip");
        assert_eq!(candidate.currency, "EUR");
        assert_eq!(candidate.mode, ExecutionMode::Paper);
        assert!((candidate.sma - 210.0).abs() < 1e-9);

        let blank = build_candidate(&run, Side::Sell, 1.0, 200.0, &None, 200.0, "eur");
        assert_eq!(blank.rationale, "no signal");
        assert_eq!(blank.sma, 200.0);
        assert!(blank.candidate_id.ends_with("-sell"));
    }
    fn order_status(id: &str, symbol: &str, state: OrderState, filled: f64) -> OrderStatus {
        OrderStatus {
            order_id: id.to_string(),
            client_order_id: Some(format!("lucina-{id}")),
            symbol: symbol.to_string(),
            side: Side::Buy,
            order_type: lucina_trading_core::OrderType::Limit,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            requested_quantity: 5.0,
            filled_quantity: filled,
            limit_price: Some(100.0),
            stop_price: None,
            average_fill_price: (filled > 0.0).then_some(99.5),
            state,
            status_message: None,
            created_at: fixed_now(),
            updated_at: fixed_now(),
        }
    }

    #[test]
    fn reconciliation_is_journaled_and_described() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("mybook")).unwrap();
        let journal = Journal::open(dir.path().join("journal.db")).unwrap();
        let run = cycle_run(dir.path(), false, false);
        let mut out = Rendered::new("paper-cycle", json!({}));

        let local = order_status("o-1", "SAPd_EQ", OrderState::Pending, 0.0);
        journal.record_order(ExecutionMode::Paper, &local).unwrap();
        let remote = vec![order_status("o-1", "SAPd_EQ", OrderState::Filled, 5.0)];
        reconcile(&journal, &remote, &run, &mut out).unwrap();

        let text = out.render(false);
        assert!(text.contains("reconciliation"), "{text}");
        assert!(
            out.value["reconciliation"]["new_fills"]
                .as_array()
                .unwrap()
                .len()
                == 1
        );
        assert_eq!(journal.health().reconciliations, 1);

        let lines = drift_lines(&reconcile_orders(std::slice::from_ref(&local), &remote));
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("new fills o-1 SAPd_EQ"), "{}", lines[0]);
    }

    #[test]
    fn a_cycle_writes_the_day_row_and_replicates_the_journal() {
        let dir = tempfile::TempDir::new().unwrap();
        let mybook = dir.path().join("mybook");
        std::fs::create_dir_all(&mybook).unwrap();
        let journal_path = dir.path().join("journal.db");
        let journal = Journal::open(&journal_path).unwrap();
        let book = MyBook::new(&mybook);
        let health = book.check_health();
        let run = cycle_run(dir.path(), true, false);
        let policy_path = dir.path().join("policy.toml");
        funded_policy(&policy_path);
        let policy = CapitalPolicy::load(&policy_path).unwrap();
        let mut out = Rendered::new("paper-cycle", json!({}));

        journal
            .record_order(
                ExecutionMode::Paper,
                &order_status("o-9", "SAPd_EQ", OrderState::Filled, 5.0),
            )
            .unwrap();
        let summary = AccountSummary {
            currency: "EUR".to_string(),
            cash: 1_000.0,
            equities: 500.0,
            total: 1_500.0,
            available_cash_to_trade: 1_000.0,
            margin_exposure: 0.0,
        };
        let positions = vec![position(5.0)];
        close_cycle(
            &mut out,
            &journal,
            &journal_path,
            &book,
            &health,
            &run,
            &policy,
            &summary,
            &positions,
            &[],
        )
        .unwrap();

        let text = out.render(false);
        assert!(text.contains("audit          snapshot"), "{text}");
        assert!(
            text.contains("day log        2026-12-07 orders=1"),
            "{text}"
        );
        assert!(text.contains("unrealised -50.00"), "{text}");
        let days = journal.load_daily_log().unwrap();
        assert_eq!(days.len(), 1);
        assert_eq!(days[0].mode, ExecutionMode::Paper);
        assert_eq!(days[0].orders_submitted, 1);
        assert_eq!(days[0].starting_capital, 1_500.0);
        assert!(days[0].gpu_window_open_at_log);
        assert_eq!(journal.health().positions, 1);

        assert!(
            mybook.join("backups").read_dir().unwrap().count() >= 1,
            "the snapshot must land on the archive"
        );
    }

    #[test]
    fn a_degraded_archive_reports_no_snapshot() {
        let dir = tempfile::TempDir::new().unwrap();
        let journal_path = dir.path().join("journal.db");
        let journal = Journal::open(&journal_path).unwrap();
        let book = MyBook::new(dir.path().join("unmounted"));
        let health = book.check_health();
        let run = cycle_run(dir.path(), true, false);
        let policy_path = dir.path().join("policy.toml");
        funded_policy(&policy_path);
        let policy = CapitalPolicy::load(&policy_path).unwrap();
        let mut out = Rendered::new("paper-cycle", json!({}));
        close_cycle(
            &mut out,
            &journal,
            &journal_path,
            &book,
            &health,
            &run,
            &policy,
            &AccountSummary {
                currency: "EUR".to_string(),
                cash: 10.0,
                equities: 0.0,
                total: 10.0,
                available_cash_to_trade: 10.0,
                margin_exposure: 0.0,
            },
            &[],
            &[],
        )
        .unwrap();
        let text = out.render(false);
        assert!(text.contains("replication skipped"), "{text}");
        assert!(journal.load_daily_log().unwrap().len() == 1);
    }

    #[test]
    fn a_halt_pulls_every_order_the_broker_might_still_fill() {
        let working = vec![
            order_status("o-1", "SAPd_EQ", OrderState::Pending, 0.0),
            order_status("o-2", "SAPd_EQ", OrderState::PartiallyFilled, 1.0),
            order_status("o-3", "SAPd_EQ", OrderState::Filled, 5.0),
            order_status("o-4", "SAPd_EQ", OrderState::Cancelled, 0.0),
            order_status("o-5", "SAPd_EQ", OrderState::Rejected, 0.0),
        ];
        let ids = orders_to_cancel(&working)
            .into_iter()
            .map(|order| order.order_id.clone())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["o-1", "o-2"]);
        assert!(orders_to_cancel(&[]).is_empty());
    }

    #[test]
    fn positions_and_actions_render_compactly() {
        assert_eq!(describe_positions(&[]), "flat");
        let text = describe_positions(&[position(4.0)]);
        assert!(text.contains("SAPd_EQ 4.0000@210.0000"), "{text}");
        assert!(text.contains("value 800.00"), "{text}");
        assert_eq!(action_name(&Action::Nothing), "nothing");
        assert_eq!(action_name(&Action::Enter { limit_price: 1.0 }), "enter");
        assert_eq!(
            action_name(&Action::Exit {
                reason: lucina_trading_strategy::ExitReason::StopLoss,
                limit_price: 1.0,
            }),
            "stop-loss"
        );
    }

    #[test]
    fn a_non_object_result_still_renders_as_json() {
        let out = Rendered::new("x", json!("plain string"));
        assert_eq!(out.value["result"], json!("plain string"));
        assert_eq!(out.value["command"], json!("x"));
        let mut with_lines = out.clone();
        with_lines.line("hello");
        assert_eq!(with_lines.render(false), "hello");
        assert!(with_lines.render(true).contains("\"result\""));
    }

    async fn bitvavo_feed() -> wiremock::MockServer {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/balance"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "EUR", "available": "1000.25", "inOrder": "99.75"},
                {"symbol": "BTC", "available": "0.5", "inOrder": "0.5"},
                {"symbol": "ADA", "available": "10", "inOrder": "0"},
                {"available": "5"}
            ])))
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/ticker/price"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "price": "46855.68"},
                {"market": "DOGE-EUR", "price": "0.05"}
            ])))
            .mount(&server)
            .await;
        server
    }

    fn paper_bitvavo(base_url: &str) -> BitvavoClient {
        BitvavoClient::paper(BitvavoCredentials::new("test-key", "test-secret"))
            .with_base_url(base_url)
    }

    #[tokio::test]
    async fn the_bitvavo_balance_is_read_and_priced_without_touching_the_account() {
        let server = bitvavo_feed().await;
        let out = bitvavo_balance_of(&paper_bitvavo(&server.uri()))
            .await
            .unwrap();

        assert_eq!(out.value["venue"], json!("bitvavo"));
        assert_eq!(out.value["mode"], json!("paper"));
        // The fourth row names no asset, so nothing is invented for it.
        let assets = out.value["assets"].as_array().unwrap();
        assert_eq!(assets.len(), 3, "{assets:?}");
        let eur = &assets[0];
        assert_eq!(eur["symbol"], json!("EUR"));
        assert_eq!(eur["available"], json!(1000.25));
        assert_eq!(eur["in_order"], json!(99.75));
        assert_eq!(eur["price_eur"], json!(1.0), "EUR is the account currency");
        assert_eq!(eur["value_eur"], json!(1100.0));
        let btc = &assets[1];
        assert_eq!(btc["held"], json!(1.0));
        assert_eq!(btc["price_eur"], json!(46855.68));
        assert!(
            (btc["value_eur"].as_f64().unwrap() - 46855.68).abs() < 1e-6,
            "{btc}"
        );
        // ADA has no ticker row: it is listed, valued at zero and named as unpriced.
        assert_eq!(assets[2]["price_eur"], serde_json::Value::Null);
        assert_eq!(assets[2]["value_eur"], json!(0.0));
        assert_eq!(out.value["unpriced"], json!(["ADA"]));
        assert!(
            (out.value["total_value_eur"].as_f64().unwrap() - 47955.68).abs() < 1e-6,
            "{}",
            out.value["total_value_eur"]
        );

        let text = out.render(false);
        assert!(text.contains("read-only"), "{text}");
        assert!(text.contains("no ticker price"), "{text}");

        let requests = server.received_requests().await.unwrap();
        let paths: Vec<String> = requests
            .iter()
            .map(|request| request.url.path().to_string())
            .collect();
        assert_eq!(paths, vec!["/balance", "/ticker/price"]);
        let signed = requests
            .iter()
            .find(|request| request.url.path() == "/balance")
            .unwrap();
        assert_eq!(
            signed
                .headers
                .get("bitvavo-access-key")
                .expect("the balance read is signed")
                .to_str()
                .unwrap(),
            "test-key"
        );
    }

    #[tokio::test]
    async fn the_balance_output_never_carries_a_credential() {
        let server = bitvavo_feed().await;
        let out = bitvavo_balance_of(&paper_bitvavo(&server.uri()))
            .await
            .unwrap();
        assert!(out.render(false).contains("EUR"));
        for rendered in [out.render(false), out.render(true)] {
            assert!(!rendered.contains("test-key"), "{rendered}");
            assert!(!rendered.contains("test-secret"), "{rendered}");
        }
        let debug = format!("{:?}", BitvavoCredentials::new("test-key", "test-secret"));
        assert!(!debug.contains("test-secret"), "{debug}");
    }
}
