//! Local SSD execution journal.
//!
//! Every decision the pipeline makes is written here before anything else, so a
//! run can always be reconstructed after the fact. SQLite runs in WAL mode with
//! `synchronous = FULL`: an acknowledged write survives a power cut, and a
//! disconnected MyBook can never take the journal down with it.

use std::path::{Path, PathBuf};

use chrono::{DateTime, NaiveDate, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use lucina_trading_core::{
    DailyLogEntry, ExecutionMode, Fill, MarketObservation, OrderState, OrderStatus, OrderType,
    Position, RejectionReason, Side, TimeValidity, TradeCandidate,
};

/// Errors surfaced by the journal.
#[derive(Debug, Error)]
pub enum JournalError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("cannot access the journal: {0}")]
    Io(#[from] std::io::Error),
    #[error("cannot encode journal payload: {0}")]
    Json(#[from] serde_json::Error),
    #[error("cannot parse stored timestamp: {0}")]
    Time(#[from] chrono::ParseError),
    #[error("journal row is malformed: {0}")]
    Corrupt(String),
}

pub type Result<T> = std::result::Result<T, JournalError>;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS orders (
    order_id           TEXT PRIMARY KEY,
    client_order_id    TEXT,
    symbol             TEXT NOT NULL,
    side               TEXT NOT NULL,
    order_type         TEXT NOT NULL,
    time_validity      TEXT NOT NULL,
    requested_quantity REAL NOT NULL,
    filled_quantity    REAL NOT NULL,
    limit_price        REAL,
    stop_price         REAL,
    average_fill_price REAL,
    state              TEXT NOT NULL,
    status_message     TEXT,
    rationale          TEXT,
    currency           TEXT NOT NULL,
    mode               TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_symbol ON orders (symbol);
CREATE INDEX IF NOT EXISTS idx_orders_state ON orders (state);

CREATE TABLE IF NOT EXISTS fills (
    fill_id     TEXT PRIMARY KEY,
    order_id    TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    side        TEXT NOT NULL,
    quantity    REAL NOT NULL,
    price       REAL NOT NULL,
    commission  REAL NOT NULL,
    fx_fee      REAL NOT NULL,
    currency    TEXT NOT NULL,
    mode        TEXT NOT NULL,
    traded_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fills_order ON fills (order_id);

CREATE TABLE IF NOT EXISTS positions (
    symbol          TEXT PRIMARY KEY,
    quantity        REAL NOT NULL,
    average_price   REAL NOT NULL,
    current_price   REAL,
    market_value    REAL NOT NULL,
    unrealised_pnl REAL NOT NULL,
    currency        TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol       TEXT NOT NULL,
    observed_at  TEXT NOT NULL,
    last_price   REAL NOT NULL,
    bid          REAL,
    ask          REAL,
    spread_bps   REAL,
    daily_volume REAL NOT NULL,
    sma          REAL,
    divergence   REAL,
    mode         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_observations_symbol ON observations (symbol);

CREATE TABLE IF NOT EXISTS rejected_candidates (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id      TEXT NOT NULL,
    expected_notional REAL NOT NULL,
    symbol            TEXT NOT NULL,
    side              TEXT NOT NULL,
    quantity          REAL NOT NULL,
    limit_price       REAL NOT NULL,
    currency          TEXT NOT NULL,
    sma               REAL NOT NULL,
    divergence        REAL NOT NULL,
    rationale         TEXT NOT NULL,
    reasons           TEXT NOT NULL,
    mode              TEXT NOT NULL,
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rejected_symbol ON rejected_candidates (symbol);

CREATE TABLE IF NOT EXISTS daily_logbook (
    day                 TEXT NOT NULL,
    mode                TEXT NOT NULL,
    starting_capital    REAL NOT NULL,
    ending_capital      REAL NOT NULL,
    realised_pnl        REAL NOT NULL,
    unrealised_pnl     REAL NOT NULL,
    commission_total    REAL NOT NULL,
    fx_fee_total        REAL NOT NULL,
    orders_submitted    INTEGER NOT NULL,
    orders_filled       INTEGER NOT NULL,
    candidates_rejected INTEGER NOT NULL,
    gpu_window_open     INTEGER NOT NULL,
    notes               TEXT NOT NULL,
    logged_at           TEXT NOT NULL,
    PRIMARY KEY (day, mode)
);

CREATE TABLE IF NOT EXISTS reconciliations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at       TEXT NOT NULL,
    mode         TEXT NOT NULL,
    local_count  INTEGER NOT NULL,
    remote_count INTEGER NOT NULL,
    report       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    id                  TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    expires_at          TEXT NOT NULL,
    status              TEXT NOT NULL,
    symbol              TEXT NOT NULL,
    venue               TEXT NOT NULL,
    side                TEXT NOT NULL,
    order_type          TEXT NOT NULL,
    quantity            REAL,
    amount_quote        REAL,
    limit_price         REAL,
    stop_price          REAL,
    estimated_value_eur REAL NOT NULL,
    rationale           TEXT NOT NULL,
    meter_score         REAL NOT NULL,
    meter_label         TEXT NOT NULL,
    strategies          TEXT NOT NULL,
    risk_decision       TEXT NOT NULL,
    risk_reasons        TEXT NOT NULL,
    order_status        TEXT,
    error               TEXT
);
CREATE INDEX IF NOT EXISTS idx_proposals_status ON proposals (status);
CREATE INDEX IF NOT EXISTS idx_proposals_symbol ON proposals (symbol);

CREATE TABLE IF NOT EXISTS approvals (
    proposal_id TEXT PRIMARY KEY,
    code_hash   TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    wrong_codes INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS placements (
    proposal_id TEXT PRIMARY KEY,
    placed_at   TEXT NOT NULL,
    outcome     TEXT NOT NULL,
    order_status TEXT
);
CREATE INDEX IF NOT EXISTS idx_placements_day ON placements (placed_at);

CREATE TABLE IF NOT EXISTS watchlist (
    position   INTEGER PRIMARY KEY,
    symbol     TEXT NOT NULL UNIQUE,
    venue      TEXT NOT NULL,
    strategies TEXT NOT NULL
);
"#;

/// Row counts plus integrity state, used by `lucina-trading status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalHealth {
    pub path: PathBuf,
    pub healthy: bool,
    pub journal_mode: String,
    pub synchronous: i64,
    pub orders: u64,
    pub fills: u64,
    pub positions: u64,
    pub observations: u64,
    pub rejected_candidates: u64,
    pub daily_logbook: u64,
    pub reconciliations: u64,
    pub message: Option<String>,
}

/// Journals written before rationales existed carry no such column. Adding it in
/// place keeps an existing audit trail readable instead of asking the operator to
/// delete a journal they rely on.
fn add_rationale_column(connection: &Connection) -> Result<()> {
    let present = connection
        .prepare("SELECT 1 FROM pragma_table_info('orders') WHERE name = 'rationale'")?
        .exists([])?;
    if !present {
        connection.execute("ALTER TABLE orders ADD COLUMN rationale TEXT", [])?;
    }
    Ok(())
}

/// A journal written before stop and take-profit orders existed has nowhere to keep the
/// trigger price. The column is added in place, so an existing audit trail keeps opening
/// and its old rows simply read back as `None`.
fn add_stop_price_column(connection: &Connection) -> Result<()> {
    let present = connection
        .prepare("SELECT 1 FROM pragma_table_info('orders') WHERE name = 'stop_price'")?
        .exists([])?;
    if !present {
        connection.execute("ALTER TABLE orders ADD COLUMN stop_price REAL", [])?;
    }
    Ok(())
}

/// A journal written before the desk counted wrong confirm codes has nowhere to keep
/// the tally. The column is added in place, so an existing approval simply starts again
/// from zero rather than the journal refusing to open.
fn add_wrong_codes_column(connection: &Connection) -> Result<()> {
    let present = connection
        .prepare("SELECT 1 FROM pragma_table_info('approvals') WHERE name = 'wrong_codes'")?
        .exists([])?;
    if !present {
        connection.execute(
            "ALTER TABLE approvals ADD COLUMN wrong_codes INTEGER NOT NULL DEFAULT 0",
            [],
        )?;
    }
    Ok(())
}

/// A journaled order plus the execution mode it was submitted under.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournaledOrder {
    pub mode: ExecutionMode,
    pub status: OrderStatus,
    /// Why the strategy asked for this order, kept so a filled position can
    /// still be justified long after the bars that produced it have moved.
    pub rationale: Option<String>,
}

/// A rejected candidate and the reasons the risk engine reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournaledRejection {
    pub candidate: TradeCandidate,
    pub reasons: Vec<RejectionReason>,
}

/// One watchlist row: an instrument, the venue it is traded on, and the rule ids
/// whose consensus the meter counts for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchlistItem {
    pub symbol: String,
    pub venue: String,
    pub strategies: Vec<String>,
}

/// One desk proposal, as the journal holds it.
///
/// The lists and the order are stored as JSON text, the same way `rejected_candidates`
/// stores its reasons and `reconciliations` stores its report, so a proposal keeps the
/// whole rationale the owner approved and nothing has to be reconstructed from prose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeskProposal {
    pub id: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    /// `open`, `approved`, `sending`, `placed`, `rejected`, `expired`, `failed` or
    /// `unknown`. `sending` is the order in flight: it is written before the send and
    /// the answer replaces it, so a desk killed in between leaves it here. Nothing
    /// moves a `sending` proposal on — the owner reconciles it from the open orders.
    pub status: String,
    pub symbol: String,
    pub venue: String,
    pub side: String,
    pub order_type: String,
    pub quantity: Option<f64>,
    pub amount_quote: Option<f64>,
    pub limit_price: Option<f64>,
    pub stop_price: Option<f64>,
    pub estimated_value_eur: f64,
    pub rationale: Vec<String>,
    pub meter_score: f64,
    pub meter_label: String,
    pub strategies: Vec<String>,
    /// `accept` or `reject`.
    pub risk_decision: String,
    pub risk_reasons: Vec<String>,
    /// The venue's answer once an order was sent, `None` until then.
    pub order: Option<OrderStatus>,
    pub error: Option<String>,
}

/// One recorded placement attempt: the order the desk sent, when, and how it ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeskPlacement {
    pub proposal_id: String,
    pub placed_at: DateTime<Utc>,
    /// `placed`, `failed` or `unknown`.
    pub outcome: String,
    pub order: Option<OrderStatus>,
}

/// Local SQLite execution journal.
#[derive(Debug)]
pub struct Journal {
    connection: Connection,
    path: PathBuf,
}

impl Journal {
    /// Open (creating if needed) the journal at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let connection = Connection::open(&path)?;
        // WAL keeps readers non-blocking; FULL makes every commit durable.
        connection.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;")?;
        connection.execute_batch(SCHEMA)?;
        add_rationale_column(&connection)?;
        add_stop_price_column(&connection)?;
        add_wrong_codes_column(&connection)?;
        Ok(Self { connection, path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn text(value: DateTime<Utc>) -> String {
        value.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
    }

    fn parse(text: &str) -> Result<DateTime<Utc>> {
        Ok(DateTime::parse_from_rfc3339(text)?.with_timezone(&Utc))
    }

    /// Current SQLite journal mode, e.g. `wal`.
    pub fn journal_mode(&self) -> Result<String> {
        let mode: String = self
            .connection
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .optional()?
            .unwrap_or_else(|| "unknown".to_string());
        Ok(mode)
    }

    /// Current `synchronous` level (2 is FULL).
    pub fn synchronous(&self) -> Result<i64> {
        let level: i64 = self
            .connection
            .query_row("PRAGMA synchronous", [], |row| row.get(0))
            .optional()?
            .unwrap_or(-1);
        Ok(level)
    }

    fn count(&self, table: &str) -> Result<u64> {
        let sql = format!("SELECT COUNT(*) FROM {table}");
        let count: i64 = self.connection.query_row(&sql, [], |row| row.get(0))?;
        Ok(count.max(0) as u64)
    }

    /// Insert or update an order row.
    pub fn record_order(&self, mode: ExecutionMode, order: &OrderStatus) -> Result<()> {
        self.record_order_with_rationale(mode, order, None)
    }

    /// Record an order together with the decision text that produced it.
    ///
    /// A later refresh of the same order id must not blank a rationale that was
    /// already earned, so the update arm keeps the stored text whenever this
    /// call brings none.
    pub fn record_order_with_rationale(
        &self,
        mode: ExecutionMode,
        order: &OrderStatus,
        rationale: Option<&str>,
    ) -> Result<()> {
        self.connection.execute(
            r#"INSERT INTO orders (
                   order_id, client_order_id, symbol, side, order_type, time_validity,
                   requested_quantity, filled_quantity, limit_price, average_fill_price,
                   state, status_message, rationale, currency, mode, created_at, updated_at,
                   stop_price
               ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18)
               ON CONFLICT(order_id) DO UPDATE SET
                   client_order_id = excluded.client_order_id,
                   requested_quantity = excluded.requested_quantity,
                   filled_quantity = excluded.filled_quantity,
                   average_fill_price = excluded.average_fill_price,
                   state = excluded.state,
                   status_message = excluded.status_message,
                   rationale = COALESCE(excluded.rationale, orders.rationale),
                   updated_at = excluded.updated_at"#,
            params![
                order.order_id,
                order.client_order_id,
                order.symbol,
                order.side.as_str(),
                order.order_type.as_str(),
                order.time_validity.as_str(),
                order.requested_quantity,
                order.filled_quantity,
                order.limit_price,
                order.average_fill_price,
                order.state.as_str(),
                order.status_message,
                rationale,
                order.currency,
                mode.as_str(),
                Self::text(order.created_at),
                Self::text(order.updated_at),
                order.stop_price,
            ],
        )?;
        Ok(())
    }

    /// Record one execution.
    pub fn record_fill(&self, mode: ExecutionMode, fill: &Fill) -> Result<()> {
        self.connection.execute(
            r#"INSERT OR REPLACE INTO fills (
                   fill_id, order_id, symbol, side, quantity, price, commission, fx_fee,
                   currency, mode, traded_at
               ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)"#,
            params![
                fill.fill_id,
                fill.order_id,
                fill.symbol,
                fill.side.as_str(),
                fill.quantity,
                fill.price,
                fill.commission,
                fill.fx_fee,
                fill.currency,
                mode.as_str(),
                Self::text(fill.timestamp),
            ],
        )?;
        Ok(())
    }

    /// Store the latest snapshot of a position.
    pub fn upsert_position(&self, position: &Position, updated_at: DateTime<Utc>) -> Result<()> {
        self.connection.execute(
            r#"INSERT INTO positions (
                   symbol, quantity, average_price, current_price, market_value,
                   unrealised_pnl, currency, updated_at
               ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)
               ON CONFLICT(symbol) DO UPDATE SET
                   quantity = excluded.quantity,
                   average_price = excluded.average_price,
                   current_price = excluded.current_price,
                   market_value = excluded.market_value,
                   unrealised_pnl = excluded.unrealised_pnl,
                   updated_at = excluded.updated_at"#,
            params![
                position.symbol,
                position.quantity,
                position.average_price,
                position.current_price,
                position.market_value,
                position.unrealised_pnl,
                position.currency,
                Self::text(updated_at),
            ],
        )?;
        Ok(())
    }

    /// Record what the market looked like during a cycle.
    pub fn record_observation(&self, observation: &MarketObservation) -> Result<i64> {
        self.connection.execute(
            r#"INSERT INTO observations (
                   symbol, observed_at, last_price, bid, ask, spread_bps, daily_volume,
                   sma, divergence, mode
               ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)"#,
            params![
                observation.symbol,
                Self::text(observation.observed_at),
                observation.last_price,
                observation.bid,
                observation.ask,
                observation.spread_bps,
                observation.daily_volume,
                observation.sma,
                observation.divergence,
                observation.mode.as_str(),
            ],
        )?;
        Ok(self.connection.last_insert_rowid())
    }

    /// Record an opportunity that was not taken, with every rejection reason.
    pub fn record_rejected_candidate(
        &self,
        candidate: &TradeCandidate,
        reasons: &[RejectionReason],
    ) -> Result<i64> {
        self.connection.execute(
            r#"INSERT INTO rejected_candidates (
                   candidate_id, expected_notional, symbol, side, quantity, limit_price,
                   currency, sma, divergence, rationale, reasons, mode, created_at
               ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)"#,
            params![
                candidate.candidate_id,
                candidate.expected_notional,
                candidate.symbol,
                candidate.side.as_str(),
                candidate.quantity,
                candidate.limit_price,
                candidate.currency,
                candidate.sma,
                candidate.divergence,
                candidate.rationale,
                serde_json::to_string(reasons)?,
                candidate.mode.as_str(),
                Self::text(candidate.created_at),
            ],
        )?;
        Ok(self.connection.last_insert_rowid())
    }

    /// Write one experiment day. Rewriting the same day and mode updates the row.
    pub fn record_daily_log(&self, entry: &DailyLogEntry, logged_at: DateTime<Utc>) -> Result<()> {
        self.connection.execute(
            r#"INSERT INTO daily_logbook (
                   day, mode, starting_capital, ending_capital, realised_pnl, unrealised_pnl,
                   commission_total, fx_fee_total, orders_submitted, orders_filled,
                   candidates_rejected, gpu_window_open, notes, logged_at
               ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)
               ON CONFLICT(day, mode) DO UPDATE SET
                   starting_capital = excluded.starting_capital,
                   ending_capital = excluded.ending_capital,
                   realised_pnl = excluded.realised_pnl,
                   unrealised_pnl = excluded.unrealised_pnl,
                   commission_total = excluded.commission_total,
                   fx_fee_total = excluded.fx_fee_total,
                   orders_submitted = excluded.orders_submitted,
                   orders_filled = excluded.orders_filled,
                   candidates_rejected = excluded.candidates_rejected,
                   gpu_window_open = excluded.gpu_window_open,
                   notes = excluded.notes,
                   logged_at = excluded.logged_at"#,
            params![
                entry.day.format("%Y-%m-%d").to_string(),
                entry.mode.as_str(),
                entry.starting_capital,
                entry.ending_capital,
                entry.realised_pnl,
                entry.unrealised_pnl,
                entry.commission_total,
                entry.fx_fee_total,
                entry.orders_submitted as i64,
                entry.orders_filled as i64,
                entry.candidates_rejected as i64,
                entry.gpu_window_open_at_log as i64,
                entry.notes,
                Self::text(logged_at),
            ],
        )?;
        Ok(())
    }

    /// Store a broker reconciliation report as JSON alongside its row counts.
    pub fn record_reconciliation(
        &self,
        mode: ExecutionMode,
        run_at: DateTime<Utc>,
        local_count: usize,
        remote_count: usize,
        report: &serde_json::Value,
    ) -> Result<i64> {
        self.connection.execute(
            "INSERT INTO reconciliations (run_at, mode, local_count, remote_count, report) VALUES (?1,?2,?3,?4,?5)",
            params![
                Self::text(run_at),
                mode.as_str(),
                local_count as i64,
                remote_count as i64,
                serde_json::to_string(report)?,
            ],
        )?;
        Ok(self.connection.last_insert_rowid())
    }

    pub fn load_orders(&self) -> Result<Vec<JournaledOrder>> {
        let mut statement = self.connection.prepare(
            "SELECT order_id, client_order_id, symbol, side, order_type, time_validity,
                    requested_quantity, filled_quantity, limit_price, average_fill_price,
                    state, status_message, rationale, currency, mode, created_at, updated_at,
                    stop_price
             FROM orders ORDER BY created_at, order_id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, f64>(6)?,
                row.get::<_, f64>(7)?,
                row.get::<_, Option<f64>>(8)?,
                row.get::<_, Option<f64>>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, Option<String>>(11)?,
                row.get::<_, Option<String>>(12)?,
                row.get::<_, String>(13)?,
                row.get::<_, String>(14)?,
                row.get::<_, String>(15)?,
                row.get::<_, String>(16)?,
                row.get::<_, Option<f64>>(17)?,
            ))
        })?;
        let mut orders = Vec::new();
        for row in rows {
            let (
                order_id,
                client_order_id,
                symbol,
                side,
                order_type,
                time_validity,
                requested_quantity,
                filled_quantity,
                limit_price,
                average_fill_price,
                state,
                status_message,
                rationale,
                currency,
                mode,
                created_at,
                updated_at,
                stop_price,
            ) = row?;
            orders.push(JournaledOrder {
                rationale,
                mode: parse_mode(&mode)?,
                status: OrderStatus {
                    order_id,
                    client_order_id,
                    symbol,
                    side: parse_side(&side)?,
                    order_type: parse_order_type(&order_type)?,
                    time_validity: parse_time_validity(&time_validity)?,
                    currency,
                    requested_quantity,
                    filled_quantity,
                    limit_price,
                    stop_price,
                    average_fill_price,
                    state: parse_state(&state)?,
                    status_message,
                    created_at: Self::parse(&created_at)?,
                    updated_at: Self::parse(&updated_at)?,
                },
            })
        }
        Ok(orders)
    }

    /// Orders for one symbol, oldest first.
    pub fn load_orders_for_symbol(&self, symbol: &str) -> Result<Vec<JournaledOrder>> {
        Ok(self
            .load_orders()?
            .into_iter()
            .filter(|order| order.status.symbol == symbol)
            .collect())
    }

    pub fn load_fills(&self) -> Result<Vec<Fill>> {
        self.read_fills(None)
    }

    /// The fills taken under one execution mode, oldest first.
    ///
    /// The paper venue rebuilds its book by replaying exactly these rows, so a
    /// backtest that shares the journal cannot move a live paper balance.
    pub fn load_fills_for_mode(&self, mode: ExecutionMode) -> Result<Vec<Fill>> {
        self.read_fills(Some(mode))
    }

    fn read_fills(&self, mode: Option<ExecutionMode>) -> Result<Vec<Fill>> {
        const ALL: &str = "SELECT fill_id, order_id, symbol, side, quantity, price, commission,
                                  fx_fee, currency, traded_at
                           FROM fills ORDER BY traded_at, fill_id";
        const ONE_MODE: &str = "SELECT fill_id, order_id, symbol, side, quantity, price,
                                       commission, fx_fee, currency, traded_at
                                FROM fills WHERE mode = ?1 ORDER BY traded_at, fill_id";
        let mut statement = self.connection.prepare(match mode {
            None => ALL,
            Some(_) => ONE_MODE,
        })?;
        let map = |row: &rusqlite::Row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, f64>(6)?,
                row.get::<_, f64>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
            ))
        };
        let rows = match mode {
            Some(mode) => statement.query_map([mode.as_str()], map)?,
            None => statement.query_map([], map)?,
        };
        let mut fills = Vec::new();
        for row in rows {
            let (
                fill_id,
                order_id,
                symbol,
                side,
                quantity,
                price,
                commission,
                fx_fee,
                currency,
                traded_at,
            ) = row?;
            fills.push(Fill {
                fill_id,
                order_id,
                symbol,
                side: parse_side(&side)?,
                quantity,
                price,
                commission,
                fx_fee,
                currency,
                timestamp: Self::parse(&traded_at)?,
            })
        }
        Ok(fills)
    }

    /// Fill rows belonging to one order.
    pub fn load_fills_for_order(&self, order_id: &str) -> Result<Vec<Fill>> {
        Ok(self
            .load_fills()?
            .into_iter()
            .filter(|fill| fill.order_id == order_id)
            .collect())
    }

    pub fn load_positions(&self) -> Result<Vec<Position>> {
        let mut statement = self.connection.prepare(
            "SELECT symbol, quantity, average_price, current_price, market_value,
                    unrealised_pnl, currency
             FROM positions ORDER BY symbol",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(Position {
                symbol: row.get(0)?,
                quantity: row.get(1)?,
                average_price: row.get(2)?,
                current_price: row.get(3)?,
                market_value: row.get(4)?,
                unrealised_pnl: row.get(5)?,
                currency: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn load_observations(&self, limit: usize) -> Result<Vec<MarketObservation>> {
        let mut statement = self.connection.prepare(
            "SELECT symbol, observed_at, last_price, bid, ask, spread_bps, daily_volume,
                    sma, divergence, mode
             FROM observations ORDER BY observed_at DESC, id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f64>(2)?,
                row.get::<_, Option<f64>>(3)?,
                row.get::<_, Option<f64>>(4)?,
                row.get::<_, Option<f64>>(5)?,
                row.get::<_, f64>(6)?,
                row.get::<_, Option<f64>>(7)?,
                row.get::<_, Option<f64>>(8)?,
                row.get::<_, String>(9)?,
            ))
        })?;
        let mut observations = Vec::new();
        for row in rows {
            let (
                symbol,
                observed_at,
                last_price,
                bid,
                ask,
                spread_bps,
                daily_volume,
                sma,
                divergence,
                mode,
            ) = row?;
            observations.push(MarketObservation {
                symbol,
                observed_at: Self::parse(&observed_at)?,
                last_price,
                bid,
                ask,
                spread_bps,
                daily_volume,
                sma,
                divergence,
                mode: parse_mode(&mode)?,
            })
        }
        Ok(observations)
    }

    pub fn load_rejected_candidates(&self, limit: usize) -> Result<Vec<JournaledRejection>> {
        let mut statement = self.connection.prepare(
            "SELECT candidate_id, expected_notional, symbol, side, quantity, limit_price,
                    currency, sma, divergence, rationale, reasons, mode, created_at
             FROM rejected_candidates ORDER BY created_at DESC, id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, f64>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, f64>(7)?,
                row.get::<_, f64>(8)?,
                row.get::<_, String>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, String>(11)?,
                row.get::<_, String>(12)?,
            ))
        })?;
        let mut rejections = Vec::new();
        for row in rows {
            let (
                candidate_id,
                expected_notional,
                symbol,
                side,
                quantity,
                limit_price,
                currency,
                sma,
                divergence,
                rationale,
                reasons,
                mode,
                created_at,
            ) = row?;
            rejections.push(JournaledRejection {
                candidate: TradeCandidate {
                    candidate_id,
                    symbol,
                    side: parse_side(&side)?,
                    quantity,
                    limit_price,
                    expected_notional,
                    currency,
                    sma,
                    divergence,
                    rationale,
                    created_at: Self::parse(&created_at)?,
                    mode: parse_mode(&mode)?,
                },
                reasons: serde_json::from_str(&reasons)?,
            })
        }
        Ok(rejections)
    }

    pub fn load_daily_log(&self) -> Result<Vec<DailyLogEntry>> {
        let mut statement = self.connection.prepare(
            "SELECT day, mode, starting_capital, ending_capital, realised_pnl, unrealised_pnl,
                    commission_total, fx_fee_total, orders_submitted, orders_filled,
                    candidates_rejected, gpu_window_open, notes
             FROM daily_logbook ORDER BY day, mode",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f64>(2)?,
                row.get::<_, f64>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, f64>(6)?,
                row.get::<_, f64>(7)?,
                row.get::<_, i64>(8)?,
                row.get::<_, i64>(9)?,
                row.get::<_, i64>(10)?,
                row.get::<_, i64>(11)?,
                row.get::<_, String>(12)?,
            ))
        })?;
        let mut entries = Vec::new();
        for row in rows {
            let (
                day,
                mode,
                starting_capital,
                ending_capital,
                realised_pnl,
                unrealised_pnl,
                commission_total,
                fx_fee_total,
                orders_submitted,
                orders_filled,
                candidates_rejected,
                gpu_window_open,
                notes,
            ) = row?;
            entries.push(DailyLogEntry {
                day: NaiveDate::parse_from_str(&day, "%Y-%m-%d")?,
                mode: parse_mode(&mode)?,
                starting_capital,
                ending_capital,
                realised_pnl,
                unrealised_pnl,
                commission_total,
                fx_fee_total,
                orders_submitted: orders_submitted.max(0) as u32,
                orders_filled: orders_filled.max(0) as u32,
                candidates_rejected: candidates_rejected.max(0) as u32,
                gpu_window_open_at_log: gpu_window_open != 0,
                notes,
            })
        }
        Ok(entries)
    }

    /// Most recent reconciliation report, if any.
    pub fn latest_reconciliation(&self) -> Result<Option<serde_json::Value>> {
        let report: Option<String> = self
            .connection
            .query_row(
                "SELECT report FROM reconciliations ORDER BY run_at DESC, id DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?;
        match report {
            None => Ok(None),
            Some(text) => Ok(Some(serde_json::from_str(&text)?)),
        }
    }

    /// Total fees recorded in the journal, split by commission and FX.
    pub fn fee_totals(&self) -> Result<(f64, f64)> {
        let mut statement = self.connection.prepare(
            "SELECT COALESCE(SUM(commission), 0.0), COALESCE(SUM(fx_fee), 0.0) FROM fills",
        )?;
        let totals =
            statement.query_row([], |row| Ok((row.get::<_, f64>(0)?, row.get::<_, f64>(1)?)))?;
        Ok(totals)
    }

    /// Flush the write-ahead log into the main database file before copying it.
    pub fn checkpoint(&self) -> Result<()> {
        self.connection
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        Ok(())
    }

    /// Run SQLite's integrity check and summarise the journal.
    pub fn health(&self) -> JournalHealth {
        let integrity: String = self
            .connection
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))
            .unwrap_or_else(|error| error.to_string());
        let message = if integrity == "ok" {
            None
        } else {
            Some(integrity.clone())
        };
        JournalHealth {
            path: self.path.clone(),
            healthy: message.is_none(),
            journal_mode: self
                .journal_mode()
                .unwrap_or_else(|_| "unknown".to_string()),
            synchronous: self.synchronous().unwrap_or(-1),
            orders: self.count("orders").unwrap_or(0),
            fills: self.count("fills").unwrap_or(0),
            positions: self.count("positions").unwrap_or(0),
            observations: self.count("observations").unwrap_or(0),
            rejected_candidates: self.count("rejected_candidates").unwrap_or(0),
            daily_logbook: self.count("daily_logbook").unwrap_or(0),
            reconciliations: self.count("reconciliations").unwrap_or(0),
            message,
        }
    }

    pub fn counts(&self) -> Result<(u64, u64, u64)> {
        Ok((
            self.count("orders")?,
            self.count("fills")?,
            self.count("rejected_candidates")?,
        ))
    }

    /// Write one desk proposal, replacing the row of the same id.
    ///
    /// A proposal is updated in place — open, then approved, then placed — so the
    /// journal keeps one row per idea rather than a history of its states.
    pub fn save_proposal(&self, proposal: &DeskProposal) -> Result<()> {
        self.connection.execute(
            "INSERT INTO proposals (
                 id, created_at, updated_at, expires_at, status, symbol, venue, side,
                 order_type, quantity, amount_quote, limit_price, stop_price,
                 estimated_value_eur, rationale, meter_score, meter_label, strategies,
                 risk_decision, risk_reasons, order_status, error
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22)
             ON CONFLICT(id) DO UPDATE SET
                 updated_at = excluded.updated_at,
                 expires_at = excluded.expires_at,
                 status = excluded.status,
                 quantity = excluded.quantity,
                 amount_quote = excluded.amount_quote,
                 limit_price = excluded.limit_price,
                 stop_price = excluded.stop_price,
                 rationale = excluded.rationale,
                 meter_score = excluded.meter_score,
                 meter_label = excluded.meter_label,
                 strategies = excluded.strategies,
                 risk_decision = excluded.risk_decision,
                 risk_reasons = excluded.risk_reasons,
                 order_status = excluded.order_status,
                 error = excluded.error",
            params![
                proposal.id,
                Self::text(proposal.created_at),
                Self::text(proposal.updated_at),
                Self::text(proposal.expires_at),
                proposal.status,
                proposal.symbol,
                proposal.venue,
                proposal.side,
                proposal.order_type,
                proposal.quantity,
                proposal.amount_quote,
                proposal.limit_price,
                proposal.stop_price,
                proposal.estimated_value_eur,
                serde_json::to_string(&proposal.rationale)?,
                proposal.meter_score,
                proposal.meter_label,
                serde_json::to_string(&proposal.strategies)?,
                proposal.risk_decision,
                serde_json::to_string(&proposal.risk_reasons)?,
                proposal.order.as_ref().map(serde_json::to_string).transpose()?,
                proposal.error,
            ],
        )?;
        Ok(())
    }

    pub fn load_proposal(&self, id: &str) -> Result<Option<DeskProposal>> {
        let mut statement = self.connection.prepare(PROPOSAL_COLUMNS_BY_ID)?;
        let raw = statement
            .query_map(params![id], |row| proposal_raw(row))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut proposals = raw
            .into_iter()
            .map(proposal_built)
            .collect::<Result<Vec<_>>>()?;
        Ok(proposals.pop())
    }

    /// Proposals newest first, optionally narrowed to one status.
    pub fn load_proposals(&self, status: Option<&str>, limit: usize) -> Result<Vec<DeskProposal>> {
        let sql = if status.is_some() {
            PROPOSAL_COLUMNS_FILTERED
        } else {
            PROPOSAL_COLUMNS
        };
        let mut statement = self.connection.prepare(sql)?;
        let raw = if let Some(status) = status {
            statement
                .query_map(params![status, limit as i64], |row| proposal_raw(row))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        } else {
            statement
                .query_map(params![limit as i64], |row| proposal_raw(row))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        };
        raw.into_iter().map(proposal_built).collect()
    }

    /// Close every open proposal whose window has passed, and say how many.
    ///
    /// Expiry is a property of time, not of a request: a proposal nobody confirms
    /// must not stay confirmable forever, so every reader pays for the sweep rather
    /// than the desk keeping a timer that could be missed.
    pub fn mark_expired(&self, now: DateTime<Utc>) -> Result<usize> {
        let changed = self.connection.execute(
            "UPDATE proposals SET status = 'expired', updated_at = ?1
             WHERE status = 'open' AND expires_at <= ?1",
            params![Self::text(now)],
        )?;
        Ok(changed)
    }

    /// Store the hash of a confirm code. The code itself is never written down: a
    /// journal is a readable file, and a live order sits behind this row.
    ///
    /// A fresh approval starts the wrong-code tally at zero, so the count belongs to
    /// this approval and not to the proposal across every code it has been given.
    pub fn save_approval(
        &self,
        proposal_id: &str,
        code_hash: &str,
        expires_at: DateTime<Utc>,
    ) -> Result<()> {
        self.connection.execute(
            "INSERT INTO approvals (proposal_id, code_hash, expires_at, wrong_codes)
             VALUES (?1,?2,?3,0)
             ON CONFLICT(proposal_id) DO UPDATE SET code_hash = excluded.code_hash,
                 expires_at = excluded.expires_at, wrong_codes = 0",
            params![proposal_id, code_hash, Self::text(expires_at)],
        )?;
        Ok(())
    }

    /// The stored hash and its expiry for one proposal, if an approval is pending.
    pub fn load_approval(&self, proposal_id: &str) -> Result<Option<(String, DateTime<Utc>)>> {
        let stored: Option<(String, String)> = self
            .connection
            .prepare("SELECT code_hash, expires_at FROM approvals WHERE proposal_id = ?1")?
            .query_map(params![proposal_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .next()
            .transpose()?;
        match stored {
            Some((hash, expires)) => Ok(Some((hash, Self::parse(&expires)?))),
            None => Ok(None),
        }
    }

    pub fn clear_approval(&self, proposal_id: &str) -> Result<()> {
        self.connection.execute(
            "DELETE FROM approvals WHERE proposal_id = ?1",
            params![proposal_id],
        )?;
        Ok(())
    }

    /// Count one wrong confirm code against the approval, and answer how many have
    /// now been spent on it. A proposal with no approval pending counts nothing:
    /// there is no code there to have got wrong.
    pub fn note_wrong_code(&self, proposal_id: &str) -> Result<u32> {
        self.connection.execute(
            "UPDATE approvals SET wrong_codes = wrong_codes + 1 WHERE proposal_id = ?1",
            params![proposal_id],
        )?;
        let spent: Option<i64> = self
            .connection
            .prepare("SELECT wrong_codes FROM approvals WHERE proposal_id = ?1")?
            .query_map(params![proposal_id], |row| row.get(0))?
            .next()
            .transpose()?;
        Ok(spent.unwrap_or(0).max(0) as u32)
    }

    /// Record one placement attempt and its outcome.
    pub fn record_placement(&self, placement: &DeskPlacement) -> Result<()> {
        self.connection.execute(
            "INSERT INTO placements (proposal_id, placed_at, outcome, order_status)
             VALUES (?1,?2,?3,?4)
             ON CONFLICT(proposal_id) DO UPDATE SET placed_at = excluded.placed_at,
                 outcome = excluded.outcome, order_status = excluded.order_status",
            params![
                placement.proposal_id,
                Self::text(placement.placed_at),
                placement.outcome,
                placement
                    .order
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
            ],
        )?;
        Ok(())
    }

    /// How many orders this desk sent at or after `since` — the daily cap's counter.
    pub fn placements_since(&self, since: DateTime<Utc>) -> Result<u32> {
        let total: i64 = self.connection.query_row(
            "SELECT COUNT(*) FROM placements WHERE placed_at >= ?1",
            params![Self::text(since)],
            |row| row.get(0),
        )?;
        Ok(total.max(0) as u32)
    }

    /// Replace the whole watchlist, keeping the order the owner gave it.
    pub fn replace_watchlist(&self, items: &[WatchlistItem]) -> Result<()> {
        self.connection.execute("DELETE FROM watchlist", [])?;
        for (position, item) in items.iter().enumerate() {
            self.connection.execute(
                "INSERT INTO watchlist (position, symbol, venue, strategies) VALUES (?1,?2,?3,?4)",
                params![
                    position as i64,
                    item.symbol,
                    item.venue,
                    serde_json::to_string(&item.strategies)?,
                ],
            )?;
        }
        Ok(())
    }

    pub fn load_watchlist(&self) -> Result<Vec<WatchlistItem>> {
        let mut statement = self
            .connection
            .prepare("SELECT symbol, venue, strategies FROM watchlist ORDER BY position")?;
        let raw = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter()
            .map(|(symbol, venue, strategies)| {
                Ok(WatchlistItem {
                    symbol,
                    venue,
                    strategies: serde_json::from_str(&strategies)?,
                })
            })
            .collect()
    }
}

/// The `proposals` columns every reader needs, in the order `proposal_raw` reads them.
const PROPOSAL_COLUMNS: &str = "SELECT id, created_at, updated_at, expires_at, status, symbol,
         venue, side, order_type, quantity, amount_quote, limit_price, stop_price,
         estimated_value_eur, rationale, meter_score, meter_label, strategies,
         risk_decision, risk_reasons, order_status, error
      FROM proposals
      ORDER BY created_at DESC, id DESC LIMIT ?1";

/// The same columns, narrowed to one status.
const PROPOSAL_COLUMNS_FILTERED: &str = "SELECT id, created_at, updated_at, expires_at, status,
         symbol, venue, side, order_type, quantity, amount_quote, limit_price, stop_price,
         estimated_value_eur, rationale, meter_score, meter_label, strategies,
         risk_decision, risk_reasons, order_status, error
      FROM proposals WHERE status = ?1
      ORDER BY created_at DESC, id DESC LIMIT ?2";

/// The same columns, for one id.
const PROPOSAL_COLUMNS_BY_ID: &str = "SELECT id, created_at, updated_at, expires_at, status,
         symbol, venue, side, order_type, quantity, amount_quote, limit_price, stop_price,
         estimated_value_eur, rationale, meter_score, meter_label, strategies,
         risk_decision, risk_reasons, order_status, error
      FROM proposals WHERE id = ?1";

/// One `proposals` row as stored text: the JSON columns come back as strings and are
/// decoded by `proposal_built`, the way `rejected_candidates` decodes its reasons.
type ProposalRaw = (
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    f64,
    String,
    f64,
    String,
    String,
    String,
    String,
    Option<String>,
    Option<String>,
);

fn proposal_raw(row: &rusqlite::Row<'_>) -> rusqlite::Result<ProposalRaw> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
        row.get(9)?,
        row.get(10)?,
        row.get(11)?,
        row.get(12)?,
        row.get(13)?,
        row.get(14)?,
        row.get(15)?,
        row.get(16)?,
        row.get(17)?,
        row.get(18)?,
        row.get(19)?,
        row.get(20)?,
        row.get(21)?,
    ))
}

fn proposal_built(
    (
        id,
        created_at,
        updated_at,
        expires_at,
        status,
        symbol,
        venue,
        side,
        order_type,
        quantity,
        amount_quote,
        limit_price,
        stop_price,
        estimated_value_eur,
        rationale,
        meter_score,
        meter_label,
        strategies,
        risk_decision,
        risk_reasons,
        order,
        error,
    ): ProposalRaw,
) -> Result<DeskProposal> {
    Ok(DeskProposal {
        id,
        created_at: Journal::parse(&created_at)?,
        updated_at: Journal::parse(&updated_at)?,
        expires_at: Journal::parse(&expires_at)?,
        status,
        symbol,
        venue,
        side,
        order_type,
        quantity,
        amount_quote,
        limit_price,
        stop_price,
        estimated_value_eur,
        rationale: serde_json::from_str(&rationale)?,
        meter_score,
        meter_label,
        strategies: serde_json::from_str(&strategies)?,
        risk_decision,
        risk_reasons: serde_json::from_str(&risk_reasons)?,
        order: match order {
            Some(stored) => Some(serde_json::from_str(&stored)?),
            None => None,
        },
        error,
    })
}

fn parse_side(value: &str) -> Result<Side> {
    match value {
        "buy" => Ok(Side::Buy),
        "sell" => Ok(Side::Sell),
        other => Err(JournalError::Corrupt(format!("unknown side '{other}'"))),
    }
}

fn parse_order_type(value: &str) -> Result<OrderType> {
    match value {
        "limit" => Ok(OrderType::Limit),
        "market" => Ok(OrderType::Market),
        "stop" => Ok(OrderType::Stop),
        "stop_limit" => Ok(OrderType::StopLimit),
        "take_profit" => Ok(OrderType::TakeProfit),
        "take_profit_limit" => Ok(OrderType::TakeProfitLimit),
        other => Err(JournalError::Corrupt(format!(
            "unknown order type '{other}'"
        ))),
    }
}

fn parse_time_validity(value: &str) -> Result<TimeValidity> {
    match value {
        "DAY" => Ok(TimeValidity::Day),
        "GTC" => Ok(TimeValidity::Gtc),
        other => Err(JournalError::Corrupt(format!(
            "unknown time validity '{other}'"
        ))),
    }
}

fn parse_state(value: &str) -> Result<OrderState> {
    match value {
        "pending" => Ok(OrderState::Pending),
        "partially_filled" => Ok(OrderState::PartiallyFilled),
        "filled" => Ok(OrderState::Filled),
        "cancelled" => Ok(OrderState::Cancelled),
        "rejected" => Ok(OrderState::Rejected),
        other => Err(JournalError::Corrupt(format!("unknown state '{other}'"))),
    }
}

fn parse_mode(value: &str) -> Result<ExecutionMode> {
    match value {
        "backtest" => Ok(ExecutionMode::Backtest),
        "paper" => Ok(ExecutionMode::Paper),
        "live" => Ok(ExecutionMode::Live),
        other => Err(JournalError::Corrupt(format!("unknown mode '{other}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use lucina_trading_core::{OrderRequest, RejectionCode, Side, TimeValidity};

    fn ts() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap()
    }

    fn journal(dir: &Path) -> Journal {
        Journal::open(dir.join("lucina.db")).expect("journal opens")
    }

    fn status(order_id: &str, state: OrderState, filled: f64) -> OrderStatus {
        OrderStatus {
            order_id: order_id.to_string(),
            client_order_id: Some(format!("cid-{order_id}")),
            symbol: "VWCEd_EQ".to_string(),
            side: Side::Buy,
            order_type: OrderType::Limit,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            requested_quantity: 2.0,
            filled_quantity: filled,
            limit_price: Some(11.0),
            stop_price: None,
            average_fill_price: (filled > 0.0).then_some(10.9),
            state,
            status_message: None,
            created_at: ts(),
            updated_at: ts(),
        }
    }

    fn candidate() -> TradeCandidate {
        let request = OrderRequest::limit(
            "cid-1",
            "VWCEd_EQ",
            Side::Buy,
            2.0,
            11.0,
            TimeValidity::Day,
            "EUR",
            ts(),
        );
        let expected_notional = request.gross_value().unwrap();
        TradeCandidate {
            candidate_id: "cand-1".to_string(),
            symbol: request.symbol,
            side: request.side,
            quantity: request.quantity,
            limit_price: request.limit_price.unwrap(),
            expected_notional,
            currency: request.currency,
            sma: 12.0,
            divergence: -0.0833,
            rationale: "8.3% below 25 day SMA".to_string(),
            created_at: ts(),
            mode: ExecutionMode::Paper,
        }
    }

    #[test]
    fn journal_runs_in_wal_mode_with_full_synchronous() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        assert_eq!(journal.journal_mode().unwrap().to_lowercase(), "wal");
        assert_eq!(journal.synchronous().unwrap(), 2, "FULL == 2");
        let health = journal.health();
        assert!(health.healthy, "{:?}", health.message);
        assert_eq!(health.orders, 0);
    }

    #[test]
    fn schema_contains_every_required_table() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        let mut statement = journal
            .connection
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .unwrap();
        let tables: Vec<String> = statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        for required in [
            "orders",
            "fills",
            "positions",
            "observations",
            "rejected_candidates",
            "daily_logbook",
            "reconciliations",
        ] {
            assert!(
                tables.iter().any(|table| table == required),
                "missing {required} in {tables:?}"
            );
        }
    }

    #[test]
    fn orders_are_upserted_not_duplicated() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        journal
            .record_order(
                ExecutionMode::Paper,
                &status("o-1", OrderState::Pending, 0.0),
            )
            .unwrap();
        journal
            .record_order(
                ExecutionMode::Paper,
                &status("o-1", OrderState::PartiallyFilled, 1.0),
            )
            .unwrap();
        journal
            .record_order(
                ExecutionMode::Paper,
                &status("o-2", OrderState::Filled, 2.0),
            )
            .unwrap();

        let orders = journal.load_orders().unwrap();
        assert_eq!(orders.len(), 2, "same broker id must update in place");
        let first = orders
            .iter()
            .find(|order| order.status.order_id == "o-1")
            .unwrap();
        assert_eq!(first.status.state, OrderState::PartiallyFilled);
        assert_eq!(first.status.filled_quantity, 1.0);
        assert_eq!(first.mode, ExecutionMode::Paper);
        assert_eq!(first.status.time_validity, TimeValidity::Day);
        assert_eq!(first.status.created_at, ts());
        assert_eq!(journal.count("orders").unwrap(), 2);
        assert_eq!(journal.load_orders_for_symbol("VWCEd_EQ").unwrap().len(), 2);
        assert!(journal
            .load_orders_for_symbol("SAPd_EQ")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_recorded_rationale_survives_the_next_status_refresh() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &status("o-1", OrderState::Pending, 0.0),
                Some("25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR"),
            )
            .unwrap();
        let reloaded = journal.load_orders().unwrap().pop().unwrap();
        assert_eq!(
            reloaded.rationale.as_deref(),
            Some("25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR")
        );

        // A later read of the same order carries no rationale of its own; the
        // decision text must not be traded away for the newer state.
        journal
            .record_order(
                ExecutionMode::Paper,
                &status("o-1", OrderState::Filled, 2.0),
            )
            .unwrap();
        let reloaded = journal.load_orders().unwrap().pop().unwrap();
        assert_eq!(reloaded.status.state, OrderState::Filled);
        assert!(reloaded.rationale.is_some());

        // An explicit newer text does win.
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &status("o-1", OrderState::Filled, 2.0),
                Some("stop 7% breached; exit at market"),
            )
            .unwrap();
        assert_eq!(
            journal
                .load_orders()
                .unwrap()
                .pop()
                .unwrap()
                .rationale
                .as_deref(),
            Some("stop 7% breached; exit at market")
        );
    }

    #[test]
    fn a_journal_written_without_rationales_is_upgraded_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("old.db");
        {
            let connection = Connection::open(&path).unwrap();
            connection.execute_batch(SCHEMA).unwrap();
            // What the first journals looked like, before a rationale existed.
            connection
                .execute_batch("ALTER TABLE orders DROP COLUMN rationale")
                .unwrap();
            let rows = connection
                .prepare("SELECT 1 FROM pragma_table_info('orders') WHERE name = 'rationale'")
                .unwrap()
                .exists([])
                .unwrap();
            assert!(!rows, "the fixture must not already have the column");
            connection
                .execute(
                    r#"INSERT INTO orders (
                       order_id, client_order_id, symbol, side, order_type, time_validity,
                       requested_quantity, filled_quantity, limit_price, average_fill_price,
                       state, status_message, currency, mode, created_at, updated_at
                   ) VALUES ('o-1',NULL,'VWCEd_EQ','buy','limit','DAY',2.0,2.0,11.0,10.9,
                             'filled',NULL,'EUR','paper',?1,?2)"#,
                    params![Journal::text(ts()), Journal::text(ts())],
                )
                .unwrap();
        }

        let journal = Journal::open(&path).expect("a legacy journal opens");
        let orders = journal.load_orders().unwrap();
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].rationale, None);
        assert_eq!(orders[0].status.state, OrderState::Filled);

        // The added column is durable: reopening does not migrate twice.
        let journal = Journal::open(&path).expect("the migrated journal reopens");
        assert_eq!(journal.load_orders().unwrap().len(), 1);
    }

    /// A journal written before the desk existed still opens. The proposal,
    /// approval, placement and watchlist tables are added in place around the
    /// orders already kept, and nothing that was written is lost or rewritten.
    #[test]
    fn a_journal_written_before_the_desk_is_upgraded_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("old.db");
        {
            let connection = Connection::open(&path).unwrap();
            connection.execute_batch(SCHEMA).unwrap();
            // What a journal looked like before the desk kept its own record.
            for table in ["proposals", "approvals", "placements", "watchlist"] {
                connection
                    .execute_batch(&format!("DROP TABLE {table}"))
                    .unwrap();
            }
            let rows = connection
                .prepare("SELECT 1 FROM pragma_table_info('proposals') WHERE name = 'id'")
                .unwrap()
                .exists([])
                .unwrap();
            assert!(!rows, "the fixture must not already have the table");
            connection
                .execute(
                    r#"INSERT INTO orders (
                       order_id, client_order_id, symbol, side, order_type, time_validity,
                       requested_quantity, filled_quantity, limit_price, average_fill_price,
                       state, status_message, currency, mode, created_at, updated_at
                   ) VALUES ('o-1',NULL,'VWCEd_EQ','buy','limit','DAY',2.0,2.0,11.0,10.9,
                             'filled',NULL,'EUR','paper',?1,?2)"#,
                    params![Journal::text(ts()), Journal::text(ts())],
                )
                .unwrap();
        }

        let journal = Journal::open(&path).expect("a journal from before the desk opens");
        assert_eq!(journal.load_orders().unwrap().len(), 1);
        assert!(journal.load_proposals(None, 10).unwrap().is_empty());
        assert!(journal.load_approval("prop-1").unwrap().is_none());
        assert_eq!(journal.placements_since(ts()).unwrap(), 0);
        assert!(journal.load_watchlist().unwrap().is_empty());

        // The desk's own record is writable in the upgraded journal, and the order
        // written before the upgrade is still there beside it.
        journal
            .replace_watchlist(&[WatchlistItem {
                symbol: "BTC-EUR".to_string(),
                venue: "bitvavo".to_string(),
                strategies: vec!["sma-cross".to_string()],
            }])
            .unwrap();
        assert_eq!(journal.load_orders().unwrap().len(), 1);
        assert_eq!(journal.load_watchlist().unwrap().len(), 1);

        // The upgrade is durable: reopening does not do it twice.
        let journal = Journal::open(&path).expect("the upgraded journal reopens");
        assert_eq!(journal.load_orders().unwrap().len(), 1);
        assert_eq!(journal.load_watchlist().unwrap().len(), 1);
    }

    /// A journal written before the desk counted wrong confirm codes still opens. The
    /// tally column is added in place, the approval already stored keeps its hash and
    /// its expiry, and the tally starts from zero rather than refusing to open.
    #[test]
    fn a_journal_written_before_wrong_codes_are_counted_is_upgraded_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("old.db");
        {
            let connection = Connection::open(&path).unwrap();
            connection.execute_batch(SCHEMA).unwrap();
            // What an approval looked like before the desk counted guesses.
            connection
                .execute_batch("ALTER TABLE approvals DROP COLUMN wrong_codes")
                .unwrap();
            let rows = connection
                .prepare("SELECT 1 FROM pragma_table_info('approvals') WHERE name = 'wrong_codes'")
                .unwrap()
                .exists([])
                .unwrap();
            assert!(!rows, "the fixture must not already have the column");
            connection
                .execute(
                    "INSERT INTO approvals (proposal_id, code_hash, expires_at)
                     VALUES ('prop-1', 'salt$hash', '2026-01-15T10:00:00.000Z')",
                    [],
                )
                .unwrap();
        }

        let journal = Journal::open(&path).expect("a journal from before the tally opens");
        let (hash, expires) = journal
            .load_approval("prop-1")
            .unwrap()
            .expect("the approval written before the upgrade is there");
        assert_eq!(hash, "salt$hash");
        assert_eq!(expires, ts());
        assert_eq!(journal.note_wrong_code("prop-1").unwrap(), 1);
        assert_eq!(journal.note_wrong_code("prop-1").unwrap(), 2);

        // A fresh approval starts the tally over, and a proposal with no approval
        // pending counts nothing at all.
        journal
            .save_approval("prop-1", "salt2$hash2", ts())
            .unwrap();
        assert_eq!(journal.note_wrong_code("prop-1").unwrap(), 1);
        assert_eq!(journal.note_wrong_code("prop-2").unwrap(), 0);

        journal.clear_approval("prop-1").unwrap();
        assert!(journal.load_approval("prop-1").unwrap().is_none());
    }

    /// The whole order vocabulary, trigger price included, is what a journal must be able
    /// to answer years later: a stored order that cannot be read back as the order that
    /// was placed is an audit trail with a hole in it.
    #[test]
    fn every_order_type_and_its_trigger_survive_the_journal() {
        let temp = tempfile::tempdir().unwrap();
        let written = [
            (OrderType::Limit, None),
            (OrderType::Market, None),
            (OrderType::Stop, Some(9.5)),
            (OrderType::StopLimit, Some(9.5)),
            (OrderType::TakeProfit, Some(12.5)),
            (OrderType::TakeProfitLimit, Some(12.5)),
        ];
        {
            let journal = journal(temp.path());
            for (index, (order_type, stop_price)) in written.into_iter().enumerate() {
                let mut order = status(&format!("o-{index}"), OrderState::Pending, 0.0);
                order.order_type = order_type;
                order.stop_price = stop_price;
                journal.record_order(ExecutionMode::Live, &order).unwrap();
            }
        }

        let orders = journal(temp.path()).load_orders().unwrap();
        assert_eq!(orders.len(), written.len());
        for (index, stored) in orders.iter().enumerate() {
            assert_eq!(
                stored.status.order_type, written[index].0,
                "{}",
                stored.status.order_id
            );
            assert_eq!(stored.status.stop_price, written[index].1);
            assert_eq!(stored.mode, ExecutionMode::Live);
        }
        assert_eq!(
            orders[0].status,
            journal(temp.path())
                .load_orders_for_symbol("VWCEd_EQ")
                .unwrap()[0]
                .status,
            "an order reads back whole, not column by column"
        );
    }

    /// A journal written before any order had a trigger price must keep opening: the
    /// operator's history is not a file this tool is allowed to invalidate.
    #[test]
    fn a_journal_written_without_a_trigger_column_is_upgraded_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("old-stop.db");
        {
            let connection = Connection::open(&path).unwrap();
            connection.execute_batch(SCHEMA).unwrap();
            connection
                .execute_batch("ALTER TABLE orders DROP COLUMN stop_price")
                .unwrap();
            let present = connection
                .prepare("SELECT 1 FROM pragma_table_info('orders') WHERE name = 'stop_price'")
                .unwrap()
                .exists([])
                .unwrap();
            assert!(!present, "the fixture must not already have the column");
            connection
                .execute(
                    r#"INSERT INTO orders (
                       order_id, client_order_id, symbol, side, order_type, time_validity,
                       requested_quantity, filled_quantity, limit_price, average_fill_price,
                       state, status_message, currency, mode, created_at, updated_at
                   ) VALUES ('o-legacy',NULL,'BTC-EUR','sell','limit','GTC',0.5,0.5,90000.0,NULL,
                             'filled',NULL,'EUR','live',?1,?2)"#,
                    params![Journal::text(ts()), Journal::text(ts())],
                )
                .unwrap();
        }

        let journal = Journal::open(&path).expect("a journal with no trigger column opens");
        let orders = journal.load_orders().unwrap();
        assert_eq!(orders.len(), 1);
        assert_eq!(
            orders[0].status.stop_price, None,
            "an older row has no trigger to report"
        );
        assert_eq!(orders[0].status.state, OrderState::Filled);
        assert_eq!(orders[0].mode, ExecutionMode::Live);

        let mut stop = orders[0].status.clone();
        stop.order_id = "o-stop".to_string();
        stop.order_type = OrderType::StopLimit;
        stop.stop_price = Some(88_000.0);
        journal.record_order(ExecutionMode::Live, &stop).unwrap();

        let journal = Journal::open(&path).expect("the migrated journal reopens");
        let orders = journal.load_orders().unwrap();
        assert_eq!(orders.len(), 2, "the migration loses nothing");
        let stop = orders
            .iter()
            .find(|order| order.status.order_id == "o-stop")
            .expect("the stop order is there");
        assert_eq!(stop.status.stop_price, Some(88_000.0));
        assert_eq!(stop.status.order_type, OrderType::StopLimit);
        assert_eq!(
            orders
                .iter()
                .find(|order| order.status.order_id == "o-legacy")
                .expect("the legacy row survived")
                .status
                .stop_price,
            None
        );
    }

    #[test]
    fn fills_and_fees_round_trip() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        for (index, (quantity, commission, fx_fee)) in
            [(1.0, 0.5, 0.1), (1.0, 0.5, 0.1), (0.5, 0.25, 0.05)]
                .iter()
                .enumerate()
        {
            let fill = Fill {
                fill_id: format!("f-{index}"),
                order_id: "o-1".to_string(),
                symbol: "Novo-B_EQ".to_string(),
                side: Side::Buy,
                quantity: *quantity,
                price: 300.0,
                commission: *commission,
                fx_fee: *fx_fee,
                currency: "DKK".to_string(),
                timestamp: ts(),
            };
            journal.record_fill(ExecutionMode::Paper, &fill).unwrap();
        }
        let fills = journal.load_fills().unwrap();
        assert_eq!(fills.len(), 3);
        assert_eq!(journal.load_fills_for_order("o-1").unwrap().len(), 3);
        assert_eq!(journal.load_fills_for_order("other").unwrap().len(), 0);
        let (commission, fx_fee) = journal.fee_totals().unwrap();
        assert!((commission - 1.25).abs() < 1e-9);
        assert!((fx_fee - 0.25).abs() < 1e-9);
    }

    #[test]
    fn positions_upsert_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        let position = Position {
            symbol: "ASMLa_EQ".to_string(),
            quantity: 0.5,
            average_price: 700.0,
            current_price: Some(710.0),
            market_value: 355.0,
            unrealised_pnl: 5.0,
            currency: "EUR".to_string(),
        };
        journal.upsert_position(&position, ts()).unwrap();
        journal
            .upsert_position(
                &Position {
                    quantity: 1.0,
                    market_value: 710.0,
                    unrealised_pnl: 10.0,
                    ..position
                },
                ts(),
            )
            .unwrap();
        let positions = journal.load_positions().unwrap();
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].quantity, 1.0);
        assert_eq!(positions[0].market_value, 710.0);
        assert_eq!(positions[0].average_price, 700.0);
    }

    #[test]
    fn observations_and_rejections_round_trip() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        let observation = MarketObservation {
            symbol: "VWCEd_EQ".to_string(),
            observed_at: ts(),
            last_price: 11.0,
            bid: Some(10.99),
            ask: Some(11.01),
            spread_bps: Some(18.2),
            daily_volume: 250_000.0,
            sma: Some(12.0),
            divergence: Some(-0.0833),
            mode: ExecutionMode::Paper,
        };
        let id = journal.record_observation(&observation).unwrap();
        assert!(id > 0);
        let loaded = journal.load_observations(10).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0], observation);

        let reasons = vec![
            RejectionReason::new(RejectionCode::PositionSizeLimit, "120 > 100"),
            RejectionReason::new(RejectionCode::SpreadAboveMaximum, "40 bps > 25 bps"),
        ];
        journal
            .record_rejected_candidate(&candidate(), &reasons)
            .unwrap();
        let rejections = journal.load_rejected_candidates(10).unwrap();
        assert_eq!(rejections.len(), 1);
        assert_eq!(rejections[0].candidate, candidate());
        assert_eq!(rejections[0].reasons, reasons);
        assert_eq!(journal.count("rejected_candidates").unwrap(), 1);
    }

    #[test]
    fn daily_logbook_keys_on_day_and_mode() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        let entry = DailyLogEntry {
            day: ts().date_naive(),
            mode: ExecutionMode::Paper,
            starting_capital: 500.0,
            ending_capital: 497.5,
            realised_pnl: -2.5,
            unrealised_pnl: 1.0,
            commission_total: 2.0,
            fx_fee_total: 0.5,
            orders_submitted: 1,
            orders_filled: 1,
            candidates_rejected: 3,
            gpu_window_open_at_log: true,
            notes: "one limit fill".to_string(),
        };
        journal.record_daily_log(&entry, ts()).unwrap();
        journal
            .record_daily_log(
                &DailyLogEntry {
                    ending_capital: 501.0,
                    orders_submitted: 2,
                    ..entry.clone()
                },
                ts(),
            )
            .unwrap();
        journal
            .record_daily_log(
                &DailyLogEntry {
                    mode: ExecutionMode::Backtest,
                    ..entry.clone()
                },
                ts(),
            )
            .unwrap();

        let loaded = journal.load_daily_log().unwrap();
        assert_eq!(loaded.len(), 2, "one row per (day, mode)");
        let paper = loaded
            .iter()
            .find(|row| row.mode == ExecutionMode::Paper)
            .unwrap();
        assert_eq!(paper.ending_capital, 501.0);
        assert_eq!(paper.orders_submitted, 2);
        assert!(paper.gpu_window_open_at_log);
        assert_eq!(paper.notes, "one limit fill");
    }

    #[test]
    fn reconciliation_reports_are_stored_as_json() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        assert!(journal.latest_reconciliation().unwrap().is_none());
        let report = serde_json::json!({"drift": [{"order_id": "o-1", "kind": "missing_local"}]});
        let id = journal
            .record_reconciliation(ExecutionMode::Paper, ts(), 3, 4, &report)
            .unwrap();
        assert!(id > 0);
        assert_eq!(
            journal.latest_reconciliation().unwrap().as_ref(),
            Some(&report)
        );
        assert_eq!(journal.count("reconciliations").unwrap(), 1);
    }

    #[test]
    fn journal_survives_reopening_and_checkpoint() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("lucina.db");
        {
            let journal = Journal::open(&path).unwrap();
            journal
                .record_order(
                    ExecutionMode::Backtest,
                    &status("o-1", OrderState::Filled, 2.0),
                )
                .unwrap();
            journal
                .record_fill(
                    ExecutionMode::Backtest,
                    &Fill {
                        fill_id: "f-1".to_string(),
                        order_id: "o-1".to_string(),
                        symbol: "VWCEd_EQ".to_string(),
                        side: Side::Buy,
                        quantity: 2.0,
                        price: 10.9,
                        commission: 0.5,
                        fx_fee: 0.0,
                        currency: "EUR".to_string(),
                        timestamp: ts(),
                    },
                )
                .unwrap();
            let wal = temp.path().join("lucina.db-wal");
            assert!(wal.exists(), "WAL sidecar should exist while writing");
            journal.checkpoint().unwrap();
            assert_eq!(
                std::fs::metadata(&wal).map(|meta| meta.len()).unwrap_or(0),
                0
            );
        }
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.load_orders().unwrap().len(), 1);
        assert_eq!(reopened.load_fills().unwrap().len(), 1);
        assert!(reopened.health().healthy);
        // Re-opening is idempotent: the migration is CREATE IF NOT EXISTS.
        assert_eq!(reopened.count("orders").unwrap(), 1);
    }

    #[test]
    fn health_reports_malformed_rows() {
        let temp = tempfile::tempdir().unwrap();
        let journal = journal(temp.path());
        journal
            .record_order(
                ExecutionMode::Paper,
                &status("o-1", OrderState::Pending, 0.0),
            )
            .unwrap();
        journal
            .connection
            .execute(
                "UPDATE orders SET side = 'short' WHERE order_id = 'o-1'",
                [],
            )
            .unwrap();
        let error = journal
            .load_orders()
            .expect_err("an unknown side must not be silently accepted");
        assert!(matches!(error, JournalError::Corrupt(message) if message.contains("short")));

        journal
            .connection
            .execute("UPDATE orders SET side = 'buy' WHERE order_id = 'o-1'", [])
            .unwrap();
        assert!(journal.load_orders().unwrap().len() == 1);
    }

    #[test]
    fn nested_journal_paths_are_created() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("var").join("lib").join("lucina.db");
        let journal = Journal::open(&path).expect("parent directories are created");
        assert!(path.exists());
        assert_eq!(journal.path(), path);
    }
}
