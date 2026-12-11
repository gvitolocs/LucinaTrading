//! `lucina-trading serve` — the PAPER daemon and its read-only status surface.
//!
//! The daemon runs the same audited cycle as `paper-cycle`, on a timer, across
//! every instrument the owner authorized: refresh the archive, reconcile the
//! journal against the venue, ask the baseline what it thinks, put the answer
//! through the risk engine and journal the decision either way.
//!
//! `--venue` says where the orders go, and every venue is paper:
//!
//! - `t212-demo` — the Trading 212 **demo** account (`Trading212Client::paper`).
//! - `bitvavo-paper` — Bitvavo's live EUR prices (`/v2/ticker/book`, `/v2/candles`)
//!   driving the local book. Bitvavo is read for market data only; this module
//!   never builds an order path to it.
//! - `paper-sim` — the local book priced from the EU daily bars alone.
//! - `auto` (default) — the demo account when its credentials are installed, the
//!   local book otherwise, and the report keeps saying which one it picked.
//!
//! The local book is journal-backed: cash, positions, resting orders and fills
//! live in the same SQLite journal as everything else, so a restart continues the
//! account instead of starting a fresh one. It refuses to start when the policy
//! has no `experimental_capital`, because there would be no balance to trade. A
//! policy that sets `live_authorized = true` is refused at startup rather than
//! half-run, in every venue.
//!
//! Alongside the loop it serves a read-only HTTP surface on a loopback port:
//!
//! ```text
//! GET /health    {"status":"ok","mode":"paper","venue":"bitvavo-paper"}
//! GET /state     the full TradingStateReport, as JSON
//! GET /observe   the same state as short plain text, for Lucina to read out
//! GET /explain   recent decisions with their rationales; ?symbol= filters one
//! ```
//!
//! Handlers answer from the last published report, so a broker outage or an
//! unplugged MyBook changes what the report *says*, never whether it answers.
//! Binding anywhere but 127.0.0.1 or ::1 needs `--allow-non-loopback`, because the
//! surface names positions, prices and rationales even though it cannot change any
//! of them. Credentials are read once, at startup: install them before starting the
//! daemon and restart it to pick up a rotation. The operator kill switch stays
//! `paper-cycle --halt`; this process only ever adds paper risk.

use std::fmt::Display;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use serde::Serialize;
use serde_json::{json, Value};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::RwLock;

use lucina_trading_broker::{
    reconcile_orders, BitvavoClient, BitvavoCredentials, Broker, PaperBook, PaperQuote,
    ReconciliationReport, SimConfig, Trading212Client, Trading212Credentials,
};
use lucina_trading_core::{
    copenhagen, is_eu_market_hours, is_gpu_window_open, AccountSummary, Bar, CapitalPolicy,
    DailyLogEntry, ExecutionMode, Fill, MarketContext, MarketObservation, OrderRequest,
    OrderStatus, PortfolioState, Position, RejectionCode, RejectionReason, RiskDecision,
    RiskEngine, Side, TimeValidity, TradeCandidate,
};
use lucina_trading_storage::{Journal, MyBook, ReplicationOutcome};
use lucina_trading_strategy::{copenhagen_day, Action, BnfStrategy, Holding, Signal};

use crate::commands::{refresh_eu_bars, IngestSummary, Paths, Rendered};
use crate::explain::{self, DecisionReport, ReportError, TradingStateReport};
use crate::pnl;
use crate::yahoo;

/// Where the read-only surface listens unless the operator says otherwise.
pub const DEFAULT_BIND: &str = "127.0.0.1:18768";
/// Seconds between cycles: a quarter of an hour keeps one demo day readable and
/// costs the chart host four requests a day per instrument.
pub const DEFAULT_INTERVAL_SECS: u64 = 900;
/// How long a client gets to send a request line before the connection is dropped.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
/// A status request is one short line; anything larger is not this server's client.
const MAX_REQUEST_BYTES: usize = 8 * 1024;

/// Everything `serve` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub policy_path: PathBuf,
    pub bind: String,
    pub interval_secs: u64,
    pub paths: Paths,
    /// Decide and journal, never submit.
    pub dry_run: bool,
    /// The only way to serve outside the loopback range.
    pub allow_non_loopback: bool,
    pub json: bool,
    /// Where orders and prices come from.
    pub venue: Venue,
}

/// Which execution surface `serve` runs its paper cycles against.
///
/// Every one of these is paper-only: the difference is where the prices come
/// from and whether an order leaves this machine at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Venue {
    /// The demo account when its credentials work, the local book otherwise.
    Auto,
    /// Trading 212 Demo: orders go to the demo endpoint and nowhere else.
    T212Demo,
    /// Bitvavo's public EUR prices, executed in the local book.
    BitvavoPaper,
    /// EU daily bars, executed in the local book.
    PaperSim,
}

impl Venue {
    /// The name the surface, the log and the JSON use for this venue.
    pub fn label(self) -> &'static str {
        match self {
            Venue::Auto => "auto",
            Venue::T212Demo => "t212-demo",
            Venue::BitvavoPaper => "bitvavo-paper",
            Venue::PaperSim => "paper-sim",
        }
    }

    /// What `auto` settled on, given whether the demo credentials loaded.
    fn resolved(self, demo_available: bool) -> &'static str {
        match self {
            Venue::Auto if demo_available => Venue::T212Demo.label(),
            Venue::Auto => Venue::PaperSim.label(),
            other => other.label(),
        }
    }
}

/// The label for a daemon that connected to nothing, so a report can leave the
/// venue out instead of claiming a name that trades.
const NO_VENUE: &str = "none";

fn venue_in_report(label: &'static str) -> Option<&'static str> {
    (label != NO_VENUE).then_some(label)
}

/// The venue a daemon was handed, already resolved into its parts.
struct VenueParts {
    broker: Option<Arc<dyn Broker>>,
    paper: Option<Arc<PaperBook>>,
    bitvavo: Option<Arc<BitvavoClient>>,
    absent: Option<String>,
    note: Option<String>,
    label: &'static str,
}

/// The fee model the local book charges, from the policy the cycle is running.
///
/// Spread and slippage stay at zero because the venue prices from a real order
/// book or from a real bar: the difference between the two is already in the
/// price. What is left to charge is the fee a broker takes and the cost of
/// converting a currency the account is not denominated in.
fn paper_costs(policy: &CapitalPolicy) -> SimConfig {
    let bitvavo = policy
        .authorized_instruments
        .iter()
        .any(|symbol| symbol.to_ascii_uppercase().ends_with("-EUR"));
    SimConfig {
        commission_per_order: if bitvavo { 0.15 } else { 0.0 },
        spread_bps: 0.0,
        slippage_bps: 0.0,
        fx_fee_bps: 0.0,
        // The book charges the venue as a flat per-order commission, not a
        // percentage of notional, so there is no fee to model here.
        fee_bps: 0.0,
        base_currency: Some(
            policy
                .base_currency
                .clone()
                .unwrap_or_else(|| "EUR".to_string()),
        ),
        fractional_instruments: policy.fractional_instruments.clone(),
        fractional_quantity_step: policy.fractional_quantity_step,
    }
}

/// The Bitvavo market for a policy symbol: EUR pairs only, in the `BTC-EUR` shape
/// the adapter expects. Anything else — a Yahoo ticker, a US dollar pair — is not
/// a Bitvavo market and comes back as `None`.
fn bitvavo_market(symbol: &str) -> Option<String> {
    let upper = symbol.trim().to_ascii_uppercase();
    let (base, quote) = upper.split_once('-')?;
    if base.is_empty() || !quote.eq_ignore_ascii_case("EUR") {
        return None;
    }
    if !base.chars().all(|ch| ch.is_ascii_alphanumeric()) {
        return None;
    }
    Some(upper)
}

/// Resolve `--bind` and apply the loopback rule.
///
/// Nothing about the surface becomes writable by passing `--allow-non-loopback`,
/// but the operator has to say out loud that other machines will be able to read
/// the book before that happens.
pub fn authorize_bind(bind: &str, allow_non_loopback: bool) -> Result<SocketAddr> {
    let address = resolve_bind(bind).with_context(|| format!("cannot use bind address {bind}"))?;
    if !allow_non_loopback && !address.ip().is_loopback() {
        return Err(anyhow!(
            "refusing to bind {bind}: serve is loopback-only, pass --allow-non-loopback to expose \
             positions, prices and rationales on another interface"
        ));
    }
    Ok(address)
}

fn resolve_bind(bind: &str) -> Result<SocketAddr> {
    use std::net::ToSocketAddrs;
    let bind = bind.trim();
    if bind.is_empty() {
        return Err(anyhow!("empty bind address"));
    }
    if let Ok(address) = bind.parse::<SocketAddr>() {
        return Ok(address);
    }
    let mut resolved = bind
        .to_socket_addrs()
        .context("expected HOST:PORT or IP:PORT")?;
    resolved
        .next()
        .ok_or_else(|| anyhow!("resolves to no address"))
}

/// The two reasons this daemon will not take risk under a given policy.
///
/// The LIVE refusal is the important one: a policy written for real money must not
/// be handed to a process whose operator believes it is a paper daemon.
fn paper_only(policy: &CapitalPolicy) -> Result<(), Vec<String>> {
    let mut refusals = Vec::new();
    if policy.live_authorized {
        refusals.push(
            "live_authorized = true, and this daemon is PAPER-only: it builds no LIVE client, so \
             a policy written for real money is refused here rather than run half-understood"
                .to_string(),
        );
    }
    if let Err(errors) = RiskEngine::new(policy.clone()).validate_for_mode(ExecutionMode::Paper) {
        refusals.extend(errors);
    }
    if refusals.is_empty() {
        Ok(())
    } else {
        Err(refusals)
    }
}

/// Record that one step did not complete, and carry on. A daemon that stops
/// answering because a call failed is worse than one that says what failed.
fn noted(
    errors: &mut Vec<ReportError>,
    now: DateTime<Utc>,
    source: &str,
    action: &str,
    error: impl Display,
) {
    errors.push(ReportError::new(source, format!("{action}: {error}"), now));
}

/// What the handlers read: one pointer swap per cycle, so a request never waits on
/// the venue, the archive or the journal.
type Published = Arc<RwLock<Arc<TradingStateReport>>>;

/// What one instrument's pass through the cycle produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstrumentCycle {
    pub symbol: String,
    pub bars: usize,
    pub last_price: Option<f64>,
    /// The baseline's answer, rationale included, or `None` when the archive is too
    /// short for a moving average to mean anything.
    pub signal: Option<Signal>,
    pub submitted: Option<OrderStatus>,
    /// Every reason the gate or the sizing rule gave for refusing the candidate.
    pub rejected: Vec<RejectionReason>,
    /// Why nothing was decided, when that is the outcome.
    pub note: Option<String>,
}

/// One comparison of the journal against the venue's working order list.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Reconciliation {
    pub journaled: usize,
    pub working_at_venue: usize,
    pub report: ReconciliationReport,
}

/// What one cycle did. Written to the log as it happens and kept as the daemon's
/// own machine-readable record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CycleOutcome {
    pub at: DateTime<Utc>,
    /// `t212-demo`, `bitvavo-paper` or `paper-sim`.
    pub venue: String,
    /// What the venue choice decided, when `auto` had to settle for something.
    pub venue_note: Option<String>,
    pub eu_market_open: bool,
    pub gpu_window_open: bool,
    pub dry_run: bool,
    pub account: Option<AccountSummary>,
    pub positions: usize,
    pub reconciliation: Option<Reconciliation>,
    pub bars: Vec<IngestSummary>,
    pub instruments: Vec<InstrumentCycle>,
    /// The local book's own figures, when this cycle ran on one.
    pub paper: Option<PaperSummary>,
    pub replication: Option<ReplicationOutcome>,
    pub errors: Vec<ReportError>,
    pub submitted: usize,
}

/// What the local book did in one cycle.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PaperSummary {
    pub capital: f64,
    pub cash: f64,
    pub equity: f64,
    /// Executions taken this cycle.
    pub fills: usize,
    /// Orders whose state moved this cycle, fills included.
    pub orders_updated: usize,
    /// The prices the book was judged against, in symbol order.
    pub prices: Vec<PaperQuote>,
}

impl CycleOutcome {
    /// Operator-readable log of one cycle.
    fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "cycle          {} — eu market {} · gpu {} · venue {}{}",
            self.at.format("%Y-%m-%d %H:%M:%S UTC"),
            if self.eu_market_open {
                "open"
            } else {
                "closed"
            },
            if self.gpu_window_open {
                "open"
            } else {
                "closed"
            },
            self.venue,
            if self.dry_run { " (dry run)" } else { "" },
        )];
        if let Some(note) = &self.venue_note {
            lines.push(format!("venue          {note}"));
        }
        if let Some(summary) = &self.account {
            lines.push(format!(
                "account        {:.2} {} total, {:.2} cash, {} positions",
                summary.total, summary.currency, summary.cash, self.positions
            ));
        }
        if let Some(book) = &self.paper {
            lines.push(format!(
                "book           {:.2} cash + {:.2} held · {} fill(s) this cycle, priced from {}",
                book.cash,
                book.equity - book.cash,
                book.fills,
                book.prices
                    .iter()
                    .map(|quote| quote.source.clone())
                    .collect::<Vec<String>>()
                    .join(", ")
            ));
        }
        if let Some(reconciliation) = &self.reconciliation {
            lines.push(format!(
                "reconciliation {} ({} journaled, {} working at the venue)",
                if reconciliation.report.is_consistent() {
                    "consistent".to_string()
                } else {
                    format!("{} difference(s)", reconciliation.report.drift_count())
                },
                reconciliation.journaled,
                reconciliation.working_at_venue
            ));
        }
        if self.bars.is_empty() {
            lines.push(if self.eu_market_open {
                "bars           no window fetched into the archive this cycle".to_string()
            } else {
                "bars           outside the european session, nothing fetched".to_string()
            });
        }
        for summary in &self.bars {
            match &summary.error {
                Some(error) => {
                    lines.push(format!("{:<14} refresh FAILED — {error}", summary.ticker))
                }
                None => lines.push(format!(
                    "{:<14} {} bars ({} new, {} stored)",
                    summary.ticker, summary.bars_fetched, summary.bars_added, summary.bars_stored
                )),
            }
        }
        for entry in &self.instruments {
            let decision = match (&entry.submitted, entry.rejected.first()) {
                (Some(order), _) => format!("placed {} {}", order.side, order.order_id),
                (None, Some(_)) => format!("rejected ({} reason(s))", entry.rejected.len()),
                (None, None) => "no order".to_string(),
            };
            lines.push(format!(
                "{:<14} {} bars, last {} — {decision}",
                entry.symbol,
                entry.bars,
                entry
                    .last_price
                    .map(|price| format!("{price:.4}"))
                    .unwrap_or_else(|| "unpriced".to_string()),
            ));
            if let Some(signal) = &entry.signal {
                lines.push(format!("  signal       {}", signal.rationale));
            }
            for reason in &entry.rejected {
                lines.push(format!("  risk         {reason}"));
            }
            if let Some(note) = &entry.note {
                lines.push(format!("  note         {note}"));
            }
        }
        match &self.replication {
            Some(snapshot) => lines.push(format!(
                "audit          journal snapshot + experience jsonl on the archive ({} rows)",
                snapshot.exported_rows
            )),
            None => lines.push("audit          not replicated this cycle".to_string()),
        }
        if self.errors.is_empty() {
            lines.push("errors         none".to_string());
        } else {
            for error in &self.errors {
                lines.push(format!("error          {}: {}", error.source, error.detail));
            }
        }
        lines
    }
}

/// Everything the decision pass needs, read once per cycle. Bundled so one pass
/// over the authorized instruments takes a single argument.
struct DecisionContext<'a> {
    archive: &'a MyBook,
    engine: &'a RiskEngine,
    /// `None` when the daemon started without credentials.
    venue: Option<&'a dyn Broker>,
    account: Option<&'a AccountSummary>,
    positions: &'a [Position],
    fills: &'a [Fill],
    orders_today: u32,
    mybook_available: bool,
}

/// The daemon: a cycle timer and the surface that publishes its result.
pub struct Daemon {
    config: ServeConfig,
    /// Where the read-only surface is bound.
    bind_addr: SocketAddr,
    broker: Option<Arc<dyn Broker>>,
    /// The local book, when the venue takes orders itself. Held as a concrete
    /// type because quoting it is not part of the venue interface.
    paper: Option<Arc<PaperBook>>,
    /// Bitvavo market data for `--venue bitvavo-paper`. Read-only: no order this
    /// process makes goes through it.
    bitvavo: Option<Arc<BitvavoClient>>,
    /// `t212-demo`, `bitvavo-paper` or `paper-sim`, as the surface says it.
    venue_label: &'static str,
    /// Why there is no venue, kept so every cycle can say it in `recent_errors`.
    venue_absent: Option<String>,
    /// What the venue choice decided, when `auto` had to pick something else.
    venue_note: Option<String>,
    chart: yahoo::YahooClient,
    universe: Vec<yahoo::EuInstrument>,
    range: String,
    published: Published,
}

/// Enough to name the run in a log line; the credentials never live here.
impl std::fmt::Debug for Daemon {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Daemon")
            .field("bind", &self.bind_addr)
            .field("interval_secs", &self.config.interval_secs)
            .field("dry_run", &self.config.dry_run)
            .field("venue", &self.venue_label)
            .field("universe", &self.universe.len())
            .finish()
    }
}

impl Daemon {
    /// Build the daemon the command line asked for.
    ///
    /// `auto` is the only venue that decides anything, and it decides from one
    /// fact: whether demo credentials load. Everything else is named on the
    /// command line. A paper venue that cannot be funded is a startup failure,
    /// not a silent fall back to a demo account nobody asked for.
    pub fn new(config: &ServeConfig) -> Result<Self> {
        let chart = yahoo::YahooClient::new();
        let universe = yahoo::eu_universe();
        // Loading credentials reads files under `$XDG_RUNTIME_DIR`, so a run that
        // never names the demo account should not touch them.
        let demo = || {
            Trading212Credentials::load(None)
                .map(|credentials| {
                    Arc::new(Trading212Client::paper(credentials)) as Arc<dyn Broker>
                })
                .map_err(|error| error.to_string())
        };
        match config.venue {
            Venue::T212Demo => match demo() {
                Ok(broker) => Self::with_venue(config, Some(broker), None, chart, universe),
                Err(reason) => Err(anyhow!(
                    "--venue t212-demo needs Trading 212 demo credentials: {reason}"
                )),
            },
            Venue::Auto => match demo() {
                Ok(broker) => Self::with_venue(config, Some(broker), None, chart, universe),
                Err(reason) => {
                    let mut daemon =
                        Self::with_paper(config, Self::paper_book(config)?, None, chart, universe)?;
                    daemon.venue_label = config.venue.resolved(false);
                    daemon.venue_note = Some(format!(
                        "no demo credentials, so the local paper book took the orders: {reason}"
                    ));
                    Ok(daemon)
                }
            },
            Venue::PaperSim => {
                Self::with_paper(config, Self::paper_book(config)?, None, chart, universe)
            }
            Venue::BitvavoPaper => {
                let bitvavo = Arc::new(Self::bitvavo_reader()?);
                Self::with_paper(
                    config,
                    Self::paper_book(config)?,
                    Some(bitvavo),
                    chart,
                    universe,
                )
            }
        }
    }

    /// The local book, rebuilt from what the journal already holds.
    ///
    /// The capital comes from the policy and the fills from the journal, which is
    /// what makes a restart continue the same paper account. Nothing here opens a
    /// network connection to any broker.
    fn paper_book(config: &ServeConfig) -> Result<Arc<PaperBook>> {
        let policy = CapitalPolicy::load(&config.policy_path)
            .with_context(|| format!("cannot load policy {}", config.policy_path.display()))?;
        let store = Journal::open(config.paths.journal_path()).with_context(|| {
            format!(
                "cannot open journal {}",
                config.paths.journal_path().display()
            )
        })?;
        let fills = store
            .load_fills_for_mode(ExecutionMode::Paper)
            .context("paper fills unreadable")?;
        let resting: Vec<OrderStatus> = store
            .load_orders()?
            .into_iter()
            .filter(|row| row.mode == ExecutionMode::Paper && !row.status.state.is_terminal())
            .map(|row| row.status)
            .collect();
        let book = PaperBook::reconstruct(
            policy.experimental_capital.unwrap_or_default(),
            paper_costs(&policy),
            &resting,
            &fills,
        )
        .map_err(|error| {
            anyhow!(
                "the paper venue cannot start under policy {}: {error}",
                config.policy_path.display()
            )
        })?;
        Ok(Arc::new(book))
    }

    /// Bitvavo market data, with keys when they are installed.
    ///
    /// Only the read routes are ever called from here: a paper daemon does not
    /// have an order path to Bitvavo, and `BitvavoClient`'s own order refusal is
    /// the second thing standing between this process and a real order.
    fn bitvavo_reader() -> Result<BitvavoClient> {
        Ok(match BitvavoCredentials::load(None) {
            Ok(credentials) => BitvavoClient::paper(credentials),
            Err(_) => BitvavoClient::public(),
        })
    }

    /// Assemble a daemon whose venue, chart host and instrument table are supplied.
    ///
    /// Every startup check still applies: an unusable interval, a policy this daemon
    /// will not run, or a non-loopback bind all refuse here exactly as they do from
    /// the command line.
    pub fn with_venue(
        config: &ServeConfig,
        broker: Option<Arc<dyn Broker>>,
        venue_absent: Option<String>,
        chart: yahoo::YahooClient,
        universe: Vec<yahoo::EuInstrument>,
    ) -> Result<Self> {
        let label = if broker.is_some() {
            Venue::T212Demo.label()
        } else {
            NO_VENUE
        };
        let parts = VenueParts {
            broker,
            paper: None,
            bitvavo: None,
            absent: venue_absent,
            note: None,
            label,
        };
        Self::with_parts(config, parts, chart, universe)
    }

    /// Assemble a daemon that trades on the local paper book.
    pub fn with_paper(
        config: &ServeConfig,
        book: Arc<PaperBook>,
        bitvavo: Option<Arc<BitvavoClient>>,
        chart: yahoo::YahooClient,
        universe: Vec<yahoo::EuInstrument>,
    ) -> Result<Self> {
        let label = if bitvavo.is_some() {
            Venue::BitvavoPaper.label()
        } else {
            Venue::PaperSim.label()
        };
        let parts = VenueParts {
            paper: Some(book.clone()),
            broker: Some(book),
            bitvavo,
            absent: None,
            note: None,
            label,
        };
        Self::with_parts(config, parts, chart, universe)
    }

    fn with_parts(
        config: &ServeConfig,
        parts: VenueParts,
        chart: yahoo::YahooClient,
        universe: Vec<yahoo::EuInstrument>,
    ) -> Result<Self> {
        if config.interval_secs == 0 {
            return Err(anyhow!("--interval-secs must be at least 1"));
        }
        let policy = CapitalPolicy::load(&config.policy_path)
            .with_context(|| format!("cannot load policy {}", config.policy_path.display()))?;
        paper_only(&policy).map_err(|reasons| {
            anyhow!(
                "policy {} is refused by a PAPER-only daemon: {}",
                config.policy_path.display(),
                reasons.join("; ")
            )
        })?;
        let bind_addr = authorize_bind(&config.bind, config.allow_non_loopback)?;
        let cold = cold_state(
            config,
            venue_in_report(parts.label),
            parts.absent.as_deref(),
            Utc::now(),
        );
        Ok(Self {
            config: config.clone(),
            bind_addr,
            broker: parts.broker,
            paper: parts.paper,
            bitvavo: parts.bitvavo,
            venue_label: parts.label,
            venue_absent: parts.absent,
            venue_note: parts.note,
            chart,
            universe,
            range: yahoo::DEFAULT_RANGE.to_string(),
            published: Arc::new(RwLock::new(Arc::new(cold))),
        })
    }

    pub fn bind_addr(&self) -> SocketAddr {
        self.bind_addr
    }

    /// The report the surface is answering with right now.
    pub async fn state(&self) -> Arc<TradingStateReport> {
        self.published.read().await.clone()
    }

    /// Load the policy and decide whether this cycle may take any risk at all.
    fn trading_gate(
        &self,
        errors: &mut Vec<ReportError>,
        now: DateTime<Utc>,
    ) -> Option<RiskEngine> {
        let policy = match CapitalPolicy::load(&self.config.policy_path) {
            Ok(policy) => policy,
            Err(error) => {
                noted(
                    errors,
                    now,
                    "policy",
                    &format!("{} unreadable", self.config.policy_path.display()),
                    error,
                );
                return None;
            }
        };
        if let Err(reasons) = paper_only(&policy) {
            noted(
                errors,
                now,
                "policy",
                "no risk taken this cycle",
                reasons.join("; "),
            );
            return None;
        }
        Some(RiskEngine::new(policy))
    }

    /// One cycle, start to finish. Total by design: whatever could not be read is
    /// in `errors` and in the published report.
    pub async fn cycle(&self, now: DateTime<Utc>) -> CycleOutcome {
        let mut errors: Vec<ReportError> = Vec::new();
        if let Some(message) = &self.venue_absent {
            errors.push(ReportError::new("broker", message.clone(), now));
        }
        if let Some(message) = &self.venue_note {
            // Which venue answered is something every report should keep saying:
            // a fallback at startup is not a condition that repaired itself.
            errors.push(ReportError::new("venue", message.clone(), now));
        }
        let engine = self.trading_gate(&mut errors, now);

        let book = self.config.paths.mybook();
        let health = book.check_health();
        let journal_path = self.config.paths.journal_path();
        let journal = match Journal::open(&journal_path) {
            Ok(store) => Some(store),
            Err(error) => {
                noted(
                    &mut errors,
                    now,
                    "journal",
                    &format!("cannot open {}", journal_path.display()),
                    error,
                );
                None
            }
        };

        // --- 1: bars during the european session ----------------------------
        let bars = if is_eu_market_hours(now) {
            refresh_archive(
                &self.chart,
                &book,
                &self.universe,
                &self.range,
                &health,
                &mut errors,
                now,
            )
            .await
        } else {
            Vec::new()
        };

        // --- 2: price the local book, and write down what it executed --------
        // Before the venue is read: on a paper cycle the venue *is* this book, and
        // an account summary taken before settlement is last cycle's answer.
        let mut paper = match (journal.as_ref(), self.paper.as_ref()) {
            (Some(store), Some(venue)) => Some(
                self.settle_paper(store, venue, &book, &mut errors, now)
                    .await,
            ),
            (None, Some(_)) => {
                noted(
                    &mut errors,
                    now,
                    "journal",
                    "paper book not settled",
                    "the journal it writes to could not be opened",
                );
                None
            }
            _ => None,
        };

        // --- the venue, then the journal it must agree with -----------------
        let mut account = None;
        let mut positions: Vec<Position> = Vec::new();
        let mut working: Vec<OrderStatus> = Vec::new();
        let mut positions_read = false;
        let mut orders_read = false;
        if let Some(venue) = self.broker.as_deref() {
            match venue.account_summary().await {
                Ok(summary) => account = Some(summary),
                Err(error) => noted(&mut errors, now, "broker", "account summary failed", error),
            }
            match venue.positions().await {
                Ok(loaded) => {
                    positions = loaded;
                    positions_read = true;
                }
                Err(error) => noted(&mut errors, now, "broker", "positions failed", error),
            }
            match venue.open_orders().await {
                Ok(loaded) => {
                    working = loaded;
                    orders_read = true;
                }
                Err(error) => noted(&mut errors, now, "broker", "open orders failed", error),
            }
        }

        // Reconciliation needs both sides. Comparing against nothing would report
        // every journaled order as missing, so a failed read is an error, not drift.
        let reconciliation = if orders_read {
            match journal.as_ref() {
                Some(store) => reconcile_with_journal(store, &working, now, &mut errors),
                None => None,
            }
        } else {
            if self.broker.is_some() {
                noted(
                    &mut errors,
                    now,
                    "journal",
                    "not reconciled",
                    "no journaled orders to compare against",
                );
            }
            None
        };
        let fills = match journal
            .as_ref()
            .map(|store| store.load_fills_for_mode(ExecutionMode::Paper))
        {
            Some(Ok(loaded)) => loaded,
            Some(Err(error)) => {
                noted(&mut errors, now, "journal", "fills unreadable", error);
                Vec::new()
            }
            None => Vec::new(),
        };

        // --- 3: the baseline, the gate, the order, the audit trail ----------
        let mut instruments = Vec::new();
        if let (Some(engine), Some(store)) = (engine.as_ref(), journal.as_ref()) {
            let mut context = DecisionContext {
                archive: &book,
                engine,
                venue: self.broker.as_deref(),
                account: account.as_ref(),
                positions: &positions,
                fills: &fills,
                orders_today: orders_on(store, now),
                mybook_available: health.available,
            };
            let (decided, decision_errors) = self.evaluate(&mut context, store, now).await;
            errors.extend(decision_errors);

            // An order the book could fill the moment it arrived executed inside
            // the submission, so what it took and what the holdings now are have
            // to be written down before this cycle's audit rows are built.
            if let Some(venue) = self.paper.as_ref() {
                let (taken, orders_updated) = self.sync_paper(store, venue, &mut errors, now);
                if taken > 0 {
                    positions = venue.positions();
                    if let Ok(fresh) = venue.account_summary().await {
                        account = Some(fresh);
                    }
                }
                if let Some(summary) = paper.as_mut() {
                    // Settlement priced the book and the decision pass may have
                    // traded it: the cycle reports the account as it now is.
                    summary.fills += taken;
                    summary.orders_updated += orders_updated;
                    summary.cash = venue.cash();
                    summary.equity = venue.equity();
                }
            }

            // What the venue reported is the book the journal should mirror.
            let mirrored = positions
                .iter()
                .try_for_each(|position| store.upsert_position(position, now));
            if let Err(error) = mirrored {
                noted(&mut errors, now, "journal", "positions not mirrored", error);
            }
            match account.as_ref() {
                Some(summary) => {
                    let capital = self.paper.as_ref().map(|book| book.capital());
                    let entry = daily_entry(
                        store,
                        summary,
                        &positions,
                        &fills,
                        self.venue_label,
                        capital,
                        copenhagen_day(now),
                        now,
                    );
                    if let Err(error) = store.record_daily_log(&entry, now) {
                        noted(&mut errors, now, "journal", "day row not written", error);
                    }
                }
                None => {
                    // Without an account there is no capital to log; writing zeros
                    // would invent the number the whole report is measured against.
                    noted(
                        &mut errors,
                        now,
                        "journal",
                        "no day row written",
                        "no account read this cycle",
                    );
                }
            }
            if let Err(error) = store.checkpoint() {
                noted(&mut errors, now, "journal", "checkpoint failed", error);
            }
            instruments = decided;
        } else if engine.is_some() {
            instruments.push(InstrumentCycle {
                symbol: "*".to_string(),
                bars: 0,
                last_price: None,
                signal: None,
                submitted: None,
                rejected: Vec::new(),
                note: Some("nothing decided: the journal could not be opened".to_string()),
            });
        }
        drop(journal);
        drop(book);

        // --- 4: the audit replica, last, so it copies what this cycle wrote --
        let replication = if health.available {
            let archive = self.config.paths.mybook();
            match archive.replicate_journal_snapshot(&journal_path) {
                Ok(snapshot) => Some(snapshot),
                Err(error) => {
                    noted(
                        &mut errors,
                        now,
                        "mybook",
                        "audit replication failed",
                        error,
                    );
                    None
                }
            }
        } else {
            None
        };

        let submitted = instruments
            .iter()
            .filter(|entry| entry.submitted.is_some())
            .count();
        self.publish(
            &mut errors,
            now,
            &mut account,
            &mut positions,
            positions_read,
        )
        .await;
        CycleOutcome {
            at: now,
            venue: self.venue_label.to_string(),
            venue_note: self.venue_note.clone(),
            eu_market_open: is_eu_market_hours(now),
            gpu_window_open: is_gpu_window_open(now),
            dry_run: self.config.dry_run,
            account,
            positions: positions.len(),
            reconciliation,
            bars,
            instruments,
            paper,
            replication,
            errors,
            submitted,
        }
    }

    /// Price the local book from what the market is doing now, and write down what
    /// it executed.
    ///
    /// A symbol with a Bitvavo EUR market is judged against its live order book;
    /// every other symbol against the newest bar the archive holds. Both are prices
    /// that arrived from outside this process: the book never values a position
    /// with a number it invented, and a symbol with neither stays unpriced, which
    /// the decision pass already says instrument by instrument.
    async fn settle_paper(
        &self,
        store: &Journal,
        venue: &PaperBook,
        archive: &MyBook,
        errors: &mut Vec<ReportError>,
        now: DateTime<Utc>,
    ) -> PaperSummary {
        venue.expire_stale_orders(now);
        let mut prices = Vec::new();
        let symbols = match CapitalPolicy::load(&self.config.policy_path) {
            Ok(policy) => policy.authorized_instruments.clone(),
            Err(error) => {
                noted(errors, now, "policy", "paper book not priced", error);
                Vec::new()
            }
        };
        for symbol in &symbols {
            let mut live = false;
            if let Some(client) = self.bitvavo.as_ref() {
                if let Some(market) = bitvavo_market(symbol) {
                    match client.ticker_book(&market).await {
                        Ok(book) => {
                            let quote = PaperQuote {
                                symbol: symbol.clone(),
                                bid: book.bid,
                                ask: book.ask,
                                as_of: now,
                                source: "bitvavo-book".to_string(),
                            };
                            venue.set_quote(quote.clone());
                            prices.push(quote);
                            live = true;
                        }
                        Err(error) => noted(
                            errors,
                            now,
                            "bitvavo",
                            &format!("{symbol} book unreadable"),
                            error,
                        ),
                    }
                }
            }
            if live {
                continue;
            }
            match archive.load_bars(symbol) {
                Ok(bars) => {
                    if let Some(bar) = bars.last() {
                        venue.push_bar(bar);
                        prices.push(PaperQuote::from_bar(bar));
                    }
                }
                Err(error) => noted(
                    errors,
                    now,
                    "mybook",
                    &format!("{symbol} bars unreadable"),
                    error,
                ),
            }
        }
        let (fills, orders_updated) = self.sync_paper(store, venue, errors, now);
        PaperSummary {
            capital: venue.capital(),
            cash: venue.cash(),
            equity: venue.equity(),
            fills,
            orders_updated,
            prices,
        }
    }

    /// Copy everything the book has taken into the journal, and only then say it
    /// has been copied. A write that failed is retried next cycle, and
    /// `record_fill` replaces by id, so a retry cannot double-count.
    fn sync_paper(
        &self,
        store: &Journal,
        venue: &PaperBook,
        errors: &mut Vec<ReportError>,
        now: DateTime<Utc>,
    ) -> (usize, usize) {
        let sync = venue.unsynced();
        if sync.is_empty() {
            return (0, 0);
        }
        let mut complete = true;
        for fill in &sync.fills {
            if let Err(error) = store.record_fill(ExecutionMode::Paper, fill) {
                noted(
                    errors,
                    now,
                    "journal",
                    &format!("{} fill not written", fill.fill_id),
                    error,
                );
                complete = false;
            }
        }
        for order in &sync.orders {
            if let Err(error) = store.record_order(ExecutionMode::Paper, order) {
                noted(
                    errors,
                    now,
                    "journal",
                    &format!("{} not written", order.order_id),
                    error,
                );
                complete = false;
            }
        }
        if complete {
            venue.mark_synced();
        }
        (sync.fills.len(), sync.orders.len())
    }

    /// Fold this cycle's findings into the report the surface answers with.
    async fn publish(
        &self,
        errors: &mut Vec<ReportError>,
        now: DateTime<Utc>,
        account: &mut Option<AccountSummary>,
        positions: &mut Vec<Position>,
        positions_read: bool,
    ) {
        let mut failures = errors.clone();
        let mut source = if positions_read { "broker" } else { "none" };
        if !positions_read && positions.is_empty() {
            *positions = journaled_positions(&self.config.paths, &mut failures, now);
            if !positions.is_empty() {
                source = "journal";
            }
        }
        *errors = failures.clone();
        let report = build_state(
            &self.config,
            venue_in_report(self.venue_label),
            now,
            account.clone(),
            positions.clone(),
            source,
            failures,
        );
        *self.published.write().await = Arc::new(report);
    }

    /// Evaluate every authorized instrument, journal each observation, refusal and
    /// submission, and put qualifying limit orders on the demo account.
    async fn evaluate(
        &self,
        context: &mut DecisionContext<'_>,
        store: &Journal,
        now: DateTime<Utc>,
    ) -> (Vec<InstrumentCycle>, Vec<ReportError>) {
        let mut errors = Vec::new();
        let mut outcomes = Vec::new();
        let policy = context.engine.policy().clone();
        let base_currency = policy.base_currency().unwrap_or("EUR").to_ascii_uppercase();
        let strategy = BnfStrategy::baseline();
        let submitting = context.venue.is_some() && !self.config.dry_run;

        for symbol in &policy.authorized_instruments {
            let mut entry = InstrumentCycle {
                symbol: symbol.clone(),
                bars: 0,
                last_price: None,
                signal: None,
                submitted: None,
                rejected: Vec::new(),
                note: None,
            };
            let bars = match context.archive.load_bars(symbol) {
                Ok(bars) => bars,
                Err(error) => {
                    noted(
                        &mut errors,
                        now,
                        "mybook",
                        &format!("{symbol} bars unreadable"),
                        error,
                    );
                    outcomes.push(entry);
                    continue;
                }
            };
            let Some(index) = bars.len().checked_sub(1) else {
                entry.note = Some(format!(
                    "no archived bars: run `lucina-trading ingest-eu --symbols {symbol}` (or \
                     ingest-csv) before this instrument can be judged"
                ));
                outcomes.push(entry);
                continue;
            };
            let latest = &bars[index];
            entry.bars = bars.len();
            entry.last_price = finite(latest.close);

            let held = context
                .positions
                .iter()
                .find(|position| position.symbol.eq_ignore_ascii_case(symbol))
                .cloned();
            let holding = holding_of(symbol, &bars, held.as_ref(), context.fills);
            let signal = strategy.signal(&bars, index, holding.as_ref());
            entry.signal = signal.clone();

            let observed = observation(symbol, latest, &policy, signal.as_ref(), now);
            if let Err(error) = store.record_observation(&observed) {
                noted(
                    &mut errors,
                    now,
                    "journal",
                    &format!("{symbol} observation not written"),
                    error,
                );
            }

            let wanted = match signal.as_ref().map(|signal| signal.action) {
                Some(Action::Enter { limit_price }) => Some((Side::Buy, limit_price)),
                Some(Action::Exit { limit_price, .. }) => Some((Side::Sell, limit_price)),
                _ => None,
            }
            .filter(|(_, price)| finite(*price).is_some());
            let Some((side, limit_price)) = wanted else {
                entry.note = Some(match signal.as_ref() {
                    Some(signal) => format!("{} — no order", signal.rationale),
                    None => format!(
                        "waiting: only {} archived bars, fewer than the {} the baseline averages \
                         over",
                        bars.len(),
                        strategy.params().sma_window
                    ),
                });
                outcomes.push(entry);
                continue;
            };
            let rationale = signal
                .as_ref()
                .map(|signal| signal.rationale.clone())
                .unwrap_or_else(|| format!("{side} {symbol} at {limit_price:.4}"));

            let Some(summary) = context.account else {
                entry.note = Some(format!(
                    "{side} {limit_price:.4} was considered, but the demo account could not be \
                     read: no notional was priced and no order was submitted"
                ));
                outcomes.push(entry);
                continue;
            };

            let currency = latest
                .currency
                .clone()
                .unwrap_or_else(|| base_currency.clone());
            let capital = policy
                .experimental_capital
                .unwrap_or(summary.total)
                .min(summary.total);
            let committed: f64 = context
                .positions
                .iter()
                .filter(|position| position.symbol.eq_ignore_ascii_case(symbol))
                .map(|position| position.market_value)
                .sum();
            let budget = policy.maximum_position_size.unwrap_or(capital).min(capital);
            let quantity = match side {
                Side::Buy => {
                    policy.floor_quantity(symbol, (budget - committed).max(0.0) / limit_price)
                }
                Side::Sell => held.map(|position| position.quantity).unwrap_or(0.0),
            };
            let candidate = candidate(
                symbol,
                side,
                quantity.max(0.0),
                limit_price,
                signal.as_ref(),
                &currency,
                now,
            );

            if quantity <= 0.0 {
                let reason = RejectionReason::new(
                    RejectionCode::PositionSizeLimit,
                    format!(
                        "a {budget:.2} budget less {committed:.2} already committed buys nothing \
                         at {limit_price:.4}"
                    ),
                );
                if let Err(error) =
                    store.record_rejected_candidate(&candidate, std::slice::from_ref(&reason))
                {
                    noted(
                        &mut errors,
                        now,
                        "journal",
                        "rejection not journaled",
                        error,
                    );
                }
                entry.rejected.push(reason);
                outcomes.push(entry);
                continue;
            }

            let realised = pnl::realised_pnl(context.fills);
            let realised_today = pnl::realised_on(context.fills, copenhagen_day(now));
            let state = PortfolioState {
                mybook_durable_available: context.mybook_available,
                total_loss_breached: breached(policy.maximum_total_loss, realised),
                daily_loss_breached: breached(policy.maximum_daily_loss, realised_today),
                shutdown_active: false,
                orders_today: context.orders_today,
                realised_pnl: realised,
                realised_pnl_today: realised_today,
                positions: context.positions.to_vec(),
            };
            let request = OrderRequest::limit(
                format!(
                    "lucina-{}-{}-{}",
                    symbol.to_ascii_lowercase(),
                    side.as_str(),
                    now.with_timezone(&copenhagen()).format("%Y%m%d-%H%M")
                ),
                symbol.clone(),
                side,
                quantity,
                limit_price,
                TimeValidity::Day,
                currency.clone(),
                now,
            );
            let market = MarketContext {
                symbol: symbol.clone(),
                currency: currency.clone(),
                fx_rate_to_base: None,
                daily_volume: latest.volume,
                spread_bps: policy.maximum_spread_bps,
                reference_price: finite(latest.close),
                as_of: now,
            };
            match context
                .engine
                .evaluate_order(ExecutionMode::Paper, &request, &state, &market)
            {
                RiskDecision::Rejected(reasons) => {
                    if let Err(error) = store.record_rejected_candidate(&candidate, &reasons) {
                        noted(
                            &mut errors,
                            now,
                            "journal",
                            "rejection not journaled",
                            error,
                        );
                    }
                    entry.rejected.extend(reasons.iter().cloned());
                }
                RiskDecision::Approved if !submitting => {
                    entry.note = Some(if context.venue.is_none() {
                        "approved, but this cycle has no venue connection".to_string()
                    } else {
                        format!("dry run: would place {side} {quantity:.4} @ {limit_price:.4}")
                    });
                }
                RiskDecision::Approved => {
                    let Some(venue) = context.venue else {
                        entry.note = Some("approved, but no venue is connected".to_string());
                        outcomes.push(entry);
                        continue;
                    };
                    match venue.place_limit_order(&request).await {
                        Ok(status) => {
                            if let Err(error) = store.record_order_with_rationale(
                                ExecutionMode::Paper,
                                &status,
                                Some(&rationale),
                            ) {
                                noted(
                                    &mut errors,
                                    now,
                                    "journal",
                                    "submitted order not journaled",
                                    error,
                                );
                            }
                            // Count it here so the frequency limit bites inside one
                            // cycle, not only at the next process start.
                            context.orders_today = context.orders_today.saturating_add(1);
                            entry.submitted = Some(status);
                        }
                        Err(error) => noted(
                            &mut errors,
                            now,
                            "broker",
                            &format!("submission refused for {symbol}"),
                            error,
                        ),
                    }
                }
            }
            outcomes.push(entry);
        }
        (outcomes, errors)
    }

    /// Cycle on startup and then every interval, logging each one as it finishes.
    async fn drive(&self) {
        loop {
            let outcome = self.cycle(Utc::now()).await;
            log_cycle(&self.config, &outcome);
            tokio::time::sleep(Duration::from_secs(self.config.interval_secs)).await;
        }
    }
}

/// `lucina-trading serve`: bind the read-only surface and run paper cycles.
pub async fn run(config: ServeConfig) -> Result<Rendered> {
    let daemon = Daemon::new(&config)?;
    let listener = TcpListener::bind(daemon.bind_addr())
        .await
        .with_context(|| format!("cannot bind {}", daemon.bind_addr()))?;
    let bound = listener
        .local_addr()
        .context("the bound address cannot be read back")?;

    if !config.json {
        let startup = daemon.state().await;
        println!("serving       GET /health /state /observe /explain on {bound} (read-only)");
        println!(
            "mode          paper only, no live endpoint is ever built here{}",
            if config.dry_run {
                " · dry run: nothing is submitted"
            } else {
                ""
            }
        );
        println!(
            "policy        {} · every {}s",
            config.policy_path.display(),
            config.interval_secs
        );
        println!(
            "storage       journal {} · mybook {}",
            config.paths.journal_path().display(),
            if startup.mybook_healthy {
                "writable"
            } else {
                "unavailable"
            },
        );
        match &daemon.venue_note {
            Some(note) => println!("venue         {} — {note}", daemon.venue_label),
            None => println!("venue         {}", daemon.venue_label),
        }
        if let Some(message) = &daemon.venue_absent {
            println!("              {message} — /state and /observe still answer");
        }
    }

    let cycles = daemon.drive();
    let surface = serve_http(listener, daemon.published.clone());
    tokio::select! {
        () = cycles => {}
        served = surface => served?,
    }

    let report = daemon.state().await;
    Ok(Rendered {
        value: json!({
            "command": "serve",
            "bind": bound.to_string(),
            "interval_secs": config.interval_secs,
            "dry_run": config.dry_run,
            "mode": report.mode.as_str(),
            "venue": venue_in_report(daemon.venue_label),
            "state": serde_json::to_value(&*report)?,
        }),
        lines: vec![
            format!("stopped         serve on {bound}"),
            format!(
                "last state      as of {}",
                report.as_of.format("%Y-%m-%d %H:%M:%S UTC")
            ),
        ],
    })
}

fn log_cycle(config: &ServeConfig, outcome: &CycleOutcome) {
    if config.json {
        match serde_json::to_string(outcome) {
            Ok(line) => println!("{line}"),
            Err(error) => eprintln!("warn: cycle not encodable: {error}"),
        }
        return;
    }
    for line in outcome.lines() {
        println!("{line}");
    }
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// Serve the read-only surface until the listener stops.
async fn serve_http(listener: TcpListener, published: Published) -> Result<()> {
    loop {
        let (socket, _) = listener
            .accept()
            .await
            .context("the read-only listener stopped")?;
        let published = published.clone();
        tokio::spawn(async move {
            if let Err(error) = answer(socket, published).await {
                eprintln!("warn: serve: {error}");
            }
        });
    }
}

/// Fetch the EU window into the archive, or explain why nothing was fetched.
async fn refresh_archive(
    chart: &yahoo::YahooClient,
    book: &MyBook,
    universe: &[yahoo::EuInstrument],
    range: &str,
    health: &lucina_trading_storage::MyBookHealth,
    errors: &mut Vec<ReportError>,
    now: DateTime<Utc>,
) -> Vec<IngestSummary> {
    if !health.available {
        noted(
            errors,
            now,
            "mybook",
            "no bars fetched",
            health
                .message
                .clone()
                .unwrap_or_else(|| format!("{} is not usable", health.root.display())),
        );
        return Vec::new();
    }
    match refresh_eu_bars(chart, book, universe, range).await {
        Ok((summaries, failures)) => {
            for failure in failures {
                noted(errors, now, "ingest", "instrument not refreshed", failure);
            }
            summaries
        }
        Err(error) => {
            noted(errors, now, "ingest", "bar refresh failed", error);
            Vec::new()
        }
    }
}

/// A report before any cycle has finished: local storage only, so a cold start
/// answers immediately instead of waiting on a network call.
fn cold_state(
    config: &ServeConfig,
    venue: Option<&'static str>,
    venue_absent: Option<&str>,
    now: DateTime<Utc>,
) -> TradingStateReport {
    let mut failures = Vec::new();
    let positions = journaled_positions(&config.paths, &mut failures, now);
    let source = if positions.is_empty() {
        "none"
    } else {
        "journal"
    };
    // A cycle says why the venue is dark itself; before the first one finishes,
    // this is the only place those words come from.
    if let Some(message) = venue_absent {
        failures.push(ReportError::new("broker", message.to_string(), now));
    }
    build_state(config, venue, now, None, positions, source, failures)
}

/// The last positions mirrored into the journal, used when the venue is dark.
fn journaled_positions(
    paths: &Paths,
    failures: &mut Vec<ReportError>,
    now: DateTime<Utc>,
) -> Vec<Position> {
    let path = paths.journal_path();
    if !path.exists() {
        return Vec::new();
    }
    match Journal::open(&path).and_then(|store| store.load_positions()) {
        Ok(loaded) => loaded,
        Err(error) => {
            noted(
                failures,
                now,
                "journal",
                &format!("{} positions unreadable", path.display()),
                error,
            );
            Vec::new()
        }
    }
}

/// Compare what the journal believes is working against the venue's order list.
fn reconcile_with_journal(
    store: &Journal,
    working: &[OrderStatus],
    now: DateTime<Utc>,
    errors: &mut Vec<ReportError>,
) -> Option<Reconciliation> {
    let local: Vec<OrderStatus> = match store.load_orders() {
        Ok(rows) => rows
            .into_iter()
            .filter(|row| row.mode == ExecutionMode::Paper)
            .map(|row| row.status)
            .collect(),
        Err(error) => {
            noted(errors, now, "journal", "orders unreadable", error);
            return None;
        }
    };
    let report = reconcile_orders(&local, working);
    match serde_json::to_value(&report) {
        Ok(value) => {
            if let Err(error) = store.record_reconciliation(
                ExecutionMode::Paper,
                now,
                local.len(),
                working.len(),
                &value,
            ) {
                noted(
                    errors,
                    now,
                    "journal",
                    "reconciliation not journaled",
                    error,
                );
            }
        }
        Err(error) => noted(
            errors,
            now,
            "journal",
            "reconciliation not encodable",
            error,
        ),
    }
    Some(Reconciliation {
        journaled: local.len(),
        working_at_venue: working.len(),
        report,
    })
}

/// A loss ceiling is breached when realised P&L falls below its negative.
fn breached(ceiling: Option<f64>, realised: f64) -> bool {
    ceiling
        .filter(|ceiling| ceiling.is_finite() && *ceiling > 0.0)
        .is_some_and(|ceiling| realised.is_finite() && -realised >= ceiling)
}

fn finite(value: f64) -> Option<f64> {
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

/// The `Holding` the baseline needs, following `paper-cycle`: the position was
/// opened at the earliest buy fill the journal knows about.
fn holding_of(
    symbol: &str,
    bars: &[Bar],
    held: Option<&Position>,
    fills: &[Fill],
) -> Option<Holding> {
    let position = held.filter(|position| position.quantity > 0.0)?;
    let opened_at = fills
        .iter()
        .filter(|fill| fill.symbol.eq_ignore_ascii_case(symbol))
        .filter(|fill| fill.side == Side::Buy)
        .map(|fill| fill.timestamp)
        .min();
    let opened_at_index = match opened_at {
        Some(moment) => bars.iter().filter(|bar| bar.timestamp < moment).count(),
        None => bars.len().saturating_sub(1),
    };
    Some(Holding {
        quantity: position.quantity,
        average_price: position.average_price,
        opened_at_index,
    })
}

/// What the market looked like at the last archived bar, journaled so a later
/// reader can see the non-action was deliberate.
fn observation(
    symbol: &str,
    latest: &Bar,
    policy: &CapitalPolicy,
    signal: Option<&Signal>,
    now: DateTime<Utc>,
) -> MarketObservation {
    MarketObservation {
        symbol: symbol.to_string(),
        observed_at: now,
        last_price: latest.close,
        bid: None,
        ask: None,
        spread_bps: policy.maximum_spread_bps,
        daily_volume: latest.volume,
        sma: signal.and_then(|signal| signal.sma),
        divergence: signal.and_then(|signal| signal.divergence),
        mode: ExecutionMode::Paper,
    }
}

/// The candidate as the journal wants it, carrying the strategy's own words.
fn candidate(
    symbol: &str,
    side: Side,
    quantity: f64,
    limit_price: f64,
    signal: Option<&Signal>,
    currency: &str,
    now: DateTime<Utc>,
) -> TradeCandidate {
    TradeCandidate {
        candidate_id: format!(
            "serve-{}-{}-{}",
            copenhagen_day(now).format("%Y%m%d"),
            symbol.to_ascii_lowercase(),
            side.as_str()
        ),
        symbol: symbol.to_string(),
        side,
        quantity,
        limit_price,
        expected_notional: quantity * limit_price,
        currency: currency.to_string(),
        sma: signal.and_then(|signal| signal.sma).unwrap_or(limit_price),
        divergence: signal.and_then(|signal| signal.divergence).unwrap_or(0.0),
        rationale: signal
            .map(|signal| signal.rationale.clone())
            .unwrap_or_else(|| format!("{side} {symbol} at {limit_price:.4}")),
        created_at: now,
        mode: ExecutionMode::Paper,
    }
}

fn orders_on(store: &Journal, now: DateTime<Utc>) -> u32 {
    let day = copenhagen_day(now);
    store
        .load_orders()
        .map(|rows| {
            rows.into_iter()
                .filter(|row| row.mode == ExecutionMode::Paper)
                .filter(|row| copenhagen_day(row.status.created_at) == day)
                .count() as u32
        })
        .unwrap_or(0)
}

/// The day row, built only from numbers the cycle already has in hand.
#[allow(clippy::too_many_arguments)] // one row, every figure it holds
fn daily_entry(
    store: &Journal,
    summary: &AccountSummary,
    positions: &[Position],
    fills: &[Fill],
    venue: &str,
    capital: Option<f64>,
    day: NaiveDate,
    now: DateTime<Utc>,
) -> DailyLogEntry {
    let (commission_total, fx_fee_total) = store.fee_totals().unwrap_or((0.0, 0.0));
    let candidates_rejected = store
        .load_rejected_candidates(usize::MAX)
        .map(|rows| {
            rows.into_iter()
                .filter(|row| row.candidate.mode == ExecutionMode::Paper)
                .filter(|row| copenhagen_day(row.candidate.created_at) == day)
                .count() as u32
        })
        .unwrap_or(0);
    DailyLogEntry {
        day,
        mode: ExecutionMode::Paper,
        starting_capital: capital.unwrap_or(summary.total),
        ending_capital: summary.total,
        realised_pnl: pnl::realised_on(fills, day),
        unrealised_pnl: positions
            .iter()
            .map(|position| position.unrealised_pnl)
            .sum(),
        commission_total,
        fx_fee_total,
        orders_submitted: orders_on(store, now),
        orders_filled: fills
            .iter()
            .filter(|fill| copenhagen_day(fill.timestamp) == day)
            .count() as u32,
        candidates_rejected,
        gpu_window_open_at_log: is_gpu_window_open(now),
        notes: format!(
            "paper daemon cycle at {}; venue {venue}; european session {}",
            now.format("%Y-%m-%dT%H:%M:%SZ"),
            if is_eu_market_hours(now) {
                "open"
            } else {
                "closed"
            },
        ),
    }
}

/// Assemble the report from what the cycle read. `explain::build` is infallible:
/// every gap becomes a `recent_errors` entry instead of a failed request.
fn build_state(
    config: &ServeConfig,
    venue: Option<&'static str>,
    now: DateTime<Utc>,
    account: Option<AccountSummary>,
    positions: Vec<Position>,
    positions_source: &'static str,
    failures: Vec<ReportError>,
) -> TradingStateReport {
    let mut request = explain::ReportRequest::idle(now, config.paths.clone());
    request.policy_path = Some(config.policy_path.clone());
    request.running = true;
    request.venue = venue;
    request.account = account;
    request.positions = positions;
    request.positions_source = positions_source;
    request.failures = failures;
    explain::build(&request)
}

// ---------------------------------------------------------------------------
// the read-only surface
// ---------------------------------------------------------------------------

/// One parsed request line. Nothing is read past the headers, so there is no body.
#[derive(Debug, Clone, PartialEq)]
struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
}

impl Request {
    fn query_value(&self, key: &str) -> Option<&str> {
        self.query
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }
}

fn parse_request(raw: &str) -> Result<Request> {
    let line = raw
        .lines()
        .next()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .ok_or_else(|| anyhow!("empty request"))?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or_default().to_string();
    let target = words
        .next()
        .ok_or_else(|| anyhow!("request line names no target"))?;
    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path.to_string(), parse_query(query)),
        None => (target.to_string(), Vec::new()),
    };
    Ok(Request {
        method,
        path,
        query,
    })
}

fn parse_query(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

/// A framed response, ready for the socket.
#[derive(Debug, Clone, PartialEq)]
struct Response {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    body: String,
}

impl Response {
    fn json(value: Value) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "application/json",
            body: serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string()),
        }
    }

    fn problem(status: u16, reason: &'static str, detail: Value) -> Self {
        let mut response = Self::json(detail);
        response.status = status;
        response.reason = reason;
        response
    }

    fn text(body: impl Into<String>) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/plain; charset=utf-8",
            body: body.into(),
        }
    }

    /// HTTP/1.1 with `Connection: close`: one request per connection, so there is
    /// no keep-alive bookkeeping and nothing to pipeline against.
    fn frame(&self) -> String {
        format!(
            "HTTP/1.1 {} {}\r\ncontent-type: {}\r\ncontent-length: {}\r\ncache-control: no-store\r\nconnection: close\r\n\r\n{}",
            self.status,
            self.reason,
            self.content_type,
            self.body.len(),
            self.body,
        )
    }
}

/// What this server answers, for the 404 and 405 bodies and for the operator.
const ENDPOINTS: [&str; 4] = ["/health", "/state", "/observe", "/explain"];

/// Route one request against the published report. Read-only by construction:
/// `report` is shared and nothing here writes.
fn route(report: &TradingStateReport, request: &Request) -> Response {
    if request.method != "GET" {
        return Response::problem(
            405,
            "Method Not Allowed",
            json!({
                "error": "only GET is served",
                "method": request.method,
                "endpoints": ENDPOINTS,
            }),
        );
    }
    match request.path.as_str() {
        "/health" => {
            let mut body = json!({
                "status": "ok",
                "mode": report.mode.as_str(),
            });
            // Same rule as `/state`: a venue is named only when one is connected.
            if let Some(venue) = &report.venue {
                body["venue"] = json!(venue);
            }
            Response::json(body)
        }
        "/state" => Response::json(serde_json::to_value(report).unwrap_or_else(
            |error| json!({ "error": format!("state is not encodable: {error}") }),
        )),
        "/observe" => Response::text(format!("{}\n", explain::observe_text(report))),
        "/explain" => explain_response(report, request),
        other => Response::problem(
            404,
            "Not Found",
            json!({
                "error": format!("no such endpoint: {other}"),
                "endpoints": ENDPOINTS,
            }),
        ),
    }
}

/// Recent decisions and their rationales, narrowed to one instrument on request.
fn explain_response(report: &TradingStateReport, request: &Request) -> Response {
    let symbol = request
        .query_value("symbol")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let decisions: Vec<&DecisionReport> = match &symbol {
        Some(wanted) => report
            .recent_decisions
            .iter()
            .filter(|decision| decision.symbol.eq_ignore_ascii_case(wanted))
            .collect(),
        None => report.recent_decisions.iter().collect(),
    };
    let mut body = json!({
        "as_of": report.as_of,
        "mode": report.mode.as_str(),
        "journal_window": report.recent_decisions.len(),
        "symbol": symbol,
        "count": decisions.len(),
        "decisions": decisions,
    });
    if symbol.is_some() && decisions.is_empty() {
        body["note"] = json!(
            "nothing for this symbol inside the most recent decisions; `lucina-trading report` \
             reads the whole journal"
        );
    }
    Response::json(body)
}

/// Read one request, answer it, close.
async fn answer(mut socket: TcpStream, published: Published) -> Result<()> {
    let raw = tokio::time::timeout(REQUEST_TIMEOUT, read_request(&mut socket))
        .await
        .map_err(|_| anyhow!("the client never sent a request line"))??;
    let request = parse_request(&raw).context("malformed request")?;
    let report = published.read().await.clone();
    let framed = route(&report, &request).frame();
    socket
        .write_all(framed.as_bytes())
        .await
        .context("the response could not be written")?;
    socket
        .shutdown()
        .await
        .context("the connection could not be closed")
}

/// Read up to the end of the header block, capped so one client cannot grow the
/// daemon's memory without bound.
async fn read_request(socket: &mut TcpStream) -> Result<String> {
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 512];
    while !buffer.ends_with(b"\r\n\r\n") {
        let read = socket
            .read(&mut chunk)
            .await
            .context("the client hung up")?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.len() >= MAX_REQUEST_BYTES {
            return Err(anyhow!("request headers exceed {MAX_REQUEST_BYTES} bytes"));
        }
    }
    Ok(String::from_utf8_lossy(&buffer).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use lucina_trading_broker::{BrokerError, OrderDrift};
    use lucina_trading_core::{OrderState, OrderType};
    use std::sync::Mutex;

    /// Monday 2026-12-07, 11:00 Copenhagen: european session and GPU window open.
    fn session() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 7, 10, 0, 0).unwrap()
    }

    /// Same day, 22:00 Copenhagen: session closed, GPU window still open.
    fn closed() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 7, 21, 0, 0).unwrap()
    }

    fn later() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 7, 14, 0, 0).unwrap()
    }

    fn at(hour: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 7, hour, 0, 0).unwrap()
    }

    fn bar(symbol: &str, day: i64, close: f64) -> Bar {
        Bar {
            symbol: symbol.to_string(),
            timestamp: Utc.with_ymd_and_hms(2026, 1, 1, 8, 0, 0).unwrap()
                + chrono::Duration::days(day),
            open: close,
            high: close + 0.5,
            low: close - 0.5,
            close,
            volume: 1_200_000.0,
            currency: Some("EUR".to_string()),
        }
    }

    /// Flat at 100.00, then a break to 88.00: over a 25-bar window that is -11.6%,
    /// past the baseline's -8% entry threshold.
    fn dip_series(symbol: &str, days: usize) -> Vec<Bar> {
        (0..days)
            .map(|index| {
                let close = if index + 1 == days { 88.0 } else { 100.0 };
                bar(symbol, index as i64, close)
            })
            .collect()
    }

    fn policy_at(dir: &std::path::Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    fn funded(dir: &std::path::Path, name: &str, live: bool) -> PathBuf {
        policy_at(
            dir,
            name,
            &format!(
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
live_authorized = {live}
authorized_instruments = ["SAPd_EQ"]
shutdown_policy = "hold-existing"
"#
            ),
        )
    }

    fn config(dir: &std::path::Path, policy: PathBuf, dry_run: bool) -> ServeConfig {
        config_venue(dir, policy, dry_run, Venue::T212Demo)
    }

    fn config_venue(
        dir: &std::path::Path,
        policy: PathBuf,
        dry_run: bool,
        venue: Venue,
    ) -> ServeConfig {
        std::fs::create_dir_all(dir.join("mybook")).unwrap();
        ServeConfig {
            policy_path: policy,
            bind: "127.0.0.1:0".to_string(),
            interval_secs: 900,
            paths: Paths {
                mybook: Some(dir.join("mybook")),
                journal: Some(dir.join("journal.db")),
            },
            dry_run,
            venue,
            allow_non_loopback: false,
            json: false,
        }
    }

    /// The demo venue as the daemon sees it: it reports what it is told and
    /// remembers what it was asked to place.
    struct MockVenue {
        summary: AccountSummary,
        positions: Vec<Position>,
        working: Mutex<Vec<OrderStatus>>,
        placed: Mutex<Vec<OrderRequest>>,
        refusals: Vec<String>,
    }

    impl MockVenue {
        fn flat() -> Self {
            Self {
                summary: AccountSummary {
                    currency: "EUR".to_string(),
                    cash: 4_000.0,
                    equities: 1_000.0,
                    total: 5_000.0,
                    available_cash_to_trade: 4_000.0,
                    margin_exposure: 0.0,
                },
                positions: Vec::new(),
                working: Mutex::new(Vec::new()),
                placed: Mutex::new(Vec::new()),
                refusals: Vec::new(),
            }
        }

        fn holding(mut self, position: Position, working: Vec<OrderStatus>) -> Self {
            self.positions = vec![position];
            *self.working.lock().unwrap() = working;
            self
        }

        fn that_refuses(mut self, symbol: &str) -> Self {
            self.refusals.push(symbol.to_string());
            self
        }

        fn placed(&self) -> Vec<OrderRequest> {
            self.placed.lock().unwrap().clone()
        }
    }

    /// Keep a handle for assertions while handing the daemon a trait object.
    fn venue(mock: MockVenue) -> (Arc<MockVenue>, Option<Arc<dyn Broker>>) {
        let shared = Arc::new(mock);
        let erased: Arc<dyn Broker> = shared.clone();
        (shared, Some(erased))
    }

    #[async_trait::async_trait]
    impl Broker for MockVenue {
        fn mode(&self) -> ExecutionMode {
            ExecutionMode::Paper
        }

        async fn account_summary(&self) -> std::result::Result<AccountSummary, BrokerError> {
            Ok(self.summary.clone())
        }

        async fn positions(&self) -> std::result::Result<Vec<Position>, BrokerError> {
            Ok(self.positions.clone())
        }

        async fn open_orders(&self) -> std::result::Result<Vec<OrderStatus>, BrokerError> {
            Ok(self.working.lock().unwrap().clone())
        }

        async fn place_limit_order(
            &self,
            request: &OrderRequest,
        ) -> std::result::Result<OrderStatus, BrokerError> {
            if self.refusals.contains(&request.symbol) {
                return Err(BrokerError::Refused("insufficient funds".to_string()));
            }
            let count = {
                let mut placed = self.placed.lock().unwrap();
                placed.push(request.clone());
                placed.len()
            };
            Ok(OrderStatus {
                order_id: format!("mock-{count}"),
                client_order_id: Some(request.client_order_id.clone()),
                symbol: request.symbol.clone(),
                side: request.side,
                order_type: OrderType::Limit,
                time_validity: TimeValidity::Day,
                currency: request.currency.clone(),
                requested_quantity: request.quantity,
                filled_quantity: 0.0,
                limit_price: request.limit_price,
                stop_price: request.stop_price,
                average_fill_price: None,
                state: OrderState::Pending,
                status_message: None,
                created_at: request.created_at,
                updated_at: request.created_at,
            })
        }

        async fn cancel_order(&self, order_id: &str) -> std::result::Result<(), BrokerError> {
            self.working
                .lock()
                .unwrap()
                .retain(|order| order.order_id != order_id);
            Ok(())
        }

        async fn get_order(&self, order_id: &str) -> std::result::Result<OrderStatus, BrokerError> {
            self.working
                .lock()
                .unwrap()
                .iter()
                .find(|order| order.order_id == order_id)
                .cloned()
                .ok_or_else(|| BrokerError::Refused("unknown order".to_string()))
        }
    }

    fn order_status(id: &str, symbol: &str, state: OrderState, filled: f64) -> OrderStatus {
        OrderStatus {
            order_id: id.to_string(),
            client_order_id: Some(format!("lucina-{id}")),
            symbol: symbol.to_string(),
            side: Side::Buy,
            order_type: OrderType::Limit,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            requested_quantity: 9.0,
            filled_quantity: filled,
            limit_price: Some(88.0),
            stop_price: None,
            average_fill_price: (filled > 0.0).then_some(88.0),
            state,
            status_message: None,
            created_at: at(9),
            updated_at: at(9),
        }
    }

    fn position(symbol: &str, quantity: f64) -> Position {
        Position {
            symbol: symbol.to_string(),
            quantity,
            average_price: 100.0,
            current_price: Some(99.0),
            market_value: quantity * 99.0,
            unrealised_pnl: -quantity,
            currency: "EUR".to_string(),
        }
    }

    /// A chart host serving a dip of `days` bars for whatever symbol is asked about.
    async fn chart_host(days: usize) -> wiremock::MockServer {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path_regex(r"^/v8/finance/chart/"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(chart_document(days)))
            .mount(&server)
            .await;
        server
    }

    fn chart_document(days: usize) -> Value {
        let first = 1_750_000_000i64;
        let timestamps: Vec<i64> = (0..days as i64)
            .map(|index| first + index * 86_400)
            .collect();
        let closes: Vec<f64> = (0..days)
            .map(|index| if index + 1 == days { 88.0 } else { 100.0 })
            .collect();
        json!({
            "chart": {
                "result": [{
                    "timestamp": timestamps,
                    "indicators": { "quote": [{
                        "open": closes,
                        "high": closes,
                        "low": closes,
                        "close": closes,
                        "volume": vec![1_200_000.0; days]
                    }] },
                    "meta": { "currency": "USD", "symbol": "SAP.DE" }
                }],
                "error": null
            }
        })
    }

    fn sap() -> Vec<yahoo::EuInstrument> {
        yahoo::resolve_universe(&["SAPd_EQ".to_string()], &[]).unwrap()
    }

    fn daemon_at(
        dir: &std::path::Path,
        policy: PathBuf,
        broker: Option<Arc<dyn Broker>>,
        venue_absent: Option<String>,
        chart: yahoo::YahooClient,
        dry_run: bool,
    ) -> Daemon {
        Daemon::with_venue(
            &config(dir, policy, dry_run),
            broker,
            venue_absent,
            chart,
            sap(),
        )
        .unwrap()
    }

    /// A daemon pointed at a stubbed chart host, with the venue handle kept for
    /// assertions about what it was asked to do.
    async fn wired(
        dir: &std::path::Path,
        policy: PathBuf,
        mock: MockVenue,
        dry_run: bool,
    ) -> (Daemon, Arc<MockVenue>, wiremock::MockServer) {
        let host = chart_host(30).await;
        let (shared, broker) = venue(mock);
        let daemon = daemon_at(
            dir,
            policy,
            broker,
            None,
            yahoo::YahooClient::with_base_url(host.uri()),
            dry_run,
        );
        (daemon, shared, host)
    }

    // -----------------------------------------------------------------------
    // startup rules
    // -----------------------------------------------------------------------

    #[test]
    fn only_a_loopback_bind_is_accepted_without_an_explicit_override() {
        for bind in ["127.0.0.1:0", "127.5.5.5:18768", "[::1]:0"] {
            let address = authorize_bind(bind, false)
                .unwrap_or_else(|error| panic!("{bind} is loopback: {error}"));
            assert!(
                address.ip().is_loopback(),
                "{bind} must resolve to loopback"
            );
        }
        assert_eq!(
            authorize_bind("127.0.0.1:18768", false).unwrap().port(),
            18768
        );
        assert_eq!(authorize_bind(DEFAULT_BIND, false).unwrap().port(), 18768);

        for bind in ["0.0.0.0:18768", "192.168.1.20:18768"] {
            let error = authorize_bind(bind, false)
                .expect_err("{bind} must be refused without the override");
            assert!(
                error.to_string().contains("--allow-non-loopback"),
                "{error}"
            );
            assert!(
                authorize_bind(bind, true).is_ok(),
                "{bind} is allowed once the operator asks for it"
            );
        }
        assert_eq!(authorize_bind("0.0.0.0:0", true).unwrap().port(), 0);
        assert!(authorize_bind("not-an-address", false).is_err());
        assert!(authorize_bind("", false).is_err());
    }

    #[test]
    fn a_policy_written_for_live_is_refused_at_startup() {
        let dir = tempfile::tempdir().unwrap();
        let policy = funded(dir.path(), "live.toml", true);
        let reasons = paper_only(&CapitalPolicy::load(&policy).unwrap())
            .expect_err("live_authorized = true must be refused");
        assert!(reasons[0].contains("PAPER-only"), "{reasons:?}");

        let settings = config(dir.path(), policy, false);
        let error = Daemon::with_venue(
            &settings,
            Some(Arc::new(MockVenue::flat())),
            None,
            yahoo::YahooClient::new(),
            Vec::new(),
        )
        .expect_err("serve refuses to start under a LIVE policy");
        assert!(error.to_string().contains("live_authorized"), "{error}");
    }

    #[test]
    fn a_paper_policy_starts_and_an_unusable_setting_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let policy = funded(dir.path(), "policy.toml", false);
        assert!(paper_only(&CapitalPolicy::load(&policy).unwrap()).is_ok());
        assert!(Daemon::with_venue(
            &config(dir.path(), policy.clone(), false),
            None,
            None,
            yahoo::YahooClient::new(),
            Vec::new()
        )
        .is_ok());

        let mut settings = config(dir.path(), policy.clone(), false);
        settings.interval_secs = 0;
        let error =
            Daemon::with_venue(&settings, None, None, yahoo::YahooClient::new(), Vec::new())
                .expect_err("a zero interval would spin");
        assert!(error.to_string().contains("interval-secs"), "{error}");

        settings.interval_secs = 900;
        settings.bind = "0.0.0.0:18768".to_string();
        assert!(
            Daemon::with_venue(&settings, None, None, yahoo::YahooClient::new(), Vec::new())
                .is_err_and(|error| error.to_string().contains("loopback-only")),
            "the bind rule is enforced before any socket opens"
        );

        let missing = config(dir.path(), dir.path().join("nowhere.toml"), false);
        assert!(
            Daemon::with_venue(&missing, None, None, yahoo::YahooClient::new(), Vec::new())
                .is_err_and(|error| error.to_string().contains("cannot load policy"))
        );
    }

    #[test]
    fn a_levered_policy_never_reaches_the_daemon() {
        let dir = tempfile::tempdir().unwrap();
        let path = policy_at(
            dir.path(),
            "levered.toml",
            "base_currency = \"EUR\"\nallow_leverage = true\nlive_authorized = false\n",
        );
        let settings = config(dir.path(), path, false);
        let error =
            Daemon::with_venue(&settings, None, None, yahoo::YahooClient::new(), Vec::new())
                .expect_err("leverage is refused in every mode");
        assert!(error.to_string().contains("allow_leverage"), "{error}");
    }

    // -----------------------------------------------------------------------
    // the surface
    // -----------------------------------------------------------------------

    /// A journal and archive holding one of each kind of decision.
    fn seeded_report(dir: &std::path::Path) -> TradingStateReport {
        std::fs::create_dir_all(dir.join("mybook")).unwrap();
        MyBook::new(dir.join("mybook"))
            .upsert_bars("VWCEd_EQ", &dip_series("VWCEd_EQ", 30))
            .unwrap();
        let journal = Journal::open(dir.join("journal.db")).unwrap();
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &order_status("o-1", "SAPd_EQ", OrderState::Filled, 9.0),
                Some("25-day SMA 99.5200, last 88.0000, divergence -11.58% <= -8.00% threshold; limit buy at 88.00 EUR"),
            )
            .unwrap();
        journal
            .record_rejected_candidate(
                &candidate("VWCEd_EQ", Side::Buy, 1.0, 112.0, None, "EUR", at(11)),
                &[RejectionReason::new(
                    RejectionCode::LiquidityBelowMinimum,
                    "daily volume 40 is below minimum 1000",
                )],
            )
            .unwrap();
        journal
            .record_observation(&MarketObservation {
                symbol: "ASMLa_EQ".to_string(),
                observed_at: at(11),
                last_price: 720.0,
                bid: None,
                ask: None,
                spread_bps: Some(12.0),
                daily_volume: 90_000.0,
                sma: Some(740.0),
                divergence: Some(-0.027),
                mode: ExecutionMode::Paper,
            })
            .unwrap();
        let mut request = explain::ReportRequest::idle(
            at(12),
            Paths {
                mybook: Some(dir.join("mybook")),
                journal: Some(dir.join("journal.db")),
            },
        );
        request.running = true;
        request.policy_path = Some(funded(dir, "reported.toml", false));
        request.account = Some(AccountSummary {
            currency: "EUR".to_string(),
            cash: 3_000.0,
            equities: 891.0,
            total: 3_891.0,
            available_cash_to_trade: 3_000.0,
            margin_exposure: 0.0,
        });
        request.positions = vec![position("SAPd_EQ", 9.0)];
        request.positions_source = "broker";
        explain::build(&request)
    }

    async fn serve_dir(report: TradingStateReport) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let published: Published = Arc::new(RwLock::new(Arc::new(report)));
        let task = tokio::spawn(async move {
            serve_http(listener, published)
                .await
                .expect("the test surface keeps answering");
        });
        (addr, task)
    }

    async fn exchange(addr: SocketAddr, request: &str) -> String {
        let mut socket = TcpStream::connect(addr).await.unwrap();
        socket.write_all(request.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        socket.read_to_end(&mut raw).await.unwrap();
        String::from_utf8(raw).unwrap()
    }

    /// `(status, content-type, body)` from a raw response.
    fn split(raw: &str) -> (u16, String, String) {
        let (head, body) = raw.split_once("\r\n\r\n").expect("a framed response");
        let mut lines = head.lines();
        let status = lines
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .expect("a status code");
        let content_type = lines
            .find_map(|line| line.strip_prefix("content-type: "))
            .unwrap_or_default()
            .trim_end()
            .to_string();
        (status, content_type, body.to_string())
    }

    #[tokio::test]
    async fn the_four_get_endpoints_answer_on_loopback() {
        let dir = tempfile::tempdir().unwrap();
        let report = seeded_report(dir.path());
        let (addr, task) = serve_dir(report.clone()).await;

        let (status, content_type, body) =
            split(&exchange(addr, "GET /health HTTP/1.1\r\nhost: x\r\n\r\n").await);
        assert_eq!(status, 200);
        assert_eq!(content_type, "application/json");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap(),
            json!({ "status": "ok", "mode": "paper" })
        );

        let (status, _, body) = split(&exchange(addr, "GET /state HTTP/1.0\r\n\r\n").await);
        assert_eq!(status, 200);
        let state: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(state["running"], json!(true));
        assert_eq!(state["mode"], json!("paper"));
        assert_eq!(state["positions"][0]["symbol"], json!("SAPd_EQ"));
        assert_eq!(state["recent_decisions"].as_array().unwrap().len(), 3);
        assert_eq!(
            state["recent_errors"].as_array().unwrap().len(),
            0,
            "{state}"
        );
        assert_eq!(state["account"]["total"], json!(3_891.0));
        assert_eq!(state["mybook_healthy"], json!(true));

        let (status, content_type, body) =
            split(&exchange(addr, "GET /observe HTTP/1.1\r\n\r\n").await);
        assert_eq!(status, 200);
        assert_eq!(content_type, "text/plain; charset=utf-8");
        assert!(body.contains("PAPER"), "{body}");
        assert!(body.contains("SAPd_EQ"), "{body}");
        assert!(
            body.contains("25-day SMA 99.5200"),
            "a holding must be justified: {body}"
        );
        assert!(
            body.lines().count() <= explain::OBSERVE_LINE_LIMIT,
            "{} lines",
            body.lines().count()
        );

        let (status, _, body) = split(&exchange(addr, "GET /explain HTTP/1.1\r\n\r\n").await);
        assert_eq!(status, 200);
        let explained: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(explained["count"], json!(3));
        assert_eq!(explained["symbol"], Value::Null);
        let kinds: Vec<&str> = explained["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|decision| decision["action"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, vec!["REJECTED", "HOLD", "BUY"], "{explained}");

        task.abort();
    }

    #[tokio::test]
    async fn the_symbol_filter_keeps_one_instrument() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, task) = serve_dir(seeded_report(dir.path())).await;

        let (_, _, body) = split(
            &exchange(
                addr,
                "GET /explain?symbol=VWCEd_EQ HTTP/1.1\r\nhost: x\r\n\r\n",
            )
            .await,
        );
        let filtered: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(filtered["symbol"], json!("VWCEd_EQ"));
        assert_eq!(filtered["count"], json!(1));
        assert_eq!(filtered["decisions"][0]["action"], json!("REJECTED"));
        assert!(
            filtered["decisions"][0]["reason"]
                .as_str()
                .unwrap()
                .contains("daily volume 40 is below minimum 1000"),
            "{filtered}"
        );

        // Case-insensitive, and an empty filter is no filter at all.
        let (_, _, lower) =
            split(&exchange(addr, "GET /explain?symbol=sapd_eq HTTP/1.1\r\n\r\n").await);
        let lower: Value = serde_json::from_str(&lower).unwrap();
        assert_eq!(lower["count"], json!(1));
        assert_eq!(lower["decisions"][0]["action"], json!("BUY"));
        let (_, _, blank) = split(&exchange(addr, "GET /explain?symbol= HTTP/1.1\r\n\r\n").await);
        assert_eq!(
            serde_json::from_str::<Value>(&blank).unwrap()["count"],
            json!(3)
        );
        let (_, _, other) = split(
            &exchange(
                addr,
                "GET /explain?symbol=NOVOb_EQ&extra=1 HTTP/1.1\r\n\r\n",
            )
            .await,
        );
        let other: Value = serde_json::from_str(&other).unwrap();
        assert_eq!(other["count"], json!(0));
        assert!(
            other["note"]
                .as_str()
                .unwrap()
                .contains("most recent decisions"),
            "{other}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn nothing_but_get_on_the_four_paths_is_served() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, task) = serve_dir(seeded_report(dir.path())).await;

        let (status, _, body) = split(&exchange(addr, "POST /state HTTP/1.1\r\n\r\n").await);
        assert_eq!(status, 405);
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"],
            json!("only GET is served")
        );

        let (status, _, body) = split(&exchange(addr, "GET /cancel HTTP/1.1\r\n\r\n").await);
        assert_eq!(status, 404, "no trading surface is exposed");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["endpoints"],
            json!(ENDPOINTS)
        );

        let (status, _, _) = split(&exchange(addr, "DELETE /health HTTP/1.1\r\n\r\n").await);
        assert_eq!(status, 405, "the surface cannot be written");
        let (status, _, _) = split(&exchange(addr, "GET /observe HTTP/1.1\r\n\r\n").await);
        assert_eq!(status, 200, "a bad request never breaks the surface");

        // A request line with no target gets no response at all.
        let raw = exchange(addr, "GET\r\n\r\n").await;
        assert!(raw.is_empty(), "an unparseable line must not answer: {raw}");

        task.abort();
    }

    #[test]
    fn requests_are_parsed_and_responses_framed_without_touching_the_report() {
        let request = parse_request("GET /state HTTP/1.1").unwrap();
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, "/state");
        assert!(request.query.is_empty());
        assert_eq!(request.query_value("symbol"), None);

        let filtered = parse_request("GET /explain?symbol=SAPd_EQ&range=1d HTTP/1.1").unwrap();
        assert_eq!(filtered.query_value("symbol"), Some("SAPd_EQ"));
        assert_eq!(filtered.query_value("missing"), None);
        assert_eq!(
            parse_query("a=1&b=2&c"),
            vec![
                ("a".to_string(), "1".to_string()),
                ("b".to_string(), "2".to_string())
            ]
        );
        assert!(parse_request("").is_err());
        assert!(parse_request("garbage").is_err());

        let dir = tempfile::tempdir().unwrap();
        let report = seeded_report(dir.path());
        let unchanged = report.clone();
        let response = route(&report, &request);
        assert_eq!(report, unchanged, "routing writes nothing");

        let framed = response.frame();
        assert!(framed.starts_with("HTTP/1.1 200 OK\r\n"), "{framed}");
        assert!(
            framed.contains(&format!("content-length: {}\r\n", response.body.len())),
            "{framed}"
        );
        assert!(framed.contains("cache-control: no-store"), "{framed}");
        assert!(framed.contains("connection: close"), "{framed}");
        assert!(framed.ends_with(&response.body), "{framed}");
    }

    // -----------------------------------------------------------------------
    // the cycle
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn a_cycle_refreshes_decides_and_places_a_demo_order() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, venue, _host) = wired(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            MockVenue::flat(),
            false,
        )
        .await;

        let outcome = daemon.cycle(session()).await;

        assert!(
            outcome.eu_market_open,
            "the fixture sits inside the session"
        );
        assert!(outcome.gpu_window_open);
        assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
        assert_eq!(outcome.bars.len(), 1);
        assert_eq!(outcome.bars[0].ticker, "SAPd_EQ");
        assert_eq!(outcome.bars[0].bars_added, 30);
        assert_eq!(
            outcome.bars[0].currency, "EUR",
            "the mapping table's currency wins over the chart host's USD"
        );

        let entry = &outcome.instruments[0];
        assert_eq!(entry.bars, 30);
        assert_eq!(entry.last_price, Some(88.0));
        let signal = entry.signal.clone().expect("a signal after 30 bars");
        assert!(
            matches!(signal.action, Action::Enter { limit_price } if (limit_price - 88.0).abs() < 1e-9),
            "{signal:?}"
        );
        assert!(entry.rejected.is_empty());
        assert!(entry.note.is_none());
        let placed = venue.placed();
        assert_eq!(
            placed.len(),
            1,
            "a qualifying limit order reaches the demo venue"
        );
        assert_eq!(placed[0].symbol, "SAPd_EQ");
        assert_eq!(placed[0].side, Side::Buy);
        assert!((placed[0].quantity - 11.0).abs() < 1e-9, "{:?}", placed[0]);
        assert_eq!(placed[0].limit_price, Some(88.0));
        assert_eq!(placed[0].time_validity, TimeValidity::Day);
        let submitted = entry.submitted.clone().expect("accepted by the venue");
        assert_eq!(submitted.state, OrderState::Pending);
        assert_eq!(outcome.submitted, 1);
        assert_eq!(
            outcome.account.as_ref().map(|summary| summary.total),
            Some(5_000.0)
        );

        let store = Journal::open(dir.path().join("journal.db")).unwrap();
        let health = store.health();
        assert_eq!(health.observations, 1);
        assert_eq!(health.orders, 1);
        assert_eq!(health.daily_logbook, 1);
        let orders = store.load_orders().unwrap();
        assert_eq!(orders[0].mode, ExecutionMode::Paper);
        assert!(
            orders[0]
                .rationale
                .as_deref()
                .unwrap()
                .contains("buying the dip at 88.0000"),
            "the journaled order carries the strategy's own reason: {:?}",
            orders[0].rationale
        );
        assert_eq!(
            MyBook::new(dir.path().join("mybook"))
                .bar_count("SAPd_EQ")
                .unwrap(),
            30
        );

        assert!(
            outcome.replication.is_some(),
            "the audit trail lands on the archive"
        );
        let snapshot = outcome.replication.clone().unwrap();
        assert!(snapshot.snapshot.exists(), "{snapshot:?}");
        assert!(snapshot.experience_export.exists());

        let published = daemon.state().await;
        assert!(published.running);
        assert_eq!(published.mode, ExecutionMode::Paper);
        assert_eq!(published.account.total, Some(5_000.0));
        assert_eq!(published.positions_source, "broker");
        assert_eq!(published.last_activity, Some(session()));
        assert!(
            published.recent_errors.is_empty(),
            "{:?}",
            published.recent_errors
        );
        assert_eq!(
            published.recent_decisions[0].symbol, "SAPd_EQ",
            "{:?}",
            published.recent_decisions
        );
    }

    #[tokio::test]
    async fn a_dry_run_journals_the_decision_without_touching_the_venue() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, venue, _host) = wired(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            MockVenue::flat(),
            true,
        )
        .await;

        let outcome = daemon.cycle(session()).await;
        assert!(venue.placed().is_empty(), "--dry-run submits nothing");
        assert_eq!(outcome.submitted, 0);
        let entry = &outcome.instruments[0];
        assert!(entry.submitted.is_none());
        assert!(entry.rejected.is_empty(), "the gate still approved it");
        assert_eq!(
            entry.note.as_deref(),
            Some("dry run: would place buy 11.0000 @ 88.0000")
        );

        let health = Journal::open(dir.path().join("journal.db"))
            .unwrap()
            .health();
        assert_eq!(health.observations, 1, "the observation is still audited");
        assert_eq!(health.orders, 0, "and no order claim is recorded");
        assert_eq!(health.daily_logbook, 1);
    }

    #[test]
    fn the_cycle_log_names_every_step_of_the_run() {
        // What an operator sees on stdout: every stage, with its numbers, and a label
        // column that stays lined up.
        let outcome = CycleOutcome {
            at: session(),
            venue: Venue::T212Demo.label().to_string(),
            venue_note: None,
            eu_market_open: true,
            gpu_window_open: false,
            dry_run: true,
            account: Some(AccountSummary {
                currency: "EUR".to_string(),
                cash: 4_000.0,
                equities: 1_000.0,
                total: 5_000.0,
                available_cash_to_trade: 4_000.0,
                margin_exposure: 0.0,
            }),
            positions: 1,
            reconciliation: Some(Reconciliation {
                journaled: 3,
                working_at_venue: 2,
                report: ReconciliationReport {
                    new_fills: vec![OrderDrift {
                        order_id: "o-7".to_string(),
                        symbol: "SAPd_EQ".to_string(),
                        local_state: Some(OrderState::Pending),
                        remote_state: Some(OrderState::Filled),
                        local_filled_quantity: 0.0,
                        remote_filled_quantity: 9.0,
                        detail: "the venue filled o-7".to_string(),
                    }],
                    partial_fills: Vec::new(),
                    status_drift: Vec::new(),
                    unknown_remote_orders: Vec::new(),
                    missing_remote_orders: vec![OrderDrift {
                        order_id: "o-9".to_string(),
                        symbol: "ASMLa_EQ".to_string(),
                        local_state: Some(OrderState::Pending),
                        remote_state: None,
                        local_filled_quantity: 0.0,
                        remote_filled_quantity: 0.0,
                        detail: "the venue no longer reports o-9".to_string(),
                    }],
                },
            }),
            bars: vec![IngestSummary {
                ticker: "SAP.DE".to_string(),
                yahoo_symbol: "SAP.DE".to_string(),
                currency: "EUR".to_string(),
                venue: "GER".to_string(),
                bars_fetched: 30,
                bars_skipped: 0,
                bars_added: 1,
                bars_stored: 30,
                first_bar: Some("2026-10-26".to_string()),
                last_bar: Some("2026-12-07".to_string()),
                error: None,
            }],
            instruments: vec![
                InstrumentCycle {
                    symbol: "SAPd_EQ".to_string(),
                    bars: 30,
                    last_price: Some(88.0),
                    signal: Some(Signal {
                        action: Action::Enter { limit_price: 88.0 },
                        close: 88.0,
                        sma: Some(99.52),
                        divergence: Some(-0.1158),
                        rationale: "close 88.0000 is -11.58% below the 25-bar average 99.5200: buying the dip at 88.0000".to_string(),
                    }),
                    submitted: None,
                    rejected: vec![RejectionReason {
                        code: RejectionCode::PositionSizeLimit,
                        detail: "position would cost 968.00 EUR, above the 500.00 EUR per-position limit".to_string(),
                    }],
                    note: Some("dry run: would place buy 11.0000 @ 88.0000".to_string()),
                },
                InstrumentCycle {
                    symbol: "ASMLa_EQ".to_string(),
                    bars: 4,
                    last_price: None,
                    signal: None,
                    submitted: None,
                    rejected: Vec::new(),
                    note: Some("4 daily bars, the baseline needs 25".to_string()),
                },
            ],
            replication: None,
            paper: None,
            errors: vec![ReportError::new(
                "venue",
                "the demo venue refused: insufficient funds",
                session(),
            )],
            submitted: 0,
        };

        let lines = outcome.lines();
        assert!(
            lines[0].starts_with("cycle          2026-12-07 10:00:00 UTC"),
            "{}",
            lines[0]
        );
        assert!(lines[0].contains("eu market open"), "{}", lines[0]);
        assert!(lines[0].contains("gpu closed"), "{}", lines[0]);
        assert!(lines[0].ends_with("(dry run)"), "{}", lines[0]);
        assert_eq!(
            lines[1],
            "account        5000.00 EUR total, 4000.00 cash, 1 positions"
        );
        assert_eq!(
            lines[2],
            "reconciliation 2 difference(s) (3 journaled, 2 working at the venue)"
        );
        assert_eq!(lines[3], "SAP.DE         30 bars (1 new, 30 stored)");
        assert_eq!(
            lines[4],
            "SAPd_EQ        30 bars, last 88.0000 — rejected (1 reason(s))"
        );
        assert!(
            lines[5].starts_with("  signal       close 88.0000 is -11.58%"),
            "{}",
            lines[5]
        );
        assert!(
            lines[6]
                .starts_with("  risk         position_size_limit: position would cost 968.00 EUR"),
            "{}",
            lines[6]
        );
        assert!(
            lines[7].starts_with("  note         dry run: would place buy"),
            "{}",
            lines[7]
        );
        assert_eq!(lines[8], "ASMLa_EQ       4 bars, last unpriced — no order");
        assert_eq!(
            lines[9],
            "  note         4 daily bars, the baseline needs 25"
        );
        assert_eq!(lines[10], "audit          not replicated this cycle");
        assert_eq!(
            lines[11],
            "error          venue: the demo venue refused: insufficient funds"
        );

        // With no bars at all, the log says why rather than printing nothing.
        let mut idle = outcome.clone();
        idle.bars.clear();
        assert_eq!(
            idle.lines()[3],
            "bars           no window fetched into the archive this cycle"
        );
        let mut quiet = idle.clone();
        quiet.errors.clear();
        quiet.replication = Some(ReplicationOutcome {
            snapshot: std::path::PathBuf::from("journal-snapshot.db"),
            trades_export: std::path::PathBuf::from("trades.csv"),
            experience_export: std::path::PathBuf::from("experience.jsonl"),
            exported_rows: 7,
        });
        let quiet = quiet.lines();
        assert_eq!(quiet[quiet.len() - 1], "errors         none");
        assert_eq!(
            quiet[quiet.len() - 2],
            "audit          journal snapshot + experience jsonl on the archive (7 rows)"
        );

        // The same cycle under --json is one machine-readable line, which is what a
        // log shipper on the host reads.
        let encoded: Value =
            serde_json::from_str(&serde_json::to_string(&outcome).expect("the cycle is encodable"))
                .expect("the json log line parses");
        assert_eq!(encoded["dry_run"], serde_json::json!(true));
        assert_eq!(encoded["submitted"], serde_json::json!(0));
        assert_eq!(
            encoded["instruments"].as_array().map(Vec::len),
            Some(2),
            "{encoded}"
        );
        assert_eq!(
            encoded["reconciliation"]["report"]["new_fills"][0]["order_id"],
            "o-7"
        );
    }

    #[tokio::test]
    async fn missing_credentials_are_reported_and_the_surface_keeps_answering() {
        let dir = tempfile::tempdir().unwrap();
        let daemon = daemon_at(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            None,
            Some("no demo credentials available: tried the environment".to_string()),
            yahoo::YahooClient::new(),
            false,
        );

        let outcome = daemon.cycle(closed()).await;
        assert!(outcome.account.is_none());
        assert!(
            outcome
                .errors
                .iter()
                .any(|error| error.source == "broker" && error.detail.contains("credentials")),
            "{:?}",
            outcome.errors
        );
        assert!(outcome.bars.is_empty(), "nothing was fetched");
        let entry = &outcome.instruments[0];
        assert!(entry.submitted.is_none());
        assert!(
            entry.note.as_deref().unwrap().contains("no archived bars"),
            "{:?}",
            entry.note
        );
        assert_eq!(outcome.submitted, 0);
        assert!(
            outcome.replication.is_some(),
            "the archive mirror still runs"
        );

        let published = daemon.state().await;
        assert!(published.running, "the daemon still runs");
        assert_eq!(published.account.total, None);
        assert_eq!(published.positions_source, "none");
        assert!(
            published
                .recent_errors
                .iter()
                .any(|error| error.source == "broker" && error.detail.contains("credentials")),
            "{:?}",
            published.recent_errors
        );
        for path in ["/health", "/state", "/observe", "/explain"] {
            let request = parse_request(&format!("GET {path} HTTP/1.1")).unwrap();
            assert_eq!(
                route(&published, &request).status,
                200,
                "{path} must answer without credentials"
            );
        }
        let observe = route(&published, &parse_request("GET /observe HTTP/1.1").unwrap());
        assert_eq!(observe.content_type, "text/plain; charset=utf-8");
        assert!(observe.body.contains("credentials"), "{}", observe.body);
    }

    #[tokio::test]
    async fn a_short_history_is_recorded_as_a_waiting_instrument() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("mybook")).unwrap();
        MyBook::new(dir.path().join("mybook"))
            .upsert_bars("SAPd_EQ", &dip_series("SAPd_EQ", 6))
            .unwrap();
        let (shared, broker) = venue(MockVenue::flat());
        let daemon = daemon_at(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            broker,
            None,
            yahoo::YahooClient::new(),
            false,
        );

        // Outside the session nothing is fetched, so the six archived bars stand.
        let outcome = daemon.cycle(closed()).await;
        assert!(!outcome.eu_market_open);
        assert!(outcome.bars.is_empty());
        let entry = &outcome.instruments[0];
        assert_eq!(entry.bars, 6);
        assert_eq!(entry.last_price, Some(88.0));
        assert!(entry.signal.is_none(), "no moving average out of six bars");
        assert!(
            entry.note.as_deref().unwrap().contains("fewer than the 25"),
            "{:?}",
            entry.note
        );
        assert!(shared.placed().is_empty());
        assert_eq!(
            Journal::open(dir.path().join("journal.db"))
                .unwrap()
                .health()
                .observations,
            1,
            "the wait itself is audited"
        );
    }

    #[tokio::test]
    async fn a_disconnected_archive_is_reported_and_the_rest_of_the_cycle_completes() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, venue, _host) = wired(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            MockVenue::flat(),
            false,
        )
        .await;
        std::fs::remove_dir_all(dir.path().join("mybook")).unwrap();
        std::fs::write(dir.path().join("mybook"), "not a directory").unwrap();

        let outcome = daemon.cycle(session()).await;
        assert!(
            outcome
                .errors
                .iter()
                .any(|error| error.source == "mybook" && error.detail.contains("not a directory")),
            "{:?}",
            outcome.errors
        );
        assert!(
            outcome.bars.is_empty(),
            "no window was fetched into a broken archive"
        );
        assert!(outcome.replication.is_none(), "nothing to replicate onto");
        assert_eq!(outcome.instruments[0].bars, 0);
        assert_eq!(outcome.submitted, 0);
        assert!(
            venue.placed().is_empty(),
            "risk needs a durable audit trail"
        );

        let published = daemon.state().await;
        assert!(!published.mybook_healthy);
        assert_eq!(
            published.account.total,
            Some(5_000.0),
            "the venue was still read"
        );
        assert_eq!(published.positions_source, "broker");
    }

    #[tokio::test]
    async fn a_journaled_order_the_venue_filled_is_reported_as_drift() {
        let dir = tempfile::tempdir().unwrap();
        Journal::open(dir.path().join("journal.db"))
            .unwrap()
            .record_order(
                ExecutionMode::Paper,
                &order_status("o-7", "SAPd_EQ", OrderState::Pending, 0.0),
            )
            .unwrap();

        let mock = MockVenue::flat().holding(
            position("SAPd_EQ", 9.0),
            vec![order_status("o-7", "SAPd_EQ", OrderState::Filled, 9.0)],
        );
        let daemon = daemon_at(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            venue(mock).1,
            None,
            yahoo::YahooClient::new(),
            false,
        );
        let outcome = daemon.cycle(closed()).await;

        let reconciliation = outcome.reconciliation.clone().expect("both sides read");
        assert_eq!(
            reconciliation.report.new_fills.len(),
            1,
            "{reconciliation:?}"
        );
        assert_eq!(reconciliation.report.new_fills[0].order_id, "o-7");
        assert_eq!(reconciliation.journaled, 1);
        assert_eq!(reconciliation.working_at_venue, 1);
        assert!(!reconciliation.report.is_consistent());

        assert_eq!(
            Journal::open(dir.path().join("journal.db"))
                .unwrap()
                .health()
                .reconciliations,
            1
        );
        let published = daemon.state().await;
        assert_eq!(published.positions_source, "broker");
        assert_eq!(published.positions[0].symbol, "SAPd_EQ");
        // The account block is the venue's own numbers, not a re-derivation: positions
        // are priced by the broker, and the daemon repeats them.
        assert_eq!(published.account.equities, Some(1_000.0));
        assert_eq!(published.account.cash, Some(4_000.0));
        assert_eq!(
            published.positions[0].entry_rationale, None,
            "o-7 was journaled without a rationale, and the daemon says so rather than inventing one"
        );
    }

    #[tokio::test]
    async fn a_refused_submission_is_reported_not_a_crash() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, venue, _host) = wired(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            MockVenue::flat().that_refuses("SAPd_EQ"),
            false,
        )
        .await;

        let outcome = daemon.cycle(session()).await;
        assert!(
            venue.placed().is_empty(),
            "the venue refused before accepting"
        );
        assert!(
            outcome.errors.iter().any(
                |error| error.source == "broker" && error.detail.contains("insufficient funds")
            ),
            "{:?}",
            outcome.errors
        );
        assert_eq!(outcome.submitted, 0);
        let entry = &outcome.instruments[0];
        assert!(entry.submitted.is_none());
        assert!(
            entry.rejected.is_empty(),
            "the gate approved; the venue is what refused"
        );
        assert!(daemon.state().await.running);
    }

    #[tokio::test]
    async fn a_budget_too_small_to_buy_a_lot_is_journaled_as_a_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let policy = policy_at(
            dir.path(),
            "tiny.toml",
            "base_currency = \"EUR\"\nexperimental_capital = 5000.0\nmaximum_position_size = 1.0\n\
             maximum_order_frequency_per_day = 20\nminimum_liquidity_daily_volume = 1000.0\n\
             maximum_spread_bps = 50.0\nallow_leverage = false\nlive_authorized = false\n\
             authorized_instruments = [\"SAPd_EQ\"]\nshutdown_policy = \"hold-existing\"\n",
        );
        let (daemon, venue, _host) = wired(dir.path(), policy, MockVenue::flat(), false).await;

        let outcome = daemon.cycle(session()).await;
        let entry = &outcome.instruments[0];
        assert!(entry.submitted.is_none());
        assert!(
            venue.placed().is_empty(),
            "a refused candidate never reaches the venue"
        );
        let reason = &entry.rejected[0];
        assert_eq!(reason.code, RejectionCode::PositionSizeLimit, "{entry:?}");
        assert!(reason.detail.contains("buys nothing"), "{reason}");
        assert_eq!(
            Journal::open(dir.path().join("journal.db"))
                .unwrap()
                .load_rejected_candidates(10)
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn a_policy_turned_live_mid_run_stops_trading_but_keeps_serving() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, venue, _host) = wired(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            MockVenue::flat(),
            false,
        )
        .await;
        std::fs::write(
            &daemon.config.policy_path,
            std::fs::read_to_string(&daemon.config.policy_path)
                .unwrap()
                .replace("live_authorized = false", "live_authorized = true"),
        )
        .unwrap();

        let outcome = daemon.cycle(session()).await;
        assert!(
            outcome
                .errors
                .iter()
                .any(|error| error.source == "policy" && error.detail.contains("PAPER-only")),
            "{:?}",
            outcome.errors
        );
        assert!(outcome.instruments.is_empty(), "no risk was taken");
        assert_eq!(outcome.submitted, 0);
        assert!(venue.placed().is_empty());
        assert_eq!(
            Journal::open(dir.path().join("journal.db"))
                .unwrap()
                .health()
                .observations,
            0,
            "and nothing was even observed"
        );
        let published = daemon.state().await;
        assert!(published.running);
        assert_eq!(
            published.account.total,
            Some(5_000.0),
            "the book is still readable"
        );
    }

    #[tokio::test]
    async fn a_broken_policy_mid_run_leaves_the_daemon_reading_the_book() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, venue, _host) = wired(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            MockVenue::flat(),
            false,
        )
        .await;
        policy_at(
            dir.path(),
            "policy.toml",
            "base_currency = \"EUR\"\n[[[broken",
        );

        let outcome = daemon.cycle(session()).await;
        assert!(
            outcome
                .errors
                .iter()
                .any(|error| error.source == "policy" && error.detail.contains("unreadable")),
            "{:?}",
            outcome.errors
        );
        assert!(outcome.instruments.is_empty());
        assert!(venue.placed().is_empty());
        assert!(daemon.state().await.running);
    }

    #[tokio::test]
    async fn repeated_cycles_write_one_day_row_and_stop_at_the_daily_order_limit() {
        let dir = tempfile::tempdir().unwrap();
        let policy = policy_at(
            dir.path(),
            "once.toml",
            "base_currency = \"EUR\"\nexperimental_capital = 5000.0\n\
             maximum_order_frequency_per_day = 1\nminimum_liquidity_daily_volume = 1000.0\n\
             maximum_spread_bps = 50.0\nallow_leverage = false\nlive_authorized = false\n\
             authorized_instruments = [\"SAPd_EQ\"]\nshutdown_policy = \"hold-existing\"\n",
        );
        let (daemon, venue, _host) = wired(dir.path(), policy, MockVenue::flat(), false).await;

        let first = daemon.cycle(session()).await;
        assert_eq!(first.submitted, 1);
        let second = daemon.cycle(later()).await;

        assert_eq!(
            venue.placed().len(),
            1,
            "the second cycle never places another"
        );
        assert_eq!(second.submitted, 0);
        let entry = &second.instruments[0];
        assert_eq!(
            entry.rejected[0].code,
            RejectionCode::OrderFrequencyLimit,
            "{entry:?}"
        );
        assert!(entry.rejected[0].detail.contains("limit is 1"), "{entry:?}");
        assert_eq!(entry.bars, 30, "bars were still archived");

        let store = Journal::open(dir.path().join("journal.db")).unwrap();
        let days = store.load_daily_log().unwrap();
        assert_eq!(days.len(), 1, "one row per Copenhagen day");
        assert_eq!(days[0].mode, ExecutionMode::Paper);
        assert_eq!(days[0].starting_capital, 5_000.0);
        assert_eq!(days[0].orders_submitted, 1);
        assert_eq!(days[0].candidates_rejected, 1);
        assert!(days[0].gpu_window_open_at_log);
        assert_eq!(store.health().observations, 2);
    }

    #[tokio::test]
    async fn the_cold_report_is_served_before_the_first_cycle_finishes() {
        let dir = tempfile::tempdir().unwrap();
        Journal::open(dir.path().join("journal.db"))
            .unwrap()
            .upsert_position(&position("SAPd_EQ", 9.0), at(9))
            .unwrap();
        let daemon = daemon_at(
            dir.path(),
            funded(dir.path(), "policy.toml", false),
            None,
            Some("no demo credentials available".to_string()),
            yahoo::YahooClient::new(),
            false,
        );

        let published = daemon.state().await;
        assert!(
            published.running,
            "serve is running the moment the socket opens"
        );
        assert_eq!(published.positions_source, "journal");
        assert_eq!(published.positions[0].symbol, "SAPd_EQ");
        assert_eq!(published.account.total, None);
        let request = parse_request("GET /state HTTP/1.1").unwrap();
        assert_eq!(route(&published, &request).status, 200);
        let observe = route(&published, &parse_request("GET /observe HTTP/1.1").unwrap()).body;
        assert!(observe.contains("SAPd_EQ"), "{observe}");
        assert!(observe.contains("no demo credentials"), "{observe}");
    }
    // -----------------------------------------------------------------------
    // the paper venue
    // -----------------------------------------------------------------------

    /// A daemon trading on the local book: the venue it reports to is the book,
    /// and the only server it can talk to is the bar feed that prices it.
    async fn wired_book(
        dir: &std::path::Path,
        policy: PathBuf,
        dry_run: bool,
    ) -> (Daemon, Arc<PaperBook>, wiremock::MockServer) {
        let host = chart_host(30).await;
        let settings = config_venue(dir, policy, dry_run, Venue::PaperSim);
        let book = Daemon::paper_book(&settings)
            .unwrap_or_else(|error| panic!("the paper venue would not start: {error}"));
        let daemon = Daemon::with_paper(
            &settings,
            book.clone(),
            None,
            yahoo::YahooClient::with_base_url(host.uri()),
            sap(),
        )
        .unwrap();
        (daemon, book, host)
    }

    #[tokio::test]
    async fn an_order_the_live_quote_crosses_fills_and_lands_in_the_journal() {
        let dir = tempfile::tempdir().unwrap();
        let (daemon, book, host) =
            wired_book(dir.path(), funded(dir.path(), "paper.toml", false), false).await;

        let outcome = daemon.cycle(session()).await;

        // Nothing but the bar feed was asked for anything: this process holds no
        // broker client, and an order placed here cannot leave the book.
        assert!(daemon.bitvavo.is_none(), "no bitvavo feed was named");
        let seen = host.received_requests().await.unwrap();
        assert!(!seen.is_empty(), "the cycle read the bar feed");
        assert!(
            seen.iter()
                .all(|request| request.url.path().contains("/finance/chart")),
            "the feed saw only chart calls: {:?}",
            seen.iter()
                .map(|request| request.url.path().to_string())
                .collect::<Vec<_>>()
        );

        let summary = outcome.paper.expect("the cycle ran on the local book");
        assert_eq!(summary.capital, 5_000.0);
        assert_eq!(summary.fills, 1, "the quote crossed the resting limit");
        assert_eq!(summary.prices[0].source, "eu-bar");
        assert_eq!(summary.prices[0].symbol, "SAPd_EQ");
        assert_eq!(outcome.submitted, 1);
        assert_eq!(outcome.venue, "paper-sim");

        assert_eq!(book.fills().len(), 1);
        assert_eq!(book.fills()[0].symbol, "SAPd_EQ");
        assert_eq!(book.fills()[0].price, 88.0, "the live price, not a guess");
        assert_eq!(book.fills()[0].order_id, "paper-1");
        assert_eq!(book.cash(), 5_000.0 - 11.0 * 88.0);
        let held = book.positions();
        assert_eq!(held.len(), 1, "the holding is in the book");
        assert_eq!(held[0].quantity, 11.0);
        assert_eq!(held[0].average_price, 88.0);
        assert!(
            book.resting_orders().is_empty(),
            "a filled order stops resting"
        );

        let store = Journal::open(dir.path().join("journal.db")).unwrap();
        let fills = store.load_fills_for_mode(ExecutionMode::Paper).unwrap();
        assert_eq!(fills.len(), 1, "the journal holds the fill as well");
        assert_eq!(fills[0].fill_id, "pf-1");
        assert_eq!(fills[0].price, 88.0);
        assert!(
            store
                .load_fills_for_mode(ExecutionMode::Live)
                .unwrap()
                .is_empty(),
            "nothing here was real money"
        );
        let orders = store.load_orders().unwrap();
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].mode, ExecutionMode::Paper);
        assert_eq!(orders[0].status.order_id, "paper-1");
        assert_eq!(orders[0].status.state, OrderState::Filled);
        let days = store.load_daily_log().unwrap();
        assert_eq!(days.len(), 1);
        assert_eq!(days[0].starting_capital, 5_000.0);
        assert!(
            days[0].notes.contains("venue paper-sim"),
            "{}",
            days[0].notes
        );
        assert_eq!(store.health().fills, 1);
        assert_eq!(store.health().orders, 1);

        // Every surface names the venue that decided.
        let published = daemon.state().await;
        assert_eq!(published.venue.as_deref(), Some("paper-sim"));
        assert_eq!(published.account.total, Some(book.equity()));
        assert_eq!(published.positions[0].symbol, "SAPd_EQ");
        let health: Value = serde_json::from_str(
            &route(&published, &parse_request("GET /health HTTP/1.1").unwrap()).body,
        )
        .unwrap();
        assert_eq!(
            health,
            json!({"status": "ok", "mode": "paper", "venue": "paper-sim"})
        );
        let observe = route(&published, &parse_request("GET /observe HTTP/1.1").unwrap()).body;
        assert!(observe.contains("venue paper-sim"), "{observe}");
    }

    #[tokio::test]
    async fn a_restarted_daemon_continues_the_same_paper_account() {
        let dir = tempfile::tempdir().unwrap();
        let policy = funded(dir.path(), "paper.toml", false);
        let settings = config_venue(dir.path(), policy.clone(), false, Venue::PaperSim);
        let host = chart_host(30).await;

        let first = Daemon::paper_book(&settings).unwrap();
        let daemon = Daemon::with_paper(
            &settings,
            first.clone(),
            None,
            yahoo::YahooClient::with_base_url(host.uri()),
            sap(),
        )
        .unwrap();
        daemon.cycle(session()).await;
        assert_eq!(first.fills().len(), 1, "the first life traded");
        let (cash, capital, equity) = (first.cash(), first.capital(), first.equity());

        // A new process reading the same journal: the book is rebuilt from the
        // fills it holds, not from a fresh balance.
        drop(daemon);
        let second = Daemon::paper_book(&settings).unwrap();
        assert_eq!(second.capital(), capital);
        assert_eq!(second.cash(), cash, "the purchase survived the restart");
        assert_eq!(second.equity(), equity);
        assert_eq!(second.fills().len(), 1);
        assert_eq!(second.fills()[0].fill_id, "pf-1", "the ids carried on");
        let held = second.positions();
        assert_eq!(held.len(), 1);
        assert_eq!(held[0].symbol, "SAPd_EQ");
        assert_eq!(held[0].quantity, 11.0);
        assert_eq!(held[0].average_price, 88.0);

        // Trading on from there adds rows instead of replacing them.
        let daemon = Daemon::with_paper(
            &settings,
            second.clone(),
            None,
            yahoo::YahooClient::with_base_url(host.uri()),
            sap(),
        )
        .unwrap();
        let outcome = daemon.cycle(later()).await;
        assert_eq!(
            outcome.paper.expect("still the local book").cash,
            second.cash()
        );
        assert_eq!(second.fills().len(), 1, "the position cap leaves it alone");
        let store = Journal::open(dir.path().join("journal.db")).unwrap();
        assert_eq!(store.health().fills, 1, "one fill, not two");
        assert_eq!(store.health().orders, 1, "and one order claim");
        assert_eq!(store.load_daily_log().unwrap().len(), 1, "one row per day");
    }

    #[test]
    fn a_paper_venue_that_cannot_be_funded_refuses_to_start() {
        let dir = tempfile::tempdir().unwrap();
        let path = policy_at(
            dir.path(),
            "uncapitalised.toml",
            "base_currency = \"EUR\"\nauthorized_instruments = [\"SAPd_EQ\"]\n\
             maximum_order_frequency_per_day = 20\nminimum_liquidity_daily_volume = 1000.0\n\
             maximum_spread_bps = 50.0\nallow_leverage = false\nlive_authorized = false\n\
             shutdown_policy = \"hold-existing\"\n",
        );
        let settings = config_venue(dir.path(), path, false, Venue::PaperSim);
        let error = Daemon::new(&settings).expect_err("no capital means no book");
        assert!(
            error.to_string().contains("experimental_capital"),
            "the refusal names what is missing: {error}"
        );
    }

    #[test]
    fn the_paper_book_inherits_the_fractional_universe_from_the_policy() {
        // LTSIM-02: sizing floors by the policy, so the venue must floor by the
        // same step or the book would refuse the order the strategy sized.
        let mut policy = CapitalPolicy {
            base_currency: Some("EUR".to_string()),
            authorized_instruments: vec!["BTC-EUR".to_string()],
            ..CapitalPolicy::default()
        };
        assert_eq!(
            paper_costs(&policy).quantity_step("BTC-EUR"),
            1.0,
            "unlisted still means whole units"
        );
        policy.fractional_instruments = vec!["BTCEUR".to_string()];
        policy.fractional_quantity_step = Some(0.001);
        let costs = paper_costs(&policy);
        assert_eq!(costs.quantity_step("BTC-EUR"), 0.001);
        assert_eq!(costs.quantity_step("VWCEd_EQ"), 1.0);
    }

    #[tokio::test]
    async fn a_bitvavo_quote_prices_the_book_and_bitvavo_never_receives_an_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = policy_at(
            dir.path(),
            "crypto.toml",
            r#"
base_currency = "EUR"
experimental_capital = 6000.0
maximum_position_size = 4000.0
maximum_order_frequency_per_day = 20
minimum_liquidity_daily_volume = 1000.0
maximum_spread_bps = 500.0
allow_leverage = false
live_authorized = false
authorized_instruments = ["BTC-EUR"]
shutdown_policy = "hold-existing"
"#,
        );
        let settings = config_venue(dir.path(), path, false, Venue::BitvavoPaper);
        let book = Daemon::paper_book(&settings).unwrap();

        // A buy the offer has not crossed yet, resting in the local book.
        let request = OrderRequest::limit(
            "lucina-btceur-buy".to_string(),
            "BTC-EUR".to_string(),
            Side::Buy,
            0.05,
            61_500.0,
            TimeValidity::Day,
            "EUR".to_string(),
            session(),
        );
        let (resting, _) = book.submit(&request).unwrap();
        assert_eq!(resting.state, OrderState::Pending, "unpriced so far");

        let feed = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/ticker/book"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "bid": "60000", "bidSize": "1.5", "ask": "61000", "askSize": "2.0"}
            ])))
            .mount(&feed)
            .await;
        let daemon = Daemon::with_paper(
            &settings,
            book.clone(),
            Some(Arc::new(BitvavoClient::public().with_base_url(feed.uri()))),
            yahoo::YahooClient::new(),
            Vec::new(),
        )
        .unwrap();

        let outcome = daemon.cycle(session()).await;

        assert_eq!(outcome.venue, "bitvavo-paper");
        let summary = outcome.paper.expect("the local book took the order");
        assert_eq!(summary.fills, 1, "the live offer crossed the limit");
        assert_eq!(summary.prices[0].source, "bitvavo-book");
        assert_eq!(book.fills()[0].price, 61_000.0, "paid the offer");
        assert_eq!(book.cash(), 6_000.0 - 0.05 * 61_000.0 - 0.15);

        let store = Journal::open(dir.path().join("journal.db")).unwrap();
        assert_eq!(
            store
                .load_fills_for_mode(ExecutionMode::Paper)
                .unwrap()
                .len(),
            1,
            "the fill is in the journal"
        );
        assert!(store
            .load_fills_for_mode(ExecutionMode::Live)
            .unwrap()
            .is_empty());

        // Everything this process asked Bitvavo for was a public price read.
        let seen = feed.received_requests().await.unwrap();
        assert_eq!(seen.len(), 1, "one book read, nothing else");
        for request in &seen {
            assert!(
                request.method.to_string().starts_with("GET"),
                "read-only: {} {}",
                request.method,
                request.url
            );
            assert!(
                request.url.path().starts_with("/ticker") || request.url.path() == "/time",
                "no order route: {}",
                request.url.path()
            );
            assert!(
                request
                    .headers
                    .get(lucina_trading_broker::bitvavo::HEADER_SIGNATURE)
                    .is_none(),
                "a signed call would have been an order"
            );
        }
    }
}
