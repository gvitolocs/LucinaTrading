//! `lucina-trading paper-auto` — the engine that trades paper money by itself.
//!
//! It is a runner, not a desk: on a timer it reads Bitvavo's public candles into
//! MyBook, reads the outside world (the book, the fear and greed index, a perp
//! premium index, the wire), judges the six rules of [`DEFAULT_PAPER_STRATEGIES`]
//! over what it found, evolves how much each rule is trusted, and then records what
//! it *would* have done — fills priced off the live book with fees and slippage
//! charged, never a real order. It holds no broker credential, reaches no order
//! path and moves no money; the only things it writes are one JSON state file and
//! one append-only JSONL thinking log.
//!
//! Three things hold the design together:
//!
//! * [`run_cycle`] is the whole engine and touches no network, so a test can hand it
//!   bars and a context and read back exactly what the service would have done;
//! * the shadow book evolves each rule's weight once per newly closed bar and never
//!   twice for the same bar, so a fifteen-minute poll of a four-hour archive does not
//!   let the same candle be counted over and over;
//! * every fill is simulated against the live book with a Carver no-trade band, so a
//!   weight wiggle of a few basis points never turns into churn.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use lucina_trading_broker::bitvavo::{is_eur_market, normalize_market, CANDLE_INTERVALS};
use lucina_trading_broker::BitvavoClient;
use lucina_trading_core::Bar;
use lucina_trading_storage::MyBook;
use lucina_trading_strategy::indicators::{atr, closes, ema, highs};
use lucina_trading_strategy::registry::backtest as registry_backtest;
use lucina_trading_strategy::registry::Signal;
use lucina_trading_strategy::{
    periods_per_year_of, Registry, RuleCosts, Strategy, CALENDAR_DAYS_PER_YEAR,
};

use crate::commands::{self, Paths, Rendered};
use crate::desk::start_of_utc_day;
use crate::signals_ext::{EventRisk, ExternalContext, SignalsClient};

// ---------------------------------------------------------------------------
// The roster and its defaults
// ---------------------------------------------------------------------------

/// The six rules the engine judges every cycle, in the order it judges them.
pub const DEFAULT_PAPER_STRATEGIES: [&str; 6] = [
    "intraday-convex-breakout",
    "intraday-vol-expansion",
    "thorp-kelly-mom",
    "taleb-convex-tail",
    "hasbrouck-vr-regime",
    "elder-triple",
];

/// Markets the engine trades when it is not told otherwise.
pub const DEFAULT_MARKETS: &str = "BTC-EUR,ETH-EUR";
/// Candle cadence the rules are read on.
pub const DEFAULT_INTERVAL: &str = "4h";
/// The paper bankroll a fresh state starts with.
pub const DEFAULT_CAPITAL_EUR: f64 = 1_000.0;
/// Bitvavo's maker fee, charged on both sides of every simulated fill.
pub const DEFAULT_FEE_BPS: f64 = 15.0;
/// The adverse move beyond the half-spread, charged on both sides.
pub const DEFAULT_SLIPPAGE_BPS: f64 = 3.0;
/// Thompson exploration temperature, in `0.0..=1.0`.
pub const DEFAULT_EXPLORATION_TEMP: f64 = 0.10;
/// Seconds between cycles when the engine runs continuously.
pub const DEFAULT_POLL_SECS: u64 = 900;
/// The shortest gap between cycles the engine will accept.
pub const MIN_POLL_SECS: u64 = 30;
/// The state file's name, for a desk resolving its default beside the MyBook root.
pub const STATE_FILE_NAME: &str = "paper-auto-state.json";
/// The thinking log's name, for a desk resolving its default beside the MyBook root.
pub const THINKING_LOG_NAME: &str = "paper-thinking.jsonl";
/// Days of candles one cycle ingests: the exchange's own page maximum.
pub const INGEST_DAYS: usize = 1_000;
/// The state file's version, so a reader can tell an old one from a broken one.
pub const STATE_VERSION: u32 = 1;
/// Trades kept in the state, oldest first.
pub const MAX_RECENT_TRADES: usize = 100;
/// Thinking lines the desk answers at once.
pub const THOUGHT_PAGE: usize = 20;
/// Live headlines the engine folds into each market's thought, highest relevance first.
pub const MAX_THOUGHT_HEADLINES: usize = 3;
/// The most characters a headline title keeps in the thinking record, cut on a char boundary.
pub const MAX_HEADLINE_TITLE_CHARS: usize = 140;
/// The thinking log is trimmed once it grows past this many bytes.
pub const MAX_THOUGHT_LOG_BYTES: u64 = 20 * 1024 * 1024;
/// The thinking log is trimmed back down to this many bytes.
pub const KEEP_THOUGHT_LOG_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum byte slice read from the tail of the thinking log for `GET /api/paper-auto`.
const THOUGHT_TAIL_READ_BYTES: u64 = 2 * 1024 * 1024;
/// Hard ceiling on a single exchange/signal feed await so one hung feed cannot stall a cycle.
pub const FEED_TIMEOUT: Duration = Duration::from_secs(15);
/// Maximum accepted quoted spread in basis points (50% = 5,000 bps) so derived bid stays strictly positive.
const MAX_SPREAD_BPS: f64 = 5_000.0;
/// Process-wide nonce for unique atomic-save temp filenames.
static TEMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Resolve a sibling file beside the MyBook root: `<mybook>/../<name>`.
/// Shared by both `paper-auto` and `desk` so default paths always match.
pub fn default_beside_mybook(mybook_root: &Path, name: &str) -> PathBuf {
    mybook_root
        .parent()
        .map(|parent| parent.join(name))
        .unwrap_or_else(|| PathBuf::from(name))
}

/// Online Hedge's learning rate: how hard one bar's reading moves a weight.
pub const HEDGE_ETA: f64 = 0.15;
/// No rule is ever starved to nothing, and none is ever allowed to carry the sleeve.
pub const MIN_STRATEGY_WEIGHT: f64 = 0.05;
pub const MAX_STRATEGY_WEIGHT: f64 = 0.45;
/// Rounds the clamp-and-renormalise projection is given before it gives up.
pub const PROJECTION_ROUNDS: usize = 64;
/// Decay of the shadow return's EWMA, per bar.
pub const EWMA_DECAY: f64 = 0.96;
/// A bar that did not move is not read as infinitely sharp, so the volatility the
/// risk adjustment divides by never falls below one basis point.
pub const VOL_FLOOR: f64 = 1.0e-4;
/// One wild bar cannot move a weight on its own: the risk-adjusted return is clamped.
pub const MAX_RISK_ADJUSTED: f64 = 2.0;
/// Below this long conviction the engine stands aside entirely.
pub const MIN_LONG_WEIGHT: f64 = 0.15;
/// Carver's no-trade band, as a share of equity: a smaller change is not worth a fill.
pub const NO_TRADE_BAND: f64 = 0.05;
/// A paper trade smaller than this is not worth the fee it would pay.
pub const MIN_TRADE_NOTIONAL_EUR: f64 = 5.0;
/// No single market may carry more than half the sleeve.
pub const MAX_MARKET_SHARE: f64 = 0.50;
/// Sizing is never scaled below a quarter, whatever the wire says.
pub const MIN_FACTOR_MULTIPLIER: f64 = 0.25;
/// The edge has to clear the live round trip by this much to be called clear.
pub const FEE_HURDLE_CLEAR_MARGIN: f64 = 1.25;
/// The spread assumed when the book did not answer.
pub const FALLBACK_SPREAD_BPS: f64 = 2.0;
/// Extreme greed: the wire is euphoric, so the engine trims.
pub const EXTREME_GREED: f64 = 85.0;
/// Extreme fear: capitulation, so only a confirmed rule may sell.
pub const EXTREME_FEAR: f64 = 15.0;
/// Longs this crowded on the perp are a warning, not a reason to join.
pub const CROWDED_FUNDING_BPS: f64 = 5.0;
/// Headlines this bearish trim sizing.
pub const BEARISH_NEWS_SCORE: f64 = -0.5;
/// Sizing is never scaled above this, however clean the wire reads.
pub const MAX_FACTOR_MULTIPLIER: f64 = 1.25;
/// A perp premium this wide means contango crowding, so the size is trimmed.
pub const CROWDED_BASIS_BPS: f64 = 25.0;
/// Funding this negative means shorts are paying longs: a squeeze setup, so the size grows.
pub const SQUEEZE_FUNDING_BPS: f64 = -3.0;
/// Headlines this bullish confirm a long, so the size grows.
pub const BULLISH_NEWS_SCORE: f64 = 0.50;
/// Fear is only a contrarian tailwind when the wire is not also bearish past this score.
pub const CONTRARIAN_NEWS_FLOOR: f64 = -0.25;
/// An order book this lopsided (either side) is read as evidence; positive is bid-heavy.
pub const BOOK_IMBALANCE_THRESHOLD: f64 = 0.40;
/// A day that has already moved this much is treated as extended, so the size is trimmed.
pub const EXTENDED_MOVE_24H_PCT: f64 = 6.0;
/// A day narrower than this cannot clear Bitvavo's round trip.
pub const MIN_DAILY_ATR_PCT: f64 = 1.50;
/// The Chandelier trail multiple the convex breakout rule stops on.
pub const TRAIL_ATR_MULTIPLE: f64 = 3.0;
/// Days of the breakout channel the trigger watch reports.
pub const BREAKOUT_DAYS: f64 = 5.0;
/// Days of the macro average the trigger watch reports.
pub const MACRO_DAYS: f64 = 30.0;
/// Days of the range measure the trigger watch reports.
pub const ATR_DAYS: f64 = 7.0;
/// Bars the cadence is read from, mirroring how the quant module reads it.
const CADENCE_PREFIX_BARS: usize = 20;
/// Bars per day the cadence is clamped to.
const MAX_BARS_PER_DAY: f64 = 288.0;
/// The unit variate's floor, so Box-Muller's logarithm never sees zero.
const MIN_UNIT: f64 = 1.0e-12;
/// A quantity smaller than this is dust, and dust is closed out.
const DUST: f64 = 1.0e-10;

// ---------------------------------------------------------------------------
// The seed
// ---------------------------------------------------------------------------

/// Splitmix64, hand-rolled: the workspace carries no random crate and a paper engine
/// must not gain a dependency to draw one number.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0.0, 1.0)`.
    pub fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal, by Box-Muller. The second variate is drawn and dropped rather
    /// than cached: a cache would make the sequence depend on how many draws were
    /// asked for, and this sequence is the engine's only source of randomness.
    pub fn next_normal(&mut self) -> f64 {
        let radius = (-2.0 * self.next_unit().max(MIN_UNIT).ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * self.next_unit();
        radius * theta.cos()
    }
}

/// A startup seed, read from the clock and `/dev/urandom` the way `compute` reads it.
pub fn startup_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    let mut entropy = [0u8; 8];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(&mut entropy);
    }
    (nanos ^ u64::from_le_bytes(entropy)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

// ---------------------------------------------------------------------------
// Command line validation
// ---------------------------------------------------------------------------

/// The roster's markets, validated the way the desk validates a watchlist row.
pub fn parse_markets(raw: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let normalized =
            normalize_market(trimmed).map_err(|error| anyhow!("--markets: {error}"))?;
        if !is_eur_market(&normalized) {
            return Err(anyhow!(
                "--markets: '{trimmed}' is not a Bitvavo EUR market such as BTC-EUR"
            ));
        }
        if !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    if out.is_empty() {
        return Err(anyhow!("--markets names no market at all"));
    }
    Ok(out)
}

/// One candle cadence the engine will read the rules on.
pub fn check_interval(raw: &str) -> Result<String> {
    let interval = raw.trim();
    if !CANDLE_INTERVALS.contains(&interval) {
        return Err(anyhow!(
            "--interval must be one of {:?}, got `{interval}`",
            CANDLE_INTERVALS
        ));
    }
    Ok(interval.to_string())
}

/// A paper bankroll has to be a finite, positive number of euros.
pub fn check_capital(value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(anyhow!(
            "--capital must be a finite positive number, got {value}"
        ));
    }
    Ok(())
}

/// The exploration temperature is bounded: nothing is sampled outside `0.0..=1.0`.
pub fn check_temp(value: f64) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(anyhow!(
            "--exploration-temp must lie in 0.0..=1.0, got {value}"
        ));
    }
    Ok(())
}

/// A poll faster than [`MIN_POLL_SECS`] would hammer a public endpoint for no gain.
pub fn check_poll_secs(value: u64) -> Result<()> {
    if value < MIN_POLL_SECS {
        return Err(anyhow!(
            "--poll-secs must be at least {MIN_POLL_SECS}, got {value}"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The state
// ---------------------------------------------------------------------------

/// One market the engine is pretending to hold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaperPosition {
    pub market: String,
    pub quantity: f64,
    /// Quantity-weighted average fill price, fees excluded: they are tracked apart.
    pub avg_entry_eur: f64,
    pub last_price_eur: f64,
    pub unrealised_pnl_eur: f64,
    pub opened_at: DateTime<Utc>,
    /// The highest price seen since the position opened, which is what the Chandelier
    /// trail is measured down from.
    pub peak_price_eur: f64,
}

/// How much the engine trusts one rule, and what its shadow book has learned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyEvolution {
    /// The sleeve's share, always renormalised to sum to one across the roster.
    pub weight: f64,
    /// Whether the rule was virtually long over the bar that just closed, per market.
    pub shadow_in_position: BTreeMap<String, bool>,
    /// The close the last evolved bar settled at, per market.
    pub shadow_last_close: BTreeMap<String, f64>,
    /// The bar the last evolution read, per market: the guard that stops a repeated
    /// poll of the same candle from being counted twice.
    pub shadow_last_bar_ts: BTreeMap<String, DateTime<Utc>>,
    /// Exponentially weighted net-of-cost bar return.
    pub ewma_return: f64,
    /// Exponentially weighted bar volatility.
    pub ewma_vol: f64,
    /// Cumulative net-of-cost shadow return, ever since the state was created.
    pub shadow_cum_return: f64,
    pub updates: u64,
}

impl StrategyEvolution {
    /// An untouched rule: an even share of the sleeve and an empty shadow book.
    pub fn fresh(weight: f64) -> Self {
        Self {
            weight,
            shadow_in_position: BTreeMap::new(),
            shadow_last_close: BTreeMap::new(),
            shadow_last_bar_ts: BTreeMap::new(),
            ewma_return: 0.0,
            ewma_vol: 0.0,
            shadow_cum_return: 0.0,
            updates: 0,
        }
    }
}

/// One simulated fill, exactly as the book priced it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaperTrade {
    pub timestamp: DateTime<Utc>,
    pub market: String,
    /// `"buy"` or `"sell"`.
    pub side: String,
    pub quantity: f64,
    pub mid_price: f64,
    pub fill_price: f64,
    pub spread_bps: f64,
    pub slippage_bps: f64,
    pub slippage_eur: f64,
    pub fee_bps: f64,
    pub fee_eur: f64,
    pub notional_eur: f64,
    /// A sell's net result, this leg's fee deducted. A buy records zero: nothing has
    /// been realised until the position is closed.
    pub realised_pnl_eur: f64,
    pub reason: String,
}

/// One rule's weight move in one cycle, and what earned it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightDelta {
    pub strategy: String,
    pub before: f64,
    pub after: f64,
    pub shadow_return_bps: f64,
    pub reason: String,
}

/// One level the operator can watch, with the distance to it in plain numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriggerWatch {
    pub name: String,
    /// `"entry"`, `"exit"` or `"risk"`.
    pub kind: String,
    pub condition: String,
    pub current_value: f64,
    pub threshold_value: f64,
    /// The signed percentage the current value has to move to reach the threshold:
    /// positive means the threshold is above it.
    pub distance_pct: f64,
    pub met: bool,
}

/// One rule's reading of one market this cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyVote {
    pub strategy: String,
    pub name: String,
    /// `"enter"`, `"hold"` or `"stay out"`.
    pub signal: String,
    /// The capital fraction the rule asked for on this bar.
    pub target_fraction: f64,
    /// The evolved sleeve share, before exploration.
    pub weight: f64,
    /// The explored share actually used this cycle.
    pub effective_weight: f64,
    /// Whether the rule's folded stance over these bars is long: the conviction the sleeve
    /// counts, whether or not a new bar was evolved this cycle.
    pub shadow_in_position: bool,
    pub shadow_return_bps: f64,
    pub ewma_return: f64,
    pub ewma_vol: f64,
    pub shadow_cum_return: f64,
    pub updates: u64,
    /// Whether this cycle's bar moved the weight at all.
    pub evolved: bool,
    /// The rule's own frictionless round trip on these bars, in basis points.
    pub gross_edge_bps: Option<f64>,
    pub edge_verdict: Option<String>,
}

/// One headline the engine kept from the wire, trimmed to what the thinking record needs.
///
/// It carries only the fields the paper engine reads back — the title, where it ran, how the
/// lexicon scored it and which high-impact terms it hit — so a state file stays small and a
/// headline that changes shape in `signals_ext` cannot break an older state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadlineDigest {
    pub title: String,
    pub source: String,
    pub score: f64,
    #[serde(default)]
    pub risk_hits: Vec<String>,
}

/// One market's complete reading: what was seen, what was judged, what was done.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketThought {
    pub market: String,
    pub symbol: String,
    pub bars: usize,
    pub last_bar_ts: Option<DateTime<Utc>>,
    pub last_close: Option<f64>,
    pub mid_price: f64,
    pub spread_bps: f64,
    /// What one round trip really costs on this book, in basis points.
    pub live_round_trip_bps: f64,
    pub book_answered: bool,
    pub sentiment_value: Option<f64>,
    pub sentiment_class: Option<String>,
    pub funding_rate_bps: f64,
    pub news_score: f64,
    pub event_risk: String,
    pub factor_size_mult: f64,
    pub factor_notes: Vec<String>,
    pub contrarian_note: Option<String>,
    /// The wire headlines that drove the score, top [`MAX_THOUGHT_HEADLINES`] by relevance.
    #[serde(default)]
    pub top_headlines: Vec<HeadlineDigest>,
    /// `(bid_size - ask_size) / (bid_size + ask_size)`: positive is bid-heavy.
    #[serde(default)]
    pub book_imbalance: Option<f64>,
    #[serde(default)]
    pub change_24h_pct: Option<f64>,
    #[serde(default)]
    pub volume_24h_quote: Option<f64>,
    /// The perp's premium to its spot index, in basis points.
    #[serde(default)]
    pub basis_bps: Option<f64>,
    /// Today's fear-and-greed minus the oldest of the seven, in index points.
    #[serde(default)]
    pub sentiment_delta_7d: Option<f64>,
    /// The composite directional reading in `-1.0..=1.0`.
    #[serde(default)]
    pub external_score: f64,
    /// Share of the four external feeds that answered, in `0.0..=1.0`.
    #[serde(default)]
    pub external_confidence: f64,
    /// The regime the scenario engine recommends: `neutral`, `vol_spike` or `news_shock`.
    #[serde(default)]
    pub recommended_regime: String,
    pub fee_gate: String,
    /// The sleeve's weighted gross round-trip edge, in basis points.
    pub weighted_gross_edge_bps: f64,
    pub long_weight: f64,
    pub equity_eur: f64,
    pub cash_eur: f64,
    pub max_market_share: f64,
    /// What the sleeve wants to hold, in euros.
    pub gross_target_eur: f64,
    /// What the engine will actually aim for once the fee gate has had its say.
    pub target_notional_eur: f64,
    pub current_notional_eur: f64,
    /// `"buy"`, `"sell"` or `"hold"`.
    pub action: String,
    pub action_reason: String,
    pub trade: Option<PaperTrade>,
    pub triggers: Vec<TriggerWatch>,
    pub votes: Vec<StrategyVote>,
    pub weight_deltas: Vec<WeightDelta>,
    pub effective_weights: BTreeMap<String, f64>,
    pub position: Option<PaperPosition>,
    /// Ingest and feed degradations, in the engine's own words.
    pub notes: Vec<String>,
}

/// One cycle's complete thinking and trigger snapshot: one line of the JSONL log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThoughtEntry {
    pub cycle: u64,
    pub at: DateTime<Utc>,
    /// Always true. The engine has no order path to lie about.
    pub paper_only: bool,
    pub equity_eur: f64,
    pub cash_eur: f64,
    pub total_realised_pnl_eur: f64,
    /// The plain-English narrative, market by market.
    pub thinking: Vec<String>,
    pub markets: Vec<MarketThought>,
}

/// The whole engine's memory: the bankroll, the positions, the weights and the last
/// thing it thought.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaperAutoState {
    pub version: u32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub cycles: u64,
    pub paper_only: bool,
    pub initial_capital_eur: f64,
    pub cash_eur: f64,
    pub fee_bps: f64,
    pub slippage_bps: f64,
    pub exploration_temp: f64,
    pub peak_equity_eur: f64,
    pub max_drawdown_pct: f64,
    pub total_fees_eur: f64,
    pub total_slippage_eur: f64,
    pub total_realised_pnl_eur: f64,
    pub trades_count: u64,
    pub positions: BTreeMap<String, PaperPosition>,
    pub strategy_weights: BTreeMap<String, StrategyEvolution>,
    /// The last [`MAX_RECENT_TRADES`] fills, oldest first.
    pub recent_trades: Vec<PaperTrade>,
    pub last_thought: Option<ThoughtEntry>,
}

impl PaperAutoState {
    /// A fresh bankroll, every rule at an even share of the sleeve and no shadow book.
    pub fn fresh(
        capital_eur: f64,
        fee_bps: f64,
        slippage_bps: f64,
        exploration_temp: f64,
        now: DateTime<Utc>,
    ) -> Self {
        let even = 1.0 / DEFAULT_PAPER_STRATEGIES.len() as f64;
        Self {
            version: STATE_VERSION,
            created_at: now,
            updated_at: now,
            cycles: 0,
            paper_only: true,
            initial_capital_eur: capital_eur,
            cash_eur: capital_eur,
            fee_bps,
            slippage_bps,
            exploration_temp,
            peak_equity_eur: capital_eur,
            max_drawdown_pct: 0.0,
            total_fees_eur: 0.0,
            total_slippage_eur: 0.0,
            total_realised_pnl_eur: 0.0,
            trades_count: 0,
            positions: BTreeMap::new(),
            strategy_weights: DEFAULT_PAPER_STRATEGIES
                .iter()
                .map(|id| (id.to_string(), StrategyEvolution::fresh(even)))
                .collect(),
            recent_trades: Vec::new(),
            last_thought: None,
        }
    }

    /// Cash plus everything held, marked at the last price each position was read at.
    pub fn equity_eur(&self) -> f64 {
        let held: f64 = self
            .positions
            .values()
            .map(|position| position.quantity * position.last_price_eur)
            .sum();
        self.cash_eur + held
    }

    /// What one market is worth right now, in euros.
    pub fn notional_eur(&self, market: &str) -> f64 {
        self.positions
            .get(market)
            .map(|position| position.quantity * position.last_price_eur)
            .unwrap_or(0.0)
    }
}

/// What one market offered the cycle: archived bars, the live context, and anything
/// that degraded on the way here.
#[derive(Debug, Clone)]
pub struct MarketEvidence {
    pub market: String,
    /// The MyBook key the bars are read from, e.g. `BTCEUR_4H`.
    pub symbol: String,
    pub bars: Vec<Bar>,
    /// `None` when the venue could not quote the market at all.
    pub context: Option<ExternalContext>,
    pub notes: Vec<String>,
}

impl MarketEvidence {
    #[cfg(test)]
    pub fn new(market: impl Into<String>, symbol: impl Into<String>, bars: Vec<Bar>) -> Self {
        Self {
            market: market.into(),
            symbol: symbol.into(),
            bars,
            context: None,
            notes: Vec::new(),
        }
    }

    /// The newest archived close, when there is one a price can be read from.
    pub fn last_close(&self) -> Option<f64> {
        self.bars
            .last()
            .map(|bar| bar.close)
            .filter(|value| value.is_finite() && *value > 0.0)
    }
}

/// One cycle's outcome: the thought that was written, the fills it produced and the
/// equity it ended on.
#[derive(Debug, Clone)]
pub struct CycleReport {
    pub cycle: u64,
    pub thought: ThoughtEntry,
    #[allow(dead_code)]
    pub trades: Vec<PaperTrade>,
    #[allow(dead_code)]
    pub equity_eur: f64,
}

// ---------------------------------------------------------------------------
// The book
// ---------------------------------------------------------------------------

/// What the venue's book said, with the fallbacks applied when it did not.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quote {
    pub mid: f64,
    pub bid: f64,
    pub ask: f64,
    pub spread_bps: f64,
    /// True when the book did not answer and the last archived close stands in for it.
    pub stale: bool,
}

/// Read the book, falling back to the last close and a two-basis-point spread when a
/// side did not answer. The fallbacks are the same ones a paper fill would have to
/// live with, so a degraded feed degrades the price and not the accounting.
pub fn quote(context: Option<&ExternalContext>, last_close: f64) -> Quote {
    let venue = context.map(|context| &context.venue);
    let finite_positive =
        |value: Option<f64>| value.filter(|value| value.is_finite() && *value > 0.0);
    let safe_close = if last_close.is_finite() && last_close > 0.0 {
        last_close
    } else {
        0.0
    };
    let mid = finite_positive(venue.and_then(|venue| venue.mid)).unwrap_or(safe_close);
    let spread_bps = venue
        .and_then(|venue| venue.spread_bps)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .map(|value| value.clamp(0.0, MAX_SPREAD_BPS))
        .unwrap_or(FALLBACK_SPREAD_BPS);
    let half = spread_bps / 20_000.0;
    let derived_ask = mid * (1.0 + half);
    let derived_bid = mid * (1.0 - half);
    let raw_ask = finite_positive(venue.and_then(|venue| venue.ask));
    let raw_bid = finite_positive(venue.and_then(|venue| venue.bid));
    // Trust-boundary check: accept live bid/ask only when positive, non-inverted,
    // and consistent with mid; otherwise fall back to mid +/- clamped half-spread.
    let (bid, ask) = match (raw_bid, raw_ask) {
        (Some(b), Some(a)) if b <= a && mid > 0.0 && b <= mid * 1.5 && a >= mid * 0.5 => (b, a),
        _ => (derived_bid, derived_ask),
    };
    Quote {
        mid,
        bid,
        ask,
        spread_bps,
        stale: venue.is_none_or(|venue| !venue.status.answered()) || mid <= 0.0,
    }
}

impl Quote {
    /// True iff all prices and spread are finite and strictly positive (non-inverted).
    pub fn is_valid(&self) -> bool {
        self.mid.is_finite()
            && self.mid > 0.0
            && self.bid.is_finite()
            && self.bid > 0.0
            && self.ask.is_finite()
            && self.ask > 0.0
            && self.bid <= self.ask
            && self.spread_bps.is_finite()
            && self.spread_bps >= 0.0
    }

    /// What one round trip costs on this book, in basis points: both fees, both
    /// slippage allowances and the spread crossed once.
    pub fn round_trip_bps(&self, fee_bps: f64, slippage_bps: f64) -> f64 {
        2.0 * (fee_bps + slippage_bps) + self.spread_bps
    }

    /// The price a buy fills at: the offer, pushed further against the trade.
    pub fn buy_fill(&self, slippage_bps: f64) -> f64 {
        self.ask * (1.0 + slippage_bps / 10_000.0)
    }

    /// The price a sell fills at: the bid, pushed further against the trade.
    pub fn sell_fill(&self, slippage_bps: f64) -> f64 {
        self.bid * (1.0 - slippage_bps / 10_000.0)
    }
}

// ---------------------------------------------------------------------------
// Sizing: the factor adjustment and the fee gate
// ---------------------------------------------------------------------------

/// How the outside world scaled the size, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorAdjustment {
    pub multiplier: f64,
    pub notes: Vec<String>,
    /// Set when the sentiment is so fearful that only a confirmed rule may sell.
    pub contrarian_note: Option<String>,
}

impl FactorAdjustment {
    fn plain() -> Self {
        Self {
            multiplier: 1.0,
            notes: Vec::new(),
            contrarian_note: None,
        }
    }
}

/// Scale the size by what the wire said. Every reading is optional: a feed that did
/// not answer leaves its term out rather than guessing at it.
///
/// This is the original one-way throttle (it never grows the size past `1.0`). The live
/// engine now sizes through [`factor_adjustment_full`], which reads the whole context and
/// scales both ways; this signature is kept for its callers and its tests.
#[allow(dead_code)]
pub fn factor_adjustment(
    event_risk: EventRisk,
    sentiment_value: Option<f64>,
    funding_rate_bps: f64,
    news_score: f64,
) -> FactorAdjustment {
    let mut out = FactorAdjustment::plain();
    match event_risk {
        EventRisk::High => {
            out.multiplier *= 0.50;
            out.notes
                .push("high event risk on the wire halves the size".to_string());
        }
        EventRisk::Elevated => {
            out.multiplier *= 0.75;
            out.notes.push(
                "elevated event risk on the wire trims the size to three quarters".to_string(),
            );
        }
        EventRisk::Low => {}
    }
    if let Some(value) = sentiment_value.filter(|value| value.is_finite()) {
        if value >= EXTREME_GREED {
            out.multiplier *= 0.75;
            out.notes.push(format!(
                "fear and greed at {value:.0} is extreme greed, so the size is trimmed"
            ));
        }
        if value <= EXTREME_FEAR {
            out.contrarian_note = Some(format!(
                "fear and greed at {value:.0} is extreme fear: capitulation is extreme, so only \
                 a confirmed rule exit sells and noise does not"
            ));
        }
    }
    if funding_rate_bps.is_finite() && funding_rate_bps > CROWDED_FUNDING_BPS {
        out.multiplier *= 0.80;
        out.notes.push(format!(
            "perp funding is +{funding_rate_bps:.1} bps, which is crowded long: the size is trimmed"
        ));
    }
    if news_score.is_finite() && news_score <= BEARISH_NEWS_SCORE {
        out.multiplier *= 0.80;
        out.notes.push(format!(
            "headlines score {news_score:+.2}, which is bearish: the size is trimmed"
        ));
    }
    out.multiplier = out.multiplier.clamp(MIN_FACTOR_MULTIPLIER, 1.0);
    out
}

/// Every external reading the symmetric factor sizing needs, gathered from a live context.
///
/// Only the four fields the legacy throttle knew about (`event_risk`, `sentiment_value`,
/// `funding_rate_bps`, `news_score`) have an eager value; the rest arrive as `Option`s so a
/// feed that did not answer leaves its term out of the sizing rather than guessing at it.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorInputs {
    pub event_risk: EventRisk,
    pub sentiment_value: Option<f64>,
    pub funding_rate_bps: f64,
    pub news_score: f64,
    pub basis_bps: Option<f64>,
    pub book_imbalance: Option<f64>,
    pub change_24h_pct: Option<f64>,
    pub recommended_regime: Option<&'static str>,
}

impl Default for FactorInputs {
    fn default() -> Self {
        Self {
            event_risk: EventRisk::Low,
            sentiment_value: None,
            funding_rate_bps: 0.0,
            news_score: 0.0,
            basis_bps: None,
            book_imbalance: None,
            change_24h_pct: None,
            recommended_regime: None,
        }
    }
}

/// Scale the size symmetrically from every external reading, inside a strict band.
///
/// Downside, crowding and shock readings trim; a fearful, squeeze or confirmatory wire grows
/// the size, but a tailwind is only ever taken when the event risk is [`EventRisk::Low`] —
/// fear is not a reason to lean into a market the wire says is about to move on an event.
/// Every reading is finite-guarded and an absent one is skipped, so a feed that did not answer
/// leaves its term out. The multiplier is finally clamped to
/// `[MIN_FACTOR_MULTIPLIER, MAX_FACTOR_MULTIPLIER]`: whatever the whole wire says, it can move
/// the size at most a quarter down or a quarter up.
pub fn factor_adjustment_full(inputs: &FactorInputs) -> FactorAdjustment {
    let mut out = FactorAdjustment::plain();
    let low_risk = inputs.event_risk == EventRisk::Low;

    // -- downside, crowding and shock throttles --------------------------------
    match inputs.event_risk {
        EventRisk::High => {
            out.multiplier *= 0.50;
            out.notes
                .push("high event risk on the wire halves the size".to_string());
        }
        EventRisk::Elevated => {
            out.multiplier *= 0.75;
            out.notes.push(
                "elevated event risk on the wire trims the size to three quarters".to_string(),
            );
        }
        EventRisk::Low => {}
    }
    if let Some(value) = inputs.sentiment_value.filter(|value| value.is_finite()) {
        if value >= EXTREME_GREED {
            out.multiplier *= 0.75;
            out.notes.push(format!(
                "fear and greed at {value:.0} is extreme greed, so the size is trimmed"
            ));
        }
    }
    if inputs.funding_rate_bps.is_finite() && inputs.funding_rate_bps > CROWDED_FUNDING_BPS {
        out.multiplier *= 0.80;
        out.notes.push(format!(
            "perp funding is +{:.1} bps, which is crowded long: the size is trimmed",
            inputs.funding_rate_bps
        ));
    }
    if let Some(basis) = inputs.basis_bps.filter(|value| value.is_finite()) {
        if basis >= CROWDED_BASIS_BPS {
            out.multiplier *= 0.85;
            out.notes.push(format!(
                "the perp trades {basis:+.1} bps over its index, which is contango crowding: the \
                 size is trimmed"
            ));
        }
    }
    if inputs.news_score.is_finite() && inputs.news_score <= BEARISH_NEWS_SCORE {
        out.multiplier *= 0.80;
        out.notes.push(format!(
            "headlines score {:+.2}, which is bearish: the size is trimmed",
            inputs.news_score
        ));
    }
    if let Some(imbalance) = inputs.book_imbalance.filter(|value| value.is_finite()) {
        if imbalance <= -BOOK_IMBALANCE_THRESHOLD {
            out.multiplier *= 0.90;
            out.notes.push(format!(
                "the book is ask-heavy at {imbalance:+.2}, an imbalance wall: the size is trimmed"
            ));
        }
    }
    // A volatility-spike regime and an already-extended day are the same warning twice, so the
    // penalty is applied once however many of the two fire.
    let regime_spike = inputs.recommended_regime == Some("vol_spike");
    let extended = inputs
        .change_24h_pct
        .filter(|value| value.is_finite())
        .is_some_and(|value| value.abs() >= EXTENDED_MOVE_24H_PCT);
    if regime_spike || extended {
        out.multiplier *= 0.85;
        if regime_spike && extended {
            out.notes.push(
                "the wire reads a volatility spike and the day has already moved: the size is \
                 trimmed"
                    .to_string(),
            );
        } else if regime_spike {
            out.notes.push(
                "the wire recommends a volatility-spike regime, so the size is trimmed".to_string(),
            );
        } else {
            out.notes.push(format!(
                "the day has already moved {:+.2}%, which is extended: the size is trimmed",
                inputs.change_24h_pct.unwrap_or(0.0)
            ));
        }
    }

    // -- bounded contrarian / confirmation tailwinds (low event risk only) -----
    if let Some(value) = inputs.sentiment_value.filter(|value| value.is_finite()) {
        if value <= EXTREME_FEAR {
            out.contrarian_note = Some(format!(
                "fear and greed at {value:.0} is extreme fear: capitulation is extreme, so only \
                 a confirmed rule exit sells and noise does not"
            ));
            if low_risk
                && inputs.news_score.is_finite()
                && inputs.news_score > CONTRARIAN_NEWS_FLOOR
            {
                out.multiplier *= 1.10;
                out.notes.push(format!(
                    "fear and greed at {value:.0} with a clean wire is a contrarian tailwind, so \
                     the size grows"
                ));
            }
        }
    }
    if low_risk
        && inputs.funding_rate_bps.is_finite()
        && inputs.funding_rate_bps <= SQUEEZE_FUNDING_BPS
    {
        out.multiplier *= 1.10;
        out.notes.push(format!(
            "perp funding is {:+.1} bps, so shorts are paying longs: a squeeze tailwind, the size \
             grows",
            inputs.funding_rate_bps
        ));
    }
    if low_risk && inputs.news_score.is_finite() && inputs.news_score >= BULLISH_NEWS_SCORE {
        out.multiplier *= 1.10;
        out.notes.push(format!(
            "headlines score {:+.2}, which is bullish: a confirming wire grows the size",
            inputs.news_score
        ));
    }
    if let Some(imbalance) = inputs.book_imbalance.filter(|value| value.is_finite()) {
        if low_risk && imbalance >= BOOK_IMBALANCE_THRESHOLD {
            out.multiplier *= 1.05;
            out.notes.push(format!(
                "the book is bid-heavy at {imbalance:+.2}, which supports the size, so it grows"
            ));
        }
    }

    out.multiplier = out
        .multiplier
        .clamp(MIN_FACTOR_MULTIPLIER, MAX_FACTOR_MULTIPLIER);
    out
}

/// Trim a headline title to at most [`MAX_HEADLINE_TITLE_CHARS`] characters, cutting cleanly
/// on a UTF-8 char boundary and marking the cut with an ellipsis.
fn truncate_title(text: &str) -> String {
    if text.chars().count() <= MAX_HEADLINE_TITLE_CHARS {
        return text.to_string();
    }
    // Keep three characters for the trailing "...", then slice at the char boundary.
    let cut = text
        .char_indices()
        .nth(MAX_HEADLINE_TITLE_CHARS - 3)
        .map(|(byte, _)| byte)
        .unwrap_or(text.len());
    format!("{}...", &text[..cut])
}

/// The top [`MAX_THOUGHT_HEADLINES`] wire headlines, digested for the thinking record.
fn extract_headlines(context: Option<&ExternalContext>) -> Vec<HeadlineDigest> {
    let Some(context) = context else {
        return Vec::new();
    };
    context
        .news
        .headlines
        .iter()
        .take(MAX_THOUGHT_HEADLINES)
        .map(|headline| HeadlineDigest {
            title: truncate_title(&headline.title),
            source: headline.source.clone(),
            score: headline.score,
            risk_hits: headline.risk_hits.clone(),
        })
        .collect()
}

/// The factor adjustment read off a live context, or left unscaled when none answered.
pub fn factor_from_context(context: Option<&ExternalContext>) -> FactorAdjustment {
    let Some(context) = context else {
        let mut out = FactorAdjustment::plain();
        out.notes
            .push("no live context answered, so sizing is left unscaled".to_string());
        return out;
    };
    factor_adjustment_full(&FactorInputs {
        event_risk: context.news.event_risk,
        sentiment_value: context.sentiment.value,
        funding_rate_bps: context.funding.funding_rate_bps,
        news_score: context.news.news_score,
        basis_bps: context.funding.basis_bps,
        book_imbalance: context.venue.book_imbalance,
        change_24h_pct: context.venue.change_24h_pct,
        recommended_regime: Some(context.recommended_regime),
    })
}

/// Whether the sleeve's historical edge clears what a live round trip really costs.
pub fn fee_gate(expected_edge_rt_bps: f64, live_round_trip_bps: f64) -> &'static str {
    if expected_edge_rt_bps > FEE_HURDLE_CLEAR_MARGIN * live_round_trip_bps {
        "clear"
    } else if expected_edge_rt_bps > live_round_trip_bps {
        "tight"
    } else {
        "blocked"
    }
}

/// What the engine wants to hold, and why, before any fill is imagined.
#[derive(Debug, Clone, PartialEq)]
pub struct ExposurePlan {
    pub long_weight: f64,
    pub factor: f64,
    pub fee_gate: &'static str,
    pub max_market_share: f64,
    pub equity_eur: f64,
    /// What the conviction, the factor and the sleeve's share ask for.
    pub gross_target_eur: f64,
    /// What the fee gate and the standingaside rule allow.
    pub target_eur: f64,
    pub reason: String,
}

/// Size one market.
///
/// A blocked fee gate freezes exposure where it stands rather than liquidating it: it
/// refuses to add, and refusing to add is not the same as a rule asking to be out.
/// Only a conviction below [`MIN_LONG_WEIGHT`] — the rules themselves saying flat —
/// takes the target to zero.
pub fn plan_exposure(
    long_weight: f64,
    factor: f64,
    fee_gate: &'static str,
    equity_eur: f64,
    market_count: usize,
    current_notional_eur: f64,
) -> ExposurePlan {
    let share = (1.0 / market_count.max(1) as f64).min(MAX_MARKET_SHARE);
    // A market's ceiling is its share of the equity, whatever the factor: even at full
    // conviction and the largest allowed multiplier one market never holds more than
    // MAX_MARKET_SHARE of the book.
    let market_ceiling_eur = equity_eur * share;
    let gross_target_eur = if long_weight.is_finite() && equity_eur.is_finite() {
        (equity_eur * share * long_weight.max(0.0) * factor.max(0.0))
            .min(market_ceiling_eur)
            .max(0.0)
    } else {
        0.0
    };
    let (target_eur, reason) = if long_weight < MIN_LONG_WEIGHT {
        (
            0.0,
            format!(
                "the rules want in with only {long_weight:.3} of conviction, below the {MIN_LONG_WEIGHT} floor, so the engine stands aside"
            ),
        )
    } else if fee_gate == "blocked" {
        (
            current_notional_eur.max(0.0),
            "the fee hurdle is blocked: one round trip costs more than the sleeve's edge, so \
             exposure is frozen where it stands and nothing new is bought"
                .to_string(),
        )
    } else {
        (
            gross_target_eur,
            format!(
                "the sleeve wants {long_weight:.3} of long conviction at {factor:.2}x sizing on \
                 a {share:.2} share of {equity_eur:.2} EUR, which is {gross_target_eur:.2} EUR"
            ),
        )
    };
    ExposurePlan {
        long_weight,
        factor,
        fee_gate,
        max_market_share: share,
        equity_eur,
        gross_target_eur,
        target_eur,
        reason,
    }
}

// ---------------------------------------------------------------------------
// Weight evolution
// ---------------------------------------------------------------------------

/// Project the sleeve onto the simplex inside the weight band: clamp, divide, repeat.
///
/// Clamping alone breaks the sum and dividing alone breaks the band, so the two are
/// alternated until nothing is out of band and the total is one. With six rules the
/// band is `[0.05, 0.45]` and the total is bounded away from zero, so this converges
/// quickly and always has a solution.
pub fn clamp_and_renormalise(weights: &mut BTreeMap<String, f64>) {
    if weights.is_empty() {
        return;
    }
    for _ in 0..PROJECTION_ROUNDS {
        let mut out_of_band = false;
        for value in weights.values_mut() {
            let bounded = value.clamp(MIN_STRATEGY_WEIGHT, MAX_STRATEGY_WEIGHT);
            if bounded != *value {
                out_of_band = true;
            }
            *value = bounded;
        }
        let total: f64 = weights.values().sum();
        if !out_of_band && (total - 1.0).abs() <= 1e-12 {
            return;
        }
        if total > 0.0 && total.is_finite() {
            for value in weights.values_mut() {
                *value /= total;
            }
        } else {
            let even = 1.0 / weights.len() as f64;
            for value in weights.values_mut() {
                *value = even;
            }
            return;
        }
    }
}

/// The share of the sleeve each cycle actually trades with: the evolved weight pushed
/// by a seeded normal draw scaled by the exploration temperature.
///
/// At `0.0` this is the evolved weight exactly; at `1.0` the sleeve may reconsider
/// almost anything. The result is projected back onto the band and the simplex, so the
/// explored share is still a weight the engine can trust.
pub fn explore(weights: &BTreeMap<String, f64>, temp: f64, rng: &mut Rng) -> BTreeMap<String, f64> {
    if !temp.is_finite() || temp <= 0.0 {
        return weights.clone();
    }
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for (id, weight) in weights {
        let drawn = weight * (temp * rng.next_normal()).exp();
        out.insert(id.clone(), drawn);
    }
    clamp_and_renormalise(&mut out);
    out
}

/// One rule's shadow reading of the bar that just closed.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowReading {
    /// The net-of-cost return the rule earned over the bar, in basis points.
    pub shadow_return_bps: f64,
    /// The return divided by its own volatility, clamped: what the weight update uses.
    pub risk_adjusted: f64,
    pub was_long: bool,
    pub now_long: bool,
    pub flipped: bool,
    /// The rule's share before and after the multiplicative update, still raw: the
    /// caller projects the whole sleeve back onto the band and the simplex.
    pub weight_before: f64,
    pub weight_after: f64,
}

/// The friction one stance flip costs, in basis points: a leg's fee, a leg's slippage
/// allowance and half the spread. A round trip is two flips, so it costs twice this.
pub fn flip_cost_bps(fee_bps: f64, slippage_bps: f64, spread_bps: f64) -> f64 {
    fee_bps + slippage_bps + spread_bps / 2.0
}

/// Fold a rule's causal signal history the exact way `registry::backtest` does:
/// `Enter` => long, `Exit` => flat, `Hold` => keep prior stance.
///
/// A `Hold` carries no intent of its own, so the newest stance alone never says whether
/// the rule was long: only the fold of the whole history does.
pub fn rule_in_position(signals: &[Signal]) -> bool {
    let mut long = false;
    for &sig in signals {
        match sig {
            Signal::Enter => long = true,
            Signal::Exit => long = false,
            Signal::Hold => {}
        }
    }
    long
}

/// Read the bars that just closed into one rule's shadow book and move its weight.
///
/// Nothing is counted twice: a rule whose `shadow_last_bar_ts` for this market is
/// already at or past the newest bar's timestamp returns `None`, so a fifteen-minute
/// poll of a four-hour archive evolves the sleeve once per candle and not once per
/// poll. The bar's return is earned only while the rule was virtually long, and a
/// stance flip pays its leg's friction.
///
/// `signals` is the rule's whole causal history over `bars`, the same length or shorter,
/// folded by [`rule_in_position`]: a rule that entered an earlier bar and is merely
/// holding is long, and one that exited and is holding is flat.
pub fn evolve_shadow_with_signals(
    state: &mut PaperAutoState,
    id: &str,
    market: &str,
    bars: &[Bar],
    signals: &[Signal],
    cost_bps: f64,
) -> Option<ShadowReading> {
    if bars.len() < 2 {
        return None;
    }
    let last = bars.last()?;
    let prior = &bars[bars.len() - 2];
    if !last.close.is_finite() || !prior.close.is_finite() || prior.close <= 0.0 {
        return None;
    }
    let evolution = state
        .strategy_weights
        .entry(id.to_string())
        .or_insert_with(|| StrategyEvolution::fresh(1.0 / DEFAULT_PAPER_STRATEGIES.len() as f64));
    if let Some(seen) = evolution.shadow_last_bar_ts.get(market) {
        if *seen >= last.timestamp {
            return None;
        }
    }

    let now_long = rule_in_position(signals);
    // The stance the rule was in entering the closed bar: the book's own once this market
    // has been read before, otherwise the fold of every signal but the newest, which keeps
    // the reading causal. Deriving it from the history is also what lets a book that
    // recorded a stance wrong heal on the next closed bar instead of staying wrong.
    let was_long = if evolution.shadow_last_bar_ts.contains_key(market) {
        evolution
            .shadow_in_position
            .get(market)
            .copied()
            .unwrap_or(false)
    } else {
        rule_in_position(&signals[..signals.len().saturating_sub(1)])
    };
    let flipped = was_long != now_long;
    let gross = if was_long {
        (last.close - prior.close) / prior.close
    } else {
        0.0
    };
    let net = if flipped {
        gross - cost_bps / 10_000.0
    } else {
        gross
    };
    if !net.is_finite() {
        return None;
    }

    evolution.ewma_return = EWMA_DECAY * evolution.ewma_return + (1.0 - EWMA_DECAY) * net;
    let deviation = net - evolution.ewma_return;
    let variance = EWMA_DECAY * evolution.ewma_vol * evolution.ewma_vol
        + (1.0 - EWMA_DECAY) * deviation * deviation;
    evolution.ewma_vol = if variance.is_finite() && variance > 0.0 {
        variance.sqrt()
    } else {
        0.0
    };
    evolution.shadow_cum_return += net;
    evolution
        .shadow_in_position
        .insert(market.to_string(), now_long);
    evolution
        .shadow_last_close
        .insert(market.to_string(), last.close);
    evolution
        .shadow_last_bar_ts
        .insert(market.to_string(), last.timestamp);
    evolution.updates += 1;

    let risk_adjusted =
        (net / evolution.ewma_vol.max(VOL_FLOOR)).clamp(-MAX_RISK_ADJUSTED, MAX_RISK_ADJUSTED);
    let weight_before = evolution.weight;
    evolution.weight = weight_before * (HEDGE_ETA * risk_adjusted).exp();
    Some(ShadowReading {
        shadow_return_bps: net * 10_000.0,
        risk_adjusted,
        was_long,
        now_long,
        flipped,
        weight_before,
        weight_after: evolution.weight,
    })
}

// ---------------------------------------------------------------------------
// Triggers
// ---------------------------------------------------------------------------

/// Bars per day, read from the bar timestamps the way the quant module reads it.
fn bars_per_day(bars: &[Bar]) -> f64 {
    let prefix = &bars[..bars.len().min(CADENCE_PREFIX_BARS)];
    let periods = periods_per_year_of(prefix);
    if !periods.is_finite() || periods <= 0.0 {
        return 1.0;
    }
    (periods / CALENDAR_DAYS_PER_YEAR).clamp(1.0, MAX_BARS_PER_DAY)
}

/// A rule's day length expressed in bars at this feed's own cadence.
fn scaled_window(days: f64, bpd: f64, floor: usize) -> usize {
    (days * bpd).round().max(floor as f64).max(1.0) as usize
}

fn window_max(values: &[f64]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for value in values {
        if value.is_finite() {
            best = Some(best.map_or(*value, |held: f64| held.max(*value)));
        }
    }
    best
}

/// The signed percentage the current value has to move to reach the threshold.
fn distance_pct(current: f64, threshold: f64) -> f64 {
    if current.is_finite() && current != 0.0 {
        (threshold - current) / current * 100.0
    } else {
        0.0
    }
}

/// The exact levels the next paper trade will turn on, read off the same causal
/// indicators the rules use: the five-day breakout high, the thirty-day macro average,
/// the daily ATR against the cost hurdle, and — while a position is held — the
/// Chandelier trail the convex breakout rule stops on.
pub fn trigger_watch(item: &MarketEvidence, position: Option<&PaperPosition>) -> Vec<TriggerWatch> {
    let bars = &item.bars;
    let Some(close) = item.last_close() else {
        return Vec::new();
    };
    let bpd = bars_per_day(bars);
    let w_break = scaled_window(BREAKOUT_DAYS, bpd, 4);
    let w_macro = scaled_window(MACRO_DAYS, bpd, 20);
    let w_atr = scaled_window(ATR_DAYS, bpd, 14);
    let prices = closes(bars);
    let macro_line = ema(&prices, w_macro)
        .last()
        .copied()
        .flatten()
        .filter(|value| value.is_finite() && *value > 0.0);
    let daily_atr = atr(bars, w_atr)
        .last()
        .copied()
        .flatten()
        .map(|range| range * bpd.sqrt())
        .filter(|value| value.is_finite() && *value > 0.0);
    let prev_high = if bars.len() > w_break {
        window_max(&highs(bars)[bars.len() - 1 - w_break..bars.len() - 1])
    } else {
        None
    };

    let mut out = Vec::new();
    if let Some(top) = prev_high.filter(|value| value.is_finite() && *value > 0.0) {
        out.push(TriggerWatch {
            name: format!("{} breakout level", item.market),
            kind: "entry".to_string(),
            condition: format!(
                "the close clears the highest high of the last {BREAKOUT_DAYS} days \
                 ({w_break} bars at this cadence)"
            ),
            current_value: close,
            threshold_value: top,
            distance_pct: distance_pct(close, top),
            met: close >= top,
        });
    }
    if let Some(line) = macro_line {
        out.push(TriggerWatch {
            name: format!("{} macro trend", item.market),
            kind: "risk".to_string(),
            condition: format!(
                "the close holds above the {MACRO_DAYS}-day average price the rules filter on"
            ),
            current_value: close,
            threshold_value: line,
            distance_pct: distance_pct(close, line),
            met: close >= line,
        });
    }
    if let Some(range) = daily_atr {
        let atr_pct = range / close * 100.0;
        out.push(TriggerWatch {
            name: format!("{} volatility hurdle", item.market),
            kind: "risk".to_string(),
            condition: format!(
                "the {ATR_DAYS}-day range, scaled to a day, clears {MIN_DAILY_ATR_PCT:.2}% of \
                 the price, which is what Bitvavo's round trip needs"
            ),
            current_value: atr_pct,
            threshold_value: MIN_DAILY_ATR_PCT,
            distance_pct: distance_pct(atr_pct, MIN_DAILY_ATR_PCT),
            met: atr_pct >= MIN_DAILY_ATR_PCT,
        });
        if let Some(held) = position {
            let peak = held.peak_price_eur.max(held.last_price_eur);
            let trail = peak - TRAIL_ATR_MULTIPLE * range;
            out.push(TriggerWatch {
                name: format!("{} trailing stop", item.market),
                kind: "exit".to_string(),
                condition: format!(
                    "the close falls through the Chandelier stop {TRAIL_ATR_MULTIPLE} ranges below \
                     the peak close of {} EUR",
                    peak
                ),
                current_value: close,
                threshold_value: trail,
                distance_pct: distance_pct(close, trail),
                met: close <= trail,
            });
        }
    }
    out
}

/// The unmet trigger closest to firing, which is what "stay patient" is quoted against.
pub fn closest_trigger(triggers: &[TriggerWatch]) -> Option<&TriggerWatch> {
    triggers
        .iter()
        .filter(|trigger| !trigger.met)
        .min_by(|left, right| left.distance_pct.abs().total_cmp(&right.distance_pct.abs()))
}

// ---------------------------------------------------------------------------
// Paper execution
// ---------------------------------------------------------------------------

/// One simulated fill against the live book, charged fees and slippage and never
/// spending more cash than the state holds.
///
/// The Carver no-trade band is what keeps the sleeve honest: a target that moved by
/// less than [`NO_TRADE_BAND`] of equity is not worth a fill, so the engine stays put
/// and says so. A full exit is the one exception — paper dust left in the book is
/// worse than the fee it costs to clear it.
pub fn apply_trade(
    state: &mut PaperAutoState,
    market: &str,
    quote: Quote,
    target_notional_eur: f64,
    now: DateTime<Utc>,
    reason: &str,
) -> Option<PaperTrade> {
    if !quote.is_valid() {
        return None;
    }
    let fee_rate = state.fee_bps / 10_000.0;
    let slip_bps = state.slippage_bps;
    if !fee_rate.is_finite()
        || !(0.0..1.0).contains(&fee_rate)
        || !slip_bps.is_finite()
        || !(0.0..MAX_SPREAD_BPS).contains(&slip_bps)
    {
        return None;
    }
    let target = if target_notional_eur.is_finite() {
        target_notional_eur.max(0.0)
    } else {
        0.0
    };
    let current_quantity = state
        .positions
        .get(market)
        .map(|position| position.quantity)
        .unwrap_or(0.0);
    let current_notional_eur = current_quantity * quote.mid;
    let equity_eur = state.equity_eur();
    let delta = target - current_notional_eur;
    let band_cleared = delta.abs() >= NO_TRADE_BAND * equity_eur;
    let full_exit = target <= 0.0 && current_quantity > DUST;
    if !(band_cleared || full_exit) {
        return None;
    }

    if delta > 0.0 {
        let fill = quote.buy_fill(slip_bps);
        if !fill.is_finite() || fill <= 0.0 {
            return None;
        }
        let mut quantity = delta / fill;
        // Zero leverage: the cash spent, fees included, never exceeds the bankroll.
        let affordable = state.cash_eur / (fill * (1.0 + fee_rate));
        if quantity > affordable {
            quantity = affordable;
        }
        let notional_eur = quantity * fill;
        if notional_eur < MIN_TRADE_NOTIONAL_EUR {
            return None;
        }
        let fee_eur = notional_eur * fee_rate;
        let slippage_eur = quantity * (fill - quote.mid).max(0.0);
        // The quantity was capped by the cash above, so a shortfall here is rounding
        // dust and never a real overspend.
        state.cash_eur = (state.cash_eur - notional_eur - fee_eur).max(0.0);
        state.total_fees_eur += fee_eur;
        state.total_slippage_eur += slippage_eur;
        state.trades_count += 1;

        let position = state
            .positions
            .entry(market.to_string())
            .or_insert_with(|| PaperPosition {
                market: market.to_string(),
                quantity: 0.0,
                avg_entry_eur: fill,
                last_price_eur: quote.mid,
                unrealised_pnl_eur: 0.0,
                opened_at: now,
                peak_price_eur: quote.mid,
            });
        let held_cost = position.avg_entry_eur * position.quantity;
        position.quantity += quantity;
        position.avg_entry_eur = (held_cost + notional_eur) / position.quantity;
        position.last_price_eur = quote.mid;
        position.peak_price_eur = position.peak_price_eur.max(quote.mid);
        position.unrealised_pnl_eur = (quote.mid - position.avg_entry_eur) * position.quantity;

        let trade = PaperTrade {
            timestamp: now,
            market: market.to_string(),
            side: "buy".to_string(),
            quantity,
            mid_price: quote.mid,
            fill_price: fill,
            spread_bps: quote.spread_bps,
            slippage_bps: slip_bps,
            slippage_eur,
            fee_bps: state.fee_bps,
            fee_eur,
            notional_eur,
            realised_pnl_eur: 0.0,
            reason: reason.to_string(),
        };
        record_trade(state, trade.clone());
        Some(trade)
    } else {
        if current_quantity <= DUST {
            return None;
        }
        let fill = quote.sell_fill(slip_bps);
        if !fill.is_finite() || fill <= 0.0 {
            return None;
        }
        let quantity = if full_exit {
            current_quantity
        } else {
            (-delta / fill).min(current_quantity)
        };
        if !quantity.is_finite() || quantity <= 0.0 {
            return None;
        }
        let notional_eur = quantity * fill;
        // A full exit clears the floor too: paper dust left in the book is worse than
        // the few cents it costs to close it.
        if !full_exit && notional_eur < MIN_TRADE_NOTIONAL_EUR {
            return None;
        }
        let fee_eur = notional_eur * fee_rate;
        let slippage_eur = quantity * (quote.mid - fill).max(0.0);
        let entry_eur = state
            .positions
            .get(market)
            .map(|position| position.avg_entry_eur)
            .unwrap_or(fill);
        // Gross price PnL on the closed quantity; fees from both legs are tracked
        // separately in `total_fees_eur` so the exact accounting identity holds:
        // equity - initial_capital == total_realised_pnl + total_unrealised_pnl - total_fees.
        let realised_pnl_eur = (fill - entry_eur) * quantity;

        state.cash_eur += (notional_eur - fee_eur).max(0.0);
        state.total_realised_pnl_eur += realised_pnl_eur;
        state.total_fees_eur += fee_eur;
        state.total_slippage_eur += slippage_eur;
        state.trades_count += 1;

        let closing = match state.positions.get_mut(market) {
            Some(position) => {
                position.quantity -= quantity;
                position.last_price_eur = quote.mid;
                position.unrealised_pnl_eur =
                    (quote.mid - position.avg_entry_eur) * position.quantity;
                position.quantity <= DUST
            }
            None => true,
        };
        if closing {
            state.positions.remove(market);
        }

        let trade = PaperTrade {
            timestamp: now,
            market: market.to_string(),
            side: "sell".to_string(),
            quantity,
            mid_price: quote.mid,
            fill_price: fill,
            spread_bps: quote.spread_bps,
            slippage_bps: slip_bps,
            slippage_eur,
            fee_bps: state.fee_bps,
            fee_eur,
            notional_eur,
            realised_pnl_eur,
            reason: reason.to_string(),
        };
        record_trade(state, trade.clone());
        Some(trade)
    }
}

// ---------------------------------------------------------------------------
// The cycle
// ---------------------------------------------------------------------------

/// Mark every held position at the newest archived close, so the equity the band is
/// measured against is the equity the engine would actually see.
fn mark_to_market(state: &mut PaperAutoState, evidence: &[MarketEvidence]) {
    for item in evidence {
        let Some(price) = item.last_close() else {
            continue;
        };
        if let Some(position) = state.positions.get_mut(&item.market) {
            position.last_price_eur = price;
            position.peak_price_eur = position.peak_price_eur.max(price);
            position.unrealised_pnl_eur = (price - position.avg_entry_eur) * position.quantity;
        }
    }
}

/// Record the peak and the deepest drawdown the equity has suffered since the state
/// was created.
fn settle(state: &mut PaperAutoState) {
    let equity = state.equity_eur();
    if equity.is_finite() && equity > state.peak_equity_eur {
        state.peak_equity_eur = equity;
    }
    if state.peak_equity_eur > 0.0 && state.peak_equity_eur.is_finite() {
        let drawdown = (state.peak_equity_eur - equity) / state.peak_equity_eur * 100.0;
        if drawdown.is_finite() && drawdown > state.max_drawdown_pct {
            state.max_drawdown_pct = drawdown;
        }
    }
}

/// Make sure every rule in the roster has a share of the sleeve, so a state written
/// by an older roster still sums to one.
fn ensure_roster(state: &mut PaperAutoState) {
    let even = 1.0 / DEFAULT_PAPER_STRATEGIES.len() as f64;
    let mut added = false;
    for id in DEFAULT_PAPER_STRATEGIES {
        if !state.strategy_weights.contains_key(id) {
            state
                .strategy_weights
                .insert(id.to_string(), StrategyEvolution::fresh(even));
            added = true;
        }
    }
    if added {
        let mut weights: BTreeMap<String, f64> = state
            .strategy_weights
            .iter()
            .map(|(id, evolution)| (id.clone(), evolution.weight))
            .collect();
        clamp_and_renormalise(&mut weights);
        for (id, weight) in weights {
            if let Some(evolution) = state.strategy_weights.get_mut(&id) {
                evolution.weight = weight;
            }
        }
    }
}

/// The geometric mean gross return of one round trip, in basis points. `None` when the
/// rule never traded on these bars: no evidence is not an edge of zero.
fn gross_edge_bps(trades: usize, total_return: f64) -> Option<f64> {
    if trades == 0 || !total_return.is_finite() || total_return <= -1.0 {
        return None;
    }
    let per_trade = (1.0 + total_return).powf(1.0 / trades as f64) - 1.0;
    per_trade
        .is_finite()
        .then_some(per_trade * 10_000.0)
        .filter(|value| value.is_finite())
}

/// Judge one market: evolve the sleeve, scale it, gate it, watch it, and trade it.
#[allow(clippy::too_many_arguments)]
fn judge_market(
    state: &mut PaperAutoState,
    item: &MarketEvidence,
    selected: &[&dyn Strategy],
    gross_costs: &RuleCosts,
    live_costs: &RuleCosts,
    market_count: usize,
    rng: &mut Rng,
    now: DateTime<Utc>,
    thinking: &mut Vec<String>,
    trades: &mut Vec<PaperTrade>,
) -> MarketThought {
    let prefix = format!("{}:", item.market);
    let spread_bps = item
        .context
        .as_ref()
        .and_then(|context| context.venue.spread_bps)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(FALLBACK_SPREAD_BPS);
    let book = quote(item.context.as_ref(), item.last_close().unwrap_or(0.0));
    let live_round_trip_bps = book.round_trip_bps(state.fee_bps, state.slippage_bps);

    // Everything the wider context carries, read once so both this market's records — the
    // degraded one and the full one — carry the same view of the wire. Non-finite readings are
    // dropped to `None`, so a feed that answered badly is not mistaken for evidence.
    let ctx = item.context.as_ref();
    let top_headlines = extract_headlines(ctx);
    let book_imbalance = ctx
        .and_then(|context| context.venue.book_imbalance)
        .filter(|value| value.is_finite());
    let change_24h_pct = ctx
        .and_then(|context| context.venue.change_24h_pct)
        .filter(|value| value.is_finite());
    let volume_24h_quote = ctx
        .and_then(|context| context.venue.volume_24h_quote)
        .filter(|value| value.is_finite());
    let basis_bps = ctx
        .and_then(|context| context.funding.basis_bps)
        .filter(|value| value.is_finite());
    let sentiment_delta_7d = ctx
        .and_then(|context| context.sentiment.delta_7d)
        .filter(|value| value.is_finite());
    let external_score = ctx
        .map(|context| context.external_score)
        .filter(|value| value.is_finite())
        .unwrap_or(0.0);
    let external_confidence = ctx
        .map(|context| context.confidence)
        .filter(|value| value.is_finite())
        .unwrap_or(0.0);
    let recommended_regime = ctx
        .map(|context| context.recommended_regime.to_string())
        .unwrap_or_default();

    // Degraded-data guard: if no bars or no valid positive price exist, preserve any
    // open position rather than running empty strategies or filling at price 0.
    if item.bars.is_empty() || !book.is_valid() {
        let held_notional = state.notional_eur(&item.market);
        let reason = if item.bars.is_empty() {
            "degraded data: no archived bars available; holding existing state untouched"
        } else {
            "degraded data: no valid positive price available; holding existing state untouched"
        };
        thinking.push(format!("{prefix} {reason}"));
        let mut market_notes = item.notes.clone();
        market_notes.push(reason.to_string());
        let position = state.positions.get(&item.market).cloned();
        return MarketThought {
            market: item.market.clone(),
            symbol: item.symbol.clone(),
            bars: item.bars.len(),
            last_bar_ts: item.bars.last().map(|bar| bar.timestamp),
            last_close: item.last_close(),
            mid_price: book.mid,
            spread_bps: book.spread_bps,
            live_round_trip_bps,
            book_answered: !book.stale,
            sentiment_value: item
                .context
                .as_ref()
                .and_then(|context| context.sentiment.value)
                .filter(|value| value.is_finite()),
            sentiment_class: item
                .context
                .as_ref()
                .and_then(|context| context.sentiment.classification.clone()),
            funding_rate_bps: item
                .context
                .as_ref()
                .map(|context| context.funding.funding_rate_bps)
                .unwrap_or(0.0),
            news_score: item
                .context
                .as_ref()
                .map(|context| context.news.news_score)
                .unwrap_or(0.0),
            event_risk: item
                .context
                .as_ref()
                .map(|context| context.news.event_risk.to_string())
                .unwrap_or_else(|| "low".to_string()),
            factor_size_mult: 1.0,
            factor_notes: Vec::new(),
            contrarian_note: None,
            top_headlines,
            book_imbalance,
            change_24h_pct,
            volume_24h_quote,
            basis_bps,
            sentiment_delta_7d,
            external_score,
            external_confidence,
            recommended_regime,
            fee_gate: "blocked".to_string(),
            weighted_gross_edge_bps: 0.0,
            long_weight: 0.0,
            equity_eur: state.equity_eur(),
            cash_eur: state.cash_eur,
            max_market_share: (1.0 / market_count.max(1) as f64).min(MAX_MARKET_SHARE),
            gross_target_eur: held_notional,
            target_notional_eur: held_notional,
            current_notional_eur: held_notional,
            action: "hold".to_string(),
            action_reason: reason.to_string(),
            trade: None,
            triggers: trigger_watch(item, position.as_ref()),
            votes: Vec::new(),
            weight_deltas: Vec::new(),
            effective_weights: state
                .strategy_weights
                .iter()
                .map(|(k, v)| (k.clone(), v.weight))
                .collect(),
            position,
            notes: market_notes,
        };
    }

    let mut votes: Vec<StrategyVote> = Vec::with_capacity(selected.len());
    let mut deltas: Vec<WeightDelta> = Vec::new();
    let cost_bps = flip_cost_bps(state.fee_bps, state.slippage_bps, spread_bps);

    for strategy in selected.iter() {
        let id = strategy.id();
        let signals = strategy.signals(&item.bars);
        let fractions = strategy.target_fractions(&item.bars);
        let last_index = item.bars.len().saturating_sub(1);
        let signal = signals.last().copied().unwrap_or(Signal::Exit);
        let target_fraction = match &fractions {
            None => 1.0,
            Some(values) => values
                .get(last_index)
                .copied()
                .filter(|value| value.is_finite())
                .map(|value| value.clamp(0.0, 1.0))
                .unwrap_or(0.0),
        };

        let in_position = rule_in_position(&signals);
        let reading =
            evolve_shadow_with_signals(state, id, &item.market, &item.bars, &signals, cost_bps);
        if let Some(reading) = &reading {
            let reason = if reading.flipped {
                format!(
                    "the shadow book flipped stance on a {:+.1} bps bar and paid {:.1} bps of \
                     friction",
                    reading.shadow_return_bps,
                    flip_cost_bps(state.fee_bps, state.slippage_bps, spread_bps)
                )
            } else if reading.was_long {
                format!(
                    "the rule was virtually long and earned {:+.1} bps over the closed bar",
                    reading.shadow_return_bps
                )
            } else {
                format!(
                    "the rule was flat over the closed bar, so it earned nothing and is \
                     re-weighted at {:+.1} bps",
                    reading.shadow_return_bps
                )
            };
            deltas.push(WeightDelta {
                strategy: id.to_string(),
                before: reading.weight_before,
                after: 0.0,
                shadow_return_bps: reading.shadow_return_bps,
                reason,
            });
        }

        let gross = registry_backtest(*strategy, &item.bars, 1.0, gross_costs);
        let net = registry_backtest(*strategy, &item.bars, 1.0, live_costs);
        let edge = gross_edge_bps(gross.trades, gross.total_return);
        let verdict = net
            .edge
            .as_ref()
            .map(|edge| edge.verdict.as_str().to_string());

        let evolution = state.strategy_weights.get(id);
        votes.push(StrategyVote {
            strategy: id.to_string(),
            name: strategy.name().to_string(),
            signal: signal.as_str().to_string(),
            target_fraction,
            weight: evolution.map(|evolution| evolution.weight).unwrap_or(0.0),
            effective_weight: 0.0,
            shadow_in_position: in_position,
            shadow_return_bps: reading.as_ref().map_or(0.0, |r| r.shadow_return_bps),
            ewma_return: evolution
                .map(|evolution| evolution.ewma_return)
                .unwrap_or(0.0),
            ewma_vol: evolution.map(|evolution| evolution.ewma_vol).unwrap_or(0.0),
            shadow_cum_return: evolution
                .map(|evolution| evolution.shadow_cum_return)
                .unwrap_or(0.0),
            updates: evolution.map(|evolution| evolution.updates).unwrap_or(0),
            evolved: reading.is_some(),
            gross_edge_bps: edge,
            edge_verdict: verdict,
        });
    }

    // One projection per market, so every rule's share is inside the band and the
    // sleeve sums to one before the explored weights are drawn from it.
    let mut weights: BTreeMap<String, f64> = state
        .strategy_weights
        .iter()
        .map(|(id, evolution)| (id.clone(), evolution.weight))
        .collect();
    clamp_and_renormalise(&mut weights);
    for (id, weight) in &weights {
        if let Some(evolution) = state.strategy_weights.get_mut(id) {
            evolution.weight = *weight;
        }
    }
    for delta in &mut deltas {
        if let Some(weight) = weights.get(&delta.strategy) {
            delta.after = *weight;
        }
    }

    let effective = explore(&weights, state.exploration_temp, rng);
    for vote in &mut votes {
        if let Some(weight) = effective.get(&vote.strategy) {
            vote.effective_weight = *weight;
        }
    }

    // Conviction is the rules' folded stance, not their newest word: a rule holding long
    // wants in and one holding flat does not, whatever its last signal read.
    let long_weight: f64 = votes
        .iter()
        .filter(|vote| vote.shadow_in_position)
        .map(|vote| vote.effective_weight * vote.target_fraction)
        .sum();

    // The sleeve's gross edge, weighted over the rules that actually traded on these
    // bars. A rule with no completed round trip has nothing to say about the hurdle.
    let measurable: Vec<(f64, f64)> = votes
        .iter()
        .filter_map(|vote| {
            vote.gross_edge_bps
                .map(|edge| (vote.effective_weight, edge))
        })
        .collect();
    let measured_total: f64 = measurable.iter().map(|(weight, _)| weight).sum();
    let weighted_gross_edge_bps = if measured_total > 0.0 {
        measurable
            .iter()
            .map(|(weight, edge)| weight / measured_total * edge)
            .sum()
    } else {
        0.0
    };
    let gate = fee_gate(weighted_gross_edge_bps, live_round_trip_bps);

    let factor = factor_from_context(item.context.as_ref());
    let equity_eur = state.equity_eur();
    // Use the exact same live-mid mark as `apply_trade` so a blocked fee gate or
    // contrarian hold cannot drift into a spurious buy or sell due to close/mid gap.
    let position = state.positions.get(&item.market).cloned();
    let current_notional_eur = position
        .as_ref()
        .map(|pos| pos.quantity * book.mid)
        .unwrap_or(0.0);
    let mut plan = plan_exposure(
        long_weight,
        factor.multiplier,
        gate,
        equity_eur,
        market_count,
        current_notional_eur,
    );
    // Finding #4: enforce the extreme-fear contrarian hold — when sentiment <= EXTREME_FEAR
    // and the sleeve still holds conviction (>= MIN_LONG_WEIGHT), suppress noise trims and
    // sell only on a confirmed rule exit.
    if factor.contrarian_note.is_some()
        && current_notional_eur > 0.0
        && long_weight >= MIN_LONG_WEIGHT
        && plan.target_eur < current_notional_eur
    {
        plan.target_eur = current_notional_eur;
        plan.reason =
            "extreme fear contrarian hold: noise trim suppressed; only a confirmed rule exit sells"
                .to_string();
    }
    // Finding #6: hard invariant — a blocked fee gate never initiates or adds to a buy.
    if gate == "blocked" && plan.target_eur > current_notional_eur {
        plan.target_eur = current_notional_eur;
    }

    let triggers = trigger_watch(item, position.as_ref());
    let trade = if gate == "blocked" && plan.target_eur > current_notional_eur {
        None
    } else {
        apply_trade(
            state,
            &item.market,
            book,
            plan.target_eur,
            now,
            &plan.reason,
        )
    };
    if let Some(trade) = &trade {
        trades.push(trade.clone());
    }

    let action = match &trade {
        Some(trade) => trade.side.clone(),
        None => "hold".to_string(),
    };
    let action_reason = match &trade {
        Some(trade) => format!(
            "{}: {:.6} at {:.2} EUR",
            trade.side, trade.quantity, trade.fill_price
        ),
        None => {
            let delta = plan.target_eur - current_notional_eur;
            if delta.abs() < NO_TRADE_BAND * equity_eur && plan.target_eur > 0.0 {
                format!(
                    "no trade: the target moved {:+.2} EUR, less than the {:.0}% of equity the \
                     no-trade band asks for",
                    delta,
                    NO_TRADE_BAND * 100.0
                )
            } else {
                plan.reason.clone()
            }
        }
    };

    let last_close = item.last_close();
    let sentiment_value = item
        .context
        .as_ref()
        .and_then(|context| context.sentiment.value)
        .filter(|value| value.is_finite());
    let mut market_notes = item.notes.clone();
    if book.stale {
        market_notes.push(format!(
            "the book did not answer, so the last archived close {:.2} EUR stands in for it",
            last_close.unwrap_or(0.0)
        ));
    }

    thinking.push(format!(
        "{} read {} bars on `{}`, last close {} at {}",
        item.market,
        item.bars.len(),
        item.symbol,
        last_close
            .map(|close| format!("{close:.2} EUR"))
            .unwrap_or_else(|| "no usable close".to_string()),
        item.bars
            .last()
            .map(|bar| bar.timestamp.to_rfc3339_opts(SecondsFormat::Secs, true))
            .unwrap_or_else(|| "no bar".to_string())
    ));
    thinking.push(format!(
        "{} the book says {} EUR mid across {:.1} bps, so one round trip costs {:.1} bps all \
         in ({:.1} fee + {:.1} slippage, both sides, plus the spread)",
        prefix, book.mid, book.spread_bps, live_round_trip_bps, state.fee_bps, state.slippage_bps
    ));
    if let Some(context) = ctx {
        let mut wire = match sentiment_value {
            Some(sentiment) => format!(
                "{} the wire says fear and greed {:.0} ({})",
                prefix,
                sentiment,
                context
                    .sentiment
                    .classification
                    .clone()
                    .unwrap_or_else(|| "unranked".to_string())
            ),
            None => format!("{prefix} the wire says"),
        };
        wire.push_str(&format!(
            ", perp funding {:+.1} bps and headlines {:+.2} with {} event risk",
            context.funding.funding_rate_bps, context.news.news_score, context.news.event_risk
        ));
        if let Some(basis) = basis_bps {
            wire.push_str(&format!(", basis {basis:+.1} bps"));
        }
        if let Some(imbalance) = book_imbalance {
            wire.push_str(&format!(", book imbalance {imbalance:+.2}"));
        }
        if let Some(change) = change_24h_pct {
            wire.push_str(&format!(", day move {change:+.2}%"));
        }
        if let Some(delta) = sentiment_delta_7d {
            wire.push_str(&format!(", sentiment 7d {delta:+.0}"));
        }
        if !recommended_regime.is_empty() {
            wire.push_str(&format!(", regime {recommended_regime}"));
        }
        wire.push_str(&format!(", factor {:.2}x", factor.multiplier));
        thinking.push(wire);
        // Record what the news was, so a reader can see which headlines drove the score.
        for headline in top_headlines.iter().take(2) {
            thinking.push(format!(
                "{prefix}   wire headline ({}, {:+.2}): {}",
                headline.source, headline.score, headline.title
            ));
        }
    }
    for note in &factor.notes {
        thinking.push(format!("{prefix} sizing: {note}"));
    }
    if let Some(note) = &factor.contrarian_note {
        thinking.push(format!("{prefix} contrarian: {note}"));
    }
    thinking.push(format!(
        "{} {} of the 6 rules want in, which is {long_weight:.3} of long conviction; the sleeve's \
         gross round trip is {weighted_gross_edge_bps:.1} bps against {live_round_trip_bps:.1} bps of live friction, \
         so the fee hurdle is {gate}",
        prefix,
        votes.iter().filter(|vote| vote.shadow_in_position).count()
    ));
    for vote in &votes {
        thinking.push(format!(
            "{}   {} — {} ({:.3} effective of sleeve, base weight {:.3}, shadow {:+.1} bps, {} updates)",
            prefix,
            vote.strategy,
            vote.signal,
            vote.effective_weight,
            vote.weight,
            vote.shadow_return_bps,
            vote.updates
        ));
    }
    for delta in &deltas {
        thinking.push(format!(
            "{}   weight {} {:.3} -> {:.3} on a {:+.1} bps shadow bar: {}",
            prefix,
            delta.strategy,
            delta.before,
            delta.after,
            delta.shadow_return_bps,
            delta.reason
        ));
    }
    thinking.push(format!(
        "{} position: {} ({:.2} EUR held), target {:.2} EUR, factor {:.2}x",
        prefix,
        if position.is_some() {
            "holding"
        } else {
            "flat"
        },
        current_notional_eur,
        plan.target_eur,
        factor.multiplier
    ));

    let thought = MarketThought {
        market: item.market.clone(),
        symbol: item.symbol.clone(),
        bars: item.bars.len(),
        last_bar_ts: item.bars.last().map(|bar| bar.timestamp),
        last_close,
        mid_price: book.mid,
        spread_bps: book.spread_bps,
        live_round_trip_bps,
        book_answered: !book.stale,
        sentiment_value,
        sentiment_class: item
            .context
            .as_ref()
            .and_then(|context| context.sentiment.classification.clone()),
        funding_rate_bps: item
            .context
            .as_ref()
            .map(|context| context.funding.funding_rate_bps)
            .unwrap_or(0.0),
        news_score: item
            .context
            .as_ref()
            .map(|context| context.news.news_score)
            .unwrap_or(0.0),
        event_risk: item
            .context
            .as_ref()
            .map(|context| context.news.event_risk.to_string())
            .unwrap_or_else(|| "low".to_string()),
        factor_size_mult: factor.multiplier,
        factor_notes: factor.notes.clone(),
        contrarian_note: factor.contrarian_note.clone(),
        top_headlines,
        book_imbalance,
        change_24h_pct,
        volume_24h_quote,
        basis_bps,
        sentiment_delta_7d,
        external_score,
        external_confidence,
        recommended_regime,
        fee_gate: gate.to_string(),
        weighted_gross_edge_bps,
        long_weight,
        equity_eur: state.equity_eur(),
        cash_eur: state.cash_eur,
        max_market_share: plan.max_market_share,
        gross_target_eur: plan.gross_target_eur,
        target_notional_eur: plan.target_eur,
        current_notional_eur,
        action,
        action_reason,
        trade: trade.clone(),
        triggers,
        votes,
        weight_deltas: deltas,
        effective_weights: effective,
        position: state.positions.get(&item.market).cloned(),
        notes: market_notes,
    };

    if let Some(trade) = &thought.trade {
        thinking.push(format!(
            "{} {} {:.6} {} at {:.2} EUR: {:.2} EUR of slippage and {:.2} EUR of fee, {:.2} EUR \
             of cash left",
            prefix,
            trade.side,
            trade.quantity,
            trade.market,
            trade.fill_price,
            trade.slippage_eur,
            trade.fee_eur,
            state.cash_eur
        ));
    } else if let Some(trigger) = closest_trigger(&thought.triggers) {
        thinking.push(format!(
            "{} stayed patient: the closest trigger is '{}', {:.2}% away (level {:.2}, now {:.2})",
            prefix,
            trigger.name,
            trigger.distance_pct,
            trigger.threshold_value,
            trigger.current_value
        ));
    } else {
        thinking.push(format!(
            "{} stayed patient: nothing on the watchlist is close to firing",
            prefix
        ));
    }

    thought
}

/// Keep the state's bounded trade history, newest last.
fn record_trade(state: &mut PaperAutoState, trade: PaperTrade) {
    state.recent_trades.push(trade);
    let excess = state.recent_trades.len().saturating_sub(MAX_RECENT_TRADES);
    if excess > 0 {
        state.recent_trades.drain(..excess);
    }
}

/// One complete cycle, with no network and no clock of its own: bars in, decisions
/// out, state mutated in place.
pub fn run_cycle(
    state: &mut PaperAutoState,
    evidence: &[MarketEvidence],
    cycle: u64,
    now: DateTime<Utc>,
    seed: u64,
) -> Result<CycleReport> {
    if evidence.is_empty() {
        return Err(anyhow!("a paper cycle needs at least one market to read"));
    }
    ensure_roster(state);
    mark_to_market(state, evidence);
    state.cycles = cycle;
    state.updated_at = now;

    let catalogue = Registry::builtin();
    let ids: Vec<String> = DEFAULT_PAPER_STRATEGIES
        .iter()
        .map(|id| id.to_string())
        .collect();
    let selected = catalogue.select(&ids).map_err(|reason| anyhow!(reason))?;
    let gross_costs = RuleCosts::default();
    let live_costs = RuleCosts {
        fee_bps: state.fee_bps,
        slippage_bps: state.slippage_bps,
    };

    let mut rng = Rng::new(seed.wrapping_add(cycle));
    let mut thinking = vec![format!(
        "cycle {cycle} at {} — paper money only: no credential, no order, no money moves",
        now.to_rfc3339_opts(SecondsFormat::Secs, true)
    )];
    let mut thoughts = Vec::with_capacity(evidence.len());
    let mut trades = Vec::new();

    for item in evidence.iter() {
        let thought = judge_market(
            state,
            item,
            &selected,
            &gross_costs,
            &live_costs,
            evidence.len(),
            &mut rng,
            now,
            &mut thinking,
            &mut trades,
        );
        thoughts.push(thought);
    }

    settle(state);
    let thought = ThoughtEntry {
        cycle,
        at: now,
        paper_only: true,
        equity_eur: state.equity_eur(),
        cash_eur: state.cash_eur,
        total_realised_pnl_eur: state.total_realised_pnl_eur,
        thinking: thinking.clone(),
        markets: thoughts.clone(),
    };
    state.last_thought = Some(thought.clone());
    Ok(CycleReport {
        cycle,
        thought,
        trades,
        equity_eur: state.equity_eur(),
    })
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/// A unique sibling path (`<path>.tmp.<pid>.<nonce>`) used for atomic rename,
/// avoiding collisions if two invocations overlap.
fn temporary_sibling(path: &Path) -> PathBuf {
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".tmp.{}.{nonce}", std::process::id()));
    PathBuf::from(name)
}

/// Write bytes to a unique temp file, flush and `sync_all`, then atomically rename.
fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    create_parent(path)?;
    let temp = temporary_sibling(path);
    let write_res = (|| -> Result<()> {
        let mut file = std::fs::File::create(&temp)
            .with_context(|| format!("cannot create {}", temp.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("cannot write {}", temp.display()))?;
        file.sync_all()
            .with_context(|| format!("cannot fsync {}", temp.display()))?;
        Ok(())
    })();
    if let Err(error) = write_res {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(anyhow!("cannot replace {} ({})", path.display(), error));
    }
    Ok(())
}

fn create_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create the directory {}", parent.display()))?;
        }
    }
    Ok(())
}

/// The state, or `None` when there is no file to read, it is not the engine's own, or
/// it does not parse. A caller starts fresh rather than guessing at a corrupt one.
pub fn load_state(path: Option<&Path>) -> Option<PaperAutoState> {
    let path = path?;
    let text = std::fs::read_to_string(path).ok()?;
    let state: PaperAutoState = serde_json::from_str(&text).ok()?;
    (state.version == STATE_VERSION).then_some(state)
}

/// Write the state atomically: unique sibling temp file, fsync, then rename, so a
/// reader never sees a half-written bankroll and a crash never loses the old one.
pub fn save_state(state: &PaperAutoState, path: &Path) -> Result<()> {
    let body = serde_json::to_string_pretty(state).context("the paper state does not serialise")?;
    write_atomic_bytes(path, body.as_bytes())
}

/// Drop whole lines from the front of the thinking log until the remainder fits.
/// Scans raw bytes for `b'\n'` (ASCII 0x0A never appears inside a multi-byte UTF-8
/// sequence), so multibyte characters like em-dashes never trigger a char-boundary panic.
fn trim_thought_log(path: &Path) -> Result<()> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("cannot read the thinking log {}", path.display()))?;
    if (bytes.len() as u64) <= KEEP_THOUGHT_LOG_BYTES {
        return Ok(());
    }
    let cut = bytes.len() - KEEP_THOUGHT_LOG_BYTES as usize;
    let start = match bytes[cut..].iter().position(|&b| b == b'\n') {
        Some(offset) => cut + offset + 1,
        None => bytes.len(),
    };
    write_atomic_bytes(path, &bytes[start..])
}

/// Append one cycle's thinking as a single JSON line, creating the directory when it
/// has to and trimming the log once it grows past [`MAX_THOUGHT_LOG_BYTES`].
pub fn append_thought(entry: &ThoughtEntry, path: &Path) -> Result<()> {
    create_parent(path)?;
    if let Ok(metadata) = std::fs::metadata(path) {
        if metadata.len() > MAX_THOUGHT_LOG_BYTES {
            trim_thought_log(path)?;
        }
    }
    let line = serde_json::to_string(entry).context("the thinking entry does not serialise")?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("cannot open the thinking log {}", path.display()))?;
    writeln!(file, "{line}")
        .with_context(|| format!("cannot write to the thinking log {}", path.display()))?;
    Ok(())
}

/// The last `limit` thinking lines, oldest first. Nothing here fails: a missing,
/// unreadable or half-written log answers an empty list.
pub fn read_recent_thoughts(path: Option<&Path>, limit: usize) -> Vec<ThoughtEntry> {
    if limit == 0 {
        return Vec::new();
    }
    let Some(path) = path else {
        return Vec::new();
    };
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    let len = meta.len();
    // Bounded tail read so GET /api/paper-auto never allocates a 20 MB log in memory.
    let seek_to = len.saturating_sub(THOUGHT_TAIL_READ_BYTES);
    if seek_to > 0 && file.seek(SeekFrom::Start(seek_to)).is_err() {
        return Vec::new();
    }
    let mut raw = Vec::new();
    if file.read_to_end(&mut raw).is_err() {
        return Vec::new();
    }
    // If we sought mid-file, skip past the first newline to start cleanly at a UTF-8 line boundary.
    let slice = if seek_to > 0 {
        match raw.iter().position(|&b| b == b'\n') {
            Some(pos) => &raw[pos + 1..],
            None => &raw[..],
        }
    } else {
        &raw[..]
    };
    let text = String::from_utf8_lossy(slice);
    let mut out = Vec::new();
    for line in text.lines().rev() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<ThoughtEntry>(line) {
            out.push(entry);
            if out.len() >= limit {
                break;
            }
        }
    }
    out.reverse();
    out
}

// ---------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------

/// Everything `lucina-trading paper-auto` needs, assembled by `main` so the clients
/// can be pointed at a mock host in tests. No `Debug`: the two clients it holds do not
/// implement it, and nothing here ever needs to print them.
pub struct PaperAutoConfig {
    pub markets: Vec<String>,
    pub interval: String,
    pub capital_eur: f64,
    pub fee_bps: f64,
    pub slippage_bps: f64,
    pub exploration_temp: f64,
    pub poll_secs: u64,
    pub once: bool,
    pub state_file: PathBuf,
    pub thinking_log: PathBuf,
    pub paths: Paths,
    pub client: BitvavoClient,
    pub signals: SignalsClient,
    pub seed: u64,
}

/// The MyBook key `ingest-bitvavo` writes to for one market and cadence.
pub fn archive_symbol(market: &str, interval: &str) -> String {
    let base = market.replace('-', "");
    if interval == commands::BITVAVO_INTERVAL {
        base
    } else {
        format!("{base}_{}", interval.to_ascii_uppercase())
    }
}

/// Drop the candle still forming, so an incomplete bar never pollutes the archive.
fn drop_forming(bars: Vec<Bar>, interval: &str, now: DateTime<Utc>) -> Vec<Bar> {
    if interval == commands::BITVAVO_INTERVAL {
        let open_day = start_of_utc_day(now);
        return bars
            .into_iter()
            .filter(|bar| bar.timestamp < open_day)
            .collect();
    }
    match commands::interval_duration(interval) {
        Some(span) => bars
            .into_iter()
            .filter(|bar| bar.timestamp + span <= now)
            .collect(),
        None => bars,
    }
}

pub struct PaperAuto {
    config: PaperAutoConfig,
    book: MyBook,
}

impl PaperAuto {
    pub fn new(config: PaperAutoConfig) -> Self {
        let book = config.paths.mybook();
        Self { config, book }
    }

    /// The state this process continues from, or a fresh bankroll when there is none.
    /// The command line is the source of truth for the friction and the temperature,
    /// so a restarted service trades on the settings it was started with.
    fn state_or_fresh(&self, now: DateTime<Utc>) -> PaperAutoState {
        let mut state = match load_state(Some(&self.config.state_file)) {
            Some(state) => state,
            None => PaperAutoState::fresh(
                self.config.capital_eur,
                self.config.fee_bps,
                self.config.slippage_bps,
                self.config.exploration_temp,
                now,
            ),
        };
        state.fee_bps = self.config.fee_bps;
        state.slippage_bps = self.config.slippage_bps;
        state.exploration_temp = self.config.exploration_temp;
        state
    }

    /// One market's evidence: ingest what the exchange will give, read what the wire
    /// will give, and carry every degradation forward as a note rather than a failure.
    async fn evidence_for(&self, market: &str, now: DateTime<Utc>) -> MarketEvidence {
        let symbol = archive_symbol(market, &self.config.interval);
        let mut notes = Vec::new();
        let (received, context_res) = tokio::join!(
            tokio::time::timeout(
                FEED_TIMEOUT,
                self.config
                    .client
                    .candles(market, &self.config.interval, INGEST_DAYS),
            ),
            tokio::time::timeout(FEED_TIMEOUT, self.config.signals.fetch_context(market)),
        );
        match received {
            Ok(Ok(candles)) => {
                let completed = drop_forming(candles, &self.config.interval, now);
                if completed.is_empty() {
                    notes.push(format!(
                        "bitvavo sent no completed {} candle for {market}; the archive stands as \
                         it is",
                        self.config.interval
                    ));
                } else {
                    let mut bars = completed;
                    for bar in &mut bars {
                        bar.symbol = symbol.clone();
                    }
                    match self.book.upsert_bars(&symbol, &bars) {
                        Ok(_) => {}
                        Err(error) => notes.push(format!(
                            "the candles for {market} could not be archived ({error}); the \
                             archived bars are read instead"
                        )),
                    }
                }
            }
            Ok(Err(error)) => notes.push(format!(
                "the candle ingest for {market} failed ({error}); the archived bars are read \
                 instead"
            )),
            Err(_) => notes.push(format!(
                "the candle ingest for {market} timed out after {}s; the archived bars are read \
                 instead",
                FEED_TIMEOUT.as_secs()
            )),
        }

        let bars = self.book.load_bars(&symbol).unwrap_or_default();
        if bars.is_empty() {
            notes.push(format!(
                "MyBook holds no {symbol} bars, so nothing can be judged for {market} this cycle"
            ));
        }

        let context = match context_res {
            Ok(Ok(context)) => Some(context),
            Ok(Err(error)) => {
                notes.push(format!(
                    "the external context for {market} could not be read ({error}); sizing is \
                     left unscaled"
                ));
                None
            }
            Err(_) => {
                notes.push(format!(
                    "the external context for {market} timed out after {}s; sizing is left \
                     unscaled",
                    FEED_TIMEOUT.as_secs()
                ));
                None
            }
        };

        MarketEvidence {
            market: market.to_string(),
            symbol,
            bars,
            context,
            notes,
        }
    }

    /// Read every market in the roster. A market that yields nothing still yields a
    /// record, so the cycle's thinking says what was missing rather than hiding it.
    async fn evidence(&self, now: DateTime<Utc>) -> Vec<MarketEvidence> {
        let mut out = Vec::with_capacity(self.config.markets.len());
        for market in &self.config.markets {
            out.push(self.evidence_for(market, now).await);
        }
        out
    }

    /// One complete cycle: read, judge, simulate, persist.
    pub async fn cycle(&self) -> Result<CycleReport> {
        let now = Utc::now();
        let evidence = self.evidence(now).await;
        let mut state = self.state_or_fresh(now);
        let cycle = state.cycles + 1;
        let report = run_cycle(&mut state, &evidence, cycle, now, self.config.seed)?;
        save_state(&state, &self.config.state_file)
            .context("the paper state could not be written")?;
        append_thought(&report.thought, &self.config.thinking_log)
            .context("the thinking log could not be written")?;
        Ok(report)
    }

    /// `lucina-trading paper-auto`: run the roster once, or until the process is stopped.
    pub async fn run(&self) -> Result<Rendered> {
        let health = self.book.check_health();
        if !health.available {
            return Err(anyhow!(
                "MyBook at {} is unavailable ({}); the paper engine has nowhere to archive",
                health.root.display(),
                health
                    .message
                    .clone()
                    .unwrap_or_else(|| "not writable".to_string())
            ));
        }
        let mut cycles = 0u64;
        let last: Option<ThoughtEntry> = loop {
            let report = self.cycle().await?;
            cycles += 1;
            if self.config.once {
                break Some(report.thought);
            }
            announce_cycle(&report);
            tokio::time::sleep(Duration::from_secs(self.config.poll_secs)).await;
        };
        let state = load_state(Some(&self.config.state_file));
        let value = json!({
            "command": "paper-auto",
            "paper_only": true,
            "cycles": cycles,
            "markets": self.config.markets.clone(),
            "interval": self.config.interval.clone(),
            "strategies": DEFAULT_PAPER_STRATEGIES,
            "exploration_temp": self.config.exploration_temp,
            "fee_bps": self.config.fee_bps,
            "slippage_bps": self.config.slippage_bps,
            "state_file": self.config.state_file.display().to_string(),
            "thinking_log": self.config.thinking_log.display().to_string(),
            "mybook": health.root.display().to_string(),
            "state": state.as_ref().map(state_summary),
        });
        let mut lines = vec![
            format!(
                "paper-auto     {} rules over {} on {} candles — paper money only, no order path",
                DEFAULT_PAPER_STRATEGIES.len(),
                self.config.markets.join(", "),
                self.config.interval
            ),
            format!("state          {}", self.config.state_file.display()),
            format!("thinking       {}", self.config.thinking_log.display()),
            format!("archive        {} · writable", health.root.display(),),
        ];
        for market in &self.config.markets {
            let stored = self
                .book
                .bar_count(&archive_symbol(market, &self.config.interval));
            lines.push(format!(
                "roster         {market} · {} archived bar(s)",
                stored.unwrap_or(0)
            ));
        }
        lines.push(format!(
            "cycles         {cycles} completed · equity {:.2} EUR · {} trade(s) · max drawdown \
             {:.2}%",
            state
                .as_ref()
                .map(|state| state.equity_eur())
                .unwrap_or(0.0),
            state.as_ref().map(|state| state.trades_count).unwrap_or(0),
            state
                .as_ref()
                .map(|state| state.max_drawdown_pct)
                .unwrap_or(0.0),
        ));
        if let Some(thought) = last {
            lines.push(format!(
                "cycle {}      the engine's own words:",
                thought.cycle
            ));
            for line in &thought.thinking {
                lines.push(format!("  {line}"));
            }
        }
        Ok(Rendered { value, lines })
    }
}

/// One cycle's headline, printed to stdout so a systemd journal carries the engine's
/// reasoning without anyone having to read the log file.
fn announce_cycle(report: &CycleReport) {
    for market in &report.thought.markets {
        let trade = market
            .trade
            .as_ref()
            .map(|trade| {
                format!(
                    "{} {:.6} at {:.2} EUR (fee {:.2}, slippage {:.2})",
                    trade.side, trade.quantity, trade.fill_price, trade.fee_eur, trade.slippage_eur
                )
            })
            .unwrap_or_else(|| format!("no trade — {}", market.action_reason));
        println!(
            "cycle {:<5} {:<8} {trade} · {} EUR equity · gate {}",
            report.cycle, market.market, market.equity_eur, market.fee_gate
        );
    }
}

// ---------------------------------------------------------------------------
// The reading `main` prints
// ---------------------------------------------------------------------------

/// A short summary of a state, for the command's json output: the whole state carries
/// the last cycle's complete thinking, and the operator already has that in the log.
fn state_summary(state: &PaperAutoState) -> Value {
    json!({
        "cycles": state.cycles,
        "equity_eur": state.equity_eur(),
        "cash_eur": state.cash_eur,
        "initial_capital_eur": state.initial_capital_eur,
        "max_drawdown_pct": state.max_drawdown_pct,
        "total_fees_eur": state.total_fees_eur,
        "total_slippage_eur": state.total_slippage_eur,
        "total_realised_pnl_eur": state.total_realised_pnl_eur,
        "trades_count": state.trades_count,
        "positions": state.positions.len(),
        "weights": state.strategy_weights.iter().map(|(id, e)| (id.clone(), e.weight)).collect::<BTreeMap<_, _>>(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    /// A known instant, so every timestamp assertion is about a moment the test chose.
    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0)
            .single()
            .expect("the instant is valid")
    }

    /// Two bars, `first` then `second`, so a shadow reading has exactly one bar to
    /// price and nothing else to depend on.
    fn two_bars(symbol: &str, first: f64, second: f64, at: DateTime<Utc>) -> Vec<Bar> {
        vec![
            Bar::new(
                symbol,
                at,
                first,
                first * 1.01,
                first * 0.99,
                first,
                1_000.0,
                Some("EUR"),
            ),
            Bar::new(
                symbol,
                at + chrono::Duration::hours(4),
                second,
                second * 1.01,
                second * 0.99,
                second,
                1_000.0,
                Some("EUR"),
            ),
        ]
    }

    /// `closes` as bars stepping four hours apart from `start`, so a test can hand a rule
    /// a history of any length and fold a matching signal history against it.
    fn bars_from_closes(symbol: &str, closes: &[f64], start: DateTime<Utc>) -> Vec<Bar> {
        closes
            .iter()
            .enumerate()
            .map(|(index, close)| {
                Bar::new(
                    symbol,
                    start + chrono::Duration::hours(index as i64 * 4),
                    *close,
                    *close * 1.01,
                    *close * 0.99,
                    *close,
                    1_000.0,
                    Some("EUR"),
                )
            })
            .collect()
    }

    /// A deterministic price path: a slow drift plus a bounded shock, so the rules see
    /// something to react to and every number in the assertions is reproducible.
    fn fixture_bars(
        symbol: &str,
        count: usize,
        start: DateTime<Utc>,
        step: chrono::Duration,
        seed: u64,
    ) -> Vec<Bar> {
        let mut rng = Rng::new(seed);
        let mut price = 100.0;
        let mut stamp = start;
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            let shock = (rng.next_unit() - 0.5) * 3.0;
            price = (price + 0.15 + shock).max(5.0);
            let open = price - shock * 0.5;
            let high = price.max(open) + 0.5;
            let low = (price.min(open) - 0.5).max(0.01);
            out.push(Bar::new(
                symbol,
                stamp,
                open,
                high,
                low,
                price,
                1_000.0 + index as f64,
                Some("EUR"),
            ));
            stamp = stamp + step;
        }
        out
    }

    /// A book a test quotes by hand: a two-basis-point spread around a hundred.
    fn flat_book() -> Quote {
        Quote {
            mid: 100.0,
            bid: 99.99,
            ask: 100.01,
            spread_bps: 2.0,
            stale: false,
        }
    }

    /// Every rule's share, as a plain map, for the assertions about the sleeve.
    fn shares(state: &PaperAutoState) -> BTreeMap<String, f64> {
        state
            .strategy_weights
            .iter()
            .map(|(id, evolution)| (id.clone(), evolution.weight))
            .collect()
    }

    fn assert_sleeve_is_a_simplex_inside_the_band(sleeve: &BTreeMap<String, f64>) {
        let total: f64 = sleeve.values().sum();
        assert!(
            (total - 1.0).abs() < 1e-9,
            "the sleeve sums to one, but totals {total}"
        );
        for (id, weight) in sleeve {
            assert!(
                *weight >= MIN_STRATEGY_WEIGHT - 1e-9 && *weight <= MAX_STRATEGY_WEIGHT + 1e-9,
                "{id} holds {weight}, outside [{MIN_STRATEGY_WEIGHT}, {MAX_STRATEGY_WEIGHT}]"
            );
        }
    }

    // -- command line ---------------------------------------------------------

    #[test]
    fn the_command_line_is_checked_before_anything_is_written() {
        assert_eq!(
            parse_markets(DEFAULT_MARKETS).expect("the default roster parses"),
            vec!["BTC-EUR".to_string(), "ETH-EUR".to_string()]
        );
        assert_eq!(
            parse_markets("btc-eur, btc-eur ,ETH-EUR").expect("repeats collapse"),
            vec!["BTC-EUR".to_string(), "ETH-EUR".to_string()],
            "markets are uppercased and deduplicated"
        );
        assert!(
            parse_markets("BTC-EUR,,ETH-EUR").is_ok(),
            "an empty slot is skipped"
        );
        assert!(
            parse_markets("BTC-USD").is_err(),
            "a USD market is not the paper book"
        );
        assert!(
            parse_markets("   ").is_err(),
            "a roster that names nothing is refused"
        );
        assert!(parse_markets("").is_err());

        assert_eq!(
            check_interval(DEFAULT_INTERVAL).expect("the default cadence reads"),
            "4h"
        );
        for interval in CANDLE_INTERVALS {
            assert!(
                check_interval(interval).is_ok(),
                "{interval} is a real cadence"
            );
        }
        assert!(
            check_interval("3h").is_err(),
            "Bitvavo has no three-hour candle"
        );
        assert!(check_interval("").is_err());

        assert!(check_capital(1_000.0).is_ok());
        assert!(
            check_capital(0.0).is_err(),
            "a paper engine needs a bankroll"
        );
        assert!(check_capital(-1.0).is_err());
        assert!(check_capital(f64::NAN).is_err());
        assert!(check_capital(f64::INFINITY).is_err());

        assert!(check_temp(0.0).is_ok());
        assert!(check_temp(1.0).is_ok());
        assert!(check_temp(DEFAULT_EXPLORATION_TEMP).is_ok());
        assert!(check_temp(-0.1).is_err());
        assert!(check_temp(1.1).is_err());
        assert!(check_temp(f64::NAN).is_err());

        assert!(check_poll_secs(MIN_POLL_SECS).is_ok());
        assert!(check_poll_secs(DEFAULT_POLL_SECS).is_ok());
        assert!(
            check_poll_secs(MIN_POLL_SECS - 1).is_err(),
            "a faster poll hammers the venue"
        );
        assert!(check_poll_secs(0).is_err());

        assert_eq!(archive_symbol("BTC-EUR", "4h"), "BTCEUR_4H");
        assert_eq!(archive_symbol("ETH-EUR", "15m"), "ETHEUR_15M");
        assert_eq!(
            archive_symbol("BTC-EUR", "1d"),
            "BTCEUR",
            "a daily bar carries no suffix"
        );
    }

    // -- the seed and the exploration ----------------------------------------

    #[test]
    fn the_hand_rolled_draws_are_standard_normal_and_reproducible() {
        let mut rng = Rng::new(2026_12_17);
        let draws: Vec<f64> = (0..4_000).map(|_| rng.next_normal()).collect();
        assert!(draws.iter().all(|value| value.is_finite()));
        let mean: f64 = draws.iter().sum::<f64>() / draws.len() as f64;
        assert!(
            mean.abs() < 0.2,
            "the draws are centred on zero, mean {mean}"
        );
        let variance: f64 = draws
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / draws.len() as f64;
        assert!(
            (variance - 1.0).abs() < 0.15,
            "the draws are standard normal, variance {variance}"
        );

        let mut left = Rng::new(7);
        let mut right = Rng::new(7);
        for _ in 0..32 {
            assert_eq!(left.next_u64(), right.next_u64());
            assert_eq!(left.next_unit(), right.next_unit());
        }
        let mut bounded = Rng::new(11);
        for _ in 0..512 {
            let unit = bounded.next_unit();
            assert!(
                unit >= 0.0 && unit < 1.0,
                "the unit variate stays in [0, 1): {unit}"
            );
        }
        // The seed is read from the clock and urandom; all a test can say is that it
        // produces a generator that works.
        let mut seeded = Rng::new(startup_seed());
        assert!(seeded.next_unit() < 1.0);
        assert!(seeded.next_normal().is_finite());
    }

    #[test]
    fn exploration_is_off_at_zero_temperature_and_still_a_simplex_when_hot() {
        let sleeve: BTreeMap<String, f64> = DEFAULT_PAPER_STRATEGIES
            .iter()
            .map(|id| (id.to_string(), 1.0 / DEFAULT_PAPER_STRATEGIES.len() as f64))
            .collect();
        let mut cold = Rng::new(3);
        assert_eq!(
            explore(&sleeve, 0.0, &mut cold),
            sleeve,
            "no exploration means the evolved weights exactly"
        );

        let mut warm = Rng::new(3);
        let drawn = explore(&sleeve, DEFAULT_EXPLORATION_TEMP, &mut warm);
        assert_eq!(drawn.len(), sleeve.len());
        assert_sleeve_is_a_simplex_inside_the_band(&drawn);
        let mut again = Rng::new(3);
        assert_eq!(
            explore(&sleeve, DEFAULT_EXPLORATION_TEMP, &mut again),
            drawn,
            "the seed makes the draw reproducible"
        );

        let mut hot = Rng::new(5);
        assert_sleeve_is_a_simplex_inside_the_band(&explore(&sleeve, 1.0, &mut hot));
    }

    #[test]
    fn a_wild_sleeve_is_projected_onto_the_band_and_the_simplex() {
        let mut wild: BTreeMap<String, f64> = DEFAULT_PAPER_STRATEGIES
            .iter()
            .enumerate()
            .map(|(index, id)| (id.to_string(), if index == 0 { 50.0 } else { 1.0e-6 }))
            .collect();
        clamp_and_renormalise(&mut wild);
        assert_sleeve_is_a_simplex_inside_the_band(&wild);

        let mut empty: BTreeMap<String, f64> = BTreeMap::new();
        clamp_and_renormalise(&mut empty);
        assert!(
            empty.is_empty(),
            "an empty sleeve is left alone, not divided by zero"
        );
    }

    // -- online hedge weight evolution ----------------------------------------

    #[test]
    fn a_rule_that_earned_its_bar_gains_share_and_one_that_lost_it_loses_it() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let even = 1.0 / DEFAULT_PAPER_STRATEGIES.len() as f64;
        for id in DEFAULT_PAPER_STRATEGIES {
            assert!(
                (state.strategy_weights[id].weight - even).abs() < 1e-12,
                "{id} starts at an even share"
            );
        }

        let cost = flip_cost_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, FALLBACK_SPREAD_BPS);
        assert!(
            (cost - 19.0).abs() < 1e-12,
            "a leg costs 15 + 3 + half of 2 bps"
        );

        // Both rules entered on an earlier bar and hold over the one that just closed, so
        // each earns or loses the real bar return with no flip friction between them.
        let rising = two_bars("BTCEUR_4H", 100.0, 102.0, at);
        let falling = two_bars("BTCEUR_4H", 100.0, 98.0, at);
        let history = [Signal::Enter, Signal::Hold];

        let winner = evolve_shadow_with_signals(
            &mut state,
            DEFAULT_PAPER_STRATEGIES[0],
            "BTC-EUR",
            &rising,
            &history,
            cost,
        )
        .expect("a new bar evolves");
        let loser = evolve_shadow_with_signals(
            &mut state,
            DEFAULT_PAPER_STRATEGIES[1],
            "BTC-EUR",
            &falling,
            &history,
            cost,
        )
        .expect("a new bar evolves");

        assert!(winner.was_long && winner.now_long && !winner.flipped);
        assert!(
            (winner.shadow_return_bps - 200.0).abs() < 1e-9,
            "two euros on a hundred is 200 bps, got {}",
            winner.shadow_return_bps
        );
        assert!((loser.shadow_return_bps + 200.0).abs() < 1e-9);
        assert!(
            (winner.risk_adjusted - MAX_RISK_ADJUSTED).abs() < 1e-12,
            "one bar of volatility saturates the clamp"
        );
        assert!((loser.risk_adjusted + MAX_RISK_ADJUSTED).abs() < 1e-12);

        let won = state.strategy_weights[DEFAULT_PAPER_STRATEGIES[0]].weight;
        let lost = state.strategy_weights[DEFAULT_PAPER_STRATEGIES[1]].weight;
        assert!(
            won > even,
            "the rule that earned went up: {won} against {even}"
        );
        assert!(
            lost < even,
            "the rule that lost went down: {lost} against {even}"
        );
        assert!(
            (won - even * (HEDGE_ETA * MAX_RISK_ADJUSTED).exp()).abs() < 1e-12,
            "the update is the multiplicative one: {won}"
        );
        assert!(
            (lost - even * (-HEDGE_ETA * MAX_RISK_ADJUSTED).exp()).abs() < 1e-12,
            "the update is the multiplicative one: {lost}"
        );
        assert!((winner.weight_after - won).abs() < 1e-12);
        assert!((winner.weight_before - even).abs() < 1e-12);

        // A stance flip pays the leg's friction, and earns nothing over the bar that
        // formed it: the rule was not long while that bar traded.
        let mut flipping =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let opening = evolve_shadow_with_signals(
            &mut flipping,
            DEFAULT_PAPER_STRATEGIES[0],
            "BTC-EUR",
            &rising,
            &[Signal::Enter],
            cost,
        )
        .expect("the first stance is a flip");
        assert!(opening.flipped && opening.now_long && !opening.was_long);
        assert!(
            (opening.shadow_return_bps + cost).abs() < 1e-9,
            "going long pays the leg and earns nothing over the bar that formed it: {}",
            opening.shadow_return_bps
        );

        let exiting = evolve_shadow_with_signals(
            &mut flipping,
            DEFAULT_PAPER_STRATEGIES[0],
            "BTC-EUR",
            &two_bars("BTCEUR_4H", 102.0, 100.0, at + chrono::Duration::hours(4)),
            &[Signal::Enter, Signal::Exit],
            cost,
        )
        .expect("the newer candle evolves");
        assert!(exiting.flipped && !exiting.now_long && exiting.was_long);
        assert!(
            (exiting.shadow_return_bps - (-2.0 / 102.0 * 10_000.0 - cost)).abs() < 1e-9,
            "the bar was earned and the exit leg was paid: {}",
            exiting.shadow_return_bps
        );
    }

    #[test]
    fn a_repeated_poll_of_the_same_candle_never_counts_it_twice() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let cost = flip_cost_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, FALLBACK_SPREAD_BPS);
        let id = DEFAULT_PAPER_STRATEGIES[0];
        let bars = two_bars("BTCEUR_4H", 100.0, 102.0, at);
        let entered = [Signal::Enter];

        let first = evolve_shadow_with_signals(&mut state, id, "BTC-EUR", &bars, &entered, cost);
        assert!(first.is_some(), "the newest candle is read once");
        let after_first = state.strategy_weights[id].clone();

        // A four-hour candle is read every fifteen minutes: nine more polls of the very
        // same bar must change nothing at all.
        for _ in 0..9 {
            let again =
                evolve_shadow_with_signals(&mut state, id, "BTC-EUR", &bars, &entered, cost);
            assert!(again.is_none(), "the same candle is not read twice");
        }
        assert_eq!(
            state.strategy_weights[id], after_first,
            "the book is untouched"
        );
        assert_eq!(after_first.updates, 1);
        assert_eq!(
            after_first.shadow_last_bar_ts["BTC-EUR"],
            bars.last().expect("the fixture has a bar").timestamp
        );
        assert!(
            after_first.shadow_in_position["BTC-EUR"],
            "the rule went long"
        );

        // The next candle is a new bar and is read: the rule entered on the candle before
        // it and is holding over this one.
        let later = two_bars("BTCEUR_4H", 102.0, 104.0, at + chrono::Duration::hours(4));
        let holding = [Signal::Enter, Signal::Hold];
        let second = evolve_shadow_with_signals(&mut state, id, "BTC-EUR", &later, &holding, cost)
            .expect("the newer candle evolves");
        assert!(second.was_long, "the first candle put the rule long");
        assert!(!second.flipped);
        assert_eq!(state.strategy_weights[id].updates, 2);
        assert!(
            (second.shadow_return_bps - 2.0 / 102.0 * 10_000.0).abs() < 1e-9,
            "the newer bar is priced off the older close: {}",
            second.shadow_return_bps
        );
    }

    #[test]
    fn the_sleeve_stays_inside_the_band_under_repeated_evolution() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let cost = flip_cost_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, FALLBACK_SPREAD_BPS);

        for round in 0..40 {
            // Eight hours apart, so every round is a genuinely newer candle than the last
            // and none of them is skipped by the once-per-bar guard.
            let stamp = at + chrono::Duration::hours(8 * round as i64);
            for (index, id) in DEFAULT_PAPER_STRATEGIES.iter().enumerate() {
                let drift = 1.0 + (round as f64) / 100.0;
                let bars = if round % 2 == index % 2 {
                    two_bars("BTCEUR_4H", 100.0, 100.0 + drift, stamp)
                } else {
                    two_bars("BTCEUR_4H", 100.0, 100.0 - drift, stamp)
                };
                let signal = match index % 3 {
                    0 => Signal::Enter,
                    1 => Signal::Hold,
                    _ => Signal::Exit,
                };
                evolve_shadow_with_signals(&mut state, id, "BTC-EUR", &bars, &[signal], cost);
            }

            let mut projected = shares(&state);
            clamp_and_renormalise(&mut projected);
            for (id, weight) in &projected {
                state
                    .strategy_weights
                    .get_mut(id)
                    .expect("the roster")
                    .weight = *weight;
            }
            assert_sleeve_is_a_simplex_inside_the_band(&projected);
        }
        for evolution in state.strategy_weights.values() {
            assert_eq!(evolution.updates, 40, "one update per candle");
            assert!(evolution.ewma_return.is_finite() && evolution.ewma_vol.is_finite());
            assert!(evolution.ewma_vol >= 0.0);
            assert!(evolution.shadow_cum_return.is_finite());
        }
    }

    // -- the shadow stance and the folded conviction --------------------------

    #[test]
    fn rule_in_position_folds_enter_hold_exit_like_backtest() {
        assert!(!rule_in_position(&[]), "no history is no stance");
        assert!(rule_in_position(&[Signal::Enter]));
        assert!(!rule_in_position(&[Signal::Exit]));
        assert!(
            !rule_in_position(&[Signal::Hold]),
            "a bare hold says nothing"
        );
        assert!(rule_in_position(&[
            Signal::Enter,
            Signal::Hold,
            Signal::Hold
        ]));
        assert!(!rule_in_position(&[
            Signal::Enter,
            Signal::Hold,
            Signal::Exit
        ]));
        assert!(!rule_in_position(&[Signal::Exit, Signal::Hold]));
        assert!(rule_in_position(&[
            Signal::Exit,
            Signal::Enter,
            Signal::Hold
        ]));
    }

    #[test]
    fn cold_start_hold_after_prior_enter_tracks_long_and_scores_bar_return() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let even = 1.0 / DEFAULT_PAPER_STRATEGIES.len() as f64;
        let cost = flip_cost_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, FALLBACK_SPREAD_BPS);
        let id = DEFAULT_PAPER_STRATEGIES[5];

        // The shape read wrong live: the rule entered an earlier bar of the same archive and
        // is only holding over the bar that just closed, on a market the shadow book has
        // never seen before.
        let bars = bars_from_closes("ETHEUR_4H", &[100.0, 99.0, 96.0], at);
        let signals = [Signal::Enter, Signal::Hold, Signal::Hold];
        let reading = evolve_shadow_with_signals(&mut state, id, "ETH-EUR", &bars, &signals, cost)
            .expect("the first closed bar evolves");
        let earned = (96.0 - 99.0) / 99.0 * 10_000.0;

        assert!(
            reading.was_long,
            "the rule was long before the book saw this market"
        );
        assert!(reading.now_long, "holding after an enter is still long");
        assert!(
            !reading.flipped,
            "a stance the rule never left is not a flip"
        );
        assert!(
            (reading.shadow_return_bps - earned).abs() < 1e-9,
            "the closed bar's real return is scored, not a flat zero: {}",
            reading.shadow_return_bps
        );
        assert!(
            earned < 0.0,
            "the drop the rule held through is its loss: {earned}"
        );
        assert!(
            state.strategy_weights[id].shadow_in_position["ETH-EUR"],
            "the book records the rule long, which is what the sleeve reads"
        );
        let weight = state.strategy_weights[id].weight;
        assert!(
            weight < even,
            "the rule that lost the bar lost share: {weight}"
        );
        assert_eq!(state.strategy_weights[id].updates, 1);
    }

    #[test]
    fn hold_after_exit_stays_flat_and_adds_zero_conviction() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let cost = flip_cost_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, FALLBACK_SPREAD_BPS);
        let id = DEFAULT_PAPER_STRATEGIES[5];

        let bars = two_bars("ETHEUR_4H", 100.0, 97.0, at);
        let signals = [Signal::Exit, Signal::Hold];
        let reading = evolve_shadow_with_signals(&mut state, id, "ETH-EUR", &bars, &signals, cost)
            .expect("the closed bar evolves");

        assert!(!reading.was_long, "the fold of a prior exit is flat");
        assert!(!reading.now_long, "and a hold after it stays flat");
        assert!(!reading.flipped);
        assert_eq!(
            reading.shadow_return_bps, 0.0,
            "a flat rule earns nothing over the bar"
        );
        assert!(
            !rule_in_position(&signals),
            "so the rule adds no long conviction to the sleeve"
        );
        assert!(
            !state.strategy_weights[id].shadow_in_position["ETH-EUR"],
            "and the book records it flat"
        );
        assert_eq!(state.strategy_weights[id].updates, 1);
    }

    #[test]
    fn existing_stuck_false_state_self_heals_to_true_on_next_bar_when_rule_holds_long() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let cost = flip_cost_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, FALLBACK_SPREAD_BPS);
        let id = DEFAULT_PAPER_STRATEGIES[5];

        // A book written while the newest stance alone was read: it had seen this market and
        // recorded a rule that was holding long as flat.
        let evolution = state.strategy_weights.get_mut(id).expect("the roster");
        evolution
            .shadow_in_position
            .insert("ETH-EUR".to_string(), false);
        evolution
            .shadow_last_bar_ts
            .insert("ETH-EUR".to_string(), at);

        let bars = two_bars("ETHEUR_4H", 99.0, 96.0, at);
        let signals = [Signal::Enter, Signal::Hold];
        let reading = evolve_shadow_with_signals(&mut state, id, "ETH-EUR", &bars, &signals, cost)
            .expect("the newer candle evolves");
        assert!(
            reading.now_long,
            "the fold of the history says the rule is long"
        );
        assert!(
            !reading.was_long,
            "the stuck false is what the book believed"
        );
        assert!(
            reading.flipped,
            "so the healing bar pays the leg it never paid before"
        );
        assert!(
            (reading.shadow_return_bps - (-cost)).abs() < 1e-9,
            "a rule the book believed flat earns 0 over the bar and pays one leg of entry friction: {}",
            reading.shadow_return_bps
        );
        assert!(
            state.strategy_weights[id].shadow_in_position["ETH-EUR"],
            "the book heals to long on the next closed bar"
        );
    }

    #[test]
    fn the_sleeve_counts_only_the_rules_whose_folded_stance_is_long() {
        let at = now();
        let bars = fixture_bars(
            "BTCEUR_4H",
            600,
            at - chrono::Duration::hours(2400),
            chrono::Duration::hours(4),
            7,
        );
        let evidence = vec![MarketEvidence::new("BTC-EUR", "BTCEUR_4H", bars.clone())];
        let mut state = PaperAutoState::fresh(
            1_000.0,
            DEFAULT_FEE_BPS,
            DEFAULT_SLIPPAGE_BPS,
            DEFAULT_EXPLORATION_TEMP,
            at,
        );
        let report = run_cycle(&mut state, &evidence, 1, at, 11).expect("the cycle runs");
        let market = &report.thought.markets[0];
        let votes = &market.votes;

        let ids: Vec<String> = DEFAULT_PAPER_STRATEGIES
            .iter()
            .map(|id| id.to_string())
            .collect();
        let catalogue = Registry::builtin();
        let selected = catalogue.select(&ids).expect("the roster selects");
        for vote in votes {
            let rule = selected
                .iter()
                .find(|candidate| candidate.id() == vote.strategy.as_str())
                .expect("the roster voted");
            assert_eq!(
                vote.shadow_in_position,
                rule_in_position(&rule.signals(&bars)),
                "{}'s folded stance is what the sleeve reads",
                vote.strategy
            );
        }

        let counted: f64 = votes
            .iter()
            .filter(|vote| vote.shadow_in_position)
            .map(|vote| vote.effective_weight * vote.target_fraction)
            .sum();
        assert!(
            (market.long_weight - counted).abs() < 1e-12,
            "conviction is the folded stance and nothing else"
        );
        let wanting_in = votes.iter().filter(|vote| vote.shadow_in_position).count();
        assert!(
            report
                .thought
                .thinking
                .iter()
                .any(|line| line.contains(&format!("{wanting_in} of the 6 rules want in"))),
            "the narrative counts the same rules the conviction counts"
        );
    }

    // -- the factor adjustment and the fee hurdle -----------------------------

    #[test]
    fn the_factor_adjustment_trims_size_exactly_as_the_wire_asks() {
        let plain = factor_adjustment(EventRisk::Low, Some(50.0), 0.0, 0.0);
        assert_eq!(plain.multiplier, 1.0);
        assert!(plain.notes.is_empty());
        assert!(plain.contrarian_note.is_none());

        let risky = factor_adjustment(EventRisk::High, Some(50.0), 0.0, 0.0);
        assert!(
            (risky.multiplier - 0.50).abs() < 1e-12,
            "high event risk halves the size: {}",
            risky.multiplier
        );
        assert_eq!(risky.notes.len(), 1);

        let elevated = factor_adjustment(EventRisk::Elevated, Some(50.0), 0.0, 0.0);
        assert!((elevated.multiplier - 0.75).abs() < 1e-12);

        let greedy = factor_adjustment(EventRisk::Low, Some(EXTREME_GREED), 0.0, 0.0);
        assert!(
            (greedy.multiplier - 0.75).abs() < 1e-12,
            "extreme greed trims the size: {}",
            greedy.multiplier
        );
        assert!(greedy.contrarian_note.is_none());

        let fearful = factor_adjustment(EventRisk::Low, Some(EXTREME_FEAR), 0.0, 0.0);
        assert_eq!(fearful.multiplier, 1.0, "fear alone does not trim the size");
        assert!(
            fearful.contrarian_note.is_some(),
            "but it does say only a confirmed exit sells"
        );

        let crowded = factor_adjustment(EventRisk::Low, Some(50.0), CROWDED_FUNDING_BPS + 0.1, 0.0);
        assert!(
            (crowded.multiplier - 0.80).abs() < 1e-12,
            "crowded longs trim the size"
        );
        let at_hurdle = factor_adjustment(EventRisk::Low, Some(50.0), CROWDED_FUNDING_BPS, 0.0);
        assert_eq!(
            at_hurdle.multiplier, 1.0,
            "funding exactly at the hurdle does not trim"
        );

        let bearish = factor_adjustment(EventRisk::Low, Some(50.0), 0.0, BEARISH_NEWS_SCORE);
        assert!(
            (bearish.multiplier - 0.80).abs() < 1e-12,
            "bearish headlines trim the size"
        );

        let everything = factor_adjustment(EventRisk::High, Some(95.0), 20.0, -0.9);
        assert!(
            (everything.multiplier - MIN_FACTOR_MULTIPLIER).abs() < 1e-12,
            "everything at once is floored rather than multiplied into nothing: {}",
            everything.multiplier
        );
        assert_eq!(everything.notes.len(), 4);

        let silent = factor_adjustment(EventRisk::Low, None, 0.0, 0.0);
        assert_eq!(
            silent.multiplier, 1.0,
            "a feed that did not answer leaves the size alone"
        );
    }

    #[test]
    fn fear_is_only_a_tailwind_when_the_event_risk_is_low() {
        // Extreme fear with a clean wire and low event risk is a bounded contrarian buy.
        let clean = factor_adjustment_full(&FactorInputs {
            event_risk: EventRisk::Low,
            sentiment_value: Some(10.0),
            news_score: -0.20,
            ..Default::default()
        });
        assert!(
            (clean.multiplier - 1.10).abs() < 1e-12,
            "fear with a clean wire grows the size: {}",
            clean.multiplier
        );
        assert!(clean.contrarian_note.is_some());

        // The very same fear under high event risk is only a caution: the half-size stands and
        // the fear adds nothing, because leaning into a market the wire says is about to move on
        // an event is exactly what the tailwind must never do.
        let risky = factor_adjustment_full(&FactorInputs {
            event_risk: EventRisk::High,
            sentiment_value: Some(10.0),
            news_score: -0.20,
            ..Default::default()
        });
        assert!(
            (risky.multiplier - 0.50).abs() < 1e-12,
            "high event risk halves the size and the fear adds nothing: {}",
            risky.multiplier
        );
        assert!(
            risky.contrarian_note.is_some(),
            "the contrarian caution is set whatever the event risk"
        );
    }

    #[test]
    fn a_fully_clean_wire_clamps_at_the_maximum_size() {
        // Fear tailwind, squeeze funding, a bullish wire and a bid-heavy book all fire at once.
        let squeeze = factor_adjustment_full(&FactorInputs {
            event_risk: EventRisk::Low,
            sentiment_value: Some(10.0),
            funding_rate_bps: -5.0,
            news_score: 0.60,
            basis_bps: None,
            book_imbalance: Some(0.50),
            change_24h_pct: None,
            recommended_regime: Some("neutral"),
        });
        assert!(
            (squeeze.multiplier - MAX_FACTOR_MULTIPLIER).abs() < 1e-12,
            "tailwinds together are capped, not multiplied without limit: {}",
            squeeze.multiplier
        );
        assert!(squeeze.contrarian_note.is_some());
    }

    #[test]
    fn a_frothy_and_extended_market_is_trimmed_once_not_twice() {
        let both = factor_adjustment_full(&FactorInputs {
            event_risk: EventRisk::Low,
            sentiment_value: Some(50.0),
            funding_rate_bps: 0.0,
            news_score: 0.0,
            basis_bps: Some(30.0),
            book_imbalance: Some(-0.50),
            change_24h_pct: Some(7.0),
            recommended_regime: Some("vol_spike"),
        });
        let expected = 0.85 * 0.90 * 0.85; // frothy basis, ask wall, and ONE spike penalty
        assert!(
            (both.multiplier - expected).abs() < 1e-12,
            "the volatility warning is counted once: {} against {expected}",
            both.multiplier
        );
        assert_eq!(both.notes.len(), 3, "{:?}", both.notes);

        // Removing the regime still trims for the extended day, by exactly the same amount.
        let change_only = factor_adjustment_full(&FactorInputs {
            event_risk: EventRisk::Low,
            sentiment_value: Some(50.0),
            funding_rate_bps: 0.0,
            news_score: 0.0,
            basis_bps: Some(30.0),
            book_imbalance: Some(-0.50),
            change_24h_pct: Some(7.0),
            recommended_regime: Some("neutral"),
        });
        assert!(
            (change_only.multiplier - both.multiplier).abs() < 1e-12,
            "the regime and the day move are one warning, so dropping the regime changes nothing"
        );

        // And trimming for the regime alone, with no extended day, is the same penalty again.
        let regime_only = factor_adjustment_full(&FactorInputs {
            event_risk: EventRisk::Low,
            sentiment_value: Some(50.0),
            funding_rate_bps: 0.0,
            news_score: 0.0,
            basis_bps: Some(30.0),
            book_imbalance: Some(-0.50),
            change_24h_pct: None,
            recommended_regime: Some("vol_spike"),
        });
        assert!(
            (regime_only.multiplier - both.multiplier).abs() < 1e-12,
            "the spike regime alone still trims once"
        );
    }

    #[test]
    fn a_market_never_holds_more_than_its_share_even_at_full_factor() {
        // Full conviction and the largest allowed multiplier still cannot exceed MAX_MARKET_SHARE.
        let capped = plan_exposure(1.0, MAX_FACTOR_MULTIPLIER, "clear", 1_000.0, 2, 0.0);
        assert!(
            (capped.gross_target_eur - 500.0).abs() < 1e-9,
            "the gross target is capped at half the equity: {}",
            capped.gross_target_eur
        );
        assert!(
            (capped.target_eur - 500.0).abs() < 1e-9,
            "and so is the live target: {}",
            capped.target_eur
        );
        assert!(capped.max_market_share <= MAX_MARKET_SHARE + 1e-12);

        // Standing aside for too little conviction beats any factor.
        let timid = plan_exposure(0.10, MAX_FACTOR_MULTIPLIER, "clear", 1_000.0, 2, 300.0);
        assert_eq!(
            timid.target_eur, 0.0,
            "a conviction below the floor stands aside even at 1.25x"
        );
    }

    #[test]
    fn headlines_are_kept_to_the_top_three_and_truncated_on_a_char_boundary() {
        let mut ctx = test_context(100.0, 2.0, 50.0, 0.0, 0.0, EventRisk::Low);
        // A title far longer than the cap, built from multi-byte characters so a naive byte
        // cut would split a glyph or panic.
        let long_title = "é".repeat(200);
        let mut headlines = vec![scored_headline(&long_title, "utf8.com", -0.30, &["hack"])];
        headlines.extend((0..4).map(|index| {
            scored_headline(
                &format!("Headline {index}"),
                &format!("src{index}.com"),
                0.1 * index as f64,
                &[],
            )
        }));
        ctx.news.headlines = headlines;

        let digests = extract_headlines(Some(&ctx));
        assert_eq!(
            digests.len(),
            MAX_THOUGHT_HEADLINES,
            "only the top three survive"
        );
        assert_eq!(
            digests[0].title.chars().count(),
            MAX_HEADLINE_TITLE_CHARS,
            "the long title is cut to exactly the cap on a char boundary"
        );
        assert!(digests[0].title.ends_with("..."));
        assert!(
            digests[0].title.chars().all(|c| c == 'é' || c == '.'),
            "the cut never splits a multi-byte glyph"
        );
        assert_eq!(digests[0].source, "utf8.com");
        assert_eq!(digests[0].risk_hits, vec!["hack".to_string()]);
        assert_eq!(digests[1].title, "Headline 0");

        // A short title is left exactly as it was.
        assert_eq!(truncate_title("short"), "short");
        assert_eq!(truncate_title(""), "");
    }

    #[test]
    fn market_thought_reads_an_older_state_without_the_new_fields() {
        let at = now();
        let bars = fixture_bars(
            "BTCEUR_4H",
            600,
            at - chrono::Duration::hours(2400),
            chrono::Duration::hours(4),
            7,
        );
        let mut ctx = test_context(100.0, 2.0, 50.0, 0.0, 0.0, EventRisk::Low);
        ctx.news.headlines = vec![
            scored_headline("Bitcoin ETF inflow approval", "coindesk.com", 0.5, &[]),
            scored_headline(
                "Exchange hack drains reserves",
                "cointelegraph.com",
                -0.5,
                &["hack"],
            ),
        ];
        let evidence = vec![MarketEvidence {
            market: "BTC-EUR".to_string(),
            symbol: "BTCEUR_4H".to_string(),
            bars,
            context: Some(ctx),
            notes: Vec::new(),
        }];
        let mut state = PaperAutoState::fresh(
            1_000.0,
            DEFAULT_FEE_BPS,
            DEFAULT_SLIPPAGE_BPS,
            DEFAULT_EXPLORATION_TEMP,
            at,
        );
        let report = run_cycle(&mut state, &evidence, 1, at, 11).expect("the cycle runs");
        let thought = &report.thought.markets[0];

        // The live reading carries the wider context through.
        assert_eq!(thought.top_headlines.len(), 2);
        assert_eq!(thought.top_headlines[0].source, "coindesk.com");
        assert_eq!(thought.recommended_regime, "neutral");
        assert!((thought.external_confidence - 1.0).abs() < 1e-12);
        assert_eq!(thought.book_imbalance, Some(0.0));

        // An older state that predates these fields still deserializes: every new field takes
        // its default rather than refusing to read.
        let mut value = serde_json::to_value(thought).expect("the thought serialises");
        for key in [
            "top_headlines",
            "book_imbalance",
            "change_24h_pct",
            "volume_24h_quote",
            "basis_bps",
            "sentiment_delta_7d",
            "external_score",
            "external_confidence",
            "recommended_regime",
        ] {
            value.as_object_mut().expect("an object").remove(key);
        }
        let older: MarketThought =
            serde_json::from_value(value).expect("an older thought without the new fields reads");
        assert!(older.top_headlines.is_empty());
        assert_eq!(older.book_imbalance, None);
        assert_eq!(older.change_24h_pct, None);
        assert_eq!(older.volume_24h_quote, None);
        assert_eq!(older.basis_bps, None);
        assert_eq!(older.sentiment_delta_7d, None);
        assert_eq!(older.external_score, 0.0);
        assert_eq!(older.external_confidence, 0.0);
        assert_eq!(older.recommended_regime, "");
    }

    /// A headline for the thinking record's extraction tests.
    fn scored_headline(
        title: &str,
        source: &str,
        score: f64,
        risk_hits: &[&str],
    ) -> crate::signals_ext::ScoredHeadline {
        use crate::signals_ext::ScoredHeadline;
        ScoredHeadline {
            title: title.to_string(),
            link: format!("https://{source}/story"),
            source: source.to_string(),
            published_at: None,
            relevance: 2.0,
            bullish_hits: Vec::new(),
            bearish_hits: Vec::new(),
            risk_hits: risk_hits.iter().map(|term| term.to_string()).collect(),
            score,
        }
    }

    #[test]
    fn the_fee_hurdle_gates_new_buys_and_only_the_rules_can_clear_the_book() {
        let live = 2.0 * (DEFAULT_FEE_BPS + DEFAULT_SLIPPAGE_BPS) + FALLBACK_SPREAD_BPS;
        assert!(
            (live - 38.0).abs() < 1e-12,
            "36 bps of friction plus a 2 bps spread: {live}"
        );
        assert_eq!(fee_gate(live * 1.30, live), "clear");
        assert_eq!(
            fee_gate(live * 1.25, live),
            "tight",
            "an edge exactly at the clear margin is only tight"
        );
        assert_eq!(fee_gate(live * 1.10, live), "tight");
        assert_eq!(
            fee_gate(live, live),
            "blocked",
            "an edge that only matches the cost buys nothing"
        );
        assert_eq!(fee_gate(live * 0.90, live), "blocked");
        assert_eq!(fee_gate(0.0, live), "blocked", "no evidence is no edge");

        let share = (1.0_f64 / 2.0_f64).min(MAX_MARKET_SHARE);
        assert!((share - 0.50).abs() < 1e-12);

        let standing = plan_exposure(0.80, 1.0, "clear", 1_000.0, 2, 0.0);
        assert!(
            (standing.target_eur - 400.0).abs() < 1e-9,
            "half the book at 0.8 conviction"
        );
        assert!((standing.gross_target_eur - standing.target_eur).abs() < 1e-12);

        let halved = plan_exposure(0.80, 0.50, "clear", 1_000.0, 2, 0.0);
        assert!(
            (halved.target_eur - 200.0).abs() < 1e-9,
            "high event risk halves the size"
        );

        let timid = plan_exposure(0.10, 1.0, "clear", 1_000.0, 2, 200.0);
        assert_eq!(
            timid.target_eur, 0.0,
            "too little conviction means standing aside"
        );
        assert!(timid.reason.contains("stands aside"));

        let blocked_flat = plan_exposure(0.80, 1.0, "blocked", 1_000.0, 2, 0.0);
        assert_eq!(
            blocked_flat.target_eur, 0.0,
            "a blocked hurdle buys nothing"
        );
        assert!(
            blocked_flat.gross_target_eur > 0.0,
            "but the sleeve still wanted the size"
        );

        let blocked_holding = plan_exposure(0.80, 1.0, "blocked", 1_000.0, 2, 200.0);
        assert_eq!(
            blocked_holding.target_eur, 200.0,
            "a blocked hurdle freezes exposure rather than liquidating it"
        );
    }

    // -- paper execution ------------------------------------------------------

    #[test]
    fn a_paper_buy_pays_the_offer_plus_slippage_plus_fee_and_never_overspends() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let book = flat_book();

        let bought = apply_trade(
            &mut state,
            "BTC-EUR",
            book,
            500.0,
            at,
            "the sleeve wants in",
        )
        .expect("a 500 EUR target clears the band on a 1000 EUR book");
        assert_eq!(bought.side, "buy");
        assert_eq!(bought.market, "BTC-EUR");
        assert!((bought.mid_price - 100.0).abs() < 1e-12);
        assert!(
            (bought.fill_price - 100.01 * (1.0 + DEFAULT_SLIPPAGE_BPS / 10_000.0)).abs() < 1e-12,
            "the buy fills at the offer pushed further against it: {}",
            bought.fill_price
        );
        assert!(
            (bought.notional_eur - 500.0).abs() < 1e-9,
            "the quantity is sized off the fill: {}",
            bought.notional_eur
        );
        assert!(
            (bought.fee_eur - bought.quantity * bought.fill_price * (DEFAULT_FEE_BPS / 10_000.0))
                .abs()
                < 1e-12
        );
        assert!(
            (bought.slippage_eur - bought.quantity * (bought.fill_price - 100.0)).abs() < 1e-12
        );
        assert_eq!(bought.realised_pnl_eur, 0.0, "a buy realises nothing");

        assert!(
            state.cash_eur > 0.0,
            "cash never goes negative: {}",
            state.cash_eur
        );
        assert!((state.cash_eur - (1_000.0 - bought.notional_eur - bought.fee_eur)).abs() < 1e-9);
        assert!((state.total_fees_eur - bought.fee_eur).abs() < 1e-12);
        assert!((state.total_slippage_eur - bought.slippage_eur).abs() < 1e-12);
        assert_eq!(state.total_realised_pnl_eur, 0.0);
        assert_eq!(state.trades_count, 1);
        assert_eq!(state.recent_trades.len(), 1);
        assert_eq!(state.recent_trades[0].reason, "the sleeve wants in");

        let held = state
            .positions
            .get("BTC-EUR")
            .expect("the position is recorded");
        assert!((held.quantity - bought.quantity).abs() < 1e-12);
        assert!(
            (held.avg_entry_eur - bought.fill_price).abs() < 1e-12,
            "the fee sits apart from the entry price"
        );
        assert!(
            (held.unrealised_pnl_eur - (100.0 - held.avg_entry_eur) * held.quantity).abs() < 1e-9
        );
    }

    #[test]
    fn a_paper_sell_pays_the_bid_minus_slippage_minus_fee_and_records_the_realised_pnl() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let book = flat_book();
        let bought = apply_trade(&mut state, "BTC-EUR", book, 500.0, at, "in").expect("bought");
        let entry = state.positions["BTC-EUR"].avg_entry_eur;
        let cash_after_buy = state.cash_eur;

        let sold = apply_trade(
            &mut state,
            "BTC-EUR",
            book,
            0.0,
            at + chrono::Duration::hours(4),
            "the rules want out",
        )
        .expect("a full exit clears both the band and the floor");
        assert_eq!(sold.side, "sell");
        assert!(
            (sold.fill_price - 99.99 * (1.0 - DEFAULT_SLIPPAGE_BPS / 10_000.0)).abs() < 1e-12,
            "the sell fills at the bid pushed further against it: {}",
            sold.fill_price
        );
        assert!(
            (sold.quantity - bought.quantity).abs() < 1e-12,
            "the whole position went"
        );
        assert!((sold.slippage_eur - sold.quantity * (100.0 - sold.fill_price)).abs() < 1e-12);

        let fee = sold.quantity * sold.fill_price * (DEFAULT_FEE_BPS / 10_000.0);
        assert!((sold.fee_eur - fee).abs() < 1e-12);
        let realised = (sold.fill_price - entry) * sold.quantity;
        assert!(
            (sold.realised_pnl_eur - realised).abs() < 1e-12,
            "the realised pnl is the gross fill against entry (fees tracked separately): {}",
            sold.realised_pnl_eur
        );
        // Exact accounting identity: equity - initial == realised + unrealised - total_fees.
        let unrealised: f64 = state
            .positions
            .values()
            .map(|pos| pos.unrealised_pnl_eur)
            .sum();
        assert!(
            ((state.equity_eur() - state.initial_capital_eur)
                - (state.total_realised_pnl_eur + unrealised - state.total_fees_eur))
                .abs()
                < 1e-9,
            "equity delta must reconcile exactly with realised + unrealised - total_fees"
        );
        assert!(
            realised < 0.0,
            "buying at the offer and selling at the bid loses money: {realised}"
        );

        assert!(
            (state.cash_eur - (cash_after_buy + sold.notional_eur - sold.fee_eur)).abs() < 1e-9
        );
        assert!((state.total_realised_pnl_eur - realised).abs() < 1e-12);
        assert!(
            (state.total_fees_eur - bought.fee_eur - fee).abs() < 1e-12,
            "both legs are charged"
        );
        assert_eq!(state.trades_count, 2);
        assert_eq!(state.recent_trades.len(), 2);
        assert!(
            state.positions.is_empty(),
            "a full exit leaves no paper dust"
        );
    }

    #[test]
    fn the_no_trade_band_suppresses_a_tiny_weight_wiggle() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let book = flat_book();
        apply_trade(&mut state, "BTC-EUR", book, 500.0, at, "in").expect("bought");
        let held = state.notional_eur("BTC-EUR");
        let band = NO_TRADE_BAND * state.equity_eur();
        assert!(
            (band - 50.0).abs() < 1.0,
            "the band is 5% of equity: {band}"
        );

        let wiggle = apply_trade(
            &mut state,
            "BTC-EUR",
            book,
            held + 10.0,
            at + chrono::Duration::minutes(15),
            "a weight wiggle",
        );
        assert!(
            wiggle.is_none(),
            "a 10 EUR move on a 1000 EUR book is inside the {:.2} EUR band",
            band
        );
        assert_eq!(state.trades_count, 1, "nothing was filled");
        assert_eq!(state.recent_trades.len(), 1);

        let conviction = apply_trade(
            &mut state,
            "BTC-EUR",
            book,
            held + 100.0,
            at + chrono::Duration::minutes(30),
            "real conviction",
        );
        assert!(conviction.is_some(), "the band lets a real move through");
        assert_eq!(conviction.expect("filled").side, "buy");
        assert_eq!(state.trades_count, 2);
    }

    #[test]
    fn a_bankroll_too_small_for_the_floor_buys_nothing_and_keeps_its_cash() {
        let at = now();
        let book = flat_book();
        let mut dust = PaperAutoState::fresh(3.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let refused = apply_trade(&mut dust, "BTC-EUR", book, 500.0, at, "over-reach");
        assert!(
            refused.is_none(),
            "a 3 EUR bankroll cannot clear the 5 EUR floor"
        );
        assert!(dust.cash_eur > 0.0);
        assert_eq!(dust.trades_count, 0);
        assert!(dust.positions.is_empty());

        let mut small = PaperAutoState::fresh(10.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        let bought = apply_trade(&mut small, "BTC-EUR", book, 500.0, at, "over-reach")
            .expect("a 10 EUR bankroll can still afford the floor");
        assert!(
            small.cash_eur >= 0.0,
            "cash is never overspent, even on a greedy target: {}",
            small.cash_eur
        );
        assert!(
            small.total_fees_eur > 0.0,
            "the fee was charged on the capped fill"
        );
        assert!(
            (small.cash_eur + bought.notional_eur + bought.fee_eur - 10.0).abs() < 1e-9,
            "the bankroll is spent exactly once"
        );
        assert!(
            bought.notional_eur < 10.0,
            "the fill was capped by the bankroll, not by the target: {}",
            bought.notional_eur
        );
    }

    #[test]
    fn a_book_that_did_not_answer_falls_back_to_the_last_close() {
        let book = quote(None, 123.45);
        assert_eq!(book.mid, 123.45);
        assert_eq!(book.spread_bps, FALLBACK_SPREAD_BPS);
        assert!(book.stale, "a missing context is a stale book");
        assert!((book.ask - 123.45 * (1.0 + FALLBACK_SPREAD_BPS / 20_000.0)).abs() < 1e-9);
        assert!((book.bid - 123.45 * (1.0 - FALLBACK_SPREAD_BPS / 20_000.0)).abs() < 1e-9);
        assert!((book.round_trip_bps(DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS) - 38.0).abs() < 1e-12);
        assert!((book.buy_fill(3.0) - book.ask * 1.0003).abs() < 1e-12);
        assert!((book.sell_fill(3.0) - book.bid * 0.9997).abs() < 1e-12);
    }

    // -- triggers -------------------------------------------------------------

    #[test]
    fn the_watchlist_reports_the_exact_levels_the_next_trade_turns_on() {
        let at = now();
        let bars = fixture_bars(
            "BTCEUR_4H",
            600,
            at - chrono::Duration::hours(2400),
            chrono::Duration::hours(4),
            7,
        );
        let item = MarketEvidence::new("BTC-EUR", "BTCEUR_4H", bars);
        let last = item.last_close().expect("the fixture has a usable close");

        let watching = trigger_watch(&item, None);
        assert!(!watching.is_empty(), "the watchlist always names something");

        let entry = watching
            .iter()
            .find(|trigger| trigger.kind == "entry")
            .expect("the breakout level is watched");
        assert_eq!(entry.name, "BTC-EUR breakout level");
        assert!(
            (entry.current_value - last).abs() < 1e-9,
            "the close is what is measured"
        );
        assert!(entry.threshold_value > 0.0);
        assert!(
            (entry.distance_pct - (entry.threshold_value - last) / last * 100.0).abs() < 1e-9,
            "the distance is the move the close owes the level: {}",
            entry.distance_pct
        );
        assert_eq!(entry.met, last >= entry.threshold_value);

        let hurdle = watching
            .iter()
            .find(|trigger| trigger.threshold_value == MIN_DAILY_ATR_PCT)
            .expect("the volatility hurdle is watched");
        assert_eq!(hurdle.kind, "risk");
        assert!(hurdle.current_value > 0.0);
        assert!(
            (hurdle.distance_pct
                - (MIN_DAILY_ATR_PCT - hurdle.current_value) / hurdle.current_value * 100.0)
                .abs()
                < 1e-9
        );
        assert_eq!(hurdle.met, hurdle.current_value >= MIN_DAILY_ATR_PCT);

        assert!(
            watching.iter().any(|trigger| trigger.kind == "risk"),
            "the macro trend is watched too"
        );
        assert!(
            !watching.iter().any(|trigger| trigger.kind == "exit"),
            "a flat book quotes no trailing stop"
        );

        let held = PaperPosition {
            market: "BTC-EUR".to_string(),
            quantity: 1.0,
            avg_entry_eur: last,
            last_price_eur: last,
            unrealised_pnl_eur: 0.0,
            opened_at: at,
            peak_price_eur: last,
        };
        let with_stop = trigger_watch(&item, Some(&held));
        let stop = with_stop
            .iter()
            .find(|trigger| trigger.kind == "exit")
            .expect("holding a position quotes the Chandelier stop");
        assert!(
            !stop.met,
            "a peak at the close leaves the stop below the price"
        );
        assert!(stop.threshold_value < last);
        assert!(
            stop.distance_pct < 0.0,
            "the stop is {:.2}% below the close",
            stop.distance_pct
        );

        let deep = PaperPosition {
            market: "BTC-EUR".to_string(),
            quantity: 1.0,
            avg_entry_eur: last,
            last_price_eur: last,
            unrealised_pnl_eur: 0.0,
            opened_at: at,
            peak_price_eur: last * 3.0,
        };
        let breached = trigger_watch(&item, Some(&deep))
            .into_iter()
            .find(|trigger| trigger.kind == "exit")
            .expect("the stop is still watched");
        assert!(
            breached.met,
            "a peak three times the close is long through the trail"
        );
        assert!(
            breached.distance_pct > 0.0,
            "the close is already below the stop: {}",
            breached.distance_pct
        );

        let nearest = closest_trigger(&watching);
        assert!(
            nearest.is_none_or(|trigger| !trigger.met),
            "the closest trigger is one that has not fired"
        );
    }

    // -- the cycle and its persistence ---------------------------------------

    #[test]
    fn a_cycle_judges_the_roster_and_persists_across_two_cycles() {
        let at = now();
        let temp = tempfile::tempdir().expect("a temporary directory");
        let state_path = temp.path().join("paper-auto-state.json");
        let log_path = temp.path().join("thinking").join("paper-thinking.jsonl");
        let bars = fixture_bars(
            "BTCEUR_4H",
            600,
            at - chrono::Duration::hours(2400),
            chrono::Duration::hours(4),
            7,
        );
        let evidence = vec![MarketEvidence::new("BTC-EUR", "BTCEUR_4H", bars)];

        let mut state = PaperAutoState::fresh(
            1_000.0,
            DEFAULT_FEE_BPS,
            DEFAULT_SLIPPAGE_BPS,
            DEFAULT_EXPLORATION_TEMP,
            at,
        );
        let first = run_cycle(&mut state, &evidence, 1, at, 11).expect("the cycle runs");
        assert_eq!(first.cycle, 1);
        assert!(
            first.thought.paper_only,
            "the engine has no order path to lie about"
        );
        assert!(first.equity_eur.is_finite() && first.equity_eur > 0.0);
        assert!(
            state.cash_eur >= 0.0,
            "paper cash never goes negative: {}",
            state.cash_eur
        );
        assert_eq!(state.cycles, 1);
        assert!(state.last_thought.is_some());

        assert_eq!(first.thought.markets.len(), 1);
        let market = &first.thought.markets[0];
        assert_eq!(market.bars, 600);
        assert_eq!(market.symbol, "BTCEUR_4H");
        assert_eq!(market.votes.len(), DEFAULT_PAPER_STRATEGIES.len());
        assert_eq!(
            market.effective_weights.len(),
            DEFAULT_PAPER_STRATEGIES.len()
        );
        assert_sleeve_is_a_simplex_inside_the_band(&market.effective_weights);
        assert_sleeve_is_a_simplex_inside_the_band(&shares(&state));
        assert!(!market.triggers.is_empty());
        assert!(
            ["clear", "tight", "blocked"].contains(&market.fee_gate.as_str()),
            "the gate is one of the three: {}",
            market.fee_gate
        );
        assert_eq!(market.weight_deltas.len(), DEFAULT_PAPER_STRATEGIES.len());
        for delta in &market.weight_deltas {
            assert!(
                delta.after >= MIN_STRATEGY_WEIGHT - 1e-9
                    && delta.after <= MAX_STRATEGY_WEIGHT + 1e-9,
                "{} landed at {}",
                delta.strategy,
                delta.after
            );
            assert!(!delta.reason.is_empty());
        }

        // No live context, so the book is stale and the last archived close stands in.
        assert!(!market.book_answered);
        assert!(market
            .notes
            .iter()
            .any(|note| note.contains("book did not answer")));
        assert!((market.mid_price - market.last_close.expect("a close")).abs() < 1e-9);
        assert_eq!(
            market.event_risk, "low",
            "no context means the risk reads low"
        );
        assert!(market.factor_size_mult > 0.0);

        assert!(
            first
                .thought
                .thinking
                .iter()
                .any(|line| line.contains("paper money only")),
            "the narrative says what the engine is"
        );
        assert!(
            first
                .thought
                .thinking
                .iter()
                .any(|line| line.contains("round trip costs")),
            "the narrative prices the friction"
        );
        assert!(
            first.thought.thinking.iter().any(|line| {
                line.contains("stayed patient") || line.contains("EUR of cash left")
            }),
            "the narrative says what was done, or why it stayed patient"
        );

        for evolution in state.strategy_weights.values() {
            assert_eq!(evolution.updates, 1, "one candle, one update");
        }

        save_state(&state, &state_path).expect("the state writes");
        assert!(
            !temporary_sibling(&state_path).exists(),
            "the temporary file was renamed away, so no half-written state survives"
        );
        append_thought(&first.thought, &log_path).expect("the thinking appends");

        let mut reloaded = load_state(Some(state_path.as_path())).expect("the state reloads");
        assert_eq!(reloaded.version, STATE_VERSION);
        assert_eq!(reloaded.cycles, 1);
        assert!(reloaded.paper_only);
        assert_eq!(reloaded.cash_eur, state.cash_eur);
        assert_eq!(
            reloaded.strategy_weights.len(),
            state.strategy_weights.len()
        );
        for (id, got) in &reloaded.strategy_weights {
            let want = &state.strategy_weights[id];
            assert!((got.weight - want.weight).abs() < 1e-12);
            assert_eq!(got.updates, want.updates);
            assert_eq!(got.shadow_in_position, want.shadow_in_position);
            assert_eq!(got.shadow_last_bar_ts, want.shadow_last_bar_ts);
            for (mkt, got_close) in &got.shadow_last_close {
                let want_close = want.shadow_last_close[mkt];
                assert!((got_close - want_close).abs() < 1e-11);
            }
        }
        assert_eq!(
            reloaded
                .last_thought
                .as_ref()
                .expect("the last thought")
                .cycle,
            1
        );
        assert!(load_state(Some(&temp.path().join("absent.json"))).is_none());
        assert!(load_state(None).is_none());

        // The next cycle reads a newer candle and persists again.
        let mut later = evidence.clone();
        for bar in &mut later[0].bars {
            bar.timestamp += chrono::Duration::hours(4);
        }
        let second = run_cycle(
            &mut reloaded,
            &later,
            2,
            at + chrono::Duration::hours(4),
            11,
        )
        .expect("the second cycle runs");
        assert_eq!(second.cycle, 2);
        append_thought(&second.thought, &log_path).expect("the second thinking appends");

        assert_eq!(reloaded.cycles, 2);
        for evolution in reloaded.strategy_weights.values() {
            assert_eq!(evolution.updates, 2, "the newer candle is counted once");
        }
        let thoughts = read_recent_thoughts(Some(log_path.as_path()), THOUGHT_PAGE);
        assert_eq!(thoughts.len(), 2, "one JSONL line per cycle");
        assert_eq!(thoughts[0].cycle, 1);
        assert_eq!(thoughts[1].cycle, 2);
        assert_eq!(
            read_recent_thoughts(Some(log_path.as_path()), 1).len(),
            1,
            "the page is bounded"
        );
        assert!(read_recent_thoughts(None, THOUGHT_PAGE).is_empty());
        assert!(
            read_recent_thoughts(Some(&temp.path().join("absent.jsonl")), THOUGHT_PAGE).is_empty()
        );

        let raw = std::fs::read_to_string(&log_path).expect("the log reads");
        assert_eq!(
            raw.lines().count(),
            2,
            "one line per cycle, none of them blank"
        );
        assert!(raw.starts_with('{'), "the log opens with a json object");
        assert!(
            raw.trim_end().ends_with('}'),
            "and the last line closes one, newline notwithstanding"
        );
    }

    #[test]
    fn a_cycle_with_no_market_is_refused_rather_than_run() {
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, now());
        let error = run_cycle(&mut state, &[], 1, now(), 11).expect_err("nothing to read");
        assert!(error.to_string().contains("at least one market"));
    }

    #[test]
    fn a_state_that_is_not_the_engine_s_own_is_not_guessed_at() {
        let temp = tempfile::tempdir().expect("a temporary directory");
        let path = temp.path().join("paper-auto-state.json");
        std::fs::write(&path, "{ not json").expect("the junk writes");
        assert!(
            load_state(Some(&path)).is_none(),
            "a corrupt state reads as nothing"
        );

        std::fs::write(&path, "{\"version\": 99}").expect("a foreign version writes");
        assert!(
            load_state(Some(&path)).is_none(),
            "an older or newer state is refused"
        );

        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, now());
        state.cycles = 7;
        save_state(&state, &path).expect("the state writes");
        let reloaded = load_state(Some(&path)).expect("it reads back");
        assert_eq!(reloaded.cycles, 7);
        assert_eq!(reloaded.initial_capital_eur, 1_000.0);
        assert!(reloaded.paper_only);
    }

    #[test]
    fn the_thinking_log_is_trimmed_once_it_grows_past_the_cap() {
        let temp = tempfile::tempdir().expect("a temporary directory");
        let path = temp.path().join("paper-thinking.jsonl");
        let entry = ThoughtEntry {
            cycle: 1,
            at: now(),
            paper_only: true,
            equity_eur: 1_000.0,
            cash_eur: 1_000.0,
            total_realised_pnl_eur: 0.0,
            thinking: vec!["a long line".repeat(64)],
            markets: Vec::new(),
        };
        let line = serde_json::to_string(&entry).expect("the entry serialises");
        let repeats = (MAX_THOUGHT_LOG_BYTES / (line.len() as u64 + 1)) as usize + 8;
        let mut body = String::with_capacity(repeats * (line.len() + 1));
        for _ in 0..repeats {
            body.push_str(&line);
            body.push('\n');
        }
        std::fs::write(&path, &body).expect("a fat log writes");
        assert!(
            (std::fs::metadata(&path).expect("the metadata reads").len()) > MAX_THOUGHT_LOG_BYTES
        );

        append_thought(&entry, &path).expect("the append trims first");
        let remaining = std::fs::metadata(&path).expect("the metadata reads").len();
        assert!(
            remaining <= MAX_THOUGHT_LOG_BYTES,
            "the log is back under the cap: {remaining}"
        );
        let thoughts = read_recent_thoughts(Some(&path), THOUGHT_PAGE);
        assert_eq!(thoughts.len(), THOUGHT_PAGE, "the page is still bounded");
        assert_eq!(thoughts.last().expect("the newest").cycle, 1);
    }

    #[test]
    fn the_trade_history_is_bounded_and_the_drawdown_is_never_forgotten() {
        let at = now();
        let mut state =
            PaperAutoState::fresh(1_000.0, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS, 0.0, at);
        state.cash_eur = 800.0;
        settle(&mut state);
        assert!((state.max_drawdown_pct - 20.0).abs() < 1e-9);
        assert_eq!(state.peak_equity_eur, 1_000.0);

        state.cash_eur = 1_200.0;
        settle(&mut state);
        assert_eq!(state.peak_equity_eur, 1_200.0);
        assert!(
            (state.max_drawdown_pct - 20.0).abs() < 1e-9,
            "a new peak does not erase the old drawdown"
        );

        for index in 0..(MAX_RECENT_TRADES + 25) {
            record_trade(
                &mut state,
                PaperTrade {
                    timestamp: at,
                    market: "BTC-EUR".to_string(),
                    side: "buy".to_string(),
                    quantity: 1.0,
                    mid_price: 100.0,
                    fill_price: 100.0,
                    spread_bps: FALLBACK_SPREAD_BPS,
                    slippage_bps: DEFAULT_SLIPPAGE_BPS,
                    slippage_eur: 0.0,
                    fee_bps: DEFAULT_FEE_BPS,
                    fee_eur: 0.0,
                    notional_eur: 100.0,
                    realised_pnl_eur: 0.0,
                    reason: format!("trade-{index}"),
                },
            );
        }
        assert_eq!(state.recent_trades.len(), MAX_RECENT_TRADES);
        assert_eq!(
            state.recent_trades.first().expect("the oldest kept").reason,
            "trade-25",
            "the oldest trades are dropped first"
        );
        assert_eq!(
            state.recent_trades.last().expect("the newest").reason,
            format!("trade-{}", MAX_RECENT_TRADES + 24)
        );
    }

    fn test_context(
        mid: f64,
        spread_bps: f64,
        sentiment_value: f64,
        funding_bps: f64,
        news_score: f64,
        event_risk: EventRisk,
    ) -> ExternalContext {
        use crate::signals_ext::{
            FeedStatus, FundingContext, NewsContext, SentimentContext, VenueContext,
        };
        let half = spread_bps / 20_000.0;
        ExternalContext {
            market: "BTC-EUR".to_string(),
            symbol: "BTC".to_string(),
            venue: VenueContext {
                market: "BTC-EUR".to_string(),
                status: FeedStatus::Ok,
                detail: None,
                bid: Some(mid * (1.0 - half)),
                ask: Some(mid * (1.0 + half)),
                mid: Some(mid),
                spread_bps: Some(spread_bps),
                book_imbalance: Some(0.0),
                change_24h_pct: Some(0.0),
                volume_24h_quote: Some(1_000_000.0),
                maker_fee_bps: 15.0,
                taker_fee_bps: 25.0,
                maker_round_trip_bps: Some(30.0 + spread_bps),
                taker_round_trip_bps: Some(50.0 + spread_bps),
            },
            sentiment: SentimentContext {
                status: FeedStatus::Ok,
                detail: None,
                value: Some(sentiment_value),
                classification: Some("Test".to_string()),
                delta_7d: Some(0.0),
                samples: 7,
                sentiment_score: (sentiment_value - 50.0) / 50.0,
                contrarian_score: (50.0 - sentiment_value) / 50.0,
            },
            funding: FundingContext {
                symbol: "BTCUSDT".to_string(),
                status: FeedStatus::Ok,
                detail: None,
                last_funding_rate: Some(funding_bps / 10_000.0),
                funding_rate_bps: funding_bps,
                mark_price: Some(mid),
                index_price: Some(mid),
                basis_bps: Some(0.0),
                positioning_score: 0.0,
            },
            news: NewsContext {
                status: FeedStatus::Ok,
                detail: None,
                news_score,
                event_risk,
                event_risk_hits: 0,
                bullish_hits: 0,
                bearish_hits: 0,
                items_seen: 1,
                items_kept: 1,
                headlines: Vec::new(),
            },
            external_score: 0.0,
            confidence: 1.0,
            recommended_regime: "neutral",
            reasons: Vec::new(),
            as_of: now(),
        }
    }

    #[test]
    fn missing_market_data_preserves_open_position_instead_of_zero_fill_exit() {
        let at = now();
        let mut state = PaperAutoState::fresh(
            1_000.0,
            DEFAULT_FEE_BPS,
            DEFAULT_SLIPPAGE_BPS,
            DEFAULT_EXPLORATION_TEMP,
            at,
        );
        state.positions.insert(
            "BTC-EUR".to_string(),
            PaperPosition {
                market: "BTC-EUR".to_string(),
                quantity: 0.005,
                avg_entry_eur: 80_000.0,
                last_price_eur: 80_000.0,
                unrealised_pnl_eur: 0.0,
                opened_at: at,
                peak_price_eur: 80_000.0,
            },
        );
        state.cash_eur = 600.0;

        let empty_ev = vec![MarketEvidence::new("BTC-EUR", "BTC4H", Vec::new())];
        let report = run_cycle(&mut state, &empty_ev, 1, at, 42).expect("cycle succeeds degraded");
        assert!(report.trades.is_empty(), "must not liquidate on empty bars");
        assert!(
            state.positions.contains_key("BTC-EUR"),
            "position preserved"
        );
        assert_eq!(
            state.total_realised_pnl_eur, 0.0,
            "no fabricated -100% loss"
        );
        assert_eq!(report.thought.markets[0].action, "hold");
    }

    #[test]
    fn trim_thought_log_handles_multibyte_utf8_boundaries_without_panic() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("utf8-thoughts.jsonl");
        let line = "{\"cycle\":1,\"note\":\"BTC — extreme fear — hold — stay patient — ok\"}\n";
        let needed = (MAX_THOUGHT_LOG_BYTES as usize / line.len()) + 200;
        {
            let mut file = std::fs::File::create(&path).expect("create log");
            for _ in 0..needed {
                file.write_all(line.as_bytes()).expect("write line");
            }
        }
        trim_thought_log(&path).expect("UTF-8 safe trim must not panic");
        let trimmed = std::fs::read_to_string(&path).expect("trimmed file is valid UTF-8");
        assert!((trimmed.len() as u64) <= KEEP_THOUGHT_LOG_BYTES);
        assert!(trimmed.starts_with('{'));
        assert!(trimmed.ends_with('\n'));
    }

    #[test]
    fn quote_clamps_extreme_spread_and_apply_trade_rejects_invalid_prices_or_fees() {
        let at = now();
        let mut ctx = test_context(100.0, 50_000.0, 50.0, 0.0, 0.0, EventRisk::Low);
        ctx.venue.bid = Some(-10.0);
        ctx.venue.ask = Some(0.0);
        let q = quote(Some(&ctx), 100.0);
        assert!(
            q.is_valid(),
            "extreme spread clamped to keep positive bid/ask"
        );
        assert!(q.bid > 0.0 && q.ask > q.bid);
        assert!((q.spread_bps - MAX_SPREAD_BPS).abs() < 1e-9);

        let mut state = PaperAutoState::fresh(1_000.0, 15.0, 3.0, 0.1, at);
        let zero_q = quote(None, 0.0);
        assert!(!zero_q.is_valid());
        assert!(apply_trade(&mut state, "BTC-EUR", zero_q, 500.0, at, "zero").is_none());

        state.fee_bps = 15_000.0;
        let good_q = quote(None, 100.0);
        assert!(apply_trade(&mut state, "BTC-EUR", good_q, 500.0, at, "bad fee").is_none());
    }

    #[test]
    fn blocked_fee_gate_and_extreme_fear_contrarian_gate_are_enforced() {
        let at = now();
        let bars = fixture_bars(
            "BTC4H",
            120,
            at - chrono::Duration::hours(480),
            chrono::Duration::hours(4),
            17,
        );
        let mut state = PaperAutoState::fresh(1_000.0, 500.0, 200.0, 0.0, at);
        state.positions.insert(
            "BTC-EUR".to_string(),
            PaperPosition {
                market: "BTC-EUR".to_string(),
                quantity: 2.0,
                avg_entry_eur: 100.0,
                last_price_eur: 100.0,
                unrealised_pnl_eur: 0.0,
                opened_at: at,
                peak_price_eur: 100.0,
            },
        );
        state.cash_eur = 800.0;
        let ctx = test_context(500.0, 5.0, 50.0, 0.0, 0.0, EventRisk::Low);
        let ev = vec![MarketEvidence {
            market: "BTC-EUR".to_string(),
            symbol: "BTC4H".to_string(),
            bars: bars.clone(),
            context: Some(ctx),
            notes: Vec::new(),
        }];
        let report = run_cycle(&mut state, &ev, 1, at, 7).expect("cycle runs");
        assert!(
            !report.trades.iter().any(|t| t.side == "buy"),
            "blocked fee gate must never execute a buy even on large mid/close divergence"
        );

        let mut fearful_state = PaperAutoState::fresh(1_000.0, 15.0, 3.0, 0.0, at);
        let last_close = bars.last().unwrap().close;
        fearful_state.positions.insert(
            "BTC-EUR".to_string(),
            PaperPosition {
                market: "BTC-EUR".to_string(),
                quantity: 4.0,
                avg_entry_eur: last_close,
                last_price_eur: last_close,
                unrealised_pnl_eur: 0.0,
                opened_at: at,
                peak_price_eur: last_close,
            },
        );
        fearful_state.cash_eur = 200.0;
        let fear_ctx = test_context(last_close, 2.0, 10.0, 0.0, -0.5, EventRisk::High);
        let fear_ev = vec![MarketEvidence {
            market: "BTC-EUR".to_string(),
            symbol: "BTC4H".to_string(),
            bars,
            context: Some(fear_ctx),
            notes: Vec::new(),
        }];
        let fear_report = run_cycle(&mut fearful_state, &fear_ev, 1, at, 7).expect("fear cycle");
        if fear_report.thought.markets[0].long_weight >= MIN_LONG_WEIGHT {
            assert!(
                !fear_report.trades.iter().any(|t| t.side == "sell"),
                "extreme fear must suppress noise trims when rules remain long"
            );
        }

        let temp = tempfile::tempdir().expect("tempdir");
        let log_path = temp.path().join("t.jsonl");
        append_thought(&fear_report.thought, &log_path).expect("append");
        assert!(read_recent_thoughts(Some(log_path.as_path()), 0).is_empty());
    }

    #[test]
    fn default_paths_match_desk_sibling_layout() {
        let root = Path::new("/var/lib/lucina-trading/mybook");
        assert_eq!(
            default_beside_mybook(root, STATE_FILE_NAME),
            PathBuf::from("/var/lib/lucina-trading/paper-auto-state.json")
        );
        assert_eq!(
            default_beside_mybook(root, THINKING_LOG_NAME),
            PathBuf::from("/var/lib/lucina-trading/paper-thinking.jsonl")
        );
    }
}
