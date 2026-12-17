//! The proposer, and the only path that sends an order.
//!
//! Two readings make Lucina speak, and nothing else proposes. A meter at or above
//! +0.5 with nothing held makes a buy. A holding whose hold-check says exit — or a
//! meter at or below −0.5 — makes a sell of the whole position. The owner's own
//! order idea is a third kind, and it is the owner's, not Lucina's.
//!
//! An order leaves this process on exactly one path: `confirm`. That path re-checks
//! expiry, status and the venue, spends a hashed six digit code, takes the
//! placement mutex so nothing else is being sent, marks the proposal `sending`
//! before the request goes out, calls the venue once, and journals what came back.
//! An answer the venue cannot account for is `unknown`, and `unknown` is never
//! retried: the operator reconciles it from the working orders instead. A desk
//! killed between the write and the answer leaves the proposal `sending`, and no
//! path moves a `sending` proposal on either.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use lucina_trading_broker::bitvavo::{is_eur_market, normalize_market};
use lucina_trading_broker::BrokerError;
use lucina_trading_core::{
    Bar, ExecutionMode, Fill, MarketContext, OrderRequest, OrderStatus, OrderType, PortfolioState,
    Position, RiskDecision, Side, TimeValidity,
};
use lucina_trading_storage::{DeskPlacement, DeskProposal, WatchlistItem};
use lucina_trading_strategy::meter::read as read_meter;
use lucina_trading_strategy::registry::backtest as registry_backtest;
use lucina_trading_strategy::registry::Signal as RuleSignal;
use lucina_trading_strategy::{
    copenhagen_day, Action, BnfProfile, BnfStrategy, Holding, MeterConfig, MeterReading, Registry,
    RuleCosts, Strategy, Vote, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS,
};

use crate::commands::{self, IngestBitvavoRun, DEFAULT_BITVAVO_DAYS};
use crate::desk::venues::{self, Venue};
use crate::desk::{
    constant_time_eq, hex, later, new_confirm_code, new_id, random_bytes, Desk, DeskError,
    CONFIRM_TTL, DISCLAIMER, MAX_PLACED_PER_UTC_DAY, MAX_WRONG_CODES, PROPOSAL_TTL,
};
use crate::pnl;
use crate::yahoo;

/// The meter reading at or above which Lucina wants to buy.
pub const BUY_SCORE: f64 = 0.5;
/// The meter reading at or below which Lucina wants out, whatever the rules say.
pub const SELL_SCORE: f64 = -0.5;
/// The share of experimental capital one new position may take.
pub const BUY_CAP_SHARE: f64 = 0.10;
/// What a Trading 212 limit is priced at, either side of the last close.
pub const T212_BUY_PRICE: f64 = 1.002;
pub const T212_SELL_PRICE: f64 = 0.998;
/// How many proposals one read answers.
pub const PROPOSAL_PAGE: usize = 200;
/// The capital one consensus backtest starts from, as `lucina-trading strategies` does.
pub const BACKTEST_CAPITAL: f64 = 1_000.0;
/// The error a proposal carries once its approval is handed back because the code
/// was spent on guesses.
const WRONG_CODES_SPENT: &str = "three wrong codes: approve again";
/// The error a proposal carries once its approval is handed back because the code
/// it was issued with is spent or was never written down.
const CODE_GONE: &str = "the confirm code expired: approve again";

// ---------------------------------------------------------------------------
// Symbols
// ---------------------------------------------------------------------------

/// The MyBook key a watchlist item's bars live under.
///
/// Bitvavo markets are written `BTC-EUR` and the archive `ingest-bitvavo` builds
/// drops the dash, so the desk reads the same file that command wrote. Every other
/// venue's key is the symbol itself.
pub fn book_key(item: &WatchlistItem) -> String {
    if item.venue == venues::BITVAVO {
        item.symbol.replace('-', "")
    } else {
        item.symbol.clone()
    }
}

/// The Bitvavo market a symbol names, or `None` when it is not one.
pub fn bitvavo_market(symbol: &str) -> Option<String> {
    let normalized = normalize_market(symbol.trim()).ok()?;
    if is_eur_market(&normalized) {
        Some(normalized)
    } else {
        None
    }
}

/// Check one watchlist row the way the API does before it replaces the list.
pub fn validate_item(item: &WatchlistItem, registry: &Registry) -> Result<(), String> {
    let symbol = item.symbol.trim();
    if symbol.is_empty() || symbol.chars().count() > 64 {
        return Err("the symbol must name an instrument in 1 to 64 characters".to_string());
    }
    match item.venue.as_str() {
        venues::BITVAVO => {
            if bitvavo_market(symbol).is_none() {
                return Err(format!(
                    "'{symbol}' is not a Bitvavo EUR market such as BTC-EUR"
                ));
            }
        }
        venues::T212 => {}
        other => {
            return Err(format!(
                "'{other}' is not a venue; the desk holds bitvavo and t212"
            ))
        }
    }
    for id in &item.strategies {
        if registry.get(id).is_none() {
            return Err(format!(
                "'{id}' is not a rule the registry holds; it holds {}",
                registry.ids().join(", ")
            ));
        }
    }
    Ok(())
}

/// The rule the hold-check asks about, taken from the item's own BNF rule when it
/// names one and from the published baseline otherwise.
pub fn profile_for(item: &WatchlistItem) -> BnfProfile {
    if item.strategies.iter().any(|id| id == "bnf-crypto") {
        BnfProfile::Crypto
    } else {
        BnfProfile::Baseline
    }
}

// ---------------------------------------------------------------------------
// The hold-check
// ---------------------------------------------------------------------------

/// What the rules say about a position the owner already holds.
#[derive(Debug, Clone, PartialEq)]
pub struct HoldCheck {
    pub action: String,
    pub rationale: String,
    /// The protective stop, or `None` when the venue reported no cost basis to take it
    /// from. Bitvavo's spot balances carry an average price of `0.0`, and a stop of
    /// `0.0 - k * ATR` is a negative number that reads as a position already gone.
    pub stop: Option<f64>,
    pub stop_breached: bool,
    pub close: f64,
    /// The rules want the position gone: they said exit, or price is through the stop.
    pub exit: bool,
}

/// Ask the baseline rule about a holding, the way `lucina-trading hold-check` does.
///
/// The desk has no record of when a position was opened — a venue reports a
/// quantity and an average price and nothing else — so the holding is taken as
/// opened on the last bar. That reading lets the reversion and stop rules speak and
/// silences the horizon rule, rather than the other way round: a proposal to sell
/// is a decision about the owner's money and should not rest on an age the desk
/// invented.
///
/// A venue that reports no cost basis (`0.0`, or anything not a positive finite
/// price) gets the last close in its place for the rationale, so the reversion and
/// trend readings still have something to say, and no stop at all: with no entry
/// price there is nothing to measure a protective stop against, and inventing one
/// would read as a stop-loss exit the rules never called.
pub fn hold_check(
    bars: &[Bar],
    quantity: f64,
    average_price: f64,
    profile: BnfProfile,
) -> Option<HoldCheck> {
    let last = bars.len().checked_sub(1)?;
    let bar = &bars[last];
    let cost_basis = average_price.is_finite() && average_price > 0.0;
    let holding = Holding {
        quantity,
        average_price: if cost_basis {
            average_price
        } else {
            bar.close
        },
        opened_at_index: last,
    };
    let strategy = BnfStrategy::for_profile(profile);
    let params = strategy.params();
    let signal = strategy.signal(bars, last, Some(&holding))?;
    let stop = cost_basis.then(|| params.protective_stop(bars, &holding));
    let stop_breached = stop.is_some_and(|stop| bar.close <= stop);
    Some(HoldCheck {
        action: action_name(&signal.action),
        rationale: signal.rationale,
        stop,
        stop_breached,
        close: bar.close,
        exit: matches!(signal.action, Action::Exit { .. }) || stop_breached,
    })
}

fn action_name(action: &Action) -> String {
    match action {
        Action::Nothing => "nothing".to_string(),
        Action::Enter { .. } => "enter".to_string(),
        Action::Exit { reason, .. } => reason.as_str().to_string(),
    }
}

// ---------------------------------------------------------------------------
// The meter
// ---------------------------------------------------------------------------

/// The gauge for one item, at the costs the command line charges by default.
pub fn meter_reading(symbol: &str, bars: &[Bar], strategies: &[&dyn Strategy]) -> MeterReading {
    let config = MeterConfig {
        fee_bps: DEFAULT_FEE_BPS,
        slippage_bps: DEFAULT_SLIPPAGE_BPS,
        ..Default::default()
    };
    read_meter(symbol, bars, strategies, &config)
}

/// The three votes that took a side hardest, hardest first.
pub fn top_votes(reading: &MeterReading) -> Vec<String> {
    let mut votes: Vec<&Vote> = reading
        .components
        .iter()
        .flat_map(|part| part.votes.iter())
        .filter(|vote| vote.answered() && vote.vote != 0.0)
        .collect();
    votes.sort_by(|left, right| {
        right
            .vote
            .abs()
            .partial_cmp(&left.vote.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    votes
        .iter()
        .take(3)
        .map(|vote| format!("{} {} ({:+.0})", vote.indicator, vote.reason, vote.vote))
        .collect()
}

pub fn rule_costs() -> RuleCosts {
    RuleCosts {
        fee_bps: DEFAULT_FEE_BPS,
        slippage_bps: DEFAULT_SLIPPAGE_BPS,
    }
}

fn signal_name(signal: RuleSignal) -> &'static str {
    match signal {
        RuleSignal::Enter => "enter",
        RuleSignal::Exit => "exit",
        RuleSignal::Hold => "hold",
    }
}

/// Every proposal says what it is and why, and always says what it is not.
fn rationale(
    reading: &MeterReading,
    picked: &[&dyn Strategy],
    bars: &[Bar],
    hold: Option<&HoldCheck>,
) -> Vec<String> {
    let mut lines = vec![format!("meter {} at {:+.3}", reading.label, reading.score)];
    for vote in top_votes(reading) {
        lines.push(format!("vote {vote}"));
    }
    let costs = rule_costs();
    for strategy in picked {
        let result = registry_backtest(*strategy, bars, BACKTEST_CAPITAL, &costs);
        let verdict = result
            .edge
            .as_ref()
            .map(|edge| edge.verdict.as_str())
            .unwrap_or("not judged");
        lines.push(format!(
            "rule {}: {}, edge: {verdict}",
            strategy.id(),
            signal_name(result.last_signal)
        ));
    }
    if let Some(hold) = hold {
        match hold.stop {
            Some(stop) => lines.push(format!(
                "hold-check {}: stop {:.4}, {} — {}",
                hold.action,
                stop,
                if hold.stop_breached {
                    "the last close is through it"
                } else {
                    "the stop is intact"
                },
                hold.rationale
            )),
            None => lines.push(format!(
                "hold-check {}: no stop to read — the venue reports no cost basis — {}",
                hold.action, hold.rationale
            )),
        }
    }
    lines.push(DISCLAIMER.to_string());
    lines
}

// ---------------------------------------------------------------------------
// What the owner holds
// ---------------------------------------------------------------------------

/// One position the venues report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Held {
    pub quantity: f64,
    pub average_price: f64,
}

/// Everything the risk engine needs that is not in the request itself.
struct BookState {
    mybook_available: bool,
    positions: Vec<Position>,
    holdings: BTreeMap<String, Held>,
    fills: Vec<Fill>,
}

/// Read the book once per pass, so a whole refresh does not ask every venue again.
async fn read_book(desk: &Desk) -> BookState {
    let health = desk.book().check_health();
    let mut positions = Vec::new();
    let mut holdings = BTreeMap::new();
    for venue in desk.venues().all() {
        if let Ok(reported) = venue.positions().await {
            for position in reported {
                if position.quantity > 0.0 {
                    holdings.insert(
                        position.symbol.clone(),
                        Held {
                            quantity: position.quantity,
                            average_price: position.average_price,
                        },
                    );
                }
                positions.push(position);
            }
        }
    }
    let fills = desk
        .with_journal(|journal| journal.load_fills())
        .unwrap_or_default();
    BookState {
        mybook_available: health.available,
        positions,
        holdings,
        fills,
    }
}

// ---------------------------------------------------------------------------
// The proposer
// ---------------------------------------------------------------------------

/// What one refresh may do beyond proposing.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefreshOptions {
    /// The owner asked for a protective stop beside every new buy. Never automatic.
    pub with_protective_stop: bool,
}

/// One thing Lucina wants to do, before the risk engine has seen it.
#[derive(Debug, Clone)]
struct Draft {
    side: Side,
    order_type: OrderType,
    quantity: f64,
    amount_quote: Option<f64>,
    limit_price: Option<f64>,
    stop_price: Option<f64>,
    estimated_value_eur: f64,
    currency: String,
    rationale: Vec<String>,
    meter_score: f64,
    meter_label: String,
    strategies: Vec<String>,
    /// The price the risk engine is told about: the meter's last close, or better.
    reference_price: Option<f64>,
    volume: f64,
}

/// Refresh every watchlist item's bars, then propose. This is what
/// `POST /api/proposals/refresh` runs.
pub async fn refresh(
    desk: &Desk,
    now: DateTime<Utc>,
    options: RefreshOptions,
) -> Result<Vec<DeskProposal>, DeskError> {
    let items = desk.watchlist();
    for item in &items {
        if let Err(error) = refresh_bars(desk, item, now).await {
            eprintln!(
                "warn: desk: bars for {} were not refreshed: {error}",
                item.symbol
            );
        }
    }
    decide(desk, now, options, &items).await
}

/// The timer's tick: let the expired proposals go, refresh the bars, and propose
/// once on each item whose daily bar is new.
pub async fn tick(desk: &Desk, now: DateTime<Utc>) -> Result<usize, DeskError> {
    desk.with_journal(|journal| journal.mark_expired(now))
        .map_err(DeskError::internal)?;
    let mut fresh: Vec<WatchlistItem> = Vec::new();
    for item in desk.watchlist() {
        if let Err(error) = refresh_bars(desk, &item, now).await {
            eprintln!(
                "warn: desk: bars for {} were not refreshed: {error}",
                item.symbol
            );
            continue;
        }
        if let Some(day) = last_bar_day(desk, &item) {
            if desk.note_bar(&item.symbol, day) {
                fresh.push(item);
            }
        }
    }
    Ok(decide(desk, now, RefreshOptions::default(), &fresh)
        .await?
        .len())
}

/// The date of the most recent archived bar, when there is one.
fn last_bar_day(desk: &Desk, item: &WatchlistItem) -> Option<chrono::NaiveDate> {
    desk.book()
        .load_bars(&book_key(item))
        .ok()?
        .last()
        .map(|bar| bar.timestamp.date_naive())
}

/// Refresh one item's bars through the ingest path the command line already uses.
///
/// Bitvavo's candles are a public endpoint, so no credential is read here; the EU
/// bars come from the same chart host `ingest-eu` reads, resolved through its own
/// instrument table so a ticker the table does not know is reported rather than
/// guessed at.
async fn refresh_bars(desk: &Desk, item: &WatchlistItem, now: DateTime<Utc>) -> Result<(), String> {
    match item.venue.as_str() {
        venues::BITVAVO => {
            if bitvavo_market(&item.symbol).is_none() {
                return Err(format!("'{}' is not a Bitvavo EUR market", item.symbol));
            }
            let run = IngestBitvavoRun {
                market: item.symbol.clone(),
                symbol: None,
                interval: commands::BITVAVO_INTERVAL.to_string(),
                days: DEFAULT_BITVAVO_DAYS,
                client: lucina_trading_broker::BitvavoClient::public(),
                paths: desk.paths().clone(),
                now,
            };
            commands::ingest_bitvavo(&run)
                .await
                .map(|_| ())
                .map_err(|error| error.to_string())
        }
        venues::T212 => {
            let instruments = yahoo::resolve_universe(&[item.symbol.clone()], &[])
                .map_err(|error| format!("'{}' has no chart mapping: {error}", item.symbol))?;
            let client = yahoo::YahooClient::new();
            let book = desk.book();
            commands::refresh_eu_bars(&client, &book, &instruments, yahoo::DEFAULT_RANGE)
                .await
                .map(|_| ())
                .map_err(|error| error.to_string())
        }
        other => Err(format!("'{other}' is not a venue")),
    }
}

/// Propose on every item given, journaling each one the risk engine lets stand.
async fn decide(
    desk: &Desk,
    now: DateTime<Utc>,
    options: RefreshOptions,
    items: &[WatchlistItem],
) -> Result<Vec<DeskProposal>, DeskError> {
    let book = read_book(desk).await;
    let mut made = Vec::new();
    for item in items {
        match propose_item(desk, item, &book, now, options).await {
            Ok(mut proposals) => made.append(&mut proposals),
            Err(error) => {
                eprintln!(
                    "warn: desk: {} was not proposed: {}",
                    item.symbol, error.message
                )
            }
        }
    }
    Ok(made)
}

/// Everything Lucina may want to do about one watchlist item.
async fn propose_item(
    desk: &Desk,
    item: &WatchlistItem,
    book: &BookState,
    now: DateTime<Utc>,
    options: RefreshOptions,
) -> Result<Vec<DeskProposal>, DeskError> {
    let venue = venues::named(desk.venues(), &item.venue)?;
    let key = book_key(item);
    let bars = desk
        .book()
        .load_bars(&key)
        .map_err(|error| DeskError::internal(format!("cannot read bars for {key}: {error}")))?;
    if bars.is_empty() {
        return Err(DeskError::internal(format!(
            "no archived bars for {} under {key}",
            item.symbol
        )));
    }
    // The registry holds `dyn Strategy`, which is neither `Send` nor `Sync`, so
    // everything that reads it is scoped to a block that ends before the await
    // below: a spawned task's future has to stay `Send`.
    let drafts: Vec<Draft> = {
        let registry = Registry::builtin();
        let picked = registry
            .select(&item.strategies)
            .map_err(DeskError::bad_request)?;
        let reading = meter_reading(&item.symbol, &bars, &picked);
        let ids: Vec<String> = picked
            .iter()
            .map(|strategy| strategy.id().to_string())
            .collect();
        let last_close = bars
            .last()
            .map(|bar| bar.close)
            .filter(|price| price.is_finite() && *price > 0.0);
        let volume = bars.last().map_or(0.0, |bar| bar.volume);
        let held = book.holdings.get(&item.symbol).copied();

        let mut drafts: Vec<Draft> = Vec::new();
        match held {
            None => {
                if reading.score >= BUY_SCORE {
                    let base = Draft {
                        side: Side::Buy,
                        order_type: OrderType::Market,
                        quantity: 0.0,
                        amount_quote: None,
                        limit_price: None,
                        stop_price: None,
                        estimated_value_eur: 0.0,
                        currency: order_currency(desk, venue),
                        rationale: rationale(&reading, &picked, &bars, None),
                        meter_score: reading.score,
                        meter_label: reading.label.to_string(),
                        strategies: ids.clone(),
                        reference_price: last_close,
                        volume,
                    };
                    if let Some(buy) = size_buy(desk, venue, base, last_close, &item.symbol) {
                        drafts.push(buy.clone());
                        if options.with_protective_stop {
                            if let Some(stop) = size_protective_stop(&buy, &bars, profile_for(item))
                            {
                                drafts.push(stop);
                            }
                        }
                    }
                }
            }
            Some(held) => {
                let check = hold_check(&bars, held.quantity, held.average_price, profile_for(item));
                let wants_exit =
                    check.as_ref().is_some_and(|check| check.exit) || reading.score <= SELL_SCORE;
                if wants_exit {
                    let mut sell = Draft {
                        side: Side::Sell,
                        order_type: OrderType::Market,
                        quantity: held.quantity,
                        amount_quote: None,
                        limit_price: None,
                        stop_price: None,
                        estimated_value_eur: held.quantity * last_close.unwrap_or(0.0),
                        currency: order_currency(desk, venue),
                        rationale: rationale(&reading, &picked, &bars, check.as_ref()),
                        meter_score: reading.score,
                        meter_label: reading.label.to_string(),
                        strategies: ids,
                        reference_price: last_close,
                        volume,
                    };
                    if size_sell(venue, &mut sell, last_close) {
                        drafts.push(sell);
                    }
                }
            }
        }
        drafts
    };

    let mut made = Vec::new();
    for draft in drafts {
        if let Some(proposal) = journal_draft(desk, item, draft, book, venue, now).await? {
            made.push(proposal);
        }
    }
    Ok(made)
}

/// The currency an order on this venue is written in.
fn order_currency(desk: &Desk, venue: &Venue) -> String {
    if venue.name == venues::BITVAVO {
        "EUR".to_string()
    } else {
        desk.policy()
            .base_currency()
            .unwrap_or("EUR")
            .to_ascii_uppercase()
    }
}

/// What one new position may spend: the smaller of the policy's position ceiling
/// and a tenth of the experimental capital.
fn buy_budget(policy: &lucina_trading_core::CapitalPolicy) -> Option<f64> {
    let capital = policy.experimental_capital?;
    let ceiling = policy.maximum_position_size?;
    let budget = ceiling.min(capital * BUY_CAP_SHARE);
    if budget.is_finite() && budget > 0.0 {
        Some(budget)
    } else {
        None
    }
}

/// Price a buy the way its venue asks for one: Bitvavo spends a quote amount on a
/// market order, Trading 212 rests a limit just above the last close.
fn size_buy(
    desk: &Desk,
    venue: &Venue,
    mut draft: Draft,
    last_close: Option<f64>,
    symbol: &str,
) -> Option<Draft> {
    let budget = buy_budget(desk.policy())?;
    if venue.name == venues::BITVAVO {
        draft.order_type = OrderType::Market;
        draft.quantity = 0.0;
        draft.amount_quote = Some(budget);
        draft.limit_price = None;
        draft.estimated_value_eur = budget;
        return Some(draft);
    }
    let last = last_close?;
    let limit = last * T212_BUY_PRICE;
    let quantity = desk.policy().floor_quantity(symbol, budget / limit);
    if !quantity.is_finite() || quantity <= 0.0 {
        return None;
    }
    draft.order_type = OrderType::Limit;
    draft.amount_quote = None;
    draft.quantity = quantity;
    draft.limit_price = Some(limit);
    draft.estimated_value_eur = quantity * limit;
    Some(draft)
}

/// Price a sell of the whole holding the same way, on the other side of the close.
fn size_sell(venue: &Venue, draft: &mut Draft, last_close: Option<f64>) -> bool {
    if !draft.quantity.is_finite() || draft.quantity <= 0.0 {
        return false;
    }
    if venue.name == venues::BITVAVO {
        draft.order_type = OrderType::Market;
        draft.limit_price = None;
        draft.estimated_value_eur = draft.quantity * last_close.unwrap_or(0.0);
        return true;
    }
    let limit = match last_close {
        Some(last) if last.is_finite() && last > 0.0 => last * T212_SELL_PRICE,
        _ => return false,
    };
    draft.order_type = OrderType::Limit;
    draft.limit_price = Some(limit);
    draft.estimated_value_eur = draft.quantity * limit;
    true
}

/// A protective stop for a buy the owner asked for, as its own proposal.
///
/// Separate rather than attached because an order the venue holds is an order the
/// owner can see, cancel and be billed for; a stop that arrived inside another
/// order would be neither.
fn size_protective_stop(buy: &Draft, bars: &[Bar], profile: BnfProfile) -> Option<Draft> {
    let last = bars.len().checked_sub(1)?;
    let bar = &bars[last];
    if bar.close <= 0.0 || !bar.close.is_finite() {
        return None;
    }
    let quantity = if buy.quantity > 0.0 {
        buy.quantity
    } else {
        buy.amount_quote.unwrap_or(0.0) / bar.close
    };
    if !quantity.is_finite() || quantity <= 0.0 {
        return None;
    }
    let holding = Holding {
        quantity,
        average_price: bar.close,
        opened_at_index: last,
    };
    let strategy = BnfStrategy::for_profile(profile);
    let stop = strategy.params().protective_stop(bars, &holding);
    if !stop.is_finite() || stop <= 0.0 {
        return None;
    }
    Some(Draft {
        side: Side::Sell,
        order_type: OrderType::Stop,
        quantity,
        amount_quote: None,
        limit_price: None,
        stop_price: Some(stop),
        estimated_value_eur: quantity * stop,
        currency: buy.currency.clone(),
        rationale: {
            let mut lines = buy.rationale.clone();
            lines.push(format!(
                "protective stop {:.4} below a {:.4} close, asked for by the owner",
                stop, bar.close
            ));
            lines
        },
        meter_score: buy.meter_score,
        meter_label: buy.meter_label.clone(),
        strategies: buy.strategies.clone(),
        reference_price: buy.reference_price,
        volume: buy.volume,
    })
}

/// Cost one draft, decide it, and journal it — unless the key already has an open
/// proposal, which is the rule that keeps one proposal per (symbol, venue, side).
#[allow(clippy::too_many_arguments)]
async fn journal_draft(
    desk: &Desk,
    item: &WatchlistItem,
    draft: Draft,
    book: &BookState,
    venue: &Venue,
    now: DateTime<Utc>,
) -> Result<Option<DeskProposal>, DeskError> {
    let side = draft.side.as_str().to_string();
    let already_open = desk
        .with_journal(|journal| {
            journal.mark_expired(now)?;
            journal.load_proposals(Some("open"), PROPOSAL_PAGE)
        })
        .map_err(DeskError::internal)?
        .into_iter()
        .any(|open| open.symbol == item.symbol && open.venue == item.venue && open.side == side);
    if already_open {
        return Ok(None);
    }

    let id = new_id("prop").map_err(DeskError::internal)?;
    let request = build_request(&id, &item.symbol, &draft, now);
    let reference = venue
        .last_price(&item.symbol)
        .await
        .or(draft.reference_price);
    let decision = evaluate(desk, &request, venue, book, reference, draft.volume, now);

    let proposal = DeskProposal {
        id,
        created_at: now,
        updated_at: now,
        expires_at: later(now, PROPOSAL_TTL),
        status: "open".to_string(),
        symbol: item.symbol.clone(),
        venue: item.venue.clone(),
        side,
        order_type: draft.order_type.as_str().to_string(),
        quantity: if draft.quantity > 0.0 {
            Some(draft.quantity)
        } else {
            None
        },
        amount_quote: draft.amount_quote,
        limit_price: draft.limit_price,
        stop_price: draft.stop_price,
        estimated_value_eur: draft.estimated_value_eur,
        rationale: draft.rationale,
        meter_score: draft.meter_score,
        meter_label: draft.meter_label,
        strategies: draft.strategies,
        risk_decision: if decision.is_approved() {
            "accept"
        } else {
            "reject"
        }
        .to_string(),
        risk_reasons: decision
            .rejections()
            .iter()
            .map(|r| r.to_string())
            .collect(),
        order: None,
        error: None,
    };
    desk.with_journal(|journal| journal.save_proposal(&proposal))
        .map_err(DeskError::internal)?;
    Ok(Some(proposal))
}

/// The order request a proposal turns into. Built once, here, so the thing the
/// risk engine saw and the thing the venue receives are the same bytes.
fn build_request(id: &str, symbol: &str, draft: &Draft, now: DateTime<Utc>) -> OrderRequest {
    OrderRequest {
        client_order_id: id.to_string(),
        symbol: symbol.to_string(),
        side: draft.side,
        order_type: draft.order_type,
        quantity: draft.quantity,
        limit_price: draft.limit_price,
        stop_price: draft.stop_price,
        amount_quote: draft.amount_quote,
        post_only: false,
        time_validity: TimeValidity::Day,
        currency: draft.currency.clone(),
        created_at: now,
    }
}

/// The request a stored proposal turns into at confirm time.
pub fn request_from_proposal(
    proposal: &DeskProposal,
    currency: &str,
    now: DateTime<Utc>,
) -> Result<OrderRequest, DeskError> {
    let side = match proposal.side.as_str() {
        "buy" => Side::Buy,
        "sell" => Side::Sell,
        other => {
            return Err(DeskError::internal(format!(
                "proposal {id} names side '{other}'",
                id = proposal.id
            )))
        }
    };
    let order_type: OrderType = serde_json::from_str(&format!("\"{}\"", proposal.order_type))
        .map_err(|error| {
            DeskError::internal(format!(
                "proposal {} names order type '{}': {error}",
                proposal.id, proposal.order_type
            ))
        })?;
    Ok(OrderRequest {
        client_order_id: proposal.id.clone(),
        symbol: proposal.symbol.clone(),
        side,
        order_type,
        quantity: proposal.quantity.unwrap_or(0.0),
        limit_price: proposal.limit_price,
        stop_price: proposal.stop_price,
        amount_quote: proposal.amount_quote,
        post_only: false,
        time_validity: TimeValidity::Day,
        currency: currency.to_string(),
        created_at: now,
    })
}

/// Cost one order against the policy, the book and the market as it stands now.
fn evaluate(
    desk: &Desk,
    request: &OrderRequest,
    venue: &Venue,
    book: &BookState,
    reference: Option<f64>,
    volume: f64,
    now: DateTime<Utc>,
) -> RiskDecision {
    let policy = desk.policy();
    let mode = if venue.is_live() {
        ExecutionMode::Live
    } else {
        ExecutionMode::Paper
    };
    let day = copenhagen_day(now);
    let orders_today = desk
        .with_journal(|journal| journal.load_orders())
        .map(|orders| {
            orders
                .into_iter()
                .filter(|entry| entry.mode == mode)
                .filter(|entry| copenhagen_day(entry.status.created_at) == day)
                .count() as u32
        })
        .unwrap_or(0);
    let realised_total = pnl::realised_pnl(&book.fills);
    let realised_today = pnl::realised_on(&book.fills, day);
    let breached = |ceiling: Option<f64>, realised: f64| {
        ceiling.map(|ceiling| -realised >= ceiling).unwrap_or(false)
    };
    let state = PortfolioState {
        mybook_durable_available: book.mybook_available,
        total_loss_breached: breached(policy.maximum_total_loss, realised_total),
        daily_loss_breached: breached(policy.maximum_daily_loss, realised_today),
        shutdown_active: false,
        orders_today,
        realised_pnl: realised_total,
        realised_pnl_today: realised_today,
        positions: book.positions.clone(),
    };
    let context = MarketContext {
        symbol: request.symbol.clone(),
        currency: request.currency.clone(),
        fx_rate_to_base: None,
        daily_volume: volume,
        spread_bps: policy.maximum_spread_bps,
        reference_price: reference,
        as_of: now,
    };
    desk.engine()
        .evaluate_order(mode, request, &state, &context)
}

// ---------------------------------------------------------------------------
// The owner's own order idea
// ---------------------------------------------------------------------------

/// Read a number the owner wrote, refusing anything that is not a positive finite
/// figure rather than rounding a guess into an order.
fn positive(body: &Value, field: &str) -> Result<Option<f64>, DeskError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| DeskError::bad_request(format!("'{field}' must be a number")))?;
            if !number.is_finite() || number <= 0.0 {
                return Err(DeskError::bad_request(format!(
                    "'{field}' must be a positive finite number"
                )));
            }
            Ok(Some(number))
        }
    }
}

fn text(body: &Value, field: &str) -> Result<String, DeskError> {
    body.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| DeskError::bad_request(format!("the body names no '{field}'")))
}

/// Turn the owner's own order idea into a proposal, costed like every other one.
pub async fn own_order(
    desk: &Desk,
    body: &Value,
    now: DateTime<Utc>,
) -> Result<DeskProposal, DeskError> {
    let symbol = text(body, "symbol")?;
    let venue_name = text(body, "venue")?;
    let item = WatchlistItem {
        symbol: symbol.clone(),
        venue: venue_name.clone(),
        strategies: desk
            .watchlist()
            .into_iter()
            .find(|entry| {
                entry.symbol.eq_ignore_ascii_case(&symbol)
                    && entry.venue.eq_ignore_ascii_case(&venue_name)
            })
            .map(|entry| entry.strategies)
            .unwrap_or_default(),
    };
    validate_item(&item, &Registry::builtin()).map_err(DeskError::bad_request)?;
    let venue = venues::named(desk.venues(), &venue_name)?;

    let side: Side = serde_json::from_value(body.get("side").cloned().unwrap_or(Value::Null))
        .map_err(|error| DeskError::bad_request(format!("'side' must be buy or sell: {error}")))?;
    let order_type: OrderType =
        serde_json::from_value(body.get("orderType").cloned().unwrap_or(Value::Null))
            .map_err(|error| DeskError::bad_request(format!("'orderType' is not one: {error}")))?;
    let quantity = positive(body, "quantity")?.unwrap_or(0.0);
    let amount_quote = positive(body, "amountQuote")?;
    let limit_price = positive(body, "limitPrice")?;
    let stop_price = positive(body, "stopPrice")?;
    if (quantity > 0.0) == amount_quote.is_some() {
        return Err(DeskError::bad_request(
            "an order sizes itself with quantity or amountQuote, never both and never neither",
        ));
    }

    // The book is read before anything that cannot cross an await is taken: a
    // registry holds `dyn Strategy`, which is not `Send`.
    let book = read_book(desk).await;
    let key = book_key(&item);
    let bars = desk.book().load_bars(&key).unwrap_or_default();
    // The registry is read and dropped before the journal await below: it holds
    // `dyn Strategy`, which is not `Send`, and an await in a spawned task needs it.
    let reading = {
        let registry = Registry::builtin();
        let picked = registry.select(&item.strategies).unwrap_or_default();
        meter_reading(&symbol, &bars, &picked)
    };
    let last_close = bars.last().map(|bar| bar.close);
    let currency = order_currency(desk, venue);
    let estimated = if let Some(amount) = amount_quote {
        amount
    } else if let Some(limit) = limit_price {
        quantity * limit
    } else {
        quantity * last_close.unwrap_or(0.0)
    };

    let draft = Draft {
        side,
        order_type,
        quantity,
        amount_quote,
        limit_price,
        stop_price,
        estimated_value_eur: estimated,
        currency,
        rationale: vec!["Your own order".to_string(), DISCLAIMER.to_string()],
        meter_score: reading.score,
        meter_label: reading.label.to_string(),
        strategies: item.strategies.clone(),
        reference_price: last_close,
        volume: bars.last().map_or(0.0, |bar| bar.volume),
    };
    journal_draft(desk, &item, draft, &book, venue, now)
        .await?
        .ok_or_else(|| {
            DeskError::conflict(format!(
                "there is already an open {} proposal for {symbol} on {venue_name}",
                side.as_str()
            ))
        })
}

// ---------------------------------------------------------------------------
// Approve, confirm, reject
// ---------------------------------------------------------------------------

/// The proposals the API answers, expired ones closed first.
pub fn list(
    desk: &Desk,
    status: Option<&str>,
    limit: usize,
) -> Result<Vec<DeskProposal>, DeskError> {
    desk.with_journal(|journal| {
        journal.mark_expired(Utc::now())?;
        journal.load_proposals(status, limit)
    })
    .map_err(DeskError::internal)
}

/// One proposal, or the refusal.
pub fn load(desk: &Desk, id: &str) -> Result<DeskProposal, DeskError> {
    desk.with_journal(|journal| journal.load_proposal(id))
        .map_err(DeskError::internal)?
        .ok_or_else(|| DeskError::not_found(format!("no proposal {id}")))
}

/// The proposal as the contract answers it.
pub fn proposal_json(proposal: &DeskProposal) -> Value {
    json!({
        "id": proposal.id,
        "createdAt": proposal.created_at,
        "expiresAt": proposal.expires_at,
        "status": proposal.status,
        "symbol": proposal.symbol,
        "venue": proposal.venue,
        "side": proposal.side,
        "orderType": proposal.order_type,
        "quantity": proposal.quantity,
        "amountQuote": proposal.amount_quote,
        "limitPrice": proposal.limit_price,
        "stopPrice": proposal.stop_price,
        "estimatedValueEur": proposal.estimated_value_eur,
        "rationale": proposal.rationale,
        "meter": { "score": proposal.meter_score, "label": proposal.meter_label },
        "strategies": proposal.strategies,
        "risk": {
            "decision": if proposal.risk_decision == "accept" { "accept" } else { "reject" },
            "reasons": proposal.risk_reasons,
        },
        "order": proposal.order,
        "error": proposal.error,
    })
}

/// Approve a proposal: re-cost it at a fresh price, then hand the owner a code.
///
/// Nothing is sent here. An approval mints a six digit code that is valid for one
/// minute and stored only as a salted hash, and moves the proposal to `approved`.
pub async fn approve(
    desk: &Desk,
    id: &str,
    now: DateTime<Utc>,
) -> Result<(DeskProposal, Value), DeskError> {
    let mut proposal = load(desk, id)?;
    if proposal.status != "open" {
        // An approval whose code is spent, or that was never written down, is not an
        // approval: the owner can ask again and be issued a fresh one. `save_approval`
        // keys on the proposal, so one proposal never holds two live codes at once.
        let spent = proposal.status == "approved"
            && match desk
                .with_journal(|journal| journal.load_approval(id))
                .map_err(DeskError::internal)?
            {
                None => true,
                Some((_, expires)) => expires <= now,
            };
        if proposal.status != "open" && !spent {
            return Err(DeskError::conflict(format!(
                "proposal {id} is {}, not open",
                proposal.status
            )));
        }
    }
    if proposal.expires_at <= now {
        expire(desk, id)?;
        return Err(DeskError::conflict(
            "the proposal expired six hours after it was made",
        ));
    }
    if proposal.risk_decision != "accept" {
        return Err(DeskError::conflict(format!(
            "the risk engine refused this proposal: {}",
            proposal.risk_reasons.join("; ")
        )));
    }
    let venue = venues::named(desk.venues(), &proposal.venue)?;
    if !venue.is_live() {
        return Err(DeskError::conflict(format!(
            "venue is not live: {} is {}",
            venue.name,
            venue.mode.as_str()
        )));
    }

    let request = request_from_proposal(&proposal, &order_currency(desk, venue), now)?;
    let book = read_book(desk).await;
    let key = book_key(&WatchlistItem {
        symbol: proposal.symbol.clone(),
        venue: proposal.venue.clone(),
        strategies: Vec::new(),
    });
    let bars = desk.book().load_bars(&key).unwrap_or_default();
    let archived = bars.last().map(|bar| bar.close);
    let reference = venue
        .last_price(&proposal.symbol)
        .await
        .or(archived)
        .or(proposal.limit_price);
    let decision = evaluate(
        desk,
        &request,
        venue,
        &book,
        reference,
        bars.last().map_or(0.0, |bar| bar.volume),
        now,
    );
    if !decision.is_approved() {
        let reasons: Vec<String> = decision
            .rejections()
            .iter()
            .map(|r| r.to_string())
            .collect();
        proposal.risk_decision = "reject".to_string();
        proposal.risk_reasons = reasons.clone();
        proposal.updated_at = now;
        let saved = proposal.clone();
        desk.with_journal(|journal| journal.save_proposal(&saved))
            .map_err(DeskError::internal)?;
        return Err(DeskError::conflict(format!(
            "the risk engine refuses this proposal at a fresh price: {}",
            reasons.join("; ")
        )));
    }

    let code = new_confirm_code().map_err(DeskError::internal)?;
    let salt = hex(&random_bytes(16).map_err(DeskError::internal)?);
    let expires_at = later(now, CONFIRM_TTL);
    desk.with_journal(|journal| {
        journal.save_approval(
            id,
            &format!("{salt}${}", code_hash(&salt, &code)),
            expires_at,
        )
    })
    .map_err(DeskError::internal)?;

    proposal.status = "approved".to_string();
    proposal.updated_at = now;
    proposal.risk_decision = "accept".to_string();
    proposal.risk_reasons = Vec::new();
    proposal.error = None;
    let saved = proposal.clone();
    desk.with_journal(|journal| journal.save_proposal(&saved))
        .map_err(DeskError::internal)?;

    Ok((proposal, json!({ "code": code, "expiresAt": expires_at })))
}

/// Spend a confirm code and place the order. The only path that sends anything.
pub async fn confirm(
    desk: &Desk,
    id: &str,
    code: &str,
    now: DateTime<Utc>,
) -> Result<(DeskProposal, Option<OrderStatus>), DeskError> {
    // One placement at a time, across every connection: two confirmations arriving
    // together must not become two orders.
    let _guard = desk.placement().lock().await;

    let mut proposal = load(desk, id)?;
    if proposal.status != "approved" {
        return Err(DeskError::conflict(format!(
            "proposal {id} is {}, not approved: a confirm code only places once",
            proposal.status
        )));
    }
    if proposal.expires_at <= now {
        expire(desk, id)?;
        return Err(DeskError::conflict(
            "the proposal expired six hours after it was made",
        ));
    }
    let venue = venues::named(desk.venues(), &proposal.venue)?;
    if !venue.is_live() {
        return Err(DeskError::conflict(format!(
            "venue is not live: {} is {}",
            venue.name,
            venue.mode.as_str()
        )));
    }

    let pending = desk
        .with_journal(|journal| journal.load_approval(id))
        .map_err(DeskError::internal)?;
    // An approval whose code is spent, or that was never written down, would leave the
    // proposal approved with nothing able to confirm it. It is handed back instead, so
    // the owner can approve again and be issued a fresh code.
    let Some((stored, _)) = pending.filter(|(_, expires)| *expires > now) else {
        reopen(desk, id, CODE_GONE, now)?;
        return Err(DeskError::conflict(CODE_GONE));
    };
    let (salt, digest) = stored.split_once('$').ok_or_else(|| {
        DeskError::conflict("the stored confirm code is not readable; approve the proposal again")
    })?;
    let presented = code_hash(salt, code.trim());
    if !constant_time_eq(digest.as_bytes(), presented.as_bytes()) {
        let spent = desk
            .with_journal(|journal| journal.note_wrong_code(id))
            .map_err(DeskError::internal)?;
        if spent < MAX_WRONG_CODES {
            return Err(DeskError::conflict(format!(
                "the confirm code does not match; nothing was sent ({MAX_WRONG_CODES} wrong \
                 codes spend the approval, {spent} spent)"
            )));
        }
        // The third wrong code clears the approval and hands the proposal back, so a
        // code guessed at in a loop cannot keep probing one that is already approved.
        reopen(desk, id, WRONG_CODES_SPENT, now)?;
        return Err(DeskError::conflict(WRONG_CODES_SPENT));
    }

    let placed_today = desk
        .with_journal(|journal| journal.placements_since(crate::desk::start_of_utc_day(now)))
        .map_err(DeskError::internal)?;
    if placed_today >= MAX_PLACED_PER_UTC_DAY {
        return Err(DeskError::conflict(format!(
            "{MAX_PLACED_PER_UTC_DAY} orders were already placed today; the desk places no more \
             until the UTC day turns"
        )));
    }

    // Built before anything is written down: a request the desk cannot make leaves
    // the proposal approved with its code intact, not stranded sending.
    let request = request_from_proposal(&proposal, &order_currency(desk, venue), now)?;

    // Sending is written down before the order goes out, in the same step that spends
    // the code: a desk killed in between then leaves a proposal that says it was
    // sending rather than one still marked approved, which the next confirm would hand
    // back and send a second time.
    proposal.status = "sending".to_string();
    proposal.updated_at = now;
    proposal.error = None;
    desk.with_journal(|journal| {
        journal.save_proposal(&proposal)?;
        journal.clear_approval(id)
    })
    .map_err(DeskError::internal)?;

    let outcome = match venue.place(&request).await {
        Ok(status) => ("placed", Some(status), None),
        // A request whose fate cannot be ruled out is never resent: the operator
        // reconciles it from the working orders.
        Err(BrokerError::OrderStateUnknown { client_order_id }) => (
            "unknown",
            None,
            Some(format!(
                "the venue did not answer for order {client_order_id}; it may or may not exist, \
                 and it was not sent again"
            )),
        ),
        Err(error) => ("failed", None, Some(error.to_string())),
    };

    proposal.status = outcome.0.to_string();
    proposal.updated_at = now;
    proposal.order = outcome.1.clone();
    proposal.error = outcome.2.clone();
    desk.with_journal(|journal| journal.save_proposal(&proposal))
        .map_err(DeskError::internal)?;
    desk.with_journal(|journal| {
        if let Some(status) = &outcome.1 {
            let mode = if venue.is_live() {
                ExecutionMode::Live
            } else {
                ExecutionMode::Paper
            };
            journal.record_order(mode, status)?;
        }
        journal.record_placement(&DeskPlacement {
            proposal_id: id.to_string(),
            placed_at: now,
            outcome: outcome.0.to_string(),
            order: outcome.1.clone(),
        })
    })
    .map_err(DeskError::internal)?;

    Ok((proposal, outcome.1))
}

/// Refuse a proposal without sending anything, and spend its code if it had one.
pub fn reject(desk: &Desk, id: &str, now: DateTime<Utc>) -> Result<DeskProposal, DeskError> {
    let mut proposal = load(desk, id)?;
    // A proposal that was sending has an order somewhere past this process, so
    // refusing it is not a refusal: the owner reconciles it from the open orders.
    if matches!(proposal.status.as_str(), "placed" | "sending" | "unknown") {
        return Err(DeskError::conflict(format!(
            "proposal {id} is {}: the order already left this process",
            proposal.status
        )));
    }
    proposal.status = "rejected".to_string();
    proposal.updated_at = now;
    let saved = proposal.clone();
    desk.with_journal(|journal| {
        journal.clear_approval(id)?;
        journal.save_proposal(&saved)?;
        Ok(())
    })
    .map_err(DeskError::internal)?;
    Ok(proposal)
}

/// Close an open proposal whose window has passed.
pub fn expire(desk: &Desk, id: &str) -> Result<(), DeskError> {
    desk.with_journal(|journal| {
        let Some(mut proposal) = journal.load_proposal(id)? else {
            return Ok(());
        };
        if proposal.status != "open" && proposal.status != "approved" {
            return Ok(());
        }
        proposal.status = "expired".to_string();
        proposal.updated_at = Utc::now();
        proposal.error = Some("the proposal expired before the owner confirmed it".to_string());
        journal.save_proposal(&proposal)?;
        journal.clear_approval(id)?;
        Ok(())
    })
    .map_err(|error| DeskError::internal(error.to_string()))?;
    Ok(())
}

/// Hand an approved proposal back to the owner: the approval is cleared and the
/// proposal goes back to `open` with `why` recorded on it, so it can be approved
/// again and issued a fresh code. Without this a spent or missing code would leave
/// the proposal approved with nothing able to confirm it.
fn reopen(desk: &Desk, id: &str, why: &str, now: DateTime<Utc>) -> Result<(), DeskError> {
    desk.with_journal(|journal| {
        let Some(mut proposal) = journal.load_proposal(id)? else {
            return Ok(());
        };
        journal.clear_approval(id)?;
        proposal.status = "open".to_string();
        proposal.updated_at = now;
        proposal.error = Some(why.to_string());
        journal.save_proposal(&proposal)
    })
    .map_err(|error| DeskError::internal(error.to_string()))?;
    Ok(())
}

/// The salted hash a confirm code is stored as.
///
/// The code itself is six digits and a journal is a readable file, so it is never
/// written down: a fresh salt per approval makes a stolen journal useless for
/// finding the code offline.
pub fn code_hash(salt: &str, code: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(salt.as_bytes());
    hasher.update(b"|");
    hasher.update(code.as_bytes());
    hex(&hasher.finalize())
}

/// Cancel one working order and report what the venue says about it now.
pub async fn cancel(
    desk: &Desk,
    venue_name: &str,
    order_id: &str,
) -> Result<OrderStatus, DeskError> {
    let venue = venues::named(desk.venues(), venue_name)?;
    venue.cancel(order_id).await.map_err(DeskError::internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use lucina_trading_broker::LiveAuthorization;
    use lucina_trading_core::{CapitalPolicy, RiskEngine};

    use crate::desk::{load_policy, DeskConfig, LoadedPolicy};

    fn bar(symbol: &str, day: i64, close: f64) -> Bar {
        Bar {
            symbol: symbol.to_string(),
            timestamp: chrono::DateTime::from_timestamp(day * 86_400, 0).expect("a valid day"),
            open: close,
            high: close + 0.5,
            low: close - 0.5,
            close,
            volume: 1_200_000.0,
            currency: Some("EUR".to_string()),
        }
    }

    #[test]
    fn the_book_key_drops_the_dash_only_for_a_bitvavo_market() {
        let market = WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: Vec::new(),
        };
        let ticker = WatchlistItem {
            symbol: "VWCEd_EQ".to_string(),
            venue: venues::T212.to_string(),
            strategies: Vec::new(),
        };
        assert_eq!(book_key(&market), "BTCEUR");
        assert_eq!(book_key(&ticker), "VWCEd_EQ");
    }

    #[test]
    fn a_watchlist_symbol_has_to_be_something_the_venue_can_trade() {
        let registry = Registry::builtin();
        let good = WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: vec!["sma-cross".to_string()],
        };
        assert!(validate_item(&good, &registry).is_ok());
        let not_a_market = WatchlistItem {
            symbol: "VWCEd_EQ".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: Vec::new(),
        };
        assert!(validate_item(&not_a_market, &registry).is_err());
        let unknown_venue = WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: "kraken".to_string(),
            strategies: Vec::new(),
        };
        assert!(validate_item(&unknown_venue, &registry).is_err());
        let unknown_rule = WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: vec!["not-a-rule".to_string()],
        };
        assert!(validate_item(&unknown_rule, &registry).is_err());
    }

    #[test]
    fn a_confirm_code_is_stored_only_as_a_hash() {
        let salt = hex(&[7u8; 16]);
        let hash = code_hash(&salt, "042813");
        assert_eq!(hash.len(), 64);
        assert!(!hash.contains("042813"));
        // A fresh salt makes the same code hash differently, so one row cannot be
        // compared against another proposal's.
        assert_ne!(hash, code_hash(&hex(&[8u8; 16]), "042813"));
        assert_eq!(hash, code_hash(&salt, "042813"));
    }

    // -- a desk a test can run ---------------------------------------------------

    /// A policy written for real money: every limit LIVE demands, one authorized
    /// instrument per venue, and the operator id Bitvavo requires on every order.
    const LIVE_POLICY: &str = r#"base_currency = "EUR"
experimental_capital = 1000.0
maximum_position_size = 250.0
maximum_daily_loss = 50.0
maximum_total_loss = 200.0
maximum_portfolio_exposure = 800.0
maximum_sector_exposure = 400.0
maximum_order_frequency_per_day = 20
minimum_liquidity_daily_volume = 1000.0
maximum_spread_bps = 50.0
live_authorized = true
authorized_instruments = ["BTC-EUR", "VWCEd_EQ"]

[venues.bitvavo]
operator_id = 4711
"#;

    /// The same policy with a position ceiling too small for the order these tests
    /// place, so the risk engine refuses it.
    const TIGHT_POLICY: &str = r#"base_currency = "EUR"
experimental_capital = 1000.0
maximum_position_size = 10.0
maximum_daily_loss = 50.0
maximum_total_loss = 200.0
maximum_portfolio_exposure = 800.0
maximum_sector_exposure = 400.0
maximum_order_frequency_per_day = 20
minimum_liquidity_daily_volume = 1000.0
maximum_spread_bps = 50.0
live_authorized = true
authorized_instruments = ["BTC-EUR"]

[venues.bitvavo]
operator_id = 4711
"#;

    fn dir() -> tempfile::TempDir {
        tempfile::tempdir().expect("a temporary directory")
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
            .expect("the mode applies");
    }

    #[cfg(not(unix))]
    fn set_mode(_path: &Path, _mode: u32) {}

    fn good_token(directory: &Path) -> PathBuf {
        let path = directory.join("desk-token");
        std::fs::write(&path, "0123456789abcdef0123456789abcdef\n").expect("the token writes");
        set_mode(&path, 0o600);
        path
    }

    /// The four credential files, in a directory a test owns. Writing them is what
    /// keeps a venue out of `off`, and the explicit directory is the last place the
    /// loader looks, so no test depends on what the machine running it happens to hold.
    fn secrets(directory: &Path) -> PathBuf {
        let dir = directory.join("secrets");
        std::fs::create_dir_all(&dir).expect("the secrets directory is made");
        for (name, value) in [
            ("bitvavo-api-key", "desk-test-key"),
            ("bitvavo-api-secret", "desk-test-secret"),
            ("trading212-api-key", "desk-test-key"),
            ("trading212-api-secret", "desk-test-secret"),
        ] {
            std::fs::write(dir.join(name), value).expect("a credential file writes");
        }
        dir
    }

    /// A desk's worth of temporary files. The directory is held so that dropping
    /// the sandbox removes all of it, even when a test panics on the way out.
    struct Sandbox {
        _temp: tempfile::TempDir,
        config: DeskConfig,
    }

    impl Sandbox {
        fn new(policy: &str, with_secrets: bool) -> Sandbox {
            let temp = dir();
            let policy_path = temp.path().join("policy.toml");
            std::fs::write(&policy_path, policy).expect("the policy writes");
            let config = DeskConfig {
                policy_path,
                bind: "127.0.0.1:0".to_string(),
                token_file: good_token(temp.path()),
                secrets_dir: with_secrets.then(|| secrets(temp.path())),
                paths: commands::Paths {
                    mybook: Some(temp.path().join("mybook")),
                    journal: Some(temp.path().join("journal.db")),
                },
                paper_state: None,
                paper_log: None,
                allow_non_loopback: false,
                json: false,
            };
            Sandbox {
                _temp: temp,
                config,
            }
        }

        fn loaded(&self) -> LoadedPolicy {
            load_policy(&self.config.policy_path).expect("the policy parses")
        }

        /// The desk over venues aimed at the two hosts a test chose.
        fn desk(&self, endpoints: (&str, &str)) -> Desk {
            let LoadedPolicy {
                policy,
                bitvavo_operator_id,
            } = self.loaded();
            let authorization =
                LiveAuthorization::from_engine(&RiskEngine::new(policy.clone())).ok();
            self.assemble(&policy, authorization, bitvavo_operator_id, endpoints)
        }

        /// The same venues with the live proof withheld, so both are paper: reads
        /// work and proposals can be made, but an approval is refused.
        fn paper_desk(&self, endpoints: (&str, &str)) -> Desk {
            let LoadedPolicy {
                policy,
                bitvavo_operator_id,
            } = self.loaded();
            self.assemble(&policy, None, bitvavo_operator_id, endpoints)
        }

        fn assemble(
            &self,
            policy: &CapitalPolicy,
            authorization: Option<LiveAuthorization>,
            operator_id: Option<i64>,
            endpoints: (&str, &str),
        ) -> Desk {
            let venues = venues::build_mocked(
                policy,
                authorization,
                operator_id,
                self.config.secrets_dir.as_deref(),
                endpoints,
            )
            .expect("the venues build");
            Desk::new_mocked(&self.config, venues).expect("the desk builds")
        }
    }

    /// Hosts nothing listens on, so a desk built without credentials cannot reach
    /// the network even if the machine running the tests happens to hold them.
    const NOWHERE: (&str, &str) = ("http://127.0.0.1:9", "http://127.0.0.1:9");

    /// One bar per day under the MyBook key the proposer reads. A risk decision is
    /// never taken on an empty book, and the liquidity floor comes from the last
    /// bar's volume.
    fn seed(desk: &Desk, key: &str, closes: &[f64]) {
        let bars: Vec<Bar> = closes
            .iter()
            .enumerate()
            .map(|(index, close)| bar(key, index as i64, *close))
            .collect();
        desk.book().upsert_bars(key, &bars).expect("the bars write");
    }

    /// A clean climb: enough trend for the gauge to take a side.
    fn ramp(count: usize) -> Vec<f64> {
        (0..count).map(|index| 100.0 + 2.0 * index as f64).collect()
    }

    /// A market that climbs with a little noise around the trend: enough trend for
    /// the gauge and the regime to take a side, without every oscillator reading
    /// the same thing a clean ramp does.
    fn climb(count: usize) -> Vec<f64> {
        (0..count)
            .map(|index| {
                let mid = 100.0 + 0.6 * index as f64;
                if index % 2 == 0 {
                    mid + 0.8
                } else {
                    mid - 0.8
                }
            })
            .collect()
    }

    /// The watchlist row a buy is proposed on. The consensus is the mean of the
    /// rules the row names, so naming one is what makes the gauge able to speak.
    fn buy_item() -> WatchlistItem {
        WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: vec!["sma-cross".to_string()],
        }
    }

    /// The owner's own order, in the body `POST /api/proposals` carries.
    fn buy_body() -> Value {
        json!({
            "symbol": "BTC-EUR",
            "venue": "bitvavo",
            "side": "buy",
            "orderType": "market",
            "amountQuote": 100.0
        })
    }

    /// The two Bitvavo calls a live market order makes: the precision table, then
    /// the order itself.
    async fn mount_bitvavo(server: &MockServer) {
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {
                    "symbol": "BTC-EUR",
                    "pricePrecision": null,
                    "tickSize": "0.01",
                    "quantityDecimals": 8,
                    "notionalDecimals": 8
                }
            ])))
            .mount(server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-12",
                "market": "BTC-EUR",
                "side": "buy",
                "orderType": "market",
                "amount": "0.001",
                "amountRemaining": "0",
                "status": "new"
            })))
            .mount(server)
            .await;
    }

    /// The one Trading 212 call a live limit order makes.
    async fn mount_t212(server: &MockServer) {
        Mock::given(method("POST"))
            .and(path("/equity/orders/limit"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "o-42",
                "clientId": "prop-1",
                "ticker": "VWCEd_EQ",
                "type": "Limit",
                "quantity": 9.0,
                "limitPrice": 11.0,
                "filledQuantity": 0.0,
                "averageFillPrice": 0.0,
                "status": "Placed",
                "timeValidity": "DAY",
                "created": "2026-01-15T10:00:00.000Z",
                "lastModified": "2026-01-15T10:05:00.000Z"
            })))
            .mount(server)
            .await;
    }

    /// How many order posts reached one venue. A read is not an order.
    async fn order_posts(server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .expect("the recorded requests")
            .iter()
            .filter(|request| request.method.as_str() == "POST")
            .count()
    }

    /// The whole path end to end: the owner's idea, an approval, a confirm code,
    /// and exactly one order post at the venue.
    #[tokio::test]
    async fn an_approved_bitvavo_proposal_places_exactly_one_order() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now)
            .await
            .expect("the owner's order is proposed");
        assert_eq!(
            proposal.risk_decision,
            "accept",
            "{}",
            proposal.risk_reasons.join("; ")
        );

        let (_, answer) = approve(&desk, &proposal.id, now)
            .await
            .expect("an accepted proposal on a live venue is approvable");
        let code = answer["code"].as_str().expect("a six digit code");
        assert_eq!(code.len(), 6);
        assert_eq!(order_posts(&bitvavo).await, 0, "an approval sends nothing");

        let (placed, order) = confirm(&desk, &proposal.id, code, now)
            .await
            .expect("the right code places the order");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );
        assert!(order.is_some(), "the venue answered with an order");
        assert_eq!(order_posts(&bitvavo).await, 1, "exactly one order post");
        assert_eq!(
            desk.with_journal(|journal| journal.load_orders())
                .expect("the journal reads")
                .len(),
            1,
            "the placed order is journaled"
        );
        assert_eq!(
            desk.with_journal(|journal| journal.load_approval(&proposal.id))
                .expect("the journal reads"),
            None,
            "the code is spent"
        );
    }

    /// The same path on the equity venue, which takes a limit order rather than a
    /// market one.
    #[tokio::test]
    async fn an_approved_t212_proposal_places_exactly_one_order() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "VWCEd_EQ", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(
            &desk,
            &json!({
                "symbol": "VWCEd_EQ",
                "venue": "t212",
                "side": "buy",
                "orderType": "limit",
                "quantity": 9.0,
                "limitPrice": 11.0
            }),
            now,
        )
        .await
        .expect("the owner's order is proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approvable");
        let code = answer["code"].as_str().expect("a six digit code");

        let (placed, _) = confirm(&desk, &proposal.id, code, now)
            .await
            .expect("the right code places the order");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );
        assert_eq!(placed.order_type, "limit");
        assert_eq!(order_posts(&t212).await, 1, "exactly one order post");
        assert_eq!(
            order_posts(&bitvavo).await,
            0,
            "the other venue is untouched"
        );
    }

    /// A code that is not the one issued places nothing, and does not spend the
    /// approval either: the owner can still place with the right code.
    #[tokio::test]
    async fn a_wrong_confirm_code_sends_nothing() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let issued = answer["code"].as_str().expect("a code").to_string();
        let wrong = format!(
            "{:06}",
            (issued.parse::<u64>().expect("digits") + 1) % 1_000_000
        );

        let error = confirm(&desk, &proposal.id, &wrong, now)
            .await
            .expect_err("a wrong code is refused");
        assert_eq!(error.status, 409);
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");

        let (placed, _) = confirm(&desk, &proposal.id, &issued, now)
            .await
            .expect("the right code still places");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );
        assert_eq!(order_posts(&bitvavo).await, 1);
    }

    /// Three wrong codes spend the approval: the code is cleared, the proposal goes
    /// back to open carrying why, and nothing was sent at any point. A code guessed
    /// at in a loop cannot keep probing a proposal that is already approved.
    #[tokio::test]
    async fn three_wrong_confirm_codes_spend_the_approval() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let issued = answer["code"].as_str().expect("a code").to_string();
        let wrong = format!(
            "{:06}",
            (issued.parse::<u64>().expect("digits") + 1) % 1_000_000
        );
        assert_ne!(wrong, issued, "the guess has to be a guess");

        for attempt in 1..MAX_WRONG_CODES {
            let error = confirm(&desk, &proposal.id, &wrong, now)
                .await
                .expect_err("a wrong code is refused");
            assert_eq!(error.status, 409);
            let still = load(&desk, &proposal.id).expect("the proposal reads");
            assert_eq!(
                still.status, "approved",
                "attempt {attempt} of {MAX_WRONG_CODES} leaves the approval standing"
            );
        }

        let error = confirm(&desk, &proposal.id, &wrong, now)
            .await
            .expect_err("the third wrong code is refused");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("three wrong codes"), "{error}");

        let spent = load(&desk, &proposal.id).expect("the proposal reads");
        assert_eq!(spent.status, "open", "the proposal is handed back");
        assert_eq!(
            spent.error.as_deref(),
            Some("three wrong codes: approve again")
        );
        let pending = desk
            .with_journal(|journal| journal.load_approval(&proposal.id))
            .expect("the approval reads");
        assert!(pending.is_none(), "the approval is cleared");

        // The code that was issued no longer places, because the approval is gone.
        let error = confirm(&desk, &proposal.id, &issued, now)
            .await
            .expect_err("a spent approval cannot place");
        assert_eq!(error.status, 409);
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");
    }

    /// A code older than its minute is spent without sending anything.
    #[tokio::test]
    async fn an_expired_confirm_code_sends_nothing() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code").to_string();

        let too_late = now + chrono::Duration::seconds(CONFIRM_TTL.as_secs() as i64 + 1);
        let error = confirm(&desk, &proposal.id, &code, too_late)
            .await
            .expect_err("an expired code is refused");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("expired"), "{error}");
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");
    }

    /// A code that is spent would otherwise leave the proposal approved with nothing
    /// able to confirm it. The confirm hands it back to open, and the owner can
    /// approve again and place with the fresh code.
    #[tokio::test]
    async fn an_expired_confirm_code_hands_the_proposal_back() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code").to_string();

        let too_late = now + chrono::Duration::seconds(CONFIRM_TTL.as_secs() as i64 + 1);
        let error = confirm(&desk, &proposal.id, &code, too_late)
            .await
            .expect_err("an expired code is refused");
        assert_eq!(error.status, 409);
        assert!(
            error.message.contains("the confirm code expired"),
            "{error}"
        );
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");

        let handed = load(&desk, &proposal.id).expect("the proposal reads");
        assert_eq!(
            handed.status, "open",
            "the proposal is not stranded approved"
        );
        assert_eq!(
            handed.error.as_deref(),
            Some("the confirm code expired: approve again")
        );

        let (_, again) = approve(&desk, &proposal.id, now)
            .await
            .expect("the proposal can be approved again");
        let fresh = again["code"].as_str().expect("a code").to_string();
        assert_ne!(fresh, code, "a fresh code is issued");
        let (placed, _) = confirm(&desk, &proposal.id, &fresh, now)
            .await
            .expect("the fresh code places");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );
        assert_eq!(order_posts(&bitvavo).await, 1);
    }

    /// An approval row that is gone while the proposal still says approved strands it
    /// the same way, and the confirm hands it back rather than refusing forever.
    #[tokio::test]
    async fn a_confirm_with_no_approval_pending_hands_the_proposal_back() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code").to_string();
        desk.with_journal(|journal| journal.clear_approval(&proposal.id))
            .expect("the approval clears");

        let error = confirm(&desk, &proposal.id, &code, now)
            .await
            .expect_err("no code is pending");
        assert_eq!(error.status, 409);
        assert!(
            error.message.contains("the confirm code expired"),
            "{error}"
        );
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");

        let handed = load(&desk, &proposal.id).expect("the proposal reads");
        assert_eq!(
            handed.status, "open",
            "the proposal is not stranded approved"
        );
        assert_eq!(
            handed.error.as_deref(),
            Some("the confirm code expired: approve again")
        );
    }

    /// An approval the owner cannot use is not an approval. Asking again is allowed
    /// once its code is spent, and the fresh code replaces the spent one rather than
    /// sitting beside it: one proposal, one approval row.
    #[tokio::test]
    async fn approving_again_replaces_a_spent_confirm_code() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let first = answer["code"].as_str().expect("a code").to_string();

        // While that code is live the proposal is approved and a second approval is
        // refused, so one approval never yields two codes the owner can spend.
        let error = approve(&desk, &proposal.id, now)
            .await
            .expect_err("a live approval is not approved twice");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("not open"), "{error}");

        let too_late = now + chrono::Duration::seconds(CONFIRM_TTL.as_secs() as i64 + 1);
        let (_, again) = approve(&desk, &proposal.id, too_late)
            .await
            .expect("a spent code leaves the proposal approvable again");
        let fresh = again["code"].as_str().expect("a code").to_string();
        assert_ne!(fresh, first, "a fresh code is issued");

        let pending = desk
            .with_journal(|journal| journal.load_approval(&proposal.id))
            .expect("the approval reads")
            .expect("one approval is pending");
        let (salt, digest) = pending.0.split_once('$').expect("a salt and a hash");
        assert_eq!(
            digest,
            code_hash(salt, &fresh),
            "the row holds the fresh code, not the spent one"
        );
        assert!(
            pending.1 > too_late,
            "the live code is the fresh one, not the spent one"
        );

        let (placed, _) = confirm(&desk, &proposal.id, &fresh, too_late)
            .await
            .expect("the fresh code places");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );
        assert_eq!(order_posts(&bitvavo).await, 1);
    }

    /// A second confirm finds the proposal placed rather than approved, so the
    /// venue is never asked twice for one approval.
    #[tokio::test]
    async fn a_double_confirm_places_nothing_a_second_time() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code").to_string();

        let (placed, _) = confirm(&desk, &proposal.id, &code, now)
            .await
            .expect("the first confirm places");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );

        let error = confirm(&desk, &proposal.id, &code, now)
            .await
            .expect_err("a second confirm is refused");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("not approved"), "{error}");
        assert_eq!(order_posts(&bitvavo).await, 1, "one proposal, one order");
    }

    /// The whole path, end to end: the row the desk writes before the send is
    /// replaced by the venue's answer, so a confirmed order ends `placed` and is
    /// never left stranded `sending`.
    #[tokio::test]
    async fn a_confirmed_order_ends_placed_and_not_sending() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code").to_string();

        let (placed, order) = confirm(&desk, &proposal.id, &code, now)
            .await
            .expect("the right code places the order");
        assert_eq!(
            placed.status,
            "placed",
            "{}",
            placed.error.unwrap_or_default()
        );
        assert!(order.is_some(), "the venue answered with an order");

        let stored = load(&desk, &proposal.id).expect("the proposal reads");
        assert_eq!(stored.status, "placed", "the row is not left sending");
        assert_eq!(stored.order, order, "the venue's order is on the row");
        assert_eq!(
            desk.with_journal(|journal| journal.load_approval(&proposal.id))
                .expect("the journal reads"),
            None,
            "the code is spent"
        );
        assert_eq!(order_posts(&bitvavo).await, 1, "exactly one order post");
        assert!(
            list(&desk, None, 10)
                .expect("the list reads")
                .iter()
                .all(|row| row.status != "sending"),
            "no proposal is left sending"
        );
    }

    /// A desk killed after the send was written down and before the venue answered
    /// leaves the proposal `sending`. Nothing moves it on: a confirm, an approval and
    /// a rejection all refuse it, and neither expiry path touches it, so the owner
    /// reconciles it from the open orders instead of the desk sending a second one.
    #[tokio::test]
    async fn a_proposal_left_sending_is_refused_and_never_moved_on() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code").to_string();
        let too_late = proposal.expires_at + chrono::Duration::seconds(1);

        // The row a restart finds: sending written down, the code spent, and the
        // venue's answer never arrived.
        let mut stranded = proposal.clone();
        stranded.status = "sending".to_string();
        stranded.updated_at = now;
        desk.with_journal(|journal| {
            journal.save_proposal(&stranded)?;
            journal.clear_approval(&stranded.id)
        })
        .expect("the stranded row writes");

        let confirm_error = confirm(&desk, &stranded.id, &code, too_late)
            .await
            .expect_err("a sending proposal is not confirmed again");
        assert_eq!(confirm_error.status, 409);
        assert!(confirm_error.message.contains("sending"), "{confirm_error}");

        let approve_error = approve(&desk, &stranded.id, too_late)
            .await
            .expect_err("a sending proposal is not approved again");
        assert_eq!(approve_error.status, 409);
        assert!(approve_error.message.contains("sending"), "{approve_error}");

        let reject_error =
            reject(&desk, &stranded.id, too_late).expect_err("a sending proposal is not rejected");
        assert_eq!(reject_error.status, 409);
        assert!(
            reject_error
                .message
                .contains("the order already left this process"),
            "{reject_error}"
        );

        desk.with_journal(|journal| journal.mark_expired(too_late))
            .expect("the sweep runs");
        expire(&desk, &stranded.id).expect("the expiry path runs");

        let unchanged = load(&desk, &stranded.id).expect("the proposal reads");
        assert_eq!(unchanged.status, "sending", "nothing moved it on");
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");
        assert!(
            list(&desk, Some("open"), 10)
                .expect("the list reads")
                .is_empty(),
            "a sending proposal is not open"
        );
        assert_eq!(
            list(&desk, Some("sending"), 10)
                .expect("the list reads")
                .iter()
                .filter(|row| row.id == proposal.id)
                .count(),
            1,
            "the startup announce finds the stranded row"
        );
    }

    /// Credentials without the live proof make a paper venue: the proposal stands
    /// and the approval is refused, because there is no live endpoint to send to.
    #[tokio::test]
    async fn a_paper_venue_refuses_the_approval() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.paper_desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now)
            .await
            .expect("a paper venue still takes proposals");
        let error = approve(&desk, &proposal.id, now)
            .await
            .expect_err("paper is not live");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("venue is not live"), "{error}");
        assert_eq!(order_posts(&bitvavo).await, 0);
        assert_eq!(order_posts(&t212).await, 0);
    }

    /// A proposal the risk engine refused is refused again at approval, with the
    /// reasons, and nothing is sent.
    #[tokio::test]
    async fn a_risk_rejected_proposal_sends_nothing() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(TIGHT_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now)
            .await
            .expect("the idea is journalled even when the engine refuses it");
        assert_eq!(proposal.risk_decision, "reject");
        assert!(!proposal.risk_reasons.is_empty());

        let error = approve(&desk, &proposal.id, now)
            .await
            .expect_err("a refused proposal stays refused");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("risk engine"), "{error}");
        assert_eq!(order_posts(&bitvavo).await, 0, "nothing was sent");
    }

    /// Ten orders in one UTC day is the cap, however many the owner approved. The
    /// cap is enforced before the venue, so the eleventh order is never posted.
    #[tokio::test]
    async fn the_daily_cap_stops_the_eleventh_order() {
        let bitvavo = MockServer::start().await;
        let t212 = MockServer::start().await;
        mount_bitvavo(&bitvavo).await;
        mount_t212(&t212).await;

        let sandbox = Sandbox::new(LIVE_POLICY, true);
        let desk = sandbox.desk((&bitvavo.uri(), &t212.uri()));
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        desk.with_journal(|journal| {
            for index in 0..MAX_PLACED_PER_UTC_DAY {
                journal.record_placement(&DeskPlacement {
                    proposal_id: format!("prop-{index}"),
                    placed_at: now,
                    outcome: "placed".to_string(),
                    order: None,
                })?;
            }
            Ok(())
        })
        .expect("the day's placements are recorded");

        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        let (_, answer) = approve(&desk, &proposal.id, now).await.expect("approved");
        let code = answer["code"].as_str().expect("a code");

        let error = confirm(&desk, &proposal.id, code, now)
            .await
            .expect_err("the cap holds");
        assert_eq!(error.status, 409);
        assert!(
            error.message.contains(&MAX_PLACED_PER_UTC_DAY.to_string()),
            "{error}"
        );
        assert_eq!(order_posts(&bitvavo).await, 0, "the cap is enforced first");
    }

    // -- the proposer -----------------------------------------------------------

    /// Lucina wants to buy when the gauge reads at or above +0.5 and nothing is
    /// held, and Bitvavo is asked for a quote amount rather than a quantity.
    #[tokio::test]
    async fn a_strong_meter_with_nothing_held_proposes_a_buy() {
        let sandbox = Sandbox::new(LIVE_POLICY, false);
        let desk = sandbox.desk(NOWHERE);
        let closes = climb(300);
        seed(&desk, "BTCEUR", &closes);

        let item = buy_item();
        let bars = desk
            .book()
            .load_bars("BTCEUR")
            .expect("the bars were written");
        let reading = {
            let registry = Registry::builtin();
            let picked = registry.select(&item.strategies).expect("the rules exist");
            meter_reading(&item.symbol, &bars, &picked)
        };
        assert!(
            reading.score >= BUY_SCORE,
            "a clean climb must read buyable, found {}",
            reading.score
        );

        let made = propose_item(
            &desk,
            &item,
            &empty_book(),
            Utc::now(),
            RefreshOptions::default(),
        )
        .await
        .expect("the item is read");
        assert_eq!(made.len(), 1, "one buy, and nothing else");
        assert_eq!(made[0].side, "buy");
        assert_eq!(made[0].order_type, "market");
        let budget = 250.0f64.min(1000.0 * BUY_CAP_SHARE);
        let spent = made[0].amount_quote.expect("Bitvavo spends a quote amount");
        assert!(
            (spent - budget).abs() < 1e-9,
            "the buy spends {spent}, the budget is {budget}"
        );
        assert!(
            made[0].rationale.iter().any(|line| line == DISCLAIMER),
            "every proposal carries the disclaimer: {:?}",
            made[0].rationale
        );
        assert!(
            made[0].stop_price.is_none(),
            "a protective stop is only proposed when the owner asks for one"
        );
    }

    /// The owner asking for a protective stop is the only thing that makes one, and
    /// it arrives as its own proposal beside the buy.
    #[tokio::test]
    async fn a_protective_stop_is_proposed_only_when_the_owner_asks() {
        let sandbox = Sandbox::new(LIVE_POLICY, false);
        let desk = sandbox.desk(NOWHERE);
        let closes = climb(300);
        seed(&desk, "BTCEUR", &closes);
        let item = buy_item();

        let made = propose_item(
            &desk,
            &item,
            &empty_book(),
            Utc::now(),
            RefreshOptions {
                with_protective_stop: true,
            },
        )
        .await
        .expect("the item is read");
        assert_eq!(made.len(), 2, "the buy and its stop");
        assert_eq!(made[0].side, "buy");
        assert_eq!(made[0].order_type, "market");
        assert_eq!(made[1].side, "sell", "a stop is the other side of the buy");
        assert_eq!(made[1].order_type, "stop");
        assert!(made[1].stop_price.is_some(), "the stop names its own price");
        assert!(
            made[1]
                .rationale
                .iter()
                .any(|line| line.contains("asked for by the owner")),
            "the stop says whose idea it was: {:?}",
            made[1].rationale
        );
    }

    /// A gauge that takes no side proposes nothing at all: nothing else speaks.
    #[tokio::test]
    async fn a_meter_that_takes_no_side_proposes_nothing() {
        let sandbox = Sandbox::new(LIVE_POLICY, false);
        let desk = sandbox.desk(NOWHERE);
        seed(&desk, "BTCEUR", &vec![100.0; 60]);
        let item = WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: Vec::new(),
        };

        let made = propose_item(
            &desk,
            &item,
            &empty_book(),
            Utc::now(),
            RefreshOptions::default(),
        )
        .await
        .expect("the item is read");
        assert!(
            made.is_empty(),
            "a flat market is not a proposal, found {:?}",
            made.iter().map(|entry| &entry.side).collect::<Vec<_>>()
        );
    }

    /// A holding whose close is through the stop is sold in whole, whatever the
    /// gauge reads.
    #[tokio::test]
    async fn a_hold_check_exit_proposes_a_sell_of_the_whole_holding() {
        let sandbox = Sandbox::new(LIVE_POLICY, false);
        let desk = sandbox.desk(NOWHERE);
        // Fifty-nine flat bars at 100 and a last one through the flat 7% stop.
        let mut closes = vec![100.0; 59];
        closes.push(90.0);
        seed(&desk, "BTCEUR", &closes);

        let bars = desk
            .book()
            .load_bars("BTCEUR")
            .expect("the bars were written");
        let check = hold_check(&bars, 0.5, 100.0, BnfProfile::Baseline).expect("the rules answer");
        assert!(
            check.stop_breached,
            "the close is through the stop: {check:?}"
        );
        assert!(check.exit, "a breached stop wants the position gone");

        let item = WatchlistItem {
            symbol: "BTC-EUR".to_string(),
            venue: venues::BITVAVO.to_string(),
            strategies: Vec::new(),
        };
        let mut book = empty_book();
        book.holdings.insert(
            "BTC-EUR".to_string(),
            Held {
                quantity: 0.5,
                average_price: 100.0,
            },
        );

        let made = propose_item(&desk, &item, &book, Utc::now(), RefreshOptions::default())
            .await
            .expect("the item is read");
        assert_eq!(made.len(), 1, "one sell, and nothing else");
        assert_eq!(made[0].side, "sell");
        assert_eq!(made[0].quantity, Some(0.5), "the whole holding");
        assert_eq!(made[0].order_type, "market", "Bitvavo sells at market");
        assert!(
            made[0].rationale.iter().any(|line| line == DISCLAIMER),
            "{:?}",
            made[0].rationale
        );
    }

    /// A venue that reports no cost basis — Bitvavo's spot balances say `0.0` — gets no
    /// stop at all. Taking the stop from a zero entry price would report a negative
    /// number, and the rationale would be judged against an entry nobody paid.
    #[test]
    fn a_holding_with_no_cost_basis_has_no_stop_and_is_not_stopped_out() {
        let mut bars: Vec<Bar> = (0..59).map(|index| bar("BTCEUR", index, 100.0)).collect();
        // Last bar sits -10% below the 25-bar average so BNF stays in (no reversion exit),
        // letting us verify that a missing cost basis never fabricates a stop-loss exit.
        bars.push(bar("BTCEUR", 59, 90.0));
        for price in [0.0, -1.0, f64::NAN] {
            let check =
                hold_check(&bars, 0.5, price, BnfProfile::Baseline).expect("the rules answer");
            assert_eq!(
                check.stop,
                None,
                "average_price {price} names no cost basis, so there is no stop"
            );
            assert!(
                !check.stop_breached,
                "a stop that was never computed is never breached"
            );
            assert!(
                !check.exit,
                "a missing stop must not read as a stop-loss exit: {check:?}"
            );
            assert_eq!(check.close, 90.0);
        }
    }

    /// A holding the venue priced keeps its stop, so the fix changes nothing about the
    /// positions that do carry a cost basis.
    #[test]
    fn a_holding_with_a_cost_basis_keeps_its_stop() {
        let bars: Vec<Bar> = (0..60).map(|index| bar("BTCEUR", index, 100.0)).collect();
        let check = hold_check(&bars, 0.5, 100.0, BnfProfile::Baseline).expect("the rules answer");
        let stop = check.stop.expect("a positive entry price names a stop");
        assert!(
            stop > 0.0 && stop < 100.0,
            "the stop sits below the entry and above zero: {stop}"
        );
        assert!(!check.stop_breached, "a close of 100 is not through it");
    }

    /// One open proposal per symbol, venue and side: a second pass on the same bar
    /// does not make a second one.
    #[tokio::test]
    async fn one_open_proposal_per_symbol_venue_and_side() {
        let sandbox = Sandbox::new(LIVE_POLICY, false);
        let desk = sandbox.desk(NOWHERE);
        seed(&desk, "BTCEUR", &climb(300));
        let item = buy_item();
        let now = Utc::now();

        let first = propose_item(&desk, &item, &empty_book(), now, RefreshOptions::default())
            .await
            .expect("the item is read");
        assert_eq!(first.len(), 1);
        let second = propose_item(&desk, &item, &empty_book(), now, RefreshOptions::default())
            .await
            .expect("the item is read again");
        assert!(second.is_empty(), "the open buy is still open");
        assert_eq!(
            list(&desk, Some("open"), 10).expect("the list reads").len(),
            1,
            "one open proposal, not two"
        );
    }

    /// A proposal stops being answerable six hours after it was made.
    #[tokio::test]
    async fn a_proposal_expires_six_hours_after_it_was_made() {
        let sandbox = Sandbox::new(LIVE_POLICY, false);
        let desk = sandbox.desk(NOWHERE);
        seed(&desk, "BTCEUR", &ramp(40));

        let now = Utc::now();
        let proposal = own_order(&desk, &buy_body(), now).await.expect("proposed");
        assert_eq!(proposal.expires_at, later(now, PROPOSAL_TTL));

        let too_late = proposal.expires_at + chrono::Duration::seconds(1);
        let error = approve(&desk, &proposal.id, too_late)
            .await
            .expect_err("an expired proposal is not answerable");
        assert_eq!(error.status, 409);
        assert!(error.message.contains("expired"), "{error}");
        assert!(
            list(&desk, Some("open"), 10)
                .expect("the list reads")
                .is_empty(),
            "reading the list closed the expired one"
        );
        assert_eq!(
            load(&desk, &proposal.id)
                .expect("the proposal still reads")
                .status,
            "expired"
        );
    }

    /// The book a risk decision starts from when no venue reports a position.
    fn empty_book() -> BookState {
        BookState {
            mybook_available: true,
            positions: Vec::new(),
            holdings: BTreeMap::new(),
            fills: Vec::new(),
        }
    }
}
