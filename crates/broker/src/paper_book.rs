//! The paper-simulation venue: a local book that fills resting limit orders
//! against live market prices, with the journal as its audit trail.
//!
//! Why this exists: `serve` should trade paper the moment it starts, without
//! Trading 212 Demo credentials and without a Bitvavo sandbox. Neither would
//! prove the pipeline works end to end, and both are outside this project's
//! control. So the venue is local and the prices are not: every fill is caused by
//! a quote handed in from outside — Bitvavo's order book, or the newest EU daily
//! bar — never by a number this module invented.
//!
//! The rules it keeps:
//!   * It makes no network request of any kind, so it cannot place a real order.
//!   * It only ever runs in [`ExecutionMode::Paper`].
//!   * It needs a capital figure before it starts and refuses to guess one.
//!   * A fill happens only when a price actually crosses a resting limit, and it
//!     pays the crossing price rather than the limit when that price is better.
//!   * Costs come from [`SimConfig`], the same cost model the backtest uses, so a
//!     paper result and a backtest result are measured on one basis.
//!   * The book is reconstructible from the journal's fills, so a restart
//!     continues the same simulated account instead of resetting the balance.
//!
//! Orders rest rather than execute at submission: `place_limit_order` queues the
//! order and then settles it against the price already in hand, so an order whose
//! limit the market is through fills in the cycle that placed it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use lucina_trading_core::{
    AccountSummary, Bar, ExecutionMode, Fill, OrderRequest, OrderState, OrderStatus, OrderType,
    Position, Side, TimeValidity,
};

use crate::sim::SimConfig;
use crate::{Broker, BrokerError, Result};

/// A price the venue was handed from outside: the best bid and offer, and when
/// they were true.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaperQuote {
    pub symbol: String,
    pub bid: f64,
    pub ask: f64,
    pub as_of: DateTime<Utc>,
    /// Where the price came from, for the audit trail: `bitvavo-book`, `eu-bar`.
    pub source: String,
}

impl PaperQuote {
    pub fn new(symbol: impl Into<String>, bid: f64, ask: f64, as_of: DateTime<Utc>) -> Self {
        Self {
            symbol: symbol.into(),
            bid,
            ask,
            as_of,
            source: "quote".to_string(),
        }
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }

    /// The middle of a two-sided book.
    pub fn mid(&self) -> f64 {
        (self.bid + self.ask) / 2.0
    }

    /// The flat price one side of a daily bar traded at.
    pub fn from_bar(bar: &Bar) -> Self {
        Self {
            symbol: bar.symbol.clone(),
            bid: bar.close,
            ask: bar.close,
            as_of: bar.timestamp,
            source: "eu-bar".to_string(),
        }
    }

    /// A price that could have come from a real book: finite, positive and not
    /// crossed. Anything else would price a fill out of thin air.
    fn usable(&self) -> bool {
        [self.bid, self.ask]
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
            && self.bid <= self.ask
    }
}

/// How the book looks, as reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaperBookState {
    pub capital: f64,
    pub cash: f64,
    pub equity: f64,
    pub positions: usize,
    pub resting_orders: usize,
    pub fills: usize,
    pub fees: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct Holding {
    symbol: String,
    currency: String,
    quantity: f64,
    /// Average acquisition cost per unit, costs included, in base currency.
    average_price: f64,
}

#[derive(Debug)]
struct BookState {
    capital: f64,
    costs: SimConfig,
    cash: f64,
    holdings: BTreeMap<String, Holding>,
    orders: Vec<OrderStatus>,
    fills: Vec<Fill>,
    quotes: BTreeMap<String, PaperQuote>,
    next_order_number: u64,
    next_fill_number: u64,
    /// Orders whose state moved since the journal was last told about them.
    dirty: BTreeSet<String>,
    /// How many fills the journal already holds.
    fills_synced: usize,
}

/// A local paper-simulation venue, safe to share behind an `Arc`.
#[derive(Debug)]
pub struct PaperBook {
    state: Mutex<BookState>,
}

impl PaperBook {
    /// A book funded with `capital`, charging `costs`.
    ///
    /// Capital is the number every other figure in the report is measured
    /// against, so an absent or unusable one is a refusal rather than a default:
    /// an assumed balance would print a plausible paper result nobody funded.
    pub fn new(capital: Option<f64>, costs: SimConfig) -> Result<Self> {
        let Some(capital) = capital else {
            return Err(BrokerError::Refused(
                "the paper venue needs experimental_capital in the policy: without it there is no \
                 balance to trade, and inventing one would report a paper result nobody funded"
                    .to_string(),
            ));
        };
        if !capital.is_finite() || capital <= 0.0 {
            return Err(BrokerError::Refused(format!(
                "experimental_capital must be a positive finite number, got {capital}"
            )));
        }
        Ok(Self {
            state: Mutex::new(BookState {
                capital,
                costs,
                cash: capital,
                holdings: BTreeMap::new(),
                orders: Vec::new(),
                fills: Vec::new(),
                quotes: BTreeMap::new(),
                next_order_number: 1,
                next_fill_number: 1,
                dirty: BTreeSet::new(),
                fills_synced: 0,
            }),
        })
    }

    /// Rebuild a book from what the journal already holds.
    ///
    /// Restored orders keep their ids, so a limit that had not crossed when the
    /// process stopped still waits for a market that comes to it — and the new
    /// orders this book writes cannot collide with rows already in the journal.
    pub fn reconstruct(
        capital: f64,
        costs: SimConfig,
        orders: &[OrderStatus],
        fills: &[Fill],
    ) -> Result<Self> {
        let book = Self::new(Some(capital), costs)?;
        {
            let mut state = book.lock();
            for order in orders {
                state.next_order_number = state
                    .next_order_number
                    .max(after_id(&order.order_id, "paper-"));
                state.orders.push(order.clone());
            }
        }
        for fill in fills {
            book.apply_fill(fill.clone());
        }
        // A rebuilt book is, by definition, already in the journal.
        book.mark_synced();
        Ok(book)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BookState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Note a price and take the executions it causes.
    pub fn set_quote(&self, quote: PaperQuote) -> Vec<Fill> {
        if !quote.usable() {
            return Vec::new();
        }
        let symbol = quote.symbol.clone();
        let resting: Vec<OrderStatus> = {
            let mut state = self.lock();
            state.quotes.insert(symbol.clone(), quote.clone());
            state
                .orders
                .iter()
                .filter(|order| !order.state.is_terminal() && order.symbol == symbol)
                .cloned()
                .collect()
        };
        let mut executed = Vec::new();
        for order in resting {
            let Some(limit) = order.limit_price else {
                continue;
            };
            let crossed = match order.side {
                Side::Buy => quote.ask <= limit,
                Side::Sell => quote.bid >= limit,
            };
            if !crossed {
                continue;
            }
            // Never worse than the limit the strategy asked for.
            let price = match order.side {
                Side::Buy => limit.min(quote.ask),
                Side::Sell => limit.max(quote.bid),
            };
            if let Some(fill) = self.execute(&order, price, quote.as_of) {
                executed.push(fill);
            }
        }
        executed
    }

    /// Note a daily bar and take the executions inside its range.
    ///
    /// This is the archive's path: a resting buy fills when the bar's low reached
    /// its limit, a sell when the high did, and the fill pays a price inside the
    /// bar. Only the newest bar of a symbol is ever handed in, so the range is
    /// what the session has actually done, not a window chosen to look good.
    pub fn push_bar(&self, bar: &Bar) -> Vec<Fill> {
        let symbol = bar.symbol.clone();
        let resting: Vec<OrderStatus> = {
            let mut state = self.lock();
            state
                .quotes
                .insert(symbol.clone(), PaperQuote::from_bar(bar));
            state
                .orders
                .iter()
                .filter(|order| !order.state.is_terminal() && order.symbol == symbol)
                .cloned()
                .collect()
        };
        let mut executed = Vec::new();
        for order in resting {
            let Some(limit) = order.limit_price else {
                continue;
            };
            let crossed = match order.side {
                Side::Buy => bar.low <= limit,
                Side::Sell => bar.high >= limit,
            };
            if !crossed {
                continue;
            }
            let base = match order.side {
                Side::Buy => limit.min(bar.open),
                Side::Sell => limit.max(bar.open),
            };
            let price = base.clamp(bar.low, bar.high);
            if let Some(fill) = self.execute(&order, price, bar.timestamp) {
                executed.push(fill);
            }
        }
        executed
    }

    /// Expire resting orders whose validity day has passed. A book that carried
    /// an order forever would fill it against a market days after the decision
    /// that asked for it.
    pub fn expire_stale_orders(&self, now: DateTime<Utc>) -> Vec<OrderStatus> {
        let mut expired = Vec::new();
        let mut state = self.lock();
        for order in &mut state.orders {
            if order.state.is_terminal() {
                continue;
            }
            let expires_daily = matches!(order.time_validity, TimeValidity::Day);
            if expires_daily && order.created_at.date_naive() != now.date_naive() {
                order.state = OrderState::Cancelled;
                order.status_message = Some("validity day passed".to_string());
                order.updated_at = now;
                expired.push(order.clone());
            }
        }
        for order in &expired {
            state.dirty.insert(order.order_id.clone());
        }
        expired
    }

    /// Queue a limit order and settle it against the price already in hand.
    pub fn submit(&self, req: &OrderRequest) -> Result<(OrderStatus, Vec<Fill>)> {
        // A fill here happens because a live quote crossed a resting limit. A
        // trigger order has no such crossing to wait for, so the book refuses it
        // rather than pretending a current price is the one the venue would give.
        if req.order_type != OrderType::Limit {
            return Err(BrokerError::Refused(format!(
                "{} orders are not permitted in the paper book, which settles a resting limit against a live quote",
                req.order_type
            )));
        }
        if let Err(reason) = req.validate() {
            return Err(BrokerError::Refused(reason.join("; ")));
        }
        let limit = req
            .limit_price
            .ok_or_else(|| BrokerError::Refused("the paper venue is limit-only".to_string()))?;
        if !limit.is_finite() || limit <= 0.0 {
            return Err(BrokerError::Refused(format!(
                "a limit price must be a positive finite number, got {limit}"
            )));
        }
        if !req.quantity.is_finite() || req.quantity <= 0.0 {
            return Err(BrokerError::Refused(format!(
                "a quantity must be a positive finite number, got {}",
                req.quantity
            )));
        }
        // A sell the book cannot deliver would open a short, which no paper
        // strategy of this project asks for, so say so instead of pretending.
        // A resting buy is different: it costs nothing to wait for cash the
        // market may hand back by selling something else.
        if req.side == Side::Sell {
            let held = self
                .lock()
                .holdings
                .get(&req.symbol)
                .map(|holding| holding.quantity)
                .unwrap_or_default();
            if held < req.quantity {
                return Err(BrokerError::Refused(format!(
                    "the paper book holds {held} of {}, not {}",
                    req.symbol, req.quantity
                )));
            }
        }
        let status = {
            let mut state = self.lock();
            let order_id = format!("paper-{}", state.next_order_number);
            state.next_order_number += 1;
            let status = OrderStatus {
                order_id,
                client_order_id: Some(req.client_order_id.clone()),
                symbol: req.symbol.clone(),
                side: req.side,
                order_type: req.order_type,
                time_validity: req.time_validity,
                currency: req.currency.clone(),
                requested_quantity: req.quantity,
                filled_quantity: 0.0,
                limit_price: req.limit_price,
                stop_price: req.stop_price,
                average_fill_price: None,
                state: OrderState::Pending,
                status_message: Some("resting in the paper book".to_string()),
                created_at: req.created_at,
                updated_at: req.created_at,
            };
            state.orders.push(status.clone());
            state.dirty.insert(status.order_id.clone());
            status
        };
        // An order whose limit the current price is through fills now; one that
        // is not, rests until a price reaches it.
        let quote = self.lock().quotes.get(&req.symbol).cloned();
        let filled = match quote {
            None => Vec::new(),
            Some(quote) => self.set_quote(quote),
        };
        let status = self
            .lock()
            .orders
            .iter()
            .find(|order| order.order_id == status.order_id)
            .cloned()
            .unwrap_or(status);
        Ok((status, filled))
    }

    pub fn cancel(&self, order_id: &str) -> Result<OrderStatus> {
        let mut state = self.lock();
        let order = state
            .orders
            .iter_mut()
            .find(|order| order.order_id == order_id)
            .ok_or_else(|| {
                BrokerError::Refused(format!("the paper book holds no order {order_id}"))
            })?;
        if order.state.is_terminal() {
            return Err(BrokerError::Refused(format!(
                "order {order_id} is already {}",
                order.state
            )));
        }
        order.state = OrderState::Cancelled;
        order.status_message = Some("cancelled".to_string());
        order.updated_at = Utc::now();
        let cancelled = order.clone();
        state.dirty.insert(order_id.to_string());
        Ok(cancelled)
    }

    pub fn order(&self, order_id: &str) -> Option<OrderStatus> {
        self.lock()
            .orders
            .iter()
            .find(|order| order.order_id == order_id)
            .cloned()
    }

    pub fn orders(&self) -> Vec<OrderStatus> {
        self.lock().orders.clone()
    }

    pub fn fills(&self) -> Vec<Fill> {
        self.lock().fills.clone()
    }

    pub fn resting_orders(&self) -> Vec<OrderStatus> {
        self.lock()
            .orders
            .iter()
            .filter(|order| !order.state.is_terminal())
            .cloned()
            .collect()
    }

    /// Every price the book holds, for the report.
    pub fn quotes(&self) -> Vec<PaperQuote> {
        self.lock().quotes.values().cloned().collect()
    }

    /// The price the book last saw for one symbol.
    pub fn quote(&self, symbol: &str) -> Option<PaperQuote> {
        self.lock().quotes.get(symbol).cloned()
    }

    pub fn cash(&self) -> f64 {
        self.lock().cash
    }

    pub fn capital(&self) -> f64 {
        self.lock().capital
    }

    /// Cash plus holdings, at the prices the book was last given.
    pub fn equity(&self) -> f64 {
        let state = self.lock();
        let held: f64 = state
            .holdings
            .values()
            .filter(|holding| holding.quantity > 0.0)
            .map(|holding| {
                holding.quantity * mark_of(&state.quotes, holding).unwrap_or(holding.average_price)
            })
            .sum();
        state.cash + held
    }

    pub fn state(&self) -> PaperBookState {
        let state = self.lock();
        PaperBookState {
            capital: state.capital,
            cash: state.cash,
            equity: state.cash
                + state
                    .holdings
                    .values()
                    .filter(|holding| holding.quantity > 0.0)
                    .map(|holding| {
                        holding.quantity
                            * mark_of(&state.quotes, holding).unwrap_or(holding.average_price)
                    })
                    .sum::<f64>(),
            positions: state
                .holdings
                .values()
                .filter(|holding| holding.quantity > 0.0)
                .count(),
            resting_orders: state
                .orders
                .iter()
                .filter(|order| !order.state.is_terminal())
                .count(),
            fills: state.fills.len(),
            fees: state
                .fills
                .iter()
                .map(|fill| fill.commission + fill.fx_fee)
                .sum(),
        }
    }

    /// What the journal does not have yet, and the mark that says whether the
    /// book has been quoted at all this cycle.
    pub fn unsynced(&self) -> BookSync {
        let state = self.lock();
        BookSync {
            fills: state.fills[state.fills_synced..].to_vec(),
            orders: state
                .dirty
                .iter()
                .filter_map(|id| {
                    state
                        .orders
                        .iter()
                        .find(|order| &order.order_id == id)
                        .cloned()
                })
                .collect(),
        }
    }

    /// Acknowledge that everything the book owed the journal has been written.
    pub fn mark_synced(&self) {
        let mut state = self.lock();
        state.fills_synced = state.fills.len();
        state.dirty.clear();
    }

    /// Positions valued at the prices the book was given.
    pub fn positions(&self) -> Vec<Position> {
        let state = self.lock();
        state
            .holdings
            .values()
            .filter(|holding| holding.quantity > 0.0)
            .map(|holding| {
                let price = mark_of(&state.quotes, holding).unwrap_or(holding.average_price);
                Position {
                    symbol: holding.symbol.clone(),
                    quantity: holding.quantity,
                    average_price: holding.average_price,
                    current_price: Some(price),
                    market_value: holding.quantity * price,
                    unrealised_pnl: (price - holding.average_price) * holding.quantity,
                    currency: holding.currency.clone(),
                }
            })
            .collect()
    }

    /// Take one execution at `price`, sized by what the book can afford or
    /// deliver, and move cash, holdings and the order around it.
    fn execute(&self, order: &OrderStatus, price: f64, at: DateTime<Utc>) -> Option<Fill> {
        let remaining = order.unfilled_quantity();
        if remaining <= 0.0 || !price.is_finite() || price <= 0.0 {
            return None;
        }
        let (commission, fx_rate) = {
            let state = self.lock();
            (
                state.costs.commission_per_order,
                fx_rate_of(&state.costs, &order.currency),
            )
        };
        let unit = price * (1.0 + fx_rate);
        let quantity = match order.side {
            Side::Buy => {
                let state = self.lock();
                // What the cash covers, to the unit the order asked for: a crypto
                // order of 0.05 must not be floored away into nothing.
                let affordable = if unit > 0.0 {
                    (state.cash - commission) / unit
                } else {
                    0.0
                };
                remaining.min(affordable.max(0.0))
            }
            Side::Sell => {
                let state = self.lock();
                let held = state
                    .holdings
                    .get(&order.symbol)
                    .map(|holding| holding.quantity)
                    .unwrap_or_default();
                remaining.min(held)
            }
        };
        if quantity <= 0.0 {
            return None;
        }
        let notional = quantity * price;
        let fill = Fill {
            fill_id: String::new(),
            order_id: order.order_id.clone(),
            symbol: order.symbol.clone(),
            side: order.side,
            quantity,
            price,
            commission,
            fx_fee: notional * fx_rate,
            currency: order.currency.clone(),
            timestamp: at,
        };
        Some(self.apply_fill(fill))
    }

    /// Move cash and holdings for one execution and record it.
    ///
    /// Used for fills the book took and for fills a journal hands back on
    /// restart, so an execution is accounted for the same way however it arrived.
    fn apply_fill(&self, mut fill: Fill) -> Fill {
        let mut state = self.lock();
        fill.fill_id = format!("pf-{}", state.next_fill_number);
        state.next_fill_number += 1;
        let notional = fill.quantity * fill.price;
        match fill.side {
            Side::Buy => {
                let cost = notional + fill.commission + fill.fx_fee;
                state.cash -= cost;
                let entry = state
                    .holdings
                    .entry(fill.symbol.clone())
                    .or_insert(Holding {
                        symbol: fill.symbol.clone(),
                        currency: fill.currency.clone(),
                        quantity: 0.0,
                        average_price: 0.0,
                    });
                let total = entry.quantity + fill.quantity;
                entry.average_price = if total > 0.0 {
                    (entry.quantity * entry.average_price + cost) / total
                } else {
                    0.0
                };
                entry.quantity = total;
            }
            Side::Sell => {
                let proceeds = notional - fill.commission - fill.fx_fee;
                state.cash += proceeds;
                if let Some(entry) = state.holdings.get_mut(&fill.symbol) {
                    entry.quantity -= fill.quantity;
                    if entry.quantity <= 1e-12 {
                        entry.quantity = 0.0;
                        entry.average_price = 0.0;
                    }
                }
            }
        }
        state.next_order_number = state
            .next_order_number
            .max(after_id(&fill.order_id, "paper-"));
        let mut touched = None;
        if let Some(order) = state
            .orders
            .iter_mut()
            .find(|order| order.order_id == fill.order_id)
        {
            let filled = order.filled_quantity + fill.quantity;
            let previous = order
                .average_fill_price
                .unwrap_or(order.limit_price.unwrap_or(fill.price));
            let before = order.filled_quantity;
            order.filled_quantity = filled;
            order.average_fill_price = if filled > 0.0 {
                Some((previous * before + fill.price * fill.quantity) / filled)
            } else {
                None
            };
            order.state = if filled >= order.requested_quantity - 1e-12 {
                OrderState::Filled
            } else {
                OrderState::PartiallyFilled
            };
            order.status_message = Some(format!("filled {filled} of {}", order.requested_quantity));
            order.updated_at = fill.timestamp;
            touched = Some(order.order_id.clone());
        }
        if let Some(order_id) = touched {
            state.dirty.insert(order_id);
        }
        state.fills.push(fill.clone());
        fill
    }
}

/// The value one held unit is worth right now, if anything has been quoted.
fn mark_of(quotes: &BTreeMap<String, PaperQuote>, holding: &Holding) -> Option<f64> {
    quotes
        .get(&holding.symbol)
        .map(PaperQuote::mid)
        .filter(|value| value.is_finite() && *value > 0.0)
}

fn fx_rate_of(costs: &SimConfig, currency: &str) -> f64 {
    let applies = match &costs.base_currency {
        Some(base) => !base.eq_ignore_ascii_case(currency),
        None => false,
    };
    if applies {
        costs.fx_fee_bps / 10_000.0
    } else {
        0.0
    }
}

/// One past the highest id of this shape, so a rebuilt book never repeats one.
fn after_id(id: &str, prefix: &str) -> u64 {
    id.strip_prefix(prefix)
        .and_then(|tail| tail.parse::<u64>().ok())
        .map(|number| number + 1)
        .unwrap_or(1)
}

/// The rows a book has taken that the journal does not hold yet.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BookSync {
    pub fills: Vec<Fill>,
    pub orders: Vec<OrderStatus>,
}

impl BookSync {
    pub fn is_empty(&self) -> bool {
        self.fills.is_empty() && self.orders.is_empty()
    }
}

#[async_trait]
impl Broker for PaperBook {
    fn mode(&self) -> ExecutionMode {
        ExecutionMode::Paper
    }

    async fn account_summary(&self) -> Result<AccountSummary> {
        let state = self.state();
        Ok(AccountSummary {
            currency: self
                .lock()
                .costs
                .base_currency
                .clone()
                .unwrap_or_else(|| "EUR".to_string()),
            cash: state.cash,
            equities: state.equity - state.cash,
            total: state.equity,
            available_cash_to_trade: state.cash,
            margin_exposure: 0.0,
        })
    }

    async fn positions(&self) -> Result<Vec<Position>> {
        Ok(self.positions())
    }

    async fn open_orders(&self) -> Result<Vec<OrderStatus>> {
        Ok(self.resting_orders())
    }

    async fn place_limit_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        self.submit(req).map(|(status, _)| status)
    }

    /// The same door: this venue settles a resting limit and nothing else.
    async fn place_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        self.submit(req).map(|(status, _)| status)
    }

    /// Orders the book has held, settled ones included, newest first.
    async fn order_history(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<OrderStatus>> {
        Ok(self
            .orders()
            .into_iter()
            .rev()
            .filter(|order| symbol.is_none_or(|wanted| order.symbol == wanted))
            .take(limit)
            .collect())
    }

    /// Fills the book booked, newest first, which is the journal's own content.
    async fn trades(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<Fill>> {
        Ok(self
            .fills()
            .into_iter()
            .rev()
            .filter(|fill| symbol.is_none_or(|wanted| fill.symbol == wanted))
            .take(limit)
            .collect())
    }

    async fn cancel_order(&self, order_id: &str) -> Result<()> {
        self.cancel(order_id).map(|_| ())
    }

    async fn get_order(&self, order_id: &str) -> Result<OrderStatus> {
        self.order(order_id).ok_or_else(|| {
            BrokerError::Refused(format!("the paper book holds no order {order_id}"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lucina_trading_core::OrderType;

    fn day(date: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(&format!("{date}T12:00:00Z"))
            .unwrap()
            .with_timezone(&Utc)
    }

    fn costs() -> SimConfig {
        SimConfig {
            commission_per_order: 1.0,
            spread_bps: 0.0,
            slippage_bps: 0.0,
            fx_fee_bps: 0.0,
            fee_bps: 0.0,
            base_currency: Some("EUR".to_string()),
            fractional_instruments: Vec::new(),
            fractional_quantity_step: None,
        }
    }

    fn buy(symbol: &str, quantity: f64, limit: f64, at: DateTime<Utc>) -> OrderRequest {
        OrderRequest::limit(
            format!("client-{symbol}-buy"),
            symbol,
            Side::Buy,
            quantity,
            limit,
            TimeValidity::Day,
            "EUR",
            at,
        )
    }

    #[test]
    fn a_book_without_capital_refuses_to_start() {
        let error = PaperBook::new(None, costs()).unwrap_err();
        assert!(
            error.to_string().contains("experimental_capital"),
            "{error}"
        );
        for capital in [0.0, -100.0, f64::NAN, f64::INFINITY] {
            assert!(PaperBook::new(Some(capital), costs()).is_err(), "{capital}");
        }
    }

    #[test]
    fn a_resting_buy_fills_when_the_offer_crosses_its_limit() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(60_000.0), costs()).unwrap();
        let (order, fills) = book.submit(&buy("BTC-EUR", 1.0, 50_000.0, now)).unwrap();
        assert!(fills.is_empty(), "nothing has been quoted yet");
        assert_eq!(order.state, OrderState::Pending);
        assert_eq!(book.cash(), 60_000.0);

        // An offer above the limit leaves the order resting.
        assert!(book
            .set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 50_100.0, now))
            .is_empty());
        assert_eq!(book.resting_orders().len(), 1);

        // The offer comes through the limit: the book pays the offer, not the limit.
        let fills = book.set_quote(PaperQuote::new("BTC-EUR", 49_800.0, 49_900.0, now));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].price, 49_900.0);
        assert_eq!(fills[0].quantity, 1.0);
        assert!((book.cash() - (60_000.0 - 49_900.0 - 1.0)).abs() < 1e-9);
        assert_eq!(book.positions()[0].quantity, 1.0);
        assert_eq!(
            book.order(&order.order_id).unwrap().state,
            OrderState::Filled
        );
    }

    #[test]
    fn a_resting_sell_needs_the_shares_and_a_better_bid_pays_the_bid() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(110_000.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 2.0, 50_000.0, now)).unwrap();
        book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 49_500.0, now));
        assert_eq!(book.positions()[0].quantity, 2.0);

        // Selling more than the book holds is refused, not partially accepted.
        let too_much = OrderRequest::limit(
            "over",
            "BTC-EUR",
            Side::Sell,
            3.0,
            49_000.0,
            TimeValidity::Day,
            "EUR",
            now,
        );
        assert!(book
            .submit(&too_much)
            .is_err_and(|error| error.to_string().contains("holds 2")));

        let rest = OrderRequest::limit(
            "half",
            "BTC-EUR",
            Side::Sell,
            1.0,
            49_000.0,
            TimeValidity::Day,
            "EUR",
            now,
        );
        let (order, fills) = book.submit(&rest).unwrap();
        assert_eq!(fills.len(), 1, "the bid already clears the limit");
        assert_eq!(fills[0].price, 49_000.0);
        assert_eq!(order.state, OrderState::Filled);
        assert_eq!(book.positions()[0].quantity, 1.0);
    }

    #[test]
    fn a_buy_the_book_cannot_afford_takes_only_what_the_cash_covers() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(100.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 5.0, 50_000.0, now)).unwrap();
        let fills = book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 49_500.0, now));
        assert_eq!(fills.len(), 1, "a fraction is all 100 EUR of BTC buys");
        assert!(fills[0].quantity < 5.0 / 100.0, "far short of the order");
        assert!(book.cash() >= 0.0, "and the book never goes negative");
        assert_eq!(book.positions()[0].quantity, fills[0].quantity);
        let rest = &book.resting_orders()[0];
        assert_eq!(rest.state, OrderState::PartiallyFilled);
        assert_eq!(rest.filled_quantity, fills[0].quantity);
    }

    #[test]
    fn a_partial_fill_takes_what_the_cash_allows_and_leaves_the_rest_resting() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(110_000.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 3.0, 50_000.0, now)).unwrap();
        let fills = book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 50_000.0, now));
        assert_eq!(fills.len(), 1);
        let covered = (110_000.0 - costs().commission_per_order) / 50_000.0;
        assert_eq!(fills[0].quantity, covered, "exactly what the cash covers");
        assert!(fills[0].quantity < 3.0, "commission takes the third unit");
        let order = book.resting_orders()[0].clone();
        assert_eq!(order.state, OrderState::PartiallyFilled);
        assert_eq!(order.filled_quantity, covered);
        assert!((order.average_fill_price.unwrap() - 50_000.0).abs() < 1e-9);
    }

    #[test]
    fn a_foreign_instrument_is_charged_the_fx_fee_it_would_really_pay() {
        let now = day("2026-05-06");
        let priced = SimConfig {
            commission_per_order: 0.0,
            fx_fee_bps: 15.0,
            ..costs()
        };
        let book = PaperBook::new(Some(10_000.0), priced).unwrap();
        let request = OrderRequest::limit(
            "us",
            "AAPL",
            Side::Buy,
            10.0,
            200.0,
            TimeValidity::Day,
            "USD",
            now,
        );
        book.submit(&request).unwrap();
        let fills = book.set_quote(PaperQuote::new("AAPL", 199.0, 200.0, now));
        assert_eq!(fills.len(), 1);
        assert!((fills[0].fx_fee - 10.0 * 200.0 * 0.0015).abs() < 1e-9);
        assert!((book.cash() - (10_000.0 - 2_000.0 - 3.0)).abs() < 1e-9);
    }

    #[test]
    fn the_journal_sync_lists_everything_it_has_not_been_told() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(60_000.0), costs()).unwrap();
        assert!(book.unsynced().is_empty());
        book.submit(&buy("BTC-EUR", 1.0, 50_000.0, now)).unwrap();
        assert_eq!(book.unsynced().orders.len(), 1, "the resting order");
        book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 49_500.0, now));
        let sync = book.unsynced();
        assert_eq!(sync.fills.len(), 1);
        assert_eq!(sync.orders.len(), 1);
        assert_eq!(sync.orders[0].state, OrderState::Filled);
        assert!(!sync.is_empty());
        book.mark_synced();
        assert!(book.unsynced().is_empty());
        // A price that changes nothing produces nothing new to write.
        book.set_quote(PaperQuote::new("BTC-EUR", 48_000.0, 48_500.0, now));
        assert!(book.unsynced().is_empty());
    }

    #[test]
    fn a_rebuilt_book_carries_the_same_account_and_never_reuses_an_id() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(60_000.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 1.0, 50_000.0, now)).unwrap();
        book.submit(&buy("ETH-EUR", 2.0, 3_000.0, now)).unwrap();
        book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 49_500.0, now));
        book.set_quote(PaperQuote::new("ETH-EUR", 2_900.0, 2_950.0, now));
        let before = book.state();

        let rebuilt =
            PaperBook::reconstruct(before.capital, costs(), &book.orders(), &book.fills()).unwrap();
        let after = rebuilt.state();
        // Equity is the one figure a rebuilt book cannot answer yet: it is the
        // next cycle's quote that values what the book is holding.
        for (name, got, want) in [
            ("capital", after.capital, before.capital),
            ("cash", after.cash, before.cash),
            ("fills", after.fills as f64, before.fills as f64),
            ("positions", after.positions as f64, before.positions as f64),
            (
                "resting",
                after.resting_orders as f64,
                before.resting_orders as f64,
            ),
            ("fees", after.fees, before.fees),
        ] {
            assert_eq!(
                (name, got),
                (name, want),
                "a restart must not move the account"
            );
        }
        assert!(rebuilt.unsynced().is_empty(), "the journal is caught up");

        // The next order continues the numbering instead of repeating `paper-1`.
        let (order, _) = rebuilt.submit(&buy("SOL-EUR", 10.0, 100.0, now)).unwrap();
        assert_eq!(order.order_id, "paper-3");
        assert_eq!(rebuilt.fills().len(), 2, "no quote has been seen yet");
        rebuilt.set_quote(PaperQuote::new("SOL-EUR", 99.0, 99.5, now));
        let ids: Vec<String> = rebuilt
            .fills()
            .iter()
            .map(|fill| fill.fill_id.clone())
            .collect();
        assert_eq!(ids, vec!["pf-1", "pf-2", "pf-3"]);
    }

    #[test]
    fn a_day_order_does_not_outlive_its_day() {
        let today = day("2026-05-06");
        let book = PaperBook::new(Some(10_000.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 1.0, 1.0, today)).unwrap();
        let tomorrow = day("2026-05-07");
        let expired = book.expire_stale_orders(tomorrow);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].state, OrderState::Cancelled);
        assert_eq!(
            expired[0].status_message.as_deref(),
            Some("validity day passed")
        );
        assert!(book.resting_orders().is_empty());
        assert_eq!(book.unsynced().orders.len(), 1);
    }

    #[test]
    fn a_crossed_or_empty_book_prices_nothing() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(10_000.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 1.0, 50_000.0, now)).unwrap();
        for (bid, ask) in [(50_100.0, 50_000.0), (0.0, 49_000.0), (f64::NAN, 49_000.0)] {
            assert!(
                book.set_quote(PaperQuote::new("BTC-EUR", bid, ask, now))
                    .is_empty(),
                "{bid}/{ask}"
            );
        }
        assert!(book.quotes().is_empty(), "no bad price was ever stored");
        assert_eq!(book.cash(), 10_000.0);
        assert_eq!(book.resting_orders().len(), 1);
    }

    #[test]
    fn a_daily_bar_fills_inside_its_own_range() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(10_000.0), costs()).unwrap();
        book.submit(&buy("ASML.AS", 1.0, 200.0, now)).unwrap();
        let bar = Bar::new(
            "ASML.AS",
            now,
            210.0,
            212.0,
            198.0,
            205.0,
            1e6,
            None::<String>,
        );
        let fills = book.push_bar(&bar);
        assert_eq!(fills.len(), 1);
        assert!(
            fills[0].price <= 200.0 && fills[0].price >= 198.0,
            "{:?}",
            fills[0]
        );
        assert_eq!(book.quote("ASML.AS").unwrap().mid(), 205.0);
    }

    #[tokio::test]
    async fn the_book_answers_the_venue_interface_in_paper_mode() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(60_000.0), costs()).unwrap();
        let venue: &dyn Broker = &book;
        assert_eq!(venue.mode(), ExecutionMode::Paper);
        let status = venue
            .place_limit_order(&buy("BTC-EUR", 1.0, 50_000.0, now))
            .await
            .unwrap();
        assert_eq!(status.order_id, "paper-1");
        assert_eq!(venue.open_orders().await.unwrap().len(), 1);
        book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 49_500.0, now));
        assert!(venue.open_orders().await.unwrap().is_empty());
        let account = venue.account_summary().await.unwrap();
        assert_eq!(account.currency, "EUR");
        assert_eq!(account.margin_exposure, 0.0);
        assert!(
            (account.total - (10_499.0 + 49_250.0)).abs() < 1e-9,
            "cash plus a holding marked at the mid: {}",
            account.total
        );
        assert!(venue.get_order("paper-99").await.is_err());
        assert!(
            venue.cancel_order("paper-1").await.is_err(),
            "already filled"
        );
    }

    #[test]
    fn an_order_type_the_venue_cannot_honour_is_refused_before_the_book_moves() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(10_000.0), costs()).unwrap();
        let mut market_order = buy("BTC-EUR", 1.0, 50_000.0, now);
        market_order.order_type = OrderType::Market;
        market_order.limit_price = None;
        assert!(book.submit(&market_order).is_err_and(|error| error
            .to_string()
            .contains("market orders are not permitted")));
        assert!(book.orders().is_empty());
    }

    #[tokio::test]
    async fn the_book_answers_history_and_fills_from_its_own_journal() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(10_000.0), costs()).unwrap();
        book.submit(&buy("BTC-EUR", 0.1, 60_000.0, now)).unwrap();
        book.submit(&buy("SOL-EUR", 10.0, 100.0, now)).unwrap();
        book.set_quote(PaperQuote::new("BTC-EUR", 50_000.0, 50_100.0, now));

        let history = book.order_history(None, 10).await.unwrap();
        let symbols: Vec<&str> = history.iter().map(|order| order.symbol.as_str()).collect();
        assert_eq!(symbols, vec!["SOL-EUR", "BTC-EUR"], "newest first");
        assert_eq!(book.order_history(None, 1).await.unwrap().len(), 1);
        let btc = book.order_history(Some("BTC-EUR"), 10).await.unwrap();
        assert_eq!(btc.len(), 1);
        assert_eq!(btc[0].state, OrderState::Filled);

        let fills = book.trades(None, 10).await.unwrap();
        assert_eq!(fills.len(), 1, "only the crossed limit filled");
        assert_eq!(fills[0].symbol, "BTC-EUR");
        assert_eq!(fills[0].price, 50_100.0);
        assert!(book.trades(Some("SOL-EUR"), 10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_trigger_order_leaves_the_book_alone() {
        let now = day("2026-05-06");
        let book = PaperBook::new(Some(10_000.0), costs()).unwrap();
        for order_type in [OrderType::Stop, OrderType::TakeProfitLimit] {
            let request = OrderRequest {
                order_type,
                limit_price: None,
                stop_price: Some(40_000.0),
                ..buy("BTC-EUR", 0.1, 60_000.0, now)
            };
            let error = book.place_order(&request).await.unwrap_err();
            assert!(
                matches!(error, BrokerError::Refused(_)),
                "{order_type}: {error}"
            );
            assert!(
                error.to_string().contains("orders are not permitted"),
                "{order_type}: {error}"
            );
        }
        assert!(book.orders().is_empty());
        assert_eq!(book.cash(), 10_000.0);
    }
}
