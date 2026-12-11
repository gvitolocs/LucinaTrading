//! Deterministic backtest broker.
//!
//! Limit orders are filled against historical bars with no look-ahead: an order
//! submitted while processing bar `t` can only be filled from bar `t + 1`
//! onwards, and a fill needs the bar range to actually cross the limit price.
//!
//! Every amount is expressed in the account base currency. This mirrors how
//! Trading 212 presents a demo account: quotes are already converted and the
//! conversion is charged as an explicit FX fee, which `fx_fee_bps` models.
//! A flat per-order commission and a percentage venue fee (`fee_bps`, charged on
//! every fill on both sides, as an exchange bills) are itemised separately in
//! `SimCosts` even though both leave the account as commission on the fill.

use std::collections::BTreeMap;
use std::sync::Mutex;

use async_trait::async_trait;
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

use lucina_trading_core::{
    floor_to_step, instrument_quantity_step, AccountSummary, Bar, ExecutionMode, Fill,
    OrderRequest, OrderState, OrderStatus, OrderType, Position, Side, TimeValidity,
};

use crate::{Broker, BrokerError, Result};

/// Cost model for simulated execution.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SimConfig {
    /// Fixed broker charge per fill event.
    pub commission_per_order: f64,
    /// Full quoted spread in basis points; a buyer pays half of it.
    pub spread_bps: f64,
    /// Adverse move applied to every fill, in basis points.
    pub slippage_bps: f64,
    /// Currency conversion fee charged when the instrument currency differs from the
    /// account base currency, in basis points.
    pub fx_fee_bps: f64,
    /// Venue fee charged on every fill, buy and sell, in basis points of the fill
    /// notional. This is the percentage toll a crypto exchange takes, as opposed to
    /// the fixed per-order commission Trading 212 charges.
    pub fee_bps: f64,
    /// Account currency. `None` means a single-currency account with no FX fee.
    pub base_currency: Option<String>,
    /// Instruments this venue trades in fractions, mirroring the policy of the
    /// same name. Anything else is filled in whole units.
    pub fractional_instruments: Vec<String>,
    /// Quantity step for a fractional instrument. Unset means 1e-8.
    pub fractional_quantity_step: Option<f64>,
}

impl SimConfig {
    /// A fee-free single currency simulation.
    pub fn frictionless(base_currency: Option<String>) -> Self {
        Self {
            base_currency,
            ..Self::default()
        }
    }

    /// Smallest quantity `symbol` can be filled in (LTSIM-02).
    pub fn quantity_step(&self, symbol: &str) -> f64 {
        instrument_quantity_step(
            &self.fractional_instruments,
            self.fractional_quantity_step,
            symbol,
        )
    }

    fn fx_fee_applies(&self, currency: &str) -> bool {
        match &self.base_currency {
            Some(base) => !base.eq_ignore_ascii_case(currency),
            None => false,
        }
    }
}

/// Aggregate costs incurred by the simulation.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SimCosts {
    pub commission: f64,
    pub spread_cost: f64,
    pub slippage_cost: f64,
    pub fx_fee: f64,
    /// Percentage venue fee paid on fills, itemised apart from the fixed
    /// per-order commission even though both leave the account as commission.
    pub fee: f64,
}

impl SimCosts {
    pub fn total(&self) -> f64 {
        self.commission + self.spread_cost + self.slippage_cost + self.fx_fee + self.fee
    }
}

#[derive(Debug, Clone)]
struct SimPosition {
    symbol: String,
    currency: String,
    quantity: f64,
    /// Average acquisition cost per unit, costs included, in base currency.
    average_price: f64,
}

#[derive(Debug)]
struct SimState {
    config: SimConfig,
    starting_capital: f64,
    cash: f64,
    next_order_number: u64,
    next_fill_number: u64,
    orders: Vec<OrderStatus>,
    fills: Vec<Fill>,
    positions: BTreeMap<String, SimPosition>,
    last_prices: BTreeMap<String, f64>,
    last_timestamps: BTreeMap<String, DateTime<Utc>>,
    /// Session day each working order was first exposed to, so `TimeValidity::Day`
    /// can end with that session instead of resting forever.
    working_days: BTreeMap<String, NaiveDate>,
    bars_applied: usize,
    realised_pnl: f64,
    costs: SimCosts,
}

/// Simulated venue used by the backtest harness.
#[derive(Debug)]
pub struct SimBroker {
    state: Mutex<SimState>,
}

impl SimBroker {
    /// Starting capital comes from the policy file, so it is validated rather
    /// than trusted.
    pub fn new(config: SimConfig, starting_capital: f64) -> std::result::Result<Self, BrokerError> {
        if !starting_capital.is_finite() || starting_capital <= 0.0 {
            return Err(BrokerError::Refused(format!(
                "a simulation needs positive finite starting capital, got {starting_capital}"
            )));
        }
        Ok(Self {
            state: Mutex::new(SimState {
                config,
                starting_capital,
                cash: starting_capital,
                next_order_number: 1,
                next_fill_number: 1,
                orders: Vec::new(),
                fills: Vec::new(),
                positions: BTreeMap::new(),
                last_prices: BTreeMap::new(),
                last_timestamps: BTreeMap::new(),
                working_days: BTreeMap::new(),
                bars_applied: 0,
                realised_pnl: 0.0,
                costs: SimCosts::default(),
            }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SimState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Advance the simulated market by one bar: end the day of every order whose
    /// session is over, then try to fill the rest inside the bar's range.
    pub fn push_bar(&self, bar: &Bar) -> Vec<Fill> {
        self.apply_bar(bar, true)
    }

    fn apply_bar(&self, bar: &Bar, counted: bool) -> Vec<Fill> {
        let mut state = self.lock();
        state.last_prices.insert(bar.symbol.clone(), bar.close);
        state
            .last_timestamps
            .insert(bar.symbol.clone(), bar.timestamp);
        if counted {
            state.bars_applied += 1;
        }
        expire_day_orders(&mut state, bar);

        let mut produced = Vec::new();
        for index in 0..state.orders.len() {
            let order = state.orders[index].clone();
            if order.state.is_terminal() || order.symbol != bar.symbol {
                continue;
            }
            let Some(fill) = try_fill(&mut state, index, bar) else {
                continue;
            };
            produced.push(fill);
        }
        produced
    }

    pub fn starting_capital(&self) -> f64 {
        self.lock().starting_capital
    }

    pub fn cash(&self) -> f64 {
        self.lock().cash
    }

    pub fn realised_pnl(&self) -> f64 {
        self.lock().realised_pnl
    }

    pub fn costs(&self) -> SimCosts {
        self.lock().costs
    }

    pub fn fills(&self) -> Vec<Fill> {
        self.lock().fills.clone()
    }

    pub fn orders(&self) -> Vec<OrderStatus> {
        self.lock().orders.clone()
    }

    /// Open positions as the ledger sees them, without the async round trip.
    pub fn holdings(&self) -> Vec<Position> {
        let state = self.lock();
        state
            .positions
            .values()
            .map(|position| {
                let price = state
                    .last_prices
                    .get(&position.symbol)
                    .copied()
                    .unwrap_or(position.average_price);
                Position {
                    symbol: position.symbol.clone(),
                    quantity: position.quantity,
                    average_price: position.average_price,
                    current_price: Some(price),
                    market_value: position.quantity * price,
                    unrealised_pnl: (price - position.average_price) * position.quantity,
                    currency: position.currency.clone(),
                }
            })
            .collect()
    }

    pub fn bars_applied(&self) -> usize {
        self.lock().bars_applied
    }

    /// Equity = cash plus open positions marked at the latest close.
    pub fn equity(&self) -> f64 {
        let state = self.lock();
        let holdings: f64 = state
            .positions
            .values()
            .map(|position| {
                let price = state
                    .last_prices
                    .get(&position.symbol)
                    .copied()
                    .unwrap_or(position.average_price);
                position.quantity * price
            })
            .sum();
        state.cash + holdings
    }

    pub fn unrealised_pnl(&self) -> f64 {
        let state = self.lock();
        state
            .positions
            .values()
            .map(|position| {
                let price = state
                    .last_prices
                    .get(&position.symbol)
                    .copied()
                    .unwrap_or(position.average_price);
                (price - position.average_price) * position.quantity
            })
            .sum()
    }

    /// Submit an order for the *next* bar, so signals never trade on the bar
    /// that produced them.
    pub fn submit(&self, req: &OrderRequest) -> Result<OrderStatus> {
        // A backtest fills a resting limit by asking whether the next bar crossed
        // it. Nothing in a historical bar answers for an order that becomes a
        // market order on a trigger, so this venue stays limit-only and says so.
        if req.order_type != OrderType::Limit {
            return Err(BrokerError::Refused(format!(
                "{} orders are not permitted in phase 1",
                req.order_type
            )));
        }
        if let Err(reason) = req.validate() {
            return Err(BrokerError::Refused(reason.join("; ")));
        }
        let mut state = self.lock();
        let order_id = format!("sim-{}", state.next_order_number);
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
            status_message: Some("queued for the next bar".to_string()),
            created_at: req.created_at,
            updated_at: req.created_at,
        };
        state.orders.push(status.clone());
        Ok(status)
    }

    /// Cancel a resting order.
    pub fn cancel(&self, order_id: &str) -> Result<()> {
        let mut state = self.lock();
        let order = state
            .orders
            .iter_mut()
            .find(|order| order.order_id == order_id)
            .ok_or_else(|| BrokerError::Refused(format!("unknown order '{order_id}'")))?;
        if order.state.is_terminal() {
            return Err(BrokerError::Refused(format!(
                "order {order_id} is already {}",
                order.state
            )));
        }
        order.state = OrderState::Cancelled;
        order.status_message = Some("cancelled".to_string());
        Ok(())
    }

    /// Last close observed for a symbol.
    pub fn last_price(&self, symbol: &str) -> Option<f64> {
        self.lock().last_prices.get(symbol).copied()
    }

    /// Close the simulated session: every open position is sold at the last
    /// observed close and any order that never crossed is cancelled, so nothing
    /// is left silently pending. Synthetic liquidation bars are not counted as
    /// market history.
    pub fn close_positions_at_last_close(&self) -> Vec<Fill> {
        let holdings: Vec<SimPosition> = self.lock().positions.values().cloned().collect();
        let mut produced = Vec::new();

        for position in holdings {
            let (price, timestamp) = {
                let state = self.lock();
                match (
                    state.last_prices.get(&position.symbol).copied(),
                    state.last_timestamps.get(&position.symbol).copied(),
                ) {
                    (Some(price), Some(timestamp)) => (price, timestamp),
                    _ => continue,
                }
            };
            let req = OrderRequest::limit(
                format!("sim-liquidate-{}", position.symbol),
                position.symbol.clone(),
                Side::Sell,
                position.quantity,
                price,
                TimeValidity::Day,
                position.currency.clone(),
                timestamp,
            );
            if self.submit(&req).is_err() {
                continue;
            }
            // A flat bar pins every fill to the close, whatever the fees.
            let bar = Bar::new(
                position.symbol.clone(),
                timestamp,
                price,
                price,
                price,
                price,
                1e12,
                None::<String>,
            );
            produced.extend(self.apply_bar(&bar, false));
        }

        let resting: Vec<String> = self
            .orders()
            .into_iter()
            .filter(|order| !order.state.is_terminal())
            .map(|order| order.order_id)
            .collect();
        for order_id in resting {
            let _ = self.cancel(&order_id);
        }
        produced
    }
}

impl Default for SimBroker {
    fn default() -> Self {
        Self::new(SimConfig::default(), 1_000.0).expect("1000 is a valid capital")
    }
}

/// Enforce `TimeValidity::Day` against the bar stream.
///
/// A day order is worked for one session: the first bar it can be challenged on,
/// which is the bar *after* the one that produced the signal since this venue never
/// trades the signal bar itself. The next bar ends that session, so an unfilled
/// remainder is cancelled rather than resting for the rest of the archive.
fn expire_day_orders(state: &mut SimState, bar: &Bar) {
    let day = bar.timestamp.date_naive();
    let mut stale = Vec::new();
    for (index, order) in state.orders.iter().enumerate() {
        if order.state.is_terminal()
            || order.symbol != bar.symbol
            || !matches!(order.time_validity, TimeValidity::Day)
        {
            continue;
        }
        if day < order.created_at.date_naive() {
            // The market clock has not reached this order yet.
            continue;
        }
        match state.working_days.get(&order.order_id).copied() {
            None => {
                state.working_days.insert(order.order_id.clone(), day);
            }
            Some(session) if session < day => stale.push(index),
            Some(_) => {}
        }
    }
    for index in stale {
        let order = &mut state.orders[index];
        order.state = OrderState::Cancelled;
        order.status_message = Some("validity day passed".to_string());
        order.updated_at = bar.timestamp;
    }
}

/// Try to fill `order_index` inside `bar`, returning the fill if one happened.
fn try_fill(state: &mut SimState, order_index: usize, bar: &Bar) -> Option<Fill> {
    let order = state.orders[order_index].clone();
    let limit_price = order.limit_price?;
    let remaining = order.unfilled_quantity();
    if remaining <= 0.0 {
        return None;
    }

    let crossed = match order.side {
        Side::Buy => bar.low <= limit_price,
        Side::Sell => bar.high >= limit_price,
    };
    if !crossed {
        return None;
    }

    let base = match order.side {
        Side::Buy => limit_price.min(bar.open),
        Side::Sell => limit_price.max(bar.open),
    };
    let half_spread = base * state.config.spread_bps / 10_000.0 / 2.0;
    let slippage = base * state.config.slippage_bps / 10_000.0;
    let raw_price = match order.side {
        Side::Buy => base + half_spread + slippage,
        Side::Sell => (base - half_spread - slippage).max(f64::EPSILON),
    };
    let price = raw_price.clamp(bar.low, bar.high);

    let fx_rate = state.config.fx_fee_bps / 10_000.0;
    let fee_rate = state.config.fee_bps / 10_000.0;
    let fx_applies = state.config.fx_fee_applies(&order.currency);
    let unit_cost = price * (1.0 + if fx_applies { fx_rate } else { 0.0 } + fee_rate);
    let commission = state.config.commission_per_order;

    let mut quantity = remaining;
    match order.side {
        Side::Buy => {
            let affordable = if unit_cost > 0.0 {
                floor_to_step(
                    (state.cash - commission) / unit_cost,
                    state.config.quantity_step(&order.symbol),
                )
            } else {
                0.0
            };
            quantity = quantity.min(affordable);
        }
        Side::Sell => {
            let held = state
                .positions
                .get(&order.symbol)
                .map(|position| position.quantity)
                .unwrap_or(0.0);
            quantity = quantity.min(held);
        }
    }
    if quantity <= 0.0 {
        return None;
    }

    let notional = quantity * price;
    let fx_fee = if fx_applies { notional * fx_rate } else { 0.0 };
    let fee = notional * fee_rate;
    let spread_cost = quantity * half_spread;
    let slippage_cost = quantity * slippage;

    match order.side {
        Side::Buy => {
            state.cash -= notional + commission + fee + fx_fee;
            let entry = state
                .positions
                .entry(order.symbol.clone())
                .or_insert(SimPosition {
                    symbol: order.symbol.clone(),
                    currency: order.currency.clone(),
                    quantity: 0.0,
                    average_price: 0.0,
                });
            let added_cost = notional + commission + fee + fx_fee;
            let new_quantity = entry.quantity + quantity;
            entry.average_price = if new_quantity > 0.0 {
                (entry.quantity * entry.average_price + added_cost) / new_quantity
            } else {
                0.0
            };
            entry.quantity = new_quantity;
        }
        Side::Sell => {
            let proceeds = notional - commission - fee - fx_fee;
            let entry = state.positions.get_mut(&order.symbol)?;
            state.cash += proceeds;
            let cost_released = quantity.min(entry.quantity) * entry.average_price;
            state.realised_pnl += proceeds - cost_released;
            entry.quantity -= quantity;
            if entry.quantity <= 1e-12 {
                state.positions.remove(&order.symbol);
            }
        }
    }

    state.costs.commission += commission;
    state.costs.spread_cost += spread_cost;
    state.costs.slippage_cost += slippage_cost;
    state.costs.fx_fee += fx_fee;
    state.costs.fee += fee;

    let fill = Fill {
        fill_id: format!("sf-{}", state.next_fill_number),
        order_id: order.order_id.clone(),
        symbol: order.symbol.clone(),
        side: order.side,
        quantity,
        price,
        // The venue takes both charges on the same ticket, and every consumer pays
        // the fill out of cash through `commission`, so the percentage fee rides
        // here and stays itemised in `SimCosts::fee`.
        commission: commission + fee,
        fx_fee,
        currency: order.currency.clone(),
        timestamp: bar.timestamp,
    };
    state.next_fill_number += 1;
    state.fills.push(fill.clone());

    let filled = order.filled_quantity + quantity;
    let previous_value = order.filled_quantity * order.average_fill_price.unwrap_or(0.0);
    let order = &mut state.orders[order_index];
    order.filled_quantity = filled;
    order.average_fill_price = if filled > 0.0 {
        Some((previous_value + quantity * price) / filled)
    } else {
        None
    };
    order.updated_at = bar.timestamp;
    order.state = if filled >= order.requested_quantity - 1e-12 {
        OrderState::Filled
    } else {
        OrderState::PartiallyFilled
    };
    order.status_message = Some(format!("filled {filled} of {}", order.requested_quantity));
    Some(fill)
}

#[async_trait]
impl Broker for SimBroker {
    fn mode(&self) -> ExecutionMode {
        ExecutionMode::Backtest
    }

    async fn account_summary(&self) -> Result<AccountSummary> {
        let state = self.lock();
        let holdings: f64 = state
            .positions
            .values()
            .map(|position| {
                let price = state
                    .last_prices
                    .get(&position.symbol)
                    .copied()
                    .unwrap_or(position.average_price);
                position.quantity * price
            })
            .sum();
        Ok(AccountSummary {
            currency: state.config.base_currency.clone().unwrap_or_default(),
            cash: state.cash,
            equities: holdings,
            total: state.cash + holdings,
            available_cash_to_trade: state.cash,
            margin_exposure: 0.0,
        })
    }

    async fn positions(&self) -> Result<Vec<Position>> {
        Ok(self.holdings())
    }

    async fn open_orders(&self) -> Result<Vec<OrderStatus>> {
        Ok(self
            .orders()
            .into_iter()
            .filter(|order| !order.state.is_terminal())
            .collect())
    }

    async fn place_limit_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        self.submit(req)
    }

    /// The same door: this venue takes a resting limit and nothing else.
    async fn place_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        self.submit(req)
    }

    /// Everything the simulation has submitted, newest first.
    async fn order_history(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<OrderStatus>> {
        Ok(self
            .orders()
            .into_iter()
            .rev()
            .filter(|order| symbol.is_none_or(|wanted| order.symbol == wanted))
            .take(limit)
            .collect())
    }

    /// Every fill the simulation booked, newest first.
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
        self.cancel(order_id)
    }

    async fn get_order(&self, order_id: &str) -> Result<OrderStatus> {
        self.lock()
            .orders
            .iter()
            .find(|order| order.order_id == order_id)
            .cloned()
            .ok_or_else(|| BrokerError::Refused(format!("unknown order '{order_id}'")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use lucina_trading_core::OrderType;

    fn at(day: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, day, 9, 0, 0).unwrap()
    }

    fn bar(symbol: &str, day: u32, open: f64, high: f64, low: f64, close: f64) -> Bar {
        Bar::new(
            symbol,
            at(day),
            open,
            high,
            low,
            close,
            1_000_000.0,
            None::<String>,
        )
    }

    fn order(side: Side, quantity: f64, limit: f64) -> OrderRequest {
        OrderRequest::limit(
            "cid-1",
            "VWCEd_EQ",
            side,
            quantity,
            limit,
            TimeValidity::Day,
            "EUR",
            at(2),
        )
    }

    /// The same ticket held across sessions instead of dying with its day, for the
    /// tests that are about something other than validity.
    fn gtc_order(side: Side, quantity: f64, limit: f64) -> OrderRequest {
        OrderRequest::limit(
            "cid-1",
            "VWCEd_EQ",
            side,
            quantity,
            limit,
            TimeValidity::Gtc,
            "EUR",
            at(2),
        )
    }

    fn book(config: SimConfig, capital: f64) -> SimBroker {
        SimBroker::new(config, capital).expect("valid capital")
    }

    #[test]
    fn a_bar_never_fills_an_order_submitted_after_it() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        // Bar 1 sits under the limit but is consumed before the order exists.
        sim.push_bar(&bar("VWCEd_EQ", 1, 9.0, 9.8, 8.9, 9.4));
        let status = sim.submit(&order(Side::Buy, 2.0, 9.5)).unwrap();
        assert_eq!(sim.cash(), 1_000.0, "submitting must not spend anything");
        assert_eq!(status.state, OrderState::Pending);
        assert_eq!(sim.bars_applied(), 1);

        let fills = sim.push_bar(&bar("VWCEd_EQ", 2, 9.6, 9.9, 9.1, 9.3));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].order_id, status.order_id);
        assert_eq!(fills[0].timestamp, at(2), "it fills on the next bar");
        assert_eq!(sim.bars_applied(), 2);
    }

    #[tokio::test]
    async fn a_limit_never_crossed_stays_resting() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.submit(&gtc_order(Side::Buy, 2.0, 9.0)).unwrap();
        for day in 1..=3 {
            assert!(sim
                .push_bar(&bar("VWCEd_EQ", day, 9.6, 9.9, 9.5, 9.7))
                .is_empty());
        }
        assert_eq!(sim.cash(), 1_000.0);
        assert!(sim.fills().is_empty());
        assert_eq!(sim.orders()[0].state, OrderState::Pending);
        assert_eq!(sim.open_orders().await.unwrap().len(), 1);
    }

    #[test]
    fn a_day_order_expires_when_its_session_ends() {
        // LTSIM-01: a limit that was never reached during its day must not fill
        // on a later one, however far the market moves into it afterwards.
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.4, 9.8, 10.1));
        sim.submit(&order(Side::Buy, 2.0, 8.0)).unwrap();

        assert!(
            sim.push_bar(&bar("VWCEd_EQ", 3, 10.0, 10.4, 9.8, 10.1))
                .is_empty(),
            "the session bar never reaches the limit"
        );
        assert_eq!(sim.orders()[0].state, OrderState::Pending);

        assert!(
            sim.push_bar(&bar("VWCEd_EQ", 4, 7.0, 7.4, 6.8, 7.1))
                .is_empty(),
            "a new day ends the order instead of filling it"
        );
        assert_eq!(sim.orders()[0].state, OrderState::Cancelled);
        assert_eq!(
            sim.orders()[0].status_message.as_deref(),
            Some("validity day passed")
        );
        assert_eq!(sim.orders()[0].unfilled_quantity(), 2.0);
        assert!(sim.fills().is_empty());
        assert_eq!(sim.cash(), 1_000.0);
        assert!(
            sim.orders().iter().all(|order| order.state.is_terminal()),
            "nothing is left working"
        );
    }

    #[test]
    fn a_partial_day_order_leaves_no_working_remainder() {
        // LTSIM-01, the shape the backtest hit: one unit filled, the rest left
        // working for two years.
        let config = SimConfig {
            commission_per_order: 1.0,
            ..SimConfig::frictionless(Some("EUR".into()))
        };
        let sim = book(config, 100.0);
        sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 10.2));
        sim.submit(&order(Side::Buy, 10.0, 10.0)).unwrap();

        let fills = sim.push_bar(&bar("VWCEd_EQ", 3, 10.0, 10.5, 9.9, 10.2));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].quantity, 9.0, "only nine units are affordable");
        assert_eq!(sim.orders()[0].state, OrderState::PartiallyFilled);

        assert!(
            sim.push_bar(&bar("VWCEd_EQ", 4, 9.0, 9.5, 8.9, 9.2))
                .is_empty(),
            "the tenth unit is cancelled with its day, not carried into the next"
        );
        assert_eq!(sim.orders()[0].state, OrderState::Cancelled);
        assert_eq!(sim.orders()[0].filled_quantity, 9.0, "the fill is kept");
        assert_eq!(sim.orders()[0].unfilled_quantity(), 1.0);
        assert_eq!(sim.fills().len(), 1);
    }

    #[test]
    fn a_gtc_order_stays_working_after_its_day() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        let request = OrderRequest {
            time_validity: TimeValidity::Gtc,
            ..order(Side::Buy, 2.0, 8.0)
        };
        sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.4, 9.8, 10.1));
        sim.submit(&request).unwrap();

        assert!(sim
            .push_bar(&bar("VWCEd_EQ", 3, 10.0, 10.4, 9.8, 10.1))
            .is_empty());
        assert_eq!(sim.orders()[0].state, OrderState::Pending);

        let fills = sim.push_bar(&bar("VWCEd_EQ", 9, 7.0, 7.4, 6.8, 7.1));
        assert_eq!(fills.len(), 1, "good until filled or cancelled");
        assert_eq!(fills[0].quantity, 2.0);
    }

    #[test]
    fn a_fractional_instrument_buys_the_coin_it_could_not_buy_before() {
        // LTSIM-02: 100 EUR against a 46,855.68 bitcoin buys a fraction of one.
        let config = SimConfig {
            fractional_instruments: vec!["BTCEUR".to_string()],
            ..SimConfig::frictionless(Some("EUR".into()))
        };
        let sim = book(config, 100.0);
        sim.submit(&btc(1.0, 46_855.68)).unwrap();

        let fills = sim.push_bar(&bar("BTCEUR", 3, 46_855.68, 47_000.0, 46_800.0, 46_900.0));
        assert_eq!(fills.len(), 1, "the dip is bought instead of rejected");
        let bought = fills[0].quantity;
        assert!((bought - 0.00213421).abs() < 1e-11, "{bought}");
        assert!(
            bought * 46_855.68 <= 100.0,
            "a fill never spends more than the cash: {bought}"
        );
        assert!(
            (bought + 1e-8) * 46_855.68 > 100.0,
            "one more step would not have fitted: {bought}"
        );
        assert!(sim.cash() >= 0.0 && sim.cash() < 1.0, "{}", sim.cash());
        assert_eq!(sim.orders()[0].state, OrderState::PartiallyFilled);
        assert!(
            (sim.orders()[0].unfilled_quantity() - (1.0 - bought)).abs() < 1e-12,
            "{:?}",
            sim.orders()[0]
        );
    }

    #[test]
    fn an_unlisted_instrument_still_buys_no_coin() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 100.0);
        sim.submit(&btc(1.0, 46_855.68)).unwrap();
        assert!(
            sim.push_bar(&bar("BTCEUR", 3, 46_855.68, 47_000.0, 46_800.0, 46_900.0))
                .is_empty(),
            "whole-unit sizing floors a fraction of a coin to nothing"
        );
        assert_eq!(sim.orders()[0].state, OrderState::Pending);
        assert_eq!(sim.cash(), 100.0);
    }

    #[test]
    fn a_coarser_fractional_step_floors_harder_and_never_up() {
        for (step, expected) in [(1e-8, 0.00213421), (0.001, 0.002), (0.01, 0.0)] {
            let config = SimConfig {
                fractional_instruments: vec!["BTCEUR".to_string()],
                fractional_quantity_step: Some(step),
                ..SimConfig::frictionless(Some("EUR".into()))
            };
            let sim = book(config, 100.0);
            sim.submit(&btc(5.0, 46_855.68)).unwrap();
            let fills = sim.push_bar(&bar("BTCEUR", 3, 46_855.68, 47_000.0, 46_800.0, 46_900.0));
            if expected <= 0.0 {
                assert!(
                    fills.is_empty(),
                    "100 EUR affords no whole {step} block at 46,855.68"
                );
                assert_eq!(sim.orders()[0].state, OrderState::Pending);
                assert_eq!(sim.cash(), 100.0);
            } else {
                assert_eq!(fills.len(), 1, "step {step}");
                assert!(
                    (fills[0].quantity - expected).abs() < 1e-12,
                    "step {step} gave {}",
                    fills[0].quantity
                );
                assert!(
                    fills[0].quantity * 46_855.68 <= 100.0,
                    "step {step} spent more than the cash"
                );
            }
        }
    }

    fn btc(quantity: f64, limit: f64) -> OrderRequest {
        OrderRequest::limit(
            "cid-btc",
            "BTCEUR",
            Side::Buy,
            quantity,
            limit,
            TimeValidity::Day,
            "EUR",
            at(2),
        )
    }

    #[test]
    fn buy_costs_are_commission_plus_half_spread_plus_slippage() {
        let config = SimConfig {
            commission_per_order: 1.0,
            spread_bps: 100.0,
            slippage_bps: 50.0,
            fx_fee_bps: 0.0,
            fee_bps: 0.0,
            base_currency: Some("EUR".into()),
            fractional_instruments: Vec::new(),
            fractional_quantity_step: None,
        };
        let sim = book(config, 1_000.0);
        sim.submit(&order(Side::Buy, 2.0, 10.0)).unwrap();
        // An open above the limit still pays the limit, not the open.
        let fills = sim.push_bar(&bar("VWCEd_EQ", 2, 10.5, 10.6, 9.8, 10.4));
        assert_eq!(fills.len(), 1);
        let fill = &fills[0];
        assert!((fill.price - 10.1).abs() < 1e-12, "{}", fill.price);
        assert_eq!(fill.quantity, 2.0);
        assert_eq!(fill.commission, 1.0);
        assert_eq!(fill.fx_fee, 0.0);
        assert_eq!(fill.fill_id, "sf-1");
        assert!((sim.cash() - (1_000.0 - 2.0 * 10.1 - 1.0)).abs() < 1e-9);

        let costs = sim.costs();
        assert!((costs.spread_cost - 0.1).abs() < 1e-12, "{costs:?}");
        assert!((costs.slippage_cost - 0.1).abs() < 1e-12, "{costs:?}");
        assert!((costs.total() - 1.2).abs() < 1e-9, "{costs:?}");

        let order = &sim.orders()[0];
        assert_eq!(order.state, OrderState::Filled);
        assert_eq!(order.filled_quantity, 2.0);
        assert!((order.average_fill_price.unwrap() - 10.1).abs() < 1e-12);
        assert_eq!(order.status_message.as_deref(), Some("filled 2 of 2"));
    }

    #[test]
    fn a_percentage_fee_is_taken_on_both_sides_of_a_round_trip() {
        let config = SimConfig {
            commission_per_order: 1.0,
            fee_bps: 100.0,
            ..SimConfig::frictionless(Some("EUR".into()))
        };
        let sim = book(config, 1_000.0);
        sim.submit(&order(Side::Buy, 10.0, 10.0)).unwrap();
        let buys = sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 10.2));
        assert_eq!(buys.len(), 1);
        let buy = &buys[0];
        assert!((buy.price - 10.0).abs() < 1e-12, "{}", buy.price);
        // 100 notional at 1%, charged on top of the flat per-order commission.
        assert!((buy.commission - 2.0).abs() < 1e-9, "{buy:?}");
        assert!(
            (sim.cash() - (1_000.0 - 100.0 - 1.0 - 1.0)).abs() < 1e-9,
            "{}",
            sim.cash()
        );

        sim.submit(&OrderRequest::limit(
            "cid-2",
            "VWCEd_EQ",
            Side::Sell,
            10.0,
            10.0,
            TimeValidity::Day,
            "EUR",
            at(2),
        ))
        .unwrap();
        let sells = sim.push_bar(&bar("VWCEd_EQ", 3, 10.5, 11.0, 10.2, 10.8));
        assert_eq!(sells.len(), 1);
        let sell = &sells[0];
        assert!((sell.price - 10.5).abs() < 1e-12, "{}", sell.price);
        assert!((sell.commission - 2.05).abs() < 1e-9, "{sell:?}");
        assert!(
            (sim.cash() - (898.0 + 105.0 - 1.0 - 1.05)).abs() < 1e-9,
            "{}",
            sim.cash()
        );

        let costs = sim.costs();
        assert!((costs.commission - 2.0).abs() < 1e-9, "{costs:?}");
        assert!((costs.fee - 2.05).abs() < 1e-9, "{costs:?}");
        assert!((costs.total() - 4.05).abs() < 1e-9, "{costs:?}");
    }

    #[test]
    fn a_fee_is_counted_before_the_cash_is_spent() {
        let config = SimConfig {
            fee_bps: 200.0,
            ..SimConfig::frictionless(Some("EUR".into()))
        };
        // 101 EUR buys 9 units at 10.0 once the 2% toll is priced in, not 10.
        let sim = book(config, 101.0);
        sim.submit(&order(Side::Buy, 10.0, 10.0)).unwrap();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 10.2));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].quantity, 9.0, "{:?}", fills[0]);
        assert!((sim.cash() - 9.2).abs() < 1e-9, "{}", sim.cash());
        assert_eq!(sim.orders()[0].state, OrderState::PartiallyFilled);
    }

    #[test]
    fn the_fee_defaults_to_zero_and_a_zero_fee_changes_nothing() {
        assert_eq!(SimConfig::default().fee_bps, 0.0, "no invented venue fee");
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.submit(&order(Side::Buy, 2.0, 10.0)).unwrap();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 10.2));
        assert_eq!(fills[0].commission, 0.0);
        assert_eq!(sim.costs().fee, 0.0);
        assert_eq!(sim.costs().total(), 0.0);
    }

    #[test]
    fn a_deeper_open_improves_a_buy_and_a_higher_open_improves_a_sell() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.submit(&order(Side::Buy, 1.0, 10.0)).unwrap();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 2, 9.2, 9.5, 9.0, 9.4));
        assert!((fills[0].price - 9.2).abs() < 1e-12, "{}", fills[0].price);

        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 10.2));
        sim.submit(&order(Side::Buy, 1.0, 10.0)).unwrap();
        sim.push_bar(&bar("VWCEd_EQ", 3, 10.2, 10.4, 10.0, 10.3));
        sim.submit(&order(Side::Sell, 1.0, 10.0)).unwrap();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 4, 10.7, 10.9, 10.6, 10.8));
        assert_eq!(fills.len(), 1);
        assert!((fills[0].price - 10.7).abs() < 1e-12, "{:?}", fills[0]);
    }

    #[test]
    fn buys_are_capped_by_available_cash() {
        let config = SimConfig {
            commission_per_order: 1.0,
            ..SimConfig::frictionless(Some("EUR".into()))
        };
        let sim = book(config, 100.0);
        sim.submit(&gtc_order(Side::Buy, 10.0, 10.0)).unwrap();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 10.2));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].quantity, 9.0, "(100 - 1) / 10 = 9 units");
        assert_eq!(sim.orders()[0].state, OrderState::PartiallyFilled);
        assert!((sim.cash() - 9.0).abs() < 1e-12, "{}", sim.cash());

        // Nothing left to spend: the remainder waits instead of borrowing.
        assert!(sim
            .push_bar(&bar("VWCEd_EQ", 3, 10.0, 10.5, 9.9, 10.2))
            .is_empty());
        assert_eq!(sim.orders()[0].state, OrderState::PartiallyFilled);
        assert_eq!(sim.orders()[0].unfilled_quantity(), 1.0);
        assert_eq!(sim.fills().len(), 1);
    }

    #[tokio::test]
    async fn sells_are_capped_by_the_holding_and_never_go_short() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.submit(&gtc_order(Side::Sell, 3.0, 12.0)).unwrap();
        assert!(sim
            .push_bar(&bar("VWCEd_EQ", 2, 12.0, 12.5, 11.5, 12.2))
            .is_empty());
        assert_eq!(sim.orders()[0].state, OrderState::Pending);
        assert!(sim.positions().await.unwrap().is_empty());

        sim.submit(&gtc_order(Side::Buy, 2.0, 12.0)).unwrap();
        sim.push_bar(&bar("VWCEd_EQ", 3, 12.0, 12.5, 11.5, 12.2));
        assert_eq!(sim.positions().await.unwrap()[0].quantity, 2.0);

        let sell_id = sim.orders()[0].order_id.clone();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 4, 12.0, 13.0, 11.9, 12.8));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].order_id, sell_id);
        assert_eq!(fills[0].quantity, 2.0, "only the two held units are sold");
        assert!((fills[0].price - 12.0).abs() < 1e-12, "{:?}", fills[0]);
        assert!(sim.positions().await.unwrap().is_empty());
        assert_eq!(
            sim.orders()[0].state,
            OrderState::PartiallyFilled,
            "the third unit stays unfilled instead of opening a short"
        );
        assert_eq!(sim.orders()[0].unfilled_quantity(), 1.0);
    }

    #[tokio::test]
    async fn realised_pnl_uses_the_average_cost_including_fees() {
        let config = SimConfig {
            commission_per_order: 1.0,
            ..SimConfig::frictionless(Some("EUR".into()))
        };
        let sim = book(config, 1_000.0);
        sim.submit(&order(Side::Buy, 2.0, 10.0)).unwrap();
        sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.5, 9.9, 11.0));

        // Basis = (2 * 10 + 1) / 2 = 10.5, marked against the 11.0 close.
        let position = &sim.positions().await.unwrap()[0];
        assert!(
            (position.average_price - 10.5).abs() < 1e-12,
            "{position:?}"
        );
        assert!((position.market_value - 22.0).abs() < 1e-12);
        assert!((position.unrealised_pnl - 1.0).abs() < 1e-12);
        assert_eq!(position.symbol, "VWCEd_EQ");
        assert!((sim.equity() - 1_001.0).abs() < 1e-9, "{}", sim.equity());
        assert!((sim.unrealised_pnl() - 1.0).abs() < 1e-12);
        assert_eq!(sim.realised_pnl(), 0.0);

        sim.submit(&order(Side::Sell, 2.0, 12.0)).unwrap();
        let fills = sim.push_bar(&bar("VWCEd_EQ", 3, 11.0, 12.0, 10.9, 11.5));
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].side, Side::Sell);
        assert!((fills[0].price - 12.0).abs() < 1e-12, "{:?}", fills[0]);
        // Proceeds 2 * 12 - 1 against a basis of 21.
        assert!(
            (sim.realised_pnl() - 2.0).abs() < 1e-9,
            "{}",
            sim.realised_pnl()
        );
        assert!(sim.positions().await.unwrap().is_empty());
        assert!((sim.equity() - 1_002.0).abs() < 1e-9, "{}", sim.equity());
        assert!((sim.costs().commission - 2.0).abs() < 1e-12);
    }

    #[tokio::test]
    async fn fx_fees_apply_only_to_foreign_instruments() {
        let config = SimConfig {
            fx_fee_bps: 150.0,
            base_currency: Some("EUR".into()),
            ..SimConfig::default()
        };
        let sim = book(config.clone(), 1_000.0);
        sim.submit(&order(Side::Buy, 1.0, 10.0)).unwrap();
        let domestic = sim.push_bar(&bar("VWCEd_EQ", 2, 10.0, 10.2, 9.9, 10.1));
        assert_eq!(domestic.len(), 1);
        assert_eq!(domestic[0].currency, "EUR");
        assert_eq!(domestic[0].fx_fee, 0.0);
        assert_eq!(sim.costs().fx_fee, 0.0);
        assert!((sim.cash() - 990.0).abs() < 1e-12);

        let mut foreign = order(Side::Buy, 1.0, 20.0);
        foreign.symbol = "AAPL_US".into();
        foreign.currency = "USD".into();
        sim.submit(&foreign).unwrap();
        let fills = sim.push_bar(&bar("AAPL_US", 3, 20.0, 20.4, 19.9, 20.2));
        assert_eq!(fills.len(), 1, "the foreign bar must not touch VWCE");
        assert!((fills[0].fx_fee - 0.3).abs() < 1e-12, "{:?}", fills[0]);
        assert_eq!(fills[0].currency, "USD");
        assert!((sim.cash() - 969.7).abs() < 1e-9, "{}", sim.cash());
        assert!((sim.costs().fx_fee - 0.3).abs() < 1e-12);

        let summary = sim.account_summary().await.unwrap();
        assert_eq!(summary.currency, "EUR");
        assert_eq!(summary.cash, sim.cash());
        assert_eq!(summary.available_cash_to_trade, sim.cash());
        assert_eq!(summary.margin_exposure, 0.0);
        assert!((summary.total - sim.equity()).abs() < 1e-9);
        assert!((summary.equities - 30.3).abs() < 1e-9, "{summary:?}");
    }

    #[tokio::test]
    async fn cancelling_a_resting_order_stops_it_from_filling() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        let status = sim.submit(&order(Side::Buy, 2.0, 10.0)).unwrap();
        sim.cancel(&status.order_id).unwrap();
        assert_eq!(sim.orders()[0].state, OrderState::Cancelled);
        assert!(sim
            .push_bar(&bar("VWCEd_EQ", 3, 10.0, 10.5, 9.0, 10.2))
            .is_empty());
        assert_eq!(sim.cash(), 1_000.0);
        assert!(sim.open_orders().await.unwrap().is_empty());

        assert!(matches!(
            sim.cancel(&status.order_id).unwrap_err(),
            BrokerError::Refused(_)
        ));
        assert!(matches!(
            sim.cancel("sim-99").unwrap_err(),
            BrokerError::Refused(_)
        ));
        assert!(matches!(
            sim.get_order("nope").await,
            Err(BrokerError::Refused(_))
        ));
    }

    #[test]
    fn market_orders_and_invalid_requests_are_refused() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        let market = OrderRequest {
            order_type: OrderType::Market,
            limit_price: None,
            ..order(Side::Buy, 1.0, 10.0)
        };
        assert!(matches!(
            sim.submit(&market).unwrap_err(),
            BrokerError::Refused(_)
        ));
        assert_eq!(
            sim.submit(&market).unwrap_err().to_string(),
            "operation refused: market orders are not permitted in phase 1"
        );
        assert!(sim.submit(&order(Side::Buy, 0.0, 10.0)).is_err());
        assert!(sim.submit(&order(Side::Buy, 1.0, 0.0)).is_err());
        assert!(sim.submit(&order(Side::Buy, f64::NAN, 10.0)).is_err());
        assert!(sim.orders().is_empty());
    }

    #[tokio::test]
    async fn no_triggered_order_is_answered_with_a_made_up_fill() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        for order_type in [
            OrderType::Stop,
            OrderType::StopLimit,
            OrderType::TakeProfit,
            OrderType::TakeProfitLimit,
        ] {
            let request = OrderRequest {
                order_type,
                stop_price: Some(9.0),
                ..order(Side::Buy, 1.0, 10.0)
            };
            let error = sim.place_order(&request).await.unwrap_err();
            assert!(
                matches!(error, BrokerError::Refused(_)),
                "{order_type}: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains(&format!("{order_type} orders are not permitted")),
                "{order_type}: {error}"
            );
        }
        assert!(sim.orders().is_empty(), "a refusal books nothing");
        assert_eq!(sim.cash(), 1_000.0);
    }

    #[tokio::test]
    async fn history_and_fills_come_from_the_journal_newest_first() {
        let sim = book(SimConfig::frictionless(Some("EUR".into())), 1_000.0);
        sim.submit(&order(Side::Buy, 2.0, 10.0)).unwrap();
        sim.submit(&OrderRequest {
            symbol: "SAPd_EQ".to_string(),
            ..order(Side::Buy, 1.0, 8.0)
        })
        .unwrap();
        sim.push_bar(&bar("VWCEd_EQ", 3, 10.0, 10.5, 9.0, 10.2));

        let symbols: Vec<String> = sim
            .order_history(None, 10)
            .await
            .unwrap()
            .iter()
            .map(|order| order.symbol.clone())
            .collect();
        assert_eq!(symbols, vec!["SAPd_EQ", "VWCEd_EQ"]);
        assert_eq!(sim.order_history(None, 1).await.unwrap().len(), 1);
        assert!(sim
            .order_history(Some("VWCEd_EQ"), 10)
            .await
            .unwrap()
            .iter()
            .all(|order| order.symbol == "VWCEd_EQ"));

        let fills = sim.trades(None, 10).await.unwrap();
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].symbol, "VWCEd_EQ");
        assert!(sim.trades(Some("SAPd_EQ"), 10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn the_session_close_marks_out_and_cancels_the_book() {
        let config = SimConfig {
            commission_per_order: 1.0,
            fx_fee_bps: 100.0,
            base_currency: Some("EUR".into()),
            ..SimConfig::default()
        };
        let sim = book(config, 1_000.0);
        sim.submit(&order(Side::Buy, 2.0, 9.0)).unwrap();
        sim.push_bar(&bar("VWCEd_EQ", 2, 11.0, 11.5, 10.9, 11.2));
        assert_eq!(
            sim.orders()[0].state,
            OrderState::Pending,
            "a buy limit under the market is never crossed"
        );

        // Nothing is held, so the close only cancels the resting buy.
        assert!(sim.close_positions_at_last_close().is_empty());
        assert_eq!(sim.orders()[0].state, OrderState::Cancelled);
        assert_eq!(sim.cash(), 1_000.0);
        assert_eq!(sim.bars_applied(), 1, "closing is not market history");

        let sim = book(
            SimConfig {
                commission_per_order: 1.0,
                fx_fee_bps: 100.0,
                base_currency: Some("EUR".into()),
                ..SimConfig::default()
            },
            1_000.0,
        );
        sim.submit(&order(Side::Buy, 2.0, 11.5)).unwrap();
        sim.push_bar(&bar("VWCEd_EQ", 2, 11.0, 11.5, 10.9, 11.2));
        assert_eq!(sim.orders()[0].state, OrderState::Filled);
        assert!((sim.cash() - 977.0).abs() < 1e-9, "{}", sim.cash());

        let fills = sim.close_positions_at_last_close();
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].side, Side::Sell);
        assert_eq!(fills[0].quantity, 2.0);
        assert!(
            (fills[0].price - 11.2).abs() < 1e-12,
            "liquidation is pinned to the close: {:?}",
            fills[0]
        );
        assert_eq!(fills[0].fx_fee, 0.0, "EUR on EUR pays no conversion");
        assert!(sim.positions().await.unwrap().is_empty());
        assert!(sim.open_orders().await.unwrap().is_empty());
        assert_eq!(sim.orders().len(), 2, "the liquidation order is recorded");
        assert_eq!(
            sim.orders()[1].client_order_id.as_deref(),
            Some("sim-liquidate-VWCEd_EQ")
        );
        assert_eq!(sim.bars_applied(), 1);
        // +0.4 gross on two units, minus two commissions.
        assert!((sim.equity() - 998.4).abs() < 1e-9, "{}", sim.equity());
        assert!(
            (sim.realised_pnl() + 1.6).abs() < 1e-9,
            "{}",
            sim.realised_pnl()
        );
    }

    #[test]
    fn orders_and_fills_are_numbered_deterministically() {
        let config = SimConfig::frictionless(Some("EUR".into()));
        let build = || {
            let sim = book(config.clone(), 1_000.0);
            for day in 1..=4 {
                sim.submit(&order(Side::Buy, 1.0, 10.0)).unwrap();
                sim.push_bar(&bar("VWCEd_EQ", day, 10.0, 10.4, 9.8, 10.1));
            }
            (
                sim.orders()
                    .iter()
                    .map(|order| (order.order_id.clone(), order.state))
                    .collect::<Vec<_>>(),
                sim.fills()
                    .iter()
                    .map(|fill| (fill.fill_id.clone(), fill.price, fill.quantity))
                    .collect::<Vec<_>>(),
                sim.cash(),
                sim.equity(),
            )
        };
        assert_eq!(build(), build(), "identical inputs give identical books");
        let (orders, fills, cash, equity) = build();
        assert_eq!(
            orders.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
            vec!["sim-1", "sim-2", "sim-3", "sim-4"]
        );
        assert_eq!(fills.len(), 4);
        assert!((cash - 960.0).abs() < 1e-9, "{cash}");
        assert!((equity - (960.0 + 4.0 * 10.1)).abs() < 1e-9, "{equity}");
    }

    #[tokio::test]
    async fn concurrent_submissions_serialise_cleanly() {
        let sim = std::sync::Arc::new(book(SimConfig::frictionless(Some("EUR".into())), 10_000.0));
        let handles: Vec<_> = (0..4u32)
            .map(|index| {
                let sim = std::sync::Arc::clone(&sim);
                std::thread::spawn(move || {
                    sim.submit(&order(Side::Buy, 1.0, 10.0)).unwrap();
                    sim.push_bar(&bar("VWCEd_EQ", index + 1, 10.0, 10.5, 9.9, 10.1))
                        .len()
                })
            })
            .collect();
        let reported: usize = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .sum();

        let fills = sim.fills();
        let orders = sim.orders();
        assert_eq!(orders.len(), 4);
        assert_eq!(fills.len(), reported, "no fill is counted twice");
        let units: f64 = fills.iter().map(|fill| fill.quantity).sum();
        assert_eq!(units, fills.len() as f64);
        assert!((sim.cash() - (10_000.0 - 10.0 * units)).abs() < 1e-9);
        let held: f64 = sim
            .positions()
            .await
            .unwrap()
            .iter()
            .map(|position| position.quantity)
            .sum();
        assert_eq!(held, units, "cash spent must equal units held");
        let mut ids: Vec<&str> = fills.iter().map(|fill| fill.order_id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), fills.len(), "each order fills once");
    }

    #[test]
    fn starting_capital_is_validated() {
        for capital in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            let error = SimBroker::new(SimConfig::default(), capital).unwrap_err();
            assert!(
                matches!(error, BrokerError::Refused(_)),
                "capital {capital} gave {error:?}"
            );
        }
        assert!(SimBroker::new(SimConfig::default(), 0.01).is_ok());
        assert_eq!(SimBroker::default().starting_capital(), 1_000.0);
        assert_eq!(SimBroker::default().mode(), ExecutionMode::Backtest);
    }
}
