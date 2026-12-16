//! Deterministic backtest harness: BNF baseline + risk engine + simulated venue.
//!
//! The loop is written so that look-ahead is structurally impossible:
//!
//! 1. the bar is handed to the simulator, which challenges whatever is already
//!    resting against it,
//! 2. the strategy is asked what to do *having seen* that bar, using only
//!    `bars[..=t]`,
//! 3. an approved order is queued and can therefore only fill from `t + 1`.
//!
//! Every reported number comes from fills that actually happened, with
//! commission, spread, slippage and FX fees itemised, and the result is stamped
//! `ExecutionMode::Backtest` so a simulated profit can never be mistaken for
//! realised money.

use chrono::{DateTime, Datelike, NaiveDate, TimeZone, Utc, Weekday};
use lucina_trading_broker::{SimBroker, SimConfig, SimCosts};
use lucina_trading_core::{
    copenhagen, is_gpu_window_open, Bar, CapitalPolicy, DailyLogEntry, ExecutionMode, Fill,
    MarketContext, MarketObservation, OrderRequest, OrderStatus, PortfolioState, Position,
    RejectionCode, RejectionReason, RiskDecision, RiskEngine, Side, TimeValidity, TradeCandidate,
};
use serde::{Deserialize, Serialize};

pub mod edge;

use self::edge::{check_returns, EdgeConfig, EdgeReport};
use crate::bnf::{Action, BnfStrategy, Holding, Signal};

/// Trading days per year used to annualise the Sharpe ratio of a daily series.
pub const ANNUAL_TRADING_DAYS: f64 = 252.0;
/// Calendar days per year, the right factor for an instrument that never closes.
pub const CALENDAR_DAYS_PER_YEAR: f64 = 365.0;
/// Share of bars falling on a weekend that proves the market trades every day.
const WEEKEND_SHARE: f64 = 0.10;

/// Everything a run needs that is neither a rule nor a bar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BacktestSetup {
    pub symbol: String,
    /// Instrument listing currency.
    pub currency: String,
    pub starting_capital: f64,
    /// Most that may be committed to the position, in base currency. The risk
    /// engine still has the final say.
    pub position_budget: f64,
    pub sim: SimConfig,
    /// Tuning for the statistical edge check carried by every report.
    pub edge: EdgeConfig,
    /// Periods per year the Sharpe and the edge check are annualised with. `None`
    /// takes what the bars themselves imply.
    pub periods_per_year: Option<f64>,
    /// Assumed quoted spread for the liquidity checks, in basis points.
    pub spread_bps: f64,
    /// Conversion from `currency` into the policy base currency; only consulted
    /// when the two differ.
    pub fx_rate_to_base: Option<f64>,
    /// Mirrors MyBook availability so a run can demonstrate the pause rule.
    pub mybook_durable_available: bool,
    /// Where the bars came from, recorded so a report is never ambiguous.
    pub data_source: String,
}

impl BacktestSetup {
    pub fn new(symbol: impl Into<String>, starting_capital: f64) -> Self {
        Self {
            symbol: symbol.into(),
            currency: "EUR".to_string(),
            starting_capital,
            position_budget: starting_capital,
            sim: SimConfig::default(),
            edge: EdgeConfig::default(),
            periods_per_year: None,
            spread_bps: 0.0,
            fx_rate_to_base: None,
            mybook_durable_available: true,
            data_source: "mybook".to_string(),
        }
    }

    pub fn with_sim(mut self, sim: SimConfig) -> Self {
        self.sim = sim;
        self
    }

    pub fn with_edge(mut self, edge: EdgeConfig) -> Self {
        self.edge = edge;
        self
    }

    /// Annualise the Sharpe and the edge check with `periods_per_year` instead of
    /// reading the cadence off the bars.
    pub fn with_periods_per_year(mut self, periods_per_year: f64) -> Self {
        self.periods_per_year = Some(periods_per_year);
        self
    }

    fn validate(&self) -> Result<(), BacktestError> {
        if self.symbol.trim().is_empty() {
            return Err(BacktestError::Refused("symbol is empty".to_string()));
        }
        if !positive(self.starting_capital) {
            return Err(BacktestError::Refused(format!(
                "starting capital must be positive and finite, got {}",
                self.starting_capital
            )));
        }
        if !positive(self.position_budget) {
            return Err(BacktestError::Refused(format!(
                "position budget must be positive and finite, got {}",
                self.position_budget
            )));
        }
        if !self.spread_bps.is_finite() || self.spread_bps < 0.0 {
            return Err(BacktestError::Refused(format!(
                "spread_bps must be finite and non-negative, got {}",
                self.spread_bps
            )));
        }
        if matches!(self.fx_rate_to_base, Some(rate) if !positive(rate)) {
            return Err(BacktestError::Refused(format!(
                "fx_rate_to_base must be positive and finite, got {:?}",
                self.fx_rate_to_base
            )));
        }
        if matches!(self.periods_per_year, Some(value) if !positive(value)) {
            return Err(BacktestError::Refused(format!(
                "periods_per_year must be positive and finite, got {:?}",
                self.periods_per_year
            )));
        }
        Ok(())
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Why a run could not be performed.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum BacktestError {
    #[error("a backtest needs at least one bar")]
    EmptyBars,
    #[error("invalid bar at index {index}: {reason}")]
    InvalidBar { index: usize, reason: String },
    #[error("bar {index} is {symbol}, not the requested {expected}")]
    WrongSymbol {
        index: usize,
        symbol: String,
        expected: String,
    },
    #[error("bars must be in ascending timestamp order (bar {index} breaks the order)")]
    UnorderedBars { index: usize },
    #[error("operation refused: {0}")]
    Refused(String),
}

/// A completed round trip, attributed to the exit fill that closed it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trade {
    pub opened_at: DateTime<Utc>,
    pub closed_at: DateTime<Utc>,
    pub quantity: f64,
    /// Average acquisition price of the units released, fees included.
    pub entry_price: f64,
    pub exit_price: f64,
    pub fees: f64,
    pub realised_pnl: f64,
    pub win: bool,
    /// True when the exit was the forced close at the end of the session.
    pub forced: bool,
}

/// A candidate the risk engine refused, kept for the audit trail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rejection {
    pub at: DateTime<Utc>,
    pub side: Side,
    pub quantity: f64,
    pub limit_price: f64,
    pub codes: Vec<RejectionCode>,
    pub reasons: Vec<String>,
}

/// Metrics and audit summary for one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BacktestReport {
    /// Always `ExecutionMode::Backtest`: nothing here is real money.
    pub mode: ExecutionMode,
    pub symbol: String,
    pub currency: String,
    pub base_currency: String,
    pub data_source: String,
    pub bars_observed: usize,
    pub first_bar: Option<DateTime<Utc>>,
    pub last_bar: Option<DateTime<Utc>>,
    pub starting_capital: f64,
    pub ending_capital: f64,
    pub total_return: f64,
    /// Peak-to-trough decline, as a positive fraction.
    pub max_drawdown: f64,
    /// Annualised from the daily equity curve; zero when undefined.
    pub sharpe_ratio: f64,
    /// Periods per year that Sharpe and the edge check were annualised with.
    #[serde(default)]
    pub periods_per_year: f64,
    /// Statistical verdict on that same curve, present whenever the check accepted it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<EdgeReport>,
    /// Why `edge` is absent, in the check's own words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_unavailable: Option<String>,
    pub trade_count: usize,
    pub winning_trades: usize,
    pub win_rate: f64,
    pub entries_filled: usize,
    pub orders_submitted: usize,
    pub rejected_candidates: usize,
    pub observations_recorded: usize,
    pub costs: SimCosts,
    pub total_costs: f64,
    /// Buy-and-hold on the benchmark series (the same bars when none is given).
    pub benchmark_return: f64,
    /// Holding cash, which by definition returns nothing.
    pub cash_return: f64,
    pub excess_over_benchmark: f64,
    pub final_positions: Vec<Position>,
    pub trades: Vec<Trade>,
    pub rejections: Vec<Rejection>,
    /// True when positions or working orders were force-closed at the end.
    pub session_forced_closed: bool,
}

impl BacktestReport {
    /// One-line verdict for logs and CLI output.
    pub fn headline(&self) -> String {
        let mut line = format!(
            "{} {} over {} bars: {:.2}% vs benchmark {:.2}% (excess {:.2}%), {} trades, {:.2}% won, max drawdown {:.2}%, Sharpe {:.2}, costs {:.4}",
            self.mode.as_str(),
            self.symbol,
            self.bars_observed,
            self.total_return * 100.0,
            self.benchmark_return * 100.0,
            self.excess_over_benchmark * 100.0,
            self.trade_count,
            self.win_rate * 100.0,
            self.max_drawdown * 100.0,
            self.sharpe_ratio,
            self.total_costs
        );
        if let Some(edge) = &self.edge {
            line.push_str(", ");
            line.push_str(&edge.summary());
        }
        line
    }
}

/// Everything a run produced, including the rows the journal wants.
#[derive(Debug, Clone, PartialEq)]
pub struct BacktestOutcome {
    pub report: BacktestReport,
    pub observations: Vec<MarketObservation>,
    pub candidates: Vec<TradeCandidate>,
    pub rejections: Vec<(TradeCandidate, Vec<RejectionReason>)>,
    pub orders: Vec<OrderStatus>,
    pub fills: Vec<Fill>,
    pub daily_log: Vec<DailyLogEntry>,
}

/// The position as the harness understands it, built from fills only.
#[derive(Debug, Clone, Copy)]
struct OpenPosition {
    quantity: f64,
    /// Average cost per unit, fill fees included.
    average_price: f64,
    opened_at: DateTime<Utc>,
}

/// Per-Copenhagen-day aggregates, so the daily log matches the policy's idea of
/// a day rather than a UTC calendar.
#[derive(Debug, Clone)]
struct DayAgg {
    day: NaiveDate,
    starting_capital: f64,
    ending_capital: f64,
    realised_at_start: f64,
    realised_at_end: f64,
    /// Cumulative through the day, so the journal can be totalled directly.
    commission_total: f64,
    fx_total: f64,
    orders: u32,
    fills: u32,
    rejected: u32,
    unrealised: f64,
    last_observed_at: DateTime<Utc>,
}

impl DayAgg {
    fn new(day: NaiveDate, capital: f64, observed_at: DateTime<Utc>, realised: f64) -> Self {
        Self {
            day,
            starting_capital: capital,
            ending_capital: capital,
            realised_at_start: realised,
            realised_at_end: realised,
            commission_total: 0.0,
            fx_total: 0.0,
            orders: 0,
            fills: 0,
            rejected: 0,
            unrealised: 0.0,
            last_observed_at: observed_at,
        }
    }

    fn entry(self, notes: &str) -> DailyLogEntry {
        DailyLogEntry {
            day: self.day,
            mode: ExecutionMode::Backtest,
            starting_capital: self.starting_capital,
            ending_capital: self.ending_capital,
            realised_pnl: self.realised_at_end - self.realised_at_start,
            unrealised_pnl: self.unrealised,
            commission_total: self.commission_total,
            fx_fee_total: self.fx_total,
            orders_submitted: self.orders,
            orders_filled: self.fills,
            candidates_rejected: self.rejected,
            gpu_window_open_at_log: is_gpu_window_open(self.last_observed_at),
            notes: notes.to_string(),
        }
    }
}

/// Run the BNF baseline across `bars`.
pub fn run(
    setup: &BacktestSetup,
    policy: &CapitalPolicy,
    engine: &RiskEngine,
    strategy: &BnfStrategy,
    bars: &[Bar],
    benchmark: Option<&[Bar]>,
) -> Result<BacktestOutcome, BacktestError> {
    setup.validate()?;
    validate_bars(bars, &setup.symbol)?;
    if let Some(series) = benchmark {
        let expected = series
            .first()
            .map(|bar| bar.symbol.clone())
            .ok_or(BacktestError::EmptyBars)?;
        validate_bars(series, &expected)?;
    }

    let sim = SimBroker::new(setup.sim.clone(), setup.starting_capital)
        .map_err(|error| BacktestError::Refused(error.to_string()))?;
    let base_currency = policy
        .base_currency
        .clone()
        .unwrap_or_else(|| setup.currency.clone());
    let ppy = setup
        .periods_per_year
        .unwrap_or_else(|| periods_per_year_of(bars));

    let mut observations = Vec::new();
    let mut candidates = Vec::new();
    let mut rejections: Vec<(TradeCandidate, Vec<RejectionReason>)> = Vec::new();
    let mut trades: Vec<Trade> = Vec::new();
    let mut daily_log: Vec<DailyLogEntry> = Vec::new();
    let mut equity_curve: Vec<f64> = vec![setup.starting_capital];
    let mut open: Option<OpenPosition> = None;
    let mut day: Option<DayAgg> = None;
    let mut entries_filled = 0usize;
    let mut orders_submitted = 0usize;

    for (index, bar) in bars.iter().enumerate() {
        // 1. the market moves first.
        let fills = sim.push_bar(bar);
        for fill in fills {
            apply_fill(&fill, &mut open, &mut trades, &mut entries_filled, false);
            if let Some(agg) = day.as_mut() {
                agg.fills += 1;
            }
        }

        let equity = sim.equity();
        let costs = sim.costs();
        let realised = sim.realised_pnl();
        let observed_day = copenhagen_day(bar.timestamp);
        let agg =
            day.get_or_insert_with(|| DayAgg::new(observed_day, equity, bar.timestamp, realised));
        if agg.day != observed_day {
            let notes = day_notes(agg, equity);
            daily_log.push(agg.clone().entry(&notes));
            *agg = DayAgg::new(observed_day, equity, bar.timestamp, realised);
        }
        agg.ending_capital = equity;
        agg.realised_at_end = realised;
        agg.commission_total = costs.commission;
        agg.fx_total = costs.fx_fee;
        agg.unrealised = sim.unrealised_pnl();
        agg.last_observed_at = bar.timestamp;
        equity_curve.push(equity);

        // 2. the strategy reads history up to and including this bar.
        let position = holding(bars, index, open.as_ref());
        let signal = strategy.signal(bars, index, position.as_ref());

        if let Some(signal) = &signal {
            observations.push(observation(setup, bar, signal));
        }
        let Some(signal) = signal.filter(|signal| signal.action.is_actionable()) else {
            continue;
        };

        // 3. one working order per symbol, so a queued exit is never doubled.
        if sim
            .orders()
            .iter()
            .any(|order| !order.state.is_terminal() && order.symbol == bar.symbol)
        {
            continue;
        }
        let (side, limit_price) = match signal.action {
            Action::Enter { limit_price } => (Side::Buy, limit_price),
            Action::Exit { limit_price, .. } => (Side::Sell, limit_price),
            Action::Nothing => continue,
        };

        let quantity = match side {
            Side::Buy => policy.floor_quantity(
                &setup.symbol,
                setup.position_budget.min(sim.cash()) / limit_price,
            ),
            Side::Sell => open.map_or(0.0, |position| position.quantity),
        };
        if quantity <= 0.0 {
            let budget = setup.position_budget.min(sim.cash());
            let agg = day.as_mut().expect("a day is open");
            let reason = RejectionReason::new(
                RejectionCode::PositionSizeLimit,
                format!("{budget:.2} of budget buys nothing at {limit_price:.4}"),
            );
            rejections.push((
                candidate(setup, bar, &signal, side, 0.0, limit_price, &base_currency),
                vec![reason],
            ));
            agg.rejected += 1;
            continue;
        }

        let request = OrderRequest::limit(
            format!("bt-{}", index + 1),
            &setup.symbol,
            side,
            quantity,
            limit_price,
            TimeValidity::Day,
            &setup.currency,
            bar.timestamp,
        );
        let candidate = candidate(
            setup,
            bar,
            &signal,
            side,
            quantity,
            limit_price,
            &base_currency,
        );
        let state = PortfolioState {
            mybook_durable_available: setup.mybook_durable_available,
            total_loss_breached: policy
                .maximum_total_loss
                .is_some_and(|limit| realised < -limit),
            daily_loss_breached: policy
                .maximum_daily_loss
                .is_some_and(|limit| realised - agg_realised_start(day.as_ref()) < -limit),
            shutdown_active: false,
            orders_today: day.as_ref().map_or(0, |agg| agg.orders),
            realised_pnl: realised,
            realised_pnl_today: realised - agg_realised_start(day.as_ref()),
            positions: sim.holdings(),
        };
        let context = MarketContext {
            symbol: setup.symbol.clone(),
            currency: setup.currency.clone(),
            fx_rate_to_base: setup.fx_rate_to_base,
            daily_volume: bar.volume,
            spread_bps: Some(setup.spread_bps),
            reference_price: Some(bar.close),
            as_of: bar.timestamp,
        };

        match engine.evaluate_order(ExecutionMode::Backtest, &request, &state, &context) {
            RiskDecision::Approved => {
                sim.submit(&request)
                    .map_err(|error| BacktestError::Refused(error.to_string()))?;
                orders_submitted += 1;
                if let Some(agg) = day.as_mut() {
                    agg.orders += 1;
                }
                candidates.push(candidate);
            }
            RiskDecision::Rejected(reasons) => {
                if let Some(agg) = day.as_mut() {
                    agg.rejected += 1;
                }
                rejections.push((candidate, reasons));
            }
        }
    }

    // Nothing may be left silently open when the session ends.
    let resting_before = sim
        .orders()
        .iter()
        .filter(|order| !order.state.is_terminal())
        .count();
    let held_before = !sim.holdings().is_empty();
    let liquidation = sim.close_positions_at_last_close();
    for fill in liquidation {
        apply_fill(&fill, &mut open, &mut trades, &mut entries_filled, true);
        if let Some(agg) = day.as_mut() {
            agg.fills += 1;
        }
    }
    let session_forced_closed = resting_before > 0 || held_before;
    if let Some(agg) = day.take() {
        let notes = day_notes(&agg, sim.equity());
        daily_log.push(agg.entry(&notes));
    }

    let ending_capital = sim.equity();
    let costs = sim.costs();
    let winning_trades = trades.iter().filter(|trade| trade.win).count();
    let benchmark_return = buy_and_hold(benchmark.unwrap_or(bars));
    let total_return = ending_capital / setup.starting_capital - 1.0;
    let (edge, edge_unavailable) = match check_returns(
        &period_returns(&equity_curve),
        &EdgeConfig {
            periods_per_year: ppy,
            ..setup.edge
        },
    ) {
        Ok(report) => (Some(report), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let report = BacktestReport {
        mode: ExecutionMode::Backtest,
        symbol: setup.symbol.clone(),
        currency: setup.currency.clone(),
        base_currency,
        data_source: setup.data_source.clone(),
        bars_observed: bars.len(),
        first_bar: bars.first().map(|bar| bar.timestamp),
        last_bar: bars.last().map(|bar| bar.timestamp),
        starting_capital: setup.starting_capital,
        ending_capital,
        total_return,
        max_drawdown: max_drawdown(&equity_curve),
        sharpe_ratio: sharpe_ratio_annualised(&equity_curve, ppy),
        periods_per_year: ppy,
        edge,
        edge_unavailable,
        trade_count: trades.len(),
        winning_trades,
        win_rate: if trades.is_empty() {
            0.0
        } else {
            winning_trades as f64 / trades.len() as f64
        },
        entries_filled,
        orders_submitted,
        rejected_candidates: rejections.len(),
        observations_recorded: observations.len(),
        total_costs: costs.total(),
        costs,
        benchmark_return,
        cash_return: 0.0,
        excess_over_benchmark: total_return - benchmark_return,
        final_positions: sim.holdings(),
        trades,
        rejections: rejections
            .iter()
            .map(|(candidate, reasons)| Rejection {
                at: candidate.created_at,
                side: candidate.side,
                quantity: candidate.quantity,
                limit_price: candidate.limit_price,
                codes: reasons.iter().map(|reason| reason.code).collect(),
                reasons: reasons.iter().map(|reason| reason.detail.clone()).collect(),
            })
            .collect(),
        session_forced_closed,
    };

    Ok(BacktestOutcome {
        report,
        observations,
        candidates,
        rejections,
        orders: sim.orders(),
        fills: sim.fills(),
        daily_log,
    })
}

fn agg_realised_start(day: Option<&DayAgg>) -> f64 {
    day.map_or(0.0, |agg| agg.realised_at_start)
}

fn day_notes(agg: &DayAgg, equity: f64) -> String {
    format!(
        "simulated {}: capital {:.2}, {} submitted, {} filled, {} rejected",
        agg.day, equity, agg.orders, agg.fills, agg.rejected
    )
}

/// Fold a fill into the harness's own position view and emit a trade on exits.
fn apply_fill(
    fill: &Fill,
    open: &mut Option<OpenPosition>,
    trades: &mut Vec<Trade>,
    entries_filled: &mut usize,
    forced: bool,
) {
    match fill.side {
        Side::Buy => {
            *entries_filled += 1;
            let paid = fill.quantity * fill.price + fill.commission + fill.fx_fee;
            let average = paid / fill.quantity;
            match open {
                Some(position) => {
                    let cost = position.quantity * position.average_price + paid;
                    position.quantity += fill.quantity;
                    position.average_price = cost / position.quantity;
                }
                None => {
                    *open = Some(OpenPosition {
                        quantity: fill.quantity,
                        average_price: average,
                        opened_at: fill.timestamp,
                    })
                }
            }
        }
        Side::Sell => {
            let average = open
                .as_ref()
                .map_or(fill.price, |position| position.average_price);
            let opened_at = open
                .as_ref()
                .map_or(fill.timestamp, |position| position.opened_at);
            let realised = fill.quantity * (fill.price - average) - fill.commission - fill.fx_fee;
            trades.push(Trade {
                opened_at,
                closed_at: fill.timestamp,
                quantity: fill.quantity,
                entry_price: average,
                exit_price: fill.price,
                fees: fill.commission + fill.fx_fee,
                realised_pnl: realised,
                win: realised > 0.0,
                forced,
            });
            if let Some(position) = open.as_mut() {
                position.quantity -= fill.quantity;
                if position.quantity <= 1e-9 {
                    *open = None;
                }
            }
        }
    }
}

/// The held position expressed against the bar index the strategy is reading,
/// so `max_holding_days` counts bars rather than clock time.
fn holding(bars: &[Bar], index: usize, open: Option<&OpenPosition>) -> Option<Holding> {
    let position = open?;
    if position.quantity <= 0.0 {
        return None;
    }
    let opened_at_index = bars
        .iter()
        .take(index + 1)
        .position(|bar| bar.timestamp >= position.opened_at)
        .unwrap_or(index);
    Some(Holding {
        quantity: position.quantity,
        average_price: position.average_price,
        opened_at_index: opened_at_index.min(index),
    })
}

fn validate_bars(bars: &[Bar], expected: &str) -> Result<(), BacktestError> {
    if bars.is_empty() {
        return Err(BacktestError::EmptyBars);
    }
    let mut previous: Option<DateTime<Utc>> = None;
    for (index, bar) in bars.iter().enumerate() {
        if let Err(reason) = bar.validate() {
            return Err(BacktestError::InvalidBar { index, reason });
        }
        if bar.symbol != expected {
            return Err(BacktestError::WrongSymbol {
                index,
                symbol: bar.symbol.clone(),
                expected: expected.to_string(),
            });
        }
        if previous.is_some_and(|last| bar.timestamp <= last) {
            return Err(BacktestError::UnorderedBars { index });
        }
        previous = Some(bar.timestamp);
    }
    Ok(())
}

/// Copenhagen calendar day a bar belongs to.
pub fn copenhagen_day(timestamp: DateTime<Utc>) -> NaiveDate {
    copenhagen()
        .from_utc_datetime(&timestamp.naive_utc())
        .date_naive()
}

fn observation(setup: &BacktestSetup, bar: &Bar, signal: &Signal) -> MarketObservation {
    MarketObservation {
        symbol: bar.symbol.clone(),
        observed_at: bar.timestamp,
        last_price: bar.close,
        bid: None,
        ask: None,
        spread_bps: Some(setup.spread_bps),
        daily_volume: bar.volume,
        sma: signal.sma,
        divergence: signal.divergence,
        mode: ExecutionMode::Backtest,
    }
}

fn candidate(
    setup: &BacktestSetup,
    bar: &Bar,
    signal: &Signal,
    side: Side,
    quantity: f64,
    limit_price: f64,
    base_currency: &str,
) -> TradeCandidate {
    let rate = if setup.currency.eq_ignore_ascii_case(base_currency) {
        1.0
    } else {
        setup.fx_rate_to_base.unwrap_or(1.0)
    };
    TradeCandidate {
        candidate_id: format!("bt-{}", bar.timestamp.timestamp_millis()),
        symbol: bar.symbol.clone(),
        side,
        quantity,
        limit_price,
        expected_notional: quantity * limit_price * rate,
        currency: setup.currency.clone(),
        sma: signal.sma.unwrap_or(bar.close),
        divergence: signal.divergence.unwrap_or(0.0),
        rationale: signal.rationale.clone(),
        created_at: bar.timestamp,
        mode: ExecutionMode::Backtest,
    }
}

/// Peak-to-trough decline of an equity curve, as a positive fraction.
pub fn max_drawdown(curve: &[f64]) -> f64 {
    let mut peak: Option<f64> = None;
    let mut worst = 0.0f64;
    for value in curve.iter().filter(|value| value.is_finite()) {
        let high = peak.map_or(*value, |stored| stored.max(*value));
        peak = Some(high);
        if high > 0.0 {
            worst = worst.max((high - value) / high);
        }
    }
    worst
}

/// Period returns of an equity curve, skipping any window that cannot form one.
fn period_returns(curve: &[f64]) -> Vec<f64> {
    curve
        .windows(2)
        .filter(|pair| positive(pair[0]) && pair[1].is_finite())
        .map(|pair| pair[1] / pair[0] - 1.0)
        .collect()
}

/// How many periods a year of these bars holds.
///
/// `ANNUAL_TRADING_DAYS` is right for a venue that shuts on Saturday and Sunday and
/// wrong for one that never closes: Bitcoin prints a daily bar on every calendar day,
/// so a year of it carries about 365 returns, and scaling its Sharpe by `sqrt(252)`
/// understates the annual number by about 17%. Rather than trust a label, the answer
/// is read back off the data — a market that really trades every day has weekend bars,
/// and an equity market's archive never does, so the ten-percent share leaves a wide
/// margin for holidays and outages without letting a few stray weekend rows decide it.
pub fn periods_per_year_of(bars: &[Bar]) -> f64 {
    if bars.len() < 2 {
        return ANNUAL_TRADING_DAYS;
    }
    let weekends = bars
        .iter()
        .filter(|bar| {
            matches!(
                copenhagen_day(bar.timestamp).weekday(),
                Weekday::Sat | Weekday::Sun
            )
        })
        .count();
    let is_24_7 = weekends as f64 >= WEEKEND_SHARE * bars.len() as f64;

    let mut deltas: Vec<i64> = bars
        .windows(2)
        .map(|pair| (pair[1].timestamp - pair[0].timestamp).num_seconds())
        .filter(|&secs| secs > 0)
        .collect();
    if !deltas.is_empty() {
        deltas.sort_unstable();
        let median_secs = deltas[deltas.len() / 2] as f64;
        // Sub-daily series (median spacing under 20 hours): scale annualisation by exact
        // bar cadence rather than pretending each intraday bar is a full day.
        if median_secs < 20.0 * 3600.0 {
            // Short crypto intraday slices may span weekdays only; overnight UTC bars
            // (00:00..05:59 or >= 22:00 UTC) confirm a 24/7 venue rather than a 6.5h session.
            let has_overnight = bars.iter().any(|bar| {
                let h = chrono::Timelike::hour(&bar.timestamp);
                !(6..22).contains(&h)
            });
            let secs_per_year = if is_24_7 || has_overnight {
                CALENDAR_DAYS_PER_YEAR * 86_400.0
            } else {
                ANNUAL_TRADING_DAYS * 6.5 * 3600.0
            };
            return (secs_per_year / median_secs)
                .round()
                .max(ANNUAL_TRADING_DAYS);
        }
    }

    if is_24_7 {
        CALENDAR_DAYS_PER_YEAR
    } else {
        ANNUAL_TRADING_DAYS
    }
}

/// Annualised Sharpe ratio of an equity curve sampled `periods_per_year` times a
/// year; zero when undefined.
pub fn sharpe_ratio_annualised(curve: &[f64], periods_per_year: f64) -> f64 {
    let returns = period_returns(curve);
    if returns.len() < 2 {
        return 0.0;
    }
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let variance = returns
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (returns.len() - 1) as f64;
    let deviation = variance.sqrt();
    if deviation <= f64::EPSILON {
        return 0.0;
    }
    mean / deviation * periods_per_year.sqrt()
}

/// Annualised Sharpe ratio of a daily equity curve; zero when undefined.
pub fn sharpe_ratio(curve: &[f64]) -> f64 {
    sharpe_ratio_annualised(curve, ANNUAL_TRADING_DAYS)
}

/// Buy-and-hold return of a price series, ignoring costs.
pub fn buy_and_hold(bars: &[Bar]) -> f64 {
    match (bars.first(), bars.last()) {
        (Some(first), Some(last)) if positive(first.close) && first.symbol == last.symbol => {
            last.close / first.close - 1.0
        }
        _ => 0.0,
    }
}

/// Deterministic synthetic history for the CLI's `--synthetic-demo` flag.
///
/// Mean-reverting around 100 through a fixed linear congruential generator, so
/// the same seed always yields the same bars. This is a fixture, not market data.
pub fn synthetic_bars(symbol: &str, days: usize, seed: u64) -> Vec<Bar> {
    let start = Utc
        .with_ymd_and_hms(2024, 1, 2, 8, 0, 0)
        .single()
        .unwrap_or_else(|| Utc.timestamp_opt(0, 0).unwrap());
    let mut state = seed;
    let mut price = 100.0f64;
    let mut bars = Vec::with_capacity(days);
    for index in 0..days {
        // Linear congruential generator: bit-identical on every platform.
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let noise = ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
        // A deep enough cycle that an eight percent divergence is reachable.
        let cycle = (index as f64 / 8.0).sin() * 14.0;
        price = (price + 0.25 * (100.0 + cycle - price) + noise * 1.5).max(1.0);
        let open = price * (1.0 + noise * 0.003);
        let close = price;
        bars.push(Bar::new(
            symbol,
            start + chrono::Duration::days(index as i64),
            open,
            open.max(close) * 1.005,
            open.min(close) * 0.995,
            close,
            1_000_000.0 + (index % 7) as f64 * 25_000.0,
            None::<String>,
        ));
    }
    bars
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnf::BnfParams;
    use lucina_trading_core::OrderState;

    use lucina_trading_core::{RejectionCode, ShutdownPolicy};
    use std::collections::HashMap;

    fn at(day: u32, hour: i64) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 1, (hour as u32) % 24, 0, 0)
            .unwrap()
            + chrono::Duration::days(day as i64 - 1)
    }

    fn bars(closes: &[f64]) -> Vec<Bar> {
        closes
            .iter()
            .enumerate()
            .map(|(index, close)| {
                Bar::new(
                    "VWCEd_EQ",
                    at(index as u32 + 1, 8),
                    close * 0.995,
                    close * 1.02,
                    close * 0.9,
                    *close,
                    2_000_000.0,
                    None::<String>,
                )
            })
            .collect()
    }

    fn policy(capital: f64, position_size: f64) -> CapitalPolicy {
        CapitalPolicy {
            base_currency: Some("EUR".to_string()),
            experimental_capital: Some(capital),
            maximum_position_size: Some(position_size),
            maximum_daily_loss: Some(capital),
            maximum_total_loss: Some(capital),
            maximum_portfolio_exposure: Some(capital),
            maximum_sector_exposure: Some(capital),
            maximum_order_frequency_per_day: Some(50),
            minimum_liquidity_daily_volume: Some(100_000.0),
            maximum_spread_bps: Some(200.0),
            authorized_instruments: vec!["VWCEd_EQ".to_string()],
            fractional_instruments: Vec::new(),
            fractional_quantity_step: None,
            sector_map: HashMap::from([("VWCEd_EQ".to_string(), "fund".to_string())]),
            allow_leverage: false,
            live_authorized: false,
            shutdown_policy: ShutdownPolicy::HoldExisting,
        }
    }

    fn setup(capital: f64) -> BacktestSetup {
        BacktestSetup::new("VWCEd_EQ", capital)
    }

    fn run_with(closes: &[f64], capital: f64, position_size: f64) -> BacktestOutcome {
        let series = bars(closes);
        let policy = policy(capital, position_size);
        let engine = RiskEngine::new(policy.clone());
        run(
            &setup(capital),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .expect("run")
    }

    fn dip_and_rebound() -> Vec<f64> {
        let mut closes = vec![100.0; 26];
        closes.extend([92.0, 91.0, 92.5, 96.0, 99.5, 100.5, 101.0]);
        closes
    }

    #[test]
    fn a_dip_is_bought_and_the_rebound_is_sold_for_a_profit() {
        let closes = dip_and_rebound();
        let outcome = run_with(&closes, 10_000.0, 10_000.0);
        let report = &outcome.report;
        assert_eq!(report.mode, ExecutionMode::Backtest);
        assert_eq!(report.bars_observed, closes.len());
        assert!(
            report.entries_filled >= 1,
            "the dip must be bought: {report:?}"
        );
        assert!(report.trade_count >= 1, "and sold again: {report:?}");
        assert!(
            report.winning_trades >= 1,
            "at a profit: {:?}",
            report.trades
        );
        assert!(report.ending_capital > report.starting_capital);
        assert!(report.total_return > 0.0);
        let trade = &report.trades[0];
        assert!((trade.entry_price - 91.0).abs() < 0.5, "{trade:?}");
        assert!(trade.exit_price > trade.entry_price, "{trade:?}");
        assert!(trade.win);
        assert_eq!(report.entries_filled, 1, "one dip, one entry");
        assert_eq!(report.trade_count, 1);
        assert!(!report.trades[0].forced);
        assert!(
            report.final_positions.is_empty(),
            "the reposition closed out"
        );
        assert!(!report.session_forced_closed, "nothing was left open");
        assert_eq!(report.ending_capital, sim_cash(&outcome));
        assert!(!report.costs.total().is_nan());
        assert!(report.sharpe_ratio.is_finite());
        assert!(
            report.max_drawdown < 0.01,
            "the position never went underwater: {}",
            report.max_drawdown
        );
        assert_eq!(report.cash_return, 0.0);
        assert_eq!(
            report.benchmark_return,
            *closes.last().unwrap() / closes[0] - 1.0
        );
        assert!(
            (report.excess_over_benchmark - (report.total_return - report.benchmark_return)).abs()
                < 1e-12
        );
        // The dip day is journalled with the observation that justified the buy.
        assert!(!outcome.observations.is_empty());
        assert!(outcome
            .observations
            .iter()
            .any(|entry| entry.divergence.is_some_and(|value| value < -0.08)));
        assert!(outcome
            .candidates
            .iter()
            .all(|candidate| candidate.mode == ExecutionMode::Backtest));
        assert!(!outcome.daily_log.is_empty());
        assert_eq!(outcome.orders.len(), report.orders_submitted);
        assert_eq!(
            outcome.fills.len(),
            report.entries_filled + report.trade_count
        );
    }

    #[test]
    fn an_oversized_order_is_rejected_by_the_risk_engine() {
        let closes = dip_and_rebound();
        // The budget fits, but a 100 EUR position ceiling does not.
        let series = bars(&closes);
        let policy = policy(10_000.0, 100.0);
        let engine = RiskEngine::new(policy.clone());
        let mut setup = setup(10_000.0);
        setup.position_budget = 10_000.0;
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        assert!(outcome.report.rejected_candidates >= 1);
        assert!(outcome.rejections.iter().any(|(_, reasons)| reasons
            .iter()
            .any(|reason| reason.code == RejectionCode::PositionSizeLimit)));
        assert_eq!(outcome.report.orders_submitted, 0, "nothing may be queued");
        assert_eq!(outcome.report.ending_capital, 10_000.0);
        assert!(outcome.report.trades.is_empty());
        assert_eq!(outcome.report.max_drawdown, 0.0);
        assert_eq!(outcome.report.sharpe_ratio, 0.0);
        assert_eq!(outcome.report.win_rate, 0.0);
        assert_eq!(outcome.fills, Vec::new());
    }

    #[test]
    fn no_fill_can_happen_on_the_bar_that_produced_its_signal() {
        /// The decisions the strategy actually got approved, ignoring whatever
        /// the end-of-session close had to invent.
        fn decisions(outcome: &BacktestOutcome) -> Vec<(DateTime<Utc>, Side, f64, f64)> {
            outcome
                .candidates
                .iter()
                .map(|candidate| {
                    (
                        candidate.created_at,
                        candidate.side,
                        candidate.quantity,
                        candidate.limit_price,
                    )
                })
                .collect()
        }

        let closes = dip_and_rebound();
        let series = bars(&closes);
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();

        // Every fill lands strictly inside a bar that follows its signal bar.
        for order in &outcome.orders {
            let Some(fill) = outcome
                .fills
                .iter()
                .find(|fill| fill.order_id == order.order_id)
                .cloned()
            else {
                continue;
            };
            let signal_bar = series
                .iter()
                .position(|bar| bar.timestamp == order.created_at)
                .expect("signal bar");
            let fill_bar = series
                .iter()
                .position(|bar| bar.timestamp == fill.timestamp)
                .expect("fill bar");
            assert!(fill_bar > signal_bar, "{order:?} filled on its signal bar");
        }

        // Truncating the future must not rewrite a single decision.
        let first_fill = outcome
            .fills
            .iter()
            .map(|fill| fill.timestamp)
            .min()
            .expect("at least one fill");
        let cut = series
            .iter()
            .position(|bar| bar.timestamp >= first_fill)
            .unwrap();
        let prefix = series[..=cut].to_vec();
        let shorter = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &prefix,
            None,
        )
        .unwrap();
        assert_eq!(
            decisions(&shorter),
            decisions(&outcome)
                .into_iter()
                .filter(|(created, ..)| *created <= prefix[cut].timestamp)
                .collect::<Vec<_>>(),
            "the same bars must produce the same orders"
        );
        assert_eq!(
            shorter.observations,
            outcome
                .observations
                .iter()
                .filter(|entry| entry.observed_at <= prefix[cut].timestamp)
                .cloned()
                .collect::<Vec<_>>()
        );
    }

    fn sim_cash(outcome: &BacktestOutcome) -> f64 {
        outcome
            .report
            .ending_capital
            .min(outcome.report.ending_capital)
    }

    #[test]
    fn an_open_position_is_force_closed_when_the_session_ends() {
        let mut closes = vec![100.0; 26];
        closes.extend([91.0, 90.0]);
        let outcome = run_with(&closes, 10_000.0, 10_000.0);
        assert_eq!(outcome.report.entries_filled, 1);
        assert_eq!(outcome.report.trade_count, 1);
        assert!(outcome.report.session_forced_closed);
        let last = outcome.report.trades.last().unwrap();
        assert!(last.forced);
        assert_eq!(last.quantity, last.quantity.round());
        assert!(outcome.report.final_positions.is_empty());
        assert_eq!(last.exit_price, 90.0, "closed at the last close");
        assert!(outcome.orders.iter().all(|order| order.state.is_terminal()));
        assert!(!outcome.fills.is_empty());
    }

    #[test]
    fn costs_are_itemised_and_deducted_once() {
        let closes = dip_and_rebound();
        let mut with_fees = setup(10_000.0);
        with_fees.sim = SimConfig {
            commission_per_order: 1.0,
            spread_bps: 20.0,
            slippage_bps: 10.0,
            fx_fee_bps: 15.0,
            fee_bps: 0.0,
            base_currency: Some("EUR".into()),
            fractional_instruments: Vec::new(),
            fractional_quantity_step: None,
        };
        with_fees.spread_bps = 12.0;
        let series = bars(&closes);
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let plain = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        let frictions = run(
            &with_fees,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();

        assert_eq!(plain.report.total_costs, 0.0);
        let costs = frictions.report.costs;
        assert!(costs.commission > 0.0, "{costs:?}");
        assert!(costs.spread_cost > 0.0, "{costs:?}");
        assert!(costs.slippage_cost > 0.0, "{costs:?}");
        assert_eq!(costs.fx_fee, 0.0, "EUR on EUR pays no conversion");
        assert!(
            (costs.total() - (costs.commission + costs.spread_cost + costs.slippage_cost)).abs()
                < 1e-9
        );
        assert_eq!(frictions.report.total_costs, costs.total());
        assert!(
            frictions.report.ending_capital < plain.report.ending_capital,
            "fees must bite: {} vs {}",
            frictions.report.ending_capital,
            plain.report.ending_capital
        );
        assert_eq!(
            frictions.report.orders_submitted,
            plain.report.orders_submitted
        );
        // A wider assumed spread is still inside the 200 bps policy ceiling.
        assert_eq!(frictions.report.rejected_candidates, 0);
    }

    #[test]
    fn a_foreign_instrument_is_charged_the_fx_fee() {
        let closes = dip_and_rebound();
        let mut series = bars(&closes);
        for bar in &mut series {
            bar.symbol = "AAPL_US".to_string();
        }
        let mut setup = setup(10_000.0);
        setup.symbol = "AAPL_US".into();
        setup.currency = "USD".into();
        setup.fx_rate_to_base = Some(0.9);
        setup.sim = SimConfig {
            commission_per_order: 0.0,
            fx_fee_bps: 100.0,
            base_currency: Some("EUR".into()),
            ..SimConfig::default()
        };
        let mut policy = policy(10_000.0, 10_000.0);
        policy.authorized_instruments = vec!["AAPL_US".to_string()];
        policy.sector_map = HashMap::from([("AAPL_US".to_string(), "tech".to_string())]);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        assert!(outcome.report.entries_filled >= 1);
        assert!(
            outcome.report.costs.fx_fee > 0.0,
            "{:?}",
            outcome.report.costs
        );
        assert_eq!(outcome.report.base_currency, "EUR");
        assert_eq!(outcome.report.currency, "USD");
        assert!(outcome
            .candidates
            .iter()
            .all(|candidate| (candidate.expected_notional
                - candidate.quantity * candidate.limit_price * 0.9)
                .abs()
                < 1e-9));
    }

    #[test]
    fn a_missing_fx_rate_blocks_the_candidate_instead_of_guessing() {
        let closes = dip_and_rebound();
        let mut series = bars(&closes);
        for bar in &mut series {
            bar.symbol = "AAPL_US".to_string();
        }
        let mut setup = setup(10_000.0);
        setup.symbol = "AAPL_US".into();
        setup.currency = "USD".into();
        setup.fx_rate_to_base = None;
        let mut policy = policy(10_000.0, 10_000.0);
        policy.authorized_instruments = vec!["AAPL_US".to_string()];
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        assert_eq!(outcome.report.orders_submitted, 0);
        assert!(outcome
            .report
            .rejections
            .iter()
            .all(|rejection| rejection.codes.contains(&RejectionCode::FxRateUnavailable)));
        assert!(outcome.report.rejections[0].reasons[0].contains("rate"));
    }

    #[test]
    fn an_unavailable_archive_pauses_new_orders() {
        let closes = dip_and_rebound();
        let series = bars(&closes);
        let mut setup = setup(10_000.0);
        setup.mybook_durable_available = false;
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        assert_eq!(outcome.report.orders_submitted, 0);
        assert!(outcome.report.entries_filled == 0);
        assert!(outcome
            .report
            .rejections
            .iter()
            .any(|rejection| rejection.codes.contains(&RejectionCode::StorageUnavailable)));
        assert_eq!(outcome.report.ending_capital, 10_000.0);
    }

    #[test]
    fn breaching_the_total_loss_ceiling_stops_new_buys() {
        // A crash the baseline keeps trying to buy, while the loss ceiling fights back.
        let mut closes = vec![100.0; 26];
        for step in 0..20 {
            closes.push(90.0 - step as f64);
        }
        let mut setup = setup(10_000.0);
        setup.position_budget = 200.0;
        let series = bars(&closes);
        let mut policy = policy(10_000.0, 200.0);
        policy.maximum_total_loss = Some(20.0);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        let breach = outcome
            .report
            .rejections
            .iter()
            .filter(|rejection| rejection.codes.contains(&RejectionCode::TotalLossBreached))
            .count();
        assert!(breach >= 1, "{:?}", outcome.report.rejections);
        let first_breach = outcome
            .report
            .rejections
            .iter()
            .find(|rejection| rejection.codes.contains(&RejectionCode::TotalLossBreached))
            .unwrap()
            .at;
        assert!(
            outcome
                .orders
                .iter()
                .all(|order| order.created_at <= first_breach || order.side != Side::Buy),
            "no buy may be queued after the ceiling is breached"
        );
    }

    #[test]
    fn daily_log_rows_follow_copenhagen_days() {
        let closes = dip_and_rebound();
        let mut series = bars(&closes);
        for (index, bar) in series.iter_mut().enumerate() {
            bar.timestamp = at(index as u32 + 1, 12);
        }
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();

        let days: Vec<NaiveDate> = outcome.daily_log.iter().map(|entry| entry.day).collect();
        let expected: Vec<NaiveDate> = series
            .iter()
            .map(|bar| copenhagen_day(bar.timestamp))
            .collect();
        assert_eq!(days, expected, "one row per Copenhagen day");
        for entry in &outcome.daily_log {
            assert_eq!(entry.mode, ExecutionMode::Backtest);
            assert!(entry.notes.contains("simulated"), "{}", entry.notes);
            assert!(entry.ending_capital.is_finite());
            assert!(entry.gpu_window_open_at_log, "12:00 UTC is 13:00 CET");
        }
        let logged: u32 = outcome
            .daily_log
            .iter()
            .map(|entry| entry.orders_submitted)
            .sum();
        assert_eq!(logged as usize, outcome.report.orders_submitted);
        let filled: u32 = outcome
            .daily_log
            .iter()
            .map(|entry| entry.orders_filled)
            .sum();
        assert_eq!(filled as usize, outcome.fills.len());

        // Two bars inside one Copenhagen day collapse into a single row.
        let mut shared = series.clone();
        shared[1].timestamp = shared[0].timestamp + chrono::Duration::hours(3);
        let merged = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &shared,
            None,
        )
        .unwrap();
        assert_eq!(merged.daily_log.len(), outcome.daily_log.len() - 1);
        assert_eq!(merged.daily_log[0].orders_submitted, 0);

        // 22:00 UTC is 23:00 CET, which is outside the GPU window.
        let mut late = series.clone();
        for bar in &mut late {
            bar.timestamp -= chrono::Duration::hours(10);
        }
        let late = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &late,
            None,
        )
        .unwrap();
        assert!(late
            .daily_log
            .iter()
            .all(|entry| !entry.gpu_window_open_at_log));
    }

    #[test]
    fn metrics_are_plain_arithmetic() {
        assert_eq!(max_drawdown(&[]), 0.0);
        assert_eq!(max_drawdown(&[100.0, 120.0, 130.0]), 0.0);
        assert!((max_drawdown(&[100.0, 50.0, 80.0]) - 0.5).abs() < 1e-12);
        assert!((max_drawdown(&[100.0, 200.0, 60.0, 240.0]) - 0.7).abs() < 1e-12);
        assert!((max_drawdown(&[100.0, f64::NAN, 90.0]) - 0.1).abs() < 1e-12);

        assert_eq!(sharpe_ratio(&[]), 0.0);
        assert_eq!(sharpe_ratio(&[100.0]), 0.0);
        assert_eq!(sharpe_ratio(&[100.0, 100.0, 100.0]), 0.0, "no volatility");
        assert!(sharpe_ratio(&[100.0, 101.0, 102.0, 103.0]) > 3.0);
        assert!(sharpe_ratio(&[100.0, 99.0, 98.0, 97.0]) < -3.0);
        assert_eq!(
            sharpe_ratio(&[0.0, 1.0, 2.0]),
            sharpe_ratio(&[1.0, 2.0]),
            "zero bases are skipped"
        );

        assert_eq!(buy_and_hold(&[]), 0.0);
        let series = bars(&[100.0, 110.0, 90.0, 120.0]);
        assert!((buy_and_hold(&series) - 0.2).abs() < 1e-12);
        let mut mismatched = series.clone();
        mismatched[3].symbol = "OTHER".into();
        assert_eq!(
            buy_and_hold(&mismatched),
            0.0,
            "never compares two instruments"
        );

        let day = copenhagen_day(at(3, 8));
        assert_eq!(day.to_string(), "2026-01-03");
        // 22:30 UTC on the 3rd is already the 4th in Copenhagen? No: 23:30 CET.
        assert_eq!(
            copenhagen_day(Utc.with_ymd_and_hms(2026, 1, 3, 23, 30, 0).unwrap()).to_string(),
            "2026-01-04"
        );
    }

    #[test]
    fn the_synthetic_fixture_is_reproducible_and_tradable() {
        let first = synthetic_bars("VWCEd_EQ", 200, 7);
        let again = synthetic_bars("VWCEd_EQ", 200, 7);
        assert_eq!(first, again, "the same seed must replay identically");
        assert_ne!(first, synthetic_bars("VWCEd_EQ", 200, 8));
        assert_eq!(first.len(), 200);
        assert_eq!(synthetic_bars("X", 0, 1), Vec::new());
        for bar in &first {
            bar.validate().expect("valid bar");
            assert!(bar.volume > 0.0);
        }
        for pair in first.windows(2) {
            assert!(pair[1].timestamp > pair[0].timestamp);
        }

        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let mut setup = setup(10_000.0);
        setup.data_source = "synthetic-demo".into();
        setup.spread_bps = 8.0;
        setup.sim = SimConfig {
            commission_per_order: 0.5,
            spread_bps: 4.0,
            slippage_bps: 2.0,
            ..SimConfig::default()
        };
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &first,
            None,
        )
        .unwrap();
        assert_eq!(outcome.report.data_source, "synthetic-demo");
        assert!(outcome.report.entries_filled >= 3, "{:?}", outcome.report);
        assert!(outcome.report.trade_count >= 3);
        assert!(outcome.report.winning_trades >= 1);
        assert!(outcome.report.max_drawdown > 0.0);
        assert!(outcome.report.sharpe_ratio.is_finite());
        assert!(outcome.report.costs.commission > 0.0);
        assert!(outcome.report.ending_capital.is_finite());
        assert!(!outcome.report.headline().is_empty());

        // Two identical runs are byte-identical, including the JSON shape.
        let repeat = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &first,
            None,
        )
        .unwrap();
        assert_eq!(outcome, repeat);
        let json = serde_json::to_value(&outcome.report).unwrap();
        assert_eq!(json["mode"], "backtest");
        assert_eq!(json["observations_recorded"], 176);
        assert!(json.get("simulated_pnl").is_none(), "no such field exists");
        assert!(serde_json::to_string_pretty(&outcome.report)
            .unwrap()
            .contains("\"trade_count\""));
    }

    #[test]
    fn a_separate_benchmark_series_is_used_for_comparison() {
        let closes = dip_and_rebound();
        let series = bars(&closes);
        let benchmark_closes: Vec<f64> =
            (0..closes.len()).map(|index| 50.0 + index as f64).collect();
        let mut benchmark = bars(&benchmark_closes);
        for bar in &mut benchmark {
            bar.symbol = "SP500".into();
        }
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            Some(&benchmark),
        )
        .unwrap();
        let expected = 82.0 / 50.0 - 1.0;
        assert_eq!(benchmark.len(), closes.len());
        assert!((outcome.report.benchmark_return - expected).abs() < 1e-12);
        assert!(
            (outcome.report.excess_over_benchmark - (outcome.report.total_return - expected)).abs()
                < 1e-12
        );
    }

    #[test]
    fn bad_inputs_are_refused_before_any_work() {
        let policy = policy(1_000.0, 1_000.0);
        let engine = RiskEngine::new(policy.clone());
        let strategy = BnfStrategy::baseline();
        assert_eq!(
            run(&setup(1_000.0), &policy, &engine, &strategy, &[], None),
            Err(BacktestError::EmptyBars)
        );

        let mut empty_symbol = setup(1_000.0);
        empty_symbol.symbol = " ".into();
        assert!(matches!(
            run(
                &empty_symbol,
                &policy,
                &engine,
                &strategy,
                &bars(&[1.0]),
                None
            ),
            Err(BacktestError::Refused(_))
        ));

        for capital in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad = setup(1_000.0);
            bad.starting_capital = capital;
            assert!(
                matches!(
                    run(&bad, &policy, &engine, &strategy, &bars(&[1.0]), None),
                    Err(BacktestError::Refused(_))
                ),
                "capital {capital}"
            );
        }
        for budget in [0.0, f64::NAN] {
            let mut bad = setup(1_000.0);
            bad.position_budget = budget;
            assert!(matches!(
                run(&bad, &policy, &engine, &strategy, &bars(&[1.0]), None),
                Err(BacktestError::Refused(_))
            ));
        }
        for rate in [0.0, -1.0, f64::NAN] {
            let mut bad = setup(1_000.0);
            bad.fx_rate_to_base = Some(rate);
            assert!(matches!(
                run(&bad, &policy, &engine, &strategy, &bars(&[1.0]), None),
                Err(BacktestError::Refused(_))
            ));
        }
        let mut bad = setup(1_000.0);
        bad.spread_bps = -1.0;
        assert!(matches!(
            run(&bad, &policy, &engine, &strategy, &bars(&[1.0]), None),
            Err(BacktestError::Refused(_))
        ));
        let mut bad = setup(1_000.0);
        bad.sim.fx_fee_bps = 20_000.0;
        assert!(run(&bad, &policy, &engine, &strategy, &bars(&[100.0; 30]), None).is_ok());

        // Bar validation, symbol drift and ordering are all caught.
        let mut broken = bars(&[100.0; 30]);
        broken[4].high = 0.0;
        assert_eq!(
            run(&setup(1_000.0), &policy, &engine, &strategy, &broken, None),
            Err(BacktestError::InvalidBar {
                index: 4,
                reason: "bar high must be a positive finite number, got 0".into()
            })
        );
        broken[4].high = 102.0;
        broken[7].symbol = "SAPd_EQ".into();
        assert_eq!(
            run(&setup(1_000.0), &policy, &engine, &strategy, &broken, None),
            Err(BacktestError::WrongSymbol {
                index: 7,
                symbol: "SAPd_EQ".into(),
                expected: "VWCEd_EQ".into()
            })
        );
        broken[7].symbol = "VWCEd_EQ".into();
        broken[9].timestamp = at(1, 8);
        assert_eq!(
            run(&setup(1_000.0), &policy, &engine, &strategy, &broken, None),
            Err(BacktestError::UnorderedBars { index: 9 })
        );
        // An empty benchmark series is an error too.
        assert_eq!(
            run(
                &setup(1_000.0),
                &policy,
                &engine,
                &strategy,
                &bars(&[100.0; 30]),
                Some(&[])
            ),
            Err(BacktestError::EmptyBars)
        );
    }

    #[test]
    fn a_flat_series_never_invents_profit() {
        let closes = vec![100.0; 60];
        let outcome = run_with(&closes, 1_000.0, 1_000.0);
        assert_eq!(outcome.report.entries_filled, 0);
        assert_eq!(outcome.report.orders_submitted, 0);
        assert_eq!(outcome.report.ending_capital, 1_000.0);
        assert_eq!(outcome.report.total_return, 0.0);
        assert_eq!(outcome.report.benchmark_return, 0.0);
        assert_eq!(outcome.report.max_drawdown, 0.0);
        assert_eq!(outcome.report.observations_recorded, 60 - 25 + 1);
    }

    #[test]
    fn an_unaffordable_entry_is_rejected_not_forgotten() {
        let closes = dip_and_rebound();
        let series = bars(&closes);
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let mut setup = setup(10_000.0);
        setup.position_budget = 40.0; // the dip trades around 91
        let outcome = run(
            &setup,
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .unwrap();
        assert_eq!(outcome.report.orders_submitted, 0);
        assert!(outcome.report.rejected_candidates >= 1);
        assert_eq!(
            outcome.report.rejections[0].codes,
            vec![RejectionCode::PositionSizeLimit]
        );
        assert!(outcome.report.rejections[0].reasons[0].contains("buys nothing"));
        assert_eq!(outcome.report.rejections[0].quantity, 0.0);
    }

    #[test]
    fn a_fractional_instrument_is_sized_by_the_policy_not_by_whole_units() {
        // LTSIM-02: the same 100 EUR that buys no fund unit buys a coin fraction.
        let mut closes = vec![50_000.0; 26];
        closes.extend([45_000.0, 44_000.0, 46_000.0, 49_000.0, 52_000.0]);
        let series: Vec<Bar> = closes
            .iter()
            .enumerate()
            .map(|(index, close)| {
                Bar::new(
                    "BTCEUR",
                    at(index as u32 + 1, 8),
                    close * 0.995,
                    close * 1.02,
                    close * 0.9,
                    *close,
                    2_000_000.0,
                    None::<String>,
                )
            })
            .collect();
        let mut sized = policy(100.0, 100.0);
        sized.authorized_instruments = vec!["BTCEUR".to_string()];
        sized.sector_map = HashMap::from([("BTCEUR".to_string(), "crypto".to_string())]);
        sized.fractional_instruments = vec!["BTCEUR".to_string()];
        let mut btc = BacktestSetup::new("BTCEUR", 100.0);
        btc.sim = SimConfig {
            fractional_instruments: vec!["BTCEUR".to_string()],
            ..SimConfig::default()
        };

        let engine = RiskEngine::new(sized.clone());
        let outcome = run(
            &btc,
            &sized,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .expect("a fractional run is still a run");
        assert_eq!(
            outcome.fills.len(),
            2,
            "the round trip is in fractions: {:?}",
            outcome.orders
        );
        let bought = outcome.fills[0].quantity;
        assert!(bought > 0.0 && bought < 1.0, "a fraction: {bought}");
        assert_eq!(
            outcome.fills[1].quantity, bought,
            "the whole fraction is sold again"
        );
        assert!(
            (bought - 0.00222222).abs() < 1e-11,
            "100 EUR at 45,000 floors to 0.00222222, not to nothing: {bought}"
        );
        assert!(bought * 45_000.0 <= 100.0, "the budget is never exceeded");

        let mut whole = sized.clone();
        whole.fractional_instruments.clear();
        let mut unlisted = btc.clone();
        unlisted.sim = SimConfig::default();
        let engine = RiskEngine::new(whole.clone());
        let flat = run(
            &unlisted,
            &whole,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .expect("run");
        assert!(flat.fills.is_empty(), "an unlisted coin is unaffordable");
        assert!(
            flat.report.rejections[0].reasons[0].contains("buys nothing"),
            "{:?}",
            flat.report.rejections
        );
    }

    #[test]
    fn only_one_order_rests_at_a_time() {
        // A sustained dip would otherwise queue an order per bar.
        let mut closes = vec![100.0; 26];
        closes.extend(vec![80.0; 10]);
        let outcome = run_with(&closes, 100_000.0, 100_000.0);
        let submitted = outcome
            .orders
            .iter()
            .filter(|order| order.side == Side::Buy)
            .count();
        assert_eq!(submitted, 1, "the dip is bought once: {submitted}");
        assert!(outcome
            .orders
            .iter()
            .all(|order| order.state.is_terminal() || order.state == OrderState::Cancelled));
    }

    #[test]
    fn a_day_entry_order_that_missed_its_session_is_expired_not_filled() {
        // LTSIM-01, in the shape the archive reported: an entry order whose limit
        // was never reached during its session, then crossed much later.
        let mut closes = vec![100.0; 26];
        closes.push(90.0);
        closes.extend(vec![115.0; 4]);
        closes.extend(vec![85.0; 4]);
        let outcome = run_with(&closes, 10_000.0, 10_000.0);

        let entry = outcome
            .orders
            .iter()
            .find(|order| order.created_at == at(27, 8))
            .expect("the 90.0 close signals an entry");
        assert_eq!(entry.side, Side::Buy);
        assert_eq!(
            entry.state,
            OrderState::Cancelled,
            "its session passed without a fill: {entry:?}"
        );
        assert_eq!(
            entry.status_message.as_deref(),
            Some("validity day passed"),
            "{entry:?}"
        );
        assert!(
            outcome
                .fills
                .iter()
                .all(|fill| fill.order_id != entry.order_id),
            "the 90.0 limit must not be filled by a later day: {:?}",
            outcome.fills
        );
        assert!(
            outcome
                .fills
                .iter()
                .all(|fill| fill.price < 90.0 || fill.price > 100.0),
            "no fill may sit at the expired limit: {:?}",
            outcome.fills
        );
        assert!(
            !outcome.fills.is_empty(),
            "later sessions still trade on their own orders"
        );
    }

    #[test]
    fn the_stop_loss_exit_is_recorded_as_a_loss() {
        let mut closes = vec![100.0; 26];
        closes.extend([91.0, 80.0, 70.0, 69.0]);
        let outcome = run_with(&closes, 10_000.0, 10_000.0);
        let exit = outcome
            .report
            .trades
            .iter()
            .find(|trade| !trade.forced)
            .expect("a stop exit");
        assert!(!exit.win);
        assert!(exit.realised_pnl < 0.0);
        assert!(exit.closed_at > exit.opened_at);
        assert_eq!(exit.quantity, exit.quantity.round());
        assert!(outcome.report.max_drawdown > 0.0);
    }

    #[test]
    fn custom_parameters_change_the_rules_not_the_machinery() {
        let closes = dip_and_rebound();
        let series = bars(&closes);
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let lazy = BnfStrategy::new(BnfParams {
            sma_window: 5,
            entry_divergence: -0.02,
            exit_divergence: -0.005,
            stop_loss_pct: 0.20,
            max_holding_days: 2,
            min_volume: 100_000.0,
            entry_sigma: None,
            exit_sigma: None,
            atr_stop_multiple: None,
            trend_sma_window: None,
        });
        let outcome = run(&setup(10_000.0), &policy, &engine, &lazy, &series, None).unwrap();
        assert!(outcome.report.entries_filled >= 1);
        assert!(outcome.report.trade_count >= 1);
        assert!(outcome.report.observations_recorded > 33 - 5);
    }

    /// Daily bars at 08:00 UTC on each of the given calendar days.
    fn bars_on(days: &[NaiveDate]) -> Vec<Bar> {
        days.iter()
            .map(|day| {
                Bar::new(
                    "VWCEd_EQ",
                    Utc.from_utc_datetime(&day.and_hms_opt(8, 0, 0).expect("hour 8")),
                    100.0,
                    101.0,
                    99.0,
                    100.0,
                    2_000_000.0,
                    None::<String>,
                )
            })
            .collect()
    }

    /// Exchange days only: the venue is shut every Saturday and Sunday.
    fn market_days(count: usize) -> Vec<NaiveDate> {
        let mut days = Vec::with_capacity(count);
        let mut cursor = NaiveDate::from_ymd_opt(2026, 1, 5).expect("a Monday");
        while days.len() < count {
            if !matches!(cursor.weekday(), Weekday::Sat | Weekday::Sun) {
                days.push(cursor);
            }
            cursor += chrono::Duration::days(1);
        }
        days
    }

    /// Days the equity market is closed for: Saturdays only, so a count is exact.
    fn saturdays(count: usize) -> Vec<NaiveDate> {
        let mut days = Vec::with_capacity(count);
        let mut cursor = NaiveDate::from_ymd_opt(2026, 1, 3).expect("a Saturday");
        while days.len() < count {
            if cursor.weekday() == Weekday::Sat {
                days.push(cursor);
            }
            cursor += chrono::Duration::days(1);
        }
        days
    }

    #[test]
    fn a_series_that_prints_a_bar_on_weekends_trades_every_day() {
        let closes = vec![100.0; 30];
        let series = bars(&closes);
        let weekends = series
            .iter()
            .filter(|bar| {
                matches!(
                    copenhagen_day(bar.timestamp).weekday(),
                    Weekday::Sat | Weekday::Sun
                )
            })
            .count();
        assert!(
            weekends >= 6,
            "the fixture must really span a weekend: {weekends}"
        );
        assert_eq!(periods_per_year_of(&series), CALENDAR_DAYS_PER_YEAR);
    }

    #[test]
    fn a_series_that_respects_the_weekend_keeps_trading_days() {
        let series = bars_on(&market_days(30));
        assert!(series.iter().all(|bar| !matches!(
            copenhagen_day(bar.timestamp).weekday(),
            Weekday::Sat | Weekday::Sun
        )));
        assert_eq!(periods_per_year_of(&series), ANNUAL_TRADING_DAYS);
    }

    #[test]
    fn a_lone_bar_is_no_evidence_of_an_every_day_market() {
        assert_eq!(periods_per_year_of(&bars(&[100.0])), ANNUAL_TRADING_DAYS);
        assert_eq!(periods_per_year_of(&[]), ANNUAL_TRADING_DAYS);
    }

    #[test]
    fn a_few_stray_weekend_bars_stay_below_the_ten_percent_line() {
        let quiet: Vec<NaiveDate> = market_days(91).into_iter().chain(saturdays(9)).collect();
        assert_eq!(periods_per_year_of(&bars_on(&quiet)), ANNUAL_TRADING_DAYS);
        // Ten out of a hundred is the documented threshold, and it counts as every day.
        let crossing: Vec<NaiveDate> = market_days(90).into_iter().chain(saturdays(10)).collect();
        assert_eq!(
            periods_per_year_of(&bars_on(&crossing)),
            CALENDAR_DAYS_PER_YEAR
        );
    }

    #[test]
    fn choosing_the_annualisation_only_rescales_the_sharpe() {
        let curve = [
            100.0, 101.5, 99.5, 102.0, 104.5, 103.0, 106.0, 108.5, 107.0, 111.0,
        ];
        let expected = sharpe_ratio(&curve) * (CALENDAR_DAYS_PER_YEAR / ANNUAL_TRADING_DAYS).sqrt();
        assert!(
            (sharpe_ratio_annualised(&curve, CALENDAR_DAYS_PER_YEAR) - expected).abs() < 1e-12,
            "{} vs {expected}",
            sharpe_ratio_annualised(&curve, CALENDAR_DAYS_PER_YEAR)
        );
        assert_eq!(
            sharpe_ratio_annualised(&curve, ANNUAL_TRADING_DAYS),
            sharpe_ratio(&curve),
            "the old call must mean exactly what it always meant"
        );
        assert_eq!(
            sharpe_ratio_annualised(&[100.0; 5], CALENDAR_DAYS_PER_YEAR),
            0.0
        );
        assert_eq!(
            sharpe_ratio_annualised(&[100.0], CALENDAR_DAYS_PER_YEAR),
            0.0
        );
    }

    #[test]
    fn a_run_annualises_by_the_bars_and_reports_what_it_used() {
        /// Sample standard deviation of the period returns of an equity curve.
        fn deviation(curve: &[f64]) -> f64 {
            let returns: Vec<f64> = curve
                .windows(2)
                .map(|pair| pair[1] / pair[0] - 1.0)
                .collect();
            let mean = returns.iter().sum::<f64>() / returns.len() as f64;
            (returns
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / (returns.len() - 1) as f64)
                .sqrt()
        }

        let series = synthetic_bars("VWCEd_EQ", 200, 7);
        let policy = policy(10_000.0, 10_000.0);
        let engine = RiskEngine::new(policy.clone());
        let outcome = run(
            &setup(10_000.0),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .expect("run");
        assert_eq!(outcome.report.periods_per_year, CALENDAR_DAYS_PER_YEAR);
        assert!(outcome.report.entries_filled >= 1, "{:?}", outcome.report);

        // One bar per day, so the daily log replays run()'s own equity curve.
        let curve: Vec<f64> = std::iter::once(outcome.report.starting_capital)
            .chain(outcome.daily_log.iter().map(|entry| entry.ending_capital))
            .collect();
        assert_eq!(
            outcome.report.sharpe_ratio,
            sharpe_ratio_annualised(&curve, CALENDAR_DAYS_PER_YEAR),
            "the rebuilt curve must be the one the report measured"
        );
        let sd = deviation(&curve);
        let edge = outcome
            .report
            .edge
            .as_ref()
            .expect("200 bars are judgeable");
        assert!(
            (edge.ann_vol - sd * CALENDAR_DAYS_PER_YEAR.sqrt()).abs()
                <= 1e-9 * edge.ann_vol.max(1.0),
            "ann_vol {} is not sd {} scaled by 365",
            edge.ann_vol,
            sd
        );

        let trading_days = run(
            &setup(10_000.0).with_periods_per_year(ANNUAL_TRADING_DAYS),
            &policy,
            &engine,
            &BnfStrategy::baseline(),
            &series,
            None,
        )
        .expect("run")
        .report;
        assert_eq!(trading_days.periods_per_year, ANNUAL_TRADING_DAYS);
        let forced = trading_days
            .edge
            .as_ref()
            .expect("an override leaves the series judgeable");
        assert!(
            (forced.ann_vol - sd * ANNUAL_TRADING_DAYS.sqrt()).abs()
                <= 1e-9 * forced.ann_vol.max(1.0),
            "ann_vol {} is not sd {} scaled by 252",
            forced.ann_vol,
            sd
        );
        assert!(
            (trading_days.sharpe_ratio
                - outcome.report.sharpe_ratio
                    * (ANNUAL_TRADING_DAYS / CALENDAR_DAYS_PER_YEAR).sqrt())
            .abs()
                < 1e-9,
            "the override moves nothing but the annualisation"
        );
    }

    #[test]
    fn intraday_crypto_bars_scale_periods_per_year_by_exact_bar_cadence() {
        let start = Utc.with_ymd_and_hms(2026, 11, 1, 0, 0, 0).unwrap();
        let make = |step_mins: i64, count: usize| -> Vec<Bar> {
            (0..count)
                .map(|i| Bar {
                    symbol: "BTCEUR_INTRA".to_string(),
                    timestamp: start + chrono::Duration::minutes(step_mins * i as i64),
                    open: 50_000.0,
                    high: 50_100.0,
                    low: 49_900.0,
                    close: 50_050.0,
                    volume: 10.0,
                    currency: Some("EUR".to_string()),
                })
                .collect()
        };
        assert_eq!(periods_per_year_of(&make(240, 200)), 2190.0);
        assert_eq!(periods_per_year_of(&make(60, 400)), 8760.0);
        assert_eq!(periods_per_year_of(&make(15, 800)), 35040.0);
        assert_eq!(periods_per_year_of(&make(5, 1000)), 105120.0);
        // Short 24-hour weekday-only slice still detects 24/7 crypto via overnight bars.
        let mon = Utc.with_ymd_and_hms(2026, 11, 2, 0, 0, 0).unwrap();
        let weekday_24h: Vec<Bar> = (0..24)
            .map(|i| Bar {
                symbol: "BTCEUR_1H".to_string(),
                timestamp: mon + chrono::Duration::hours(i),
                open: 50_000.0,
                high: 50_100.0,
                low: 49_900.0,
                close: 50_050.0,
                volume: 10.0,
                currency: Some("EUR".to_string()),
            })
            .collect();
        assert_eq!(periods_per_year_of(&weekday_24h), 8760.0);
    }

    #[test]
    fn a_periods_per_year_override_must_be_a_real_number_of_periods() {
        assert_eq!(setup(1_000.0).periods_per_year, None);
        assert_eq!(
            setup(1_000.0).with_periods_per_year(365.0).periods_per_year,
            Some(365.0)
        );
        let policy = policy(1_000.0, 1_000.0);
        let engine = RiskEngine::new(policy.clone());
        let series = bars(&[100.0; 30]);
        for bad in [0.0, -252.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    run(
                        &setup(1_000.0).with_periods_per_year(bad),
                        &policy,
                        &engine,
                        &BnfStrategy::baseline(),
                        &series,
                        None
                    ),
                    Err(BacktestError::Refused(_))
                ),
                "a run accepted periods_per_year = {bad}"
            );
        }
    }
}
