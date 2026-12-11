//! Decision rationale and the portfolio justification report.
//!
//! Lucina has to answer two questions in plain words: how much money is up or
//! down, and why each choice was made. Both answers already exist in the
//! journal, but scattered across `orders`, `rejected_candidates`, `observations`
//! and `daily_logbook`, and P&L is not stored anywhere because a stored number
//! can drift from the fills it came from. This module assembles them into one
//! `TradingStateReport` (the `/state` and `/explain` payload) plus a short
//! plain-English rendering (`/observe`). Nothing is invented: a figure that
//! cannot be read comes back as `null`, with a matching entry in
//! `recent_errors` saying why.
//!
//! Every number describes the **paper** book. Backtest rows live in the same
//! tables and would make the account section lie, so orders, rejections and
//! observations are filtered to `ExecutionMode::Paper`.

use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::Serialize;

use lucina_trading_core::{
    copenhagen, is_eu_market_hours, is_gpu_window_open, AccountSummary, Bar, CapitalPolicy,
    DailyLogEntry, ExecutionMode, Fill, MarketObservation, OrderState, Position, Side,
};
use lucina_trading_storage::{Journal, JournaledOrder, JournaledRejection, MyBook};
use lucina_trading_strategy::{buy_and_hold, copenhagen_day, BnfStrategy};

use crate::commands::Paths;
use crate::pnl;

/// Benchmark the book is measured against: the accumulating world ETF.
pub const BENCHMARK_SYMBOL: &str = "VWCEd_EQ";
/// How many decisions `/state`, `/explain` and `/observe` surface, newest first.
pub const RECENT_DECISION_LIMIT: usize = 15;
/// Hard ceiling on the `/observe` text: it is read straight into a chat window.
pub const OBSERVE_LINE_LIMIT: usize = 40;
/// How far the report reaches back into the observation table.
const OBSERVATION_SCAN: usize = 200;

/// One thing that went wrong while assembling or refreshing state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReportError {
    pub at: DateTime<Utc>,
    /// Subsystem that failed: `broker`, `mybook`, `journal`, `policy`, `venue` or
    /// `ingest`.
    pub source: String,
    pub detail: String,
}

impl ReportError {
    pub fn new(source: impl Into<String>, detail: impl Into<String>, at: DateTime<Utc>) -> Self {
        Self {
            at,
            source: source.into(),
            detail: detail.into(),
        }
    }
}

/// Inputs the caller has already gathered. Building a report never fails: a
/// failure to read something becomes `None` plus an entry in `recent_errors`.
#[derive(Debug, Clone)]
pub struct ReportRequest {
    pub now: DateTime<Utc>,
    pub paths: Paths,
    pub policy_path: Option<PathBuf>,
    /// True when a daemon loop is driving this state, false for a one-shot read.
    pub running: bool,
    /// Which venue the daemon picked, so a reader can tell a live demo account
    /// from a local book. `None` for a one-shot read, which has no venue at all.
    pub venue: Option<&'static str>,
    /// Broker account read; `None` when credentials are missing or the call failed.
    pub account: Option<AccountSummary>,
    pub positions: Vec<Position>,
    /// Where `positions` came from: `broker`, `journal` or `none`.
    pub positions_source: &'static str,
    /// Fill history for realised P&L; `None` asks the journal for it.
    pub fills: Option<Vec<Fill>>,
    /// Errors the caller hit while gathering, oldest first.
    pub failures: Vec<ReportError>,
}

impl ReportRequest {
    /// A request that reads nothing but local storage, for cold starts and tests.
    pub fn idle(now: DateTime<Utc>, paths: Paths) -> Self {
        Self {
            now,
            paths,
            policy_path: None,
            running: false,
            venue: None,
            account: None,
            positions: Vec::new(),
            positions_source: "none",
            fills: None,
            failures: Vec::new(),
        }
    }
}

/// What the account is worth and how far it has come.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AccountReport {
    pub currency: Option<String>,
    pub starting_capital: Option<f64>,
    /// Which reading `starting_capital` came from, so the number is auditable.
    pub capital_basis: String,
    pub cash: Option<f64>,
    pub equities: Option<f64>,
    pub total: Option<f64>,
    /// `total - starting_capital`, in the account currency.
    pub pnl_abs: Option<f64>,
    /// `pnl_abs / starting_capital * 100`.
    pub pnl_pct: Option<f64>,
    pub benchmark_symbol: String,
    /// Buy-and-hold return of the benchmark over the archived bars, in percent.
    pub benchmark_return_pct: Option<f64>,
    /// `pnl_pct - benchmark_return_pct`, in percentage points.
    pub excess_return_pct: Option<f64>,
    /// Realised P&L rebuilt from journaled fills, fees included.
    pub realised_pnl: Option<f64>,
    /// Realised P&L booked inside the current Copenhagen day.
    pub realised_pnl_today: Option<f64>,
}

impl AccountReport {
    fn cash_and_equities(&self) -> Option<(f64, f64)> {
        Some((self.cash?, self.equities?))
    }
}

/// A held instrument, with the reason it was bought attached.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PositionReport {
    pub symbol: String,
    pub quantity: f64,
    pub average_price: f64,
    pub current_price: Option<f64>,
    pub market_value: f64,
    pub unrealised_pnl: f64,
    pub currency: String,
    /// The journal's latest entry rationale for this instrument.
    pub entry_rationale: Option<String>,
}

/// What the strategy decided, in words the operator can repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum DecisionKind {
    Buy,
    Sell,
    Rejected,
    Hold,
}

impl DecisionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DecisionKind::Buy => "BUY",
            DecisionKind::Sell => "SELL",
            DecisionKind::Rejected => "REJECTED",
            DecisionKind::Hold => "HOLD",
        }
    }
}

/// One executed order, refused candidate or deliberate non-action.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecisionReport {
    pub timestamp: DateTime<Utc>,
    pub symbol: String,
    pub action: DecisionKind,
    pub price: Option<f64>,
    pub quantity: Option<f64>,
    pub reason: String,
}

impl DecisionReport {
    /// One line: price, quantity and the reason, trimmed to fit the report.
    fn summary(&self) -> String {
        let mut line = match (self.quantity, self.price) {
            (Some(quantity), Some(price)) => format!("{quantity:.4} @ {price:.4} — "),
            (Some(quantity), None) => format!("{quantity:.4} units — "),
            (None, Some(price)) => format!("at {price:.4} — "),
            (None, None) => String::new(),
        };
        line.push_str(&clip(&self.reason, 110));
        line
    }
}

/// The full `/state` payload.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TradingStateReport {
    pub running: bool,
    pub mode: ExecutionMode,
    /// Which venue the daemon is trading against: `t212-demo`, `bitvavo-paper`,
    /// `paper-sim`. Absent when nothing is connected or this was a one-shot read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub venue: Option<String>,
    pub as_of: DateTime<Utc>,
    pub gpu_window_open: bool,
    pub eu_market_open: bool,
    pub mybook_healthy: bool,
    pub journal_healthy: bool,
    /// When the paper book last recorded anything: tells a stalled daemon apart
    /// from a daemon that had nothing to do.
    pub last_activity: Option<DateTime<Utc>>,
    pub account: AccountReport,
    pub positions_source: &'static str,
    pub positions: Vec<PositionReport>,
    pub recent_decisions: Vec<DecisionReport>,
    pub recent_errors: Vec<ReportError>,
}

/// Assemble the report. Infallible by design: `/state` and `/observe` answer
/// even when the broker is unreachable and MyBook is unplugged.
pub fn build(request: &ReportRequest) -> TradingStateReport {
    let mut errors = request.failures.clone();

    let policy = match request.policy_path.as_deref() {
        None => None,
        Some(path) => match CapitalPolicy::load(path) {
            Ok(policy) => Some(policy),
            Err(error) => {
                errors.push(ReportError::new(
                    "policy",
                    format!("{} unreadable: {error}", path.display()),
                    request.now,
                ));
                None
            }
        },
    };

    let book = request.paths.mybook();
    let health = book.check_health();
    if !health.available {
        if let Some(message) = &health.message {
            errors.push(ReportError::new(
                "mybook",
                format!("{}: {message}", health.root.display()),
                request.now,
            ));
        }
    }
    let benchmark_return_pct = if health.available {
        benchmark_return(&book, request.now, &mut errors)
    } else {
        None
    };

    // A journal that does not exist yet is an empty book, not a broken one.
    let journal_path = request.paths.journal_path();
    let journal = if journal_path.exists() {
        match Journal::open(&journal_path) {
            Ok(journal) => Some(journal),
            Err(error) => {
                errors.push(ReportError::new(
                    "journal",
                    format!("{} unreadable: {error}", journal_path.display()),
                    request.now,
                ));
                None
            }
        }
    } else {
        None
    };
    let journal_healthy = match journal.as_ref() {
        Some(journal) => journal.health().healthy,
        // Absent means nothing recorded yet; present but unopenable is broken.
        None => !journal_path.exists(),
    };

    let orders = journal
        .as_ref()
        .and_then(|journal| journal.load_orders().ok())
        .unwrap_or_default();
    let rejections = journal
        .as_ref()
        .and_then(|journal| journal.load_rejected_candidates(usize::MAX).ok())
        .unwrap_or_default();
    let observations = journal
        .as_ref()
        .and_then(|journal| journal.load_observations(OBSERVATION_SCAN).ok())
        .unwrap_or_default();
    let days = journal
        .as_ref()
        .and_then(|journal| journal.load_daily_log().ok())
        .unwrap_or_default();
    let fills = match (&request.fills, journal.as_ref()) {
        (Some(fills), _) => fills.clone(),
        (None, Some(journal)) => journal.load_fills().unwrap_or_default(),
        (None, None) => Vec::new(),
    };

    let last_activity = orders
        .iter()
        .filter(|entry| entry.mode == ExecutionMode::Paper)
        .map(|entry| entry.status.updated_at)
        .chain(
            rejections
                .iter()
                .filter(|entry| entry.candidate.mode == ExecutionMode::Paper)
                .map(|entry| entry.candidate.created_at),
        )
        .chain(
            observations
                .iter()
                .filter(|observation| observation.mode == ExecutionMode::Paper)
                .map(|observation| observation.observed_at),
        )
        .filter(|moment| *moment <= request.now)
        .max();

    let currency = request
        .account
        .as_ref()
        .map(|summary| summary.currency.clone())
        .or_else(|| {
            policy
                .as_ref()
                .and_then(|policy| policy.base_currency())
                .map(str::to_owned)
        });
    let (starting_capital, capital_basis) =
        starting_capital(policy.as_ref(), &days, request.now, &mut errors);
    let account = account_report(
        request.account.as_ref(),
        currency,
        starting_capital,
        capital_basis,
        benchmark_return_pct,
        &fills,
        request.now,
    );

    let mut decisions = decisions(&orders, &rejections, &observations);
    decisions.sort_by_key(|decision| std::cmp::Reverse(decision.timestamp));
    decisions.truncate(RECENT_DECISION_LIMIT);

    let positions = positions(
        &request.positions,
        &orders,
        &observations,
        request.now,
        &mut errors,
    );
    errors.sort_by_key(|error| std::cmp::Reverse(error.at));

    TradingStateReport {
        running: request.running,
        mode: ExecutionMode::Paper,
        venue: request.venue.map(str::to_string),
        as_of: request.now,
        gpu_window_open: is_gpu_window_open(request.now),
        eu_market_open: is_eu_market_hours(request.now),
        mybook_healthy: health.available,
        journal_healthy,
        last_activity,
        account,
        positions_source: request.positions_source,
        positions,
        recent_decisions: decisions,
        recent_errors: errors,
    }
}

fn account_report(
    summary: Option<&AccountSummary>,
    currency: Option<String>,
    starting_capital: Option<f64>,
    capital_basis: String,
    benchmark_return_pct: Option<f64>,
    fills: &[Fill],
    now: DateTime<Utc>,
) -> AccountReport {
    let (cash, equities, total) = match summary {
        Some(summary) => (
            finite(summary.cash),
            finite(summary.equities),
            finite(summary.total),
        ),
        None => (None, None, None),
    };
    let pnl_abs = match (total, starting_capital) {
        (Some(total), Some(starting)) => Some(total - starting),
        _ => None,
    };
    let pnl_pct = match (pnl_abs, starting_capital) {
        (Some(delta), Some(starting)) if starting.abs() > f64::EPSILON => {
            Some(delta / starting * 100.0)
        }
        _ => None,
    };
    let excess_return_pct = match (pnl_pct, benchmark_return_pct) {
        (Some(book), Some(benchmark)) => Some(book - benchmark),
        _ => None,
    };
    AccountReport {
        currency,
        starting_capital,
        capital_basis,
        cash,
        equities,
        total,
        pnl_abs,
        pnl_pct,
        benchmark_symbol: BENCHMARK_SYMBOL.to_string(),
        benchmark_return_pct,
        excess_return_pct,
        realised_pnl: (!fills.is_empty())
            .then(|| finite(pnl::realised_pnl(fills)))
            .flatten(),
        realised_pnl_today: (!fills.is_empty())
            .then(|| finite(pnl::realised_on(fills, copenhagen_day(now))))
            .flatten(),
    }
}

/// Starting capital comes from the policy when it declares one, otherwise from
/// the first day the logbook recorded. Neither present means the report says so
/// rather than guessing what the operator began with.
fn starting_capital(
    policy: Option<&CapitalPolicy>,
    days: &[DailyLogEntry],
    now: DateTime<Utc>,
    errors: &mut Vec<ReportError>,
) -> (Option<f64>, String) {
    match policy.and_then(|policy| policy.experimental_capital) {
        Some(capital) if capital.is_finite() && capital > 0.0 => {
            return (Some(capital), "policy.experimental_capital".to_string())
        }
        Some(_) => errors.push(ReportError::new(
            "policy",
            "experimental_capital is not a positive finite number; falling back to the logbook",
            now,
        )),
        None => {}
    }
    match days
        .iter()
        .filter(|entry| entry.mode == ExecutionMode::Paper)
        .min_by_key(|entry| entry.day)
    {
        Some(entry) => (
            Some(entry.starting_capital),
            format!("journal daily_logbook {}", entry.day.format("%Y-%m-%d")),
        ),
        None => (
            None,
            "unknown: no policy capital and no logged day".to_string(),
        ),
    }
}

fn benchmark_return(
    book: &MyBook,
    now: DateTime<Utc>,
    errors: &mut Vec<ReportError>,
) -> Option<f64> {
    let bars = match book.load_bars(BENCHMARK_SYMBOL) {
        Ok(bars) => bars,
        Err(error) => {
            errors.push(ReportError::new(
                "mybook",
                format!("benchmark bars unreadable: {error}"),
                now,
            ));
            return None;
        }
    };
    if bars.len() < 2 {
        return None;
    }
    let (Some(first), Some(last)) = (bars.first(), bars.last()) else {
        return None;
    };
    if !priced(first) || !priced(last) || first.symbol != last.symbol {
        return None;
    }
    if first.currency != last.currency {
        errors.push(ReportError::new(
            "mybook",
            format!(
                "benchmark archive mixes {} and {}, so no return is quoted",
                currency_label(first),
                currency_label(last)
            ),
            now,
        ));
        return None;
    }
    Some(buy_and_hold(&bars) * 100.0)
}

fn priced(bar: &Bar) -> bool {
    bar.close.is_finite() && bar.close > 0.0
}

fn currency_label(bar: &Bar) -> String {
    bar.currency
        .clone()
        .unwrap_or_else(|| "no currency".to_string())
}

fn decisions(
    orders: &[JournaledOrder],
    rejections: &[JournaledRejection],
    observations: &[MarketObservation],
) -> Vec<DecisionReport> {
    let sma_window = BnfStrategy::baseline().params().sma_window;
    let mut decisions = Vec::new();

    for entry in orders {
        if entry.mode != ExecutionMode::Paper {
            continue;
        }
        let status = &entry.status;
        let mut reason = entry.rationale.clone().unwrap_or_else(|| {
            format!(
                "no rationale recorded for {} {} @ {}",
                status.side.as_str(),
                status.requested_quantity,
                price_text(status.average_fill_price.or(status.limit_price))
            )
        });
        if status.state != OrderState::Filled {
            reason.push_str(&format!(
                "; state {} filled {:.4} of {:.4}",
                status.state, status.filled_quantity, status.requested_quantity
            ));
        }
        if let Some(message) = &status.status_message {
            reason.push_str(&format!("; broker said {message}"));
        }
        decisions.push(DecisionReport {
            timestamp: status.created_at,
            symbol: status.symbol.clone(),
            action: match status.side {
                Side::Buy => DecisionKind::Buy,
                Side::Sell => DecisionKind::Sell,
            },
            price: status
                .average_fill_price
                .or(status.limit_price)
                .and_then(finite),
            quantity: finite(if status.filled_quantity > 0.0 {
                status.filled_quantity
            } else {
                status.requested_quantity
            }),
            reason,
        });
    }

    for entry in rejections {
        let candidate = &entry.candidate;
        if candidate.mode != ExecutionMode::Paper {
            continue;
        }
        let reason = if entry.reasons.is_empty() {
            format!(
                "rejected without a stated reason; the candidate said {}",
                candidate.rationale
            )
        } else {
            format!(
                "rejected: {}",
                entry
                    .reasons
                    .iter()
                    .map(|reason| reason.to_string())
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        };
        decisions.push(DecisionReport {
            timestamp: candidate.created_at,
            symbol: candidate.symbol.clone(),
            action: DecisionKind::Rejected,
            price: finite(candidate.limit_price),
            quantity: finite(candidate.quantity),
            reason,
        });
    }

    // A HOLD is a statement about now, so only the newest sight of an instrument
    // counts, and only when nothing was ordered off that sight of it.
    let mut covered: Vec<String> = Vec::new();
    for observation in observations {
        if observation.mode != ExecutionMode::Paper
            || covered.contains(&observation.symbol)
            || decisions.iter().any(|decision| {
                decision.symbol == observation.symbol
                    && decision.timestamp >= observation.observed_at
            })
        {
            continue;
        }
        covered.push(observation.symbol.clone());
        decisions.push(DecisionReport {
            timestamp: observation.observed_at,
            symbol: observation.symbol.clone(),
            action: DecisionKind::Hold,
            price: finite(observation.last_price),
            quantity: None,
            reason: observation_text(observation, sma_window),
        });
    }

    decisions
}

fn observation_text(observation: &MarketObservation, sma_window: usize) -> String {
    match (observation.sma.and_then(finite), observation.divergence.and_then(finite)) {
        (Some(sma), Some(divergence)) => format!(
            "{sma_window}-day SMA {sma:.4}, last {:.4}, divergence {:+.2}% — no entry or exit threshold crossed; holding",
            observation.last_price,
            divergence * 100.0
        ),
        _ => format!(
            "waiting: no {sma_window}-day average yet, so no threshold to cross"
        ),
    }
}

fn price_text(price: Option<f64>) -> String {
    match price {
        Some(price) => format!("{price:.4}"),
        None => "market".to_string(),
    }
}

fn positions(
    positions: &[Position],
    orders: &[JournaledOrder],
    observations: &[MarketObservation],
    now: DateTime<Utc>,
    errors: &mut Vec<ReportError>,
) -> Vec<PositionReport> {
    let sma_window = BnfStrategy::baseline().params().sma_window;
    let mut reports = Vec::new();
    for position in positions {
        let numbers = [
            Some(position.quantity),
            Some(position.average_price),
            position.current_price,
            Some(position.market_value),
            Some(position.unrealised_pnl),
        ];
        if numbers.iter().flatten().any(|value| !value.is_finite()) {
            errors.push(ReportError::new(
                "journal",
                format!(
                    "position {} carries a non-finite number and is left out",
                    position.symbol
                ),
                now,
            ));
            continue;
        }
        reports.push(PositionReport {
            symbol: position.symbol.clone(),
            quantity: position.quantity,
            average_price: position.average_price,
            current_price: position.current_price.and_then(finite),
            market_value: position.market_value,
            unrealised_pnl: position.unrealised_pnl,
            currency: position.currency.clone(),
            entry_rationale: entry_rationale(&position.symbol, orders, observations, sma_window),
        });
    }
    reports
}

/// The newest reason this instrument was bought, falling back to the newest
/// observation for instruments journaled before rationales were recorded.
fn entry_rationale(
    symbol: &str,
    orders: &[JournaledOrder],
    observations: &[MarketObservation],
    sma_window: usize,
) -> Option<String> {
    let bought = orders
        .iter()
        .filter(|order| order.mode == ExecutionMode::Paper)
        .filter(|order| order.status.side == Side::Buy)
        .filter(|order| order.status.symbol.eq_ignore_ascii_case(symbol))
        .filter(|order| order.rationale.is_some())
        .max_by_key(|order| order.status.created_at);
    if let Some(order) = bought {
        return order.rationale.clone();
    }
    observations
        .iter()
        .filter(|observation| observation.mode == ExecutionMode::Paper)
        .filter(|observation| observation.symbol.eq_ignore_ascii_case(symbol))
        .max_by_key(|observation| observation.observed_at)
        .map(|observation| match (observation.sma.and_then(finite), observation.divergence.and_then(finite)) {
            (Some(sma), Some(divergence)) => format!(
                "no entry rationale recorded; last seen with {sma_window}-day SMA {sma:.4} against {:.4}, divergence {:+.2}%",
                observation.last_price,
                divergence * 100.0
            ),
            _ => "no entry rationale recorded, and no moving average was available when last observed".to_string(),
        })
}

/// The report's only gate on a number: no NaN, no infinity, no negative zero.
///
/// An empty sum comes back as `-0.0`, which prints as a loss of nothing and
/// reads like a real figure, so zero is normalised here rather than at each
/// call site.
fn finite(value: f64) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    if value == 0.0 {
        return Some(0.0);
    }
    Some(value)
}

/// Plain English for Lucina to read out: at most `OBSERVE_LINE_LIMIT` lines,
/// exact figures, and the reason behind every position and decision shown.
pub fn observe_text(report: &TradingStateReport) -> String {
    let unit = report.account.currency.as_deref().unwrap_or("base");
    let mut lines = Vec::new();

    let venue = match &report.venue {
        Some(venue) => format!(" · venue {venue}"),
        None => String::new(),
    };
    lines.push(format!(
        "LucinaTrading {}{} — {} ({} Copenhagen)",
        if report.running {
            "PAPER RUNNING"
        } else {
            "PAPER idle"
        },
        venue,
        report.as_of.format("%Y-%m-%d %H:%M UTC"),
        report.as_of.with_timezone(&copenhagen()).format("%H:%M"),
    ));
    lines.push(format!(
        "windows      gpu {} · eu market {} · mybook {} · journal {}",
        on_off(report.gpu_window_open),
        on_off(report.eu_market_open),
        state(report.mybook_healthy),
        state(report.journal_healthy),
    ));
    lines.push(
        match (report.account.starting_capital, report.account.total) {
            (Some(starting), Some(total)) => format!(
                "account      started {:.2} {unit} ({}) -> now {:.2} {unit}",
                starting, report.account.capital_basis, total
            ),
            (Some(starting), None) => format!(
                "account      started {:.2} {unit} ({}) -> no account read",
                starting, report.account.capital_basis
            ),
            (None, Some(total)) => format!(
                "account      now {:.2} {unit}; start unknown ({})",
                total, report.account.capital_basis
            ),
            (None, None) => format!("account      unreadable — {}", report.account.capital_basis),
        },
    );
    lines.push(match report.account.cash_and_equities() {
        Some((cash, equities)) => {
            format!(
                "holdings     cash {:.2} + equities {:.2} {unit}",
                cash, equities
            )
        }
        None => "holdings     no account read this cycle".to_string(),
    });
    lines.push(match (report.account.pnl_abs, report.account.pnl_pct) {
        (Some(delta), Some(pct)) => format!("since start  {:+.2} {unit} ({:+.2}%)", delta, pct),
        _ => "since start  unknown — no starting capital or no account read".to_string(),
    });
    lines.push(match report.account.benchmark_return_pct {
        Some(benchmark) => match report.account.excess_return_pct {
            Some(excess) => format!(
                "benchmark    {} {:+.2}% buy-and-hold → excess {:+.2} pts",
                report.account.benchmark_symbol, benchmark, excess
            ),
            None => format!(
                "benchmark    {} {:+.2}% buy-and-hold → book return unknown, no comparison",
                report.account.benchmark_symbol, benchmark
            ),
        },
        None => format!(
            "benchmark    {} unpriced — ingest bars with `lucina-trading ingest-eu`",
            report.account.benchmark_symbol
        ),
    });
    lines.push(
        match (
            report.account.realised_pnl,
            report.account.realised_pnl_today,
        ) {
            (Some(total), Some(today)) => format!(
            "realised     {:+.2} {unit} closed so far, {:+.2} {unit} today (from journaled fills)",
            total, today
        ),
            _ => "realised     nothing closed yet".to_string(),
        },
    );

    if report.positions.is_empty() {
        lines.push("positions    flat".to_string());
    } else {
        lines.push(format!("positions    {}", report.positions.len()));
        for position in report.positions.iter().take(POSITION_LINES) {
            lines.push(format!(
                "  {} {:.4} @ {:.4} {} -> {} (value {:.2} {unit}, pnl {:+.2})",
                position.symbol,
                position.quantity,
                position.average_price,
                position.currency,
                match position.current_price {
                    Some(price) => format!("{price:.4}"),
                    None => "unpriced".to_string(),
                },
                position.market_value,
                position.unrealised_pnl,
            ));
            lines.push(format!(
                "    entry      {}",
                clip(
                    position
                        .entry_rationale
                        .as_deref()
                        .unwrap_or("no entry rationale journaled"),
                    100
                )
            ));
        }
        if report.positions.len() > POSITION_LINES {
            lines.push(format!(
                "             + {} more",
                report.positions.len() - POSITION_LINES
            ));
        }
    }

    lines.push(format!(
        "decisions    last {}",
        report.recent_decisions.len()
    ));
    for decision in report.recent_decisions.iter().take(DECISION_LINES) {
        lines.push(format!(
            "  {} {:>8} {:<10} {}",
            decision.timestamp.format("%m-%d %H:%M"),
            decision.action.as_str(),
            decision.symbol,
            decision.summary()
        ));
    }
    if report.recent_decisions.len() > DECISION_LINES {
        lines.push(format!(
            "             + {} more on /explain",
            report.recent_decisions.len() - DECISION_LINES
        ));
    }

    if report.recent_errors.is_empty() {
        lines.push("errors       none".to_string());
    } else {
        lines.push(format!("errors       {}", report.recent_errors.len()));
        for error in report.recent_errors.iter().take(ERROR_LINES) {
            lines.push(format!(
                "  {} {:<7} {}",
                error.at.format("%m-%d %H:%M"),
                error.source,
                clip(&error.detail, 100)
            ));
        }
        if report.recent_errors.len() > ERROR_LINES {
            lines.push(format!(
                "             + {} more",
                report.recent_errors.len() - ERROR_LINES
            ));
        }
    }

    debug_assert!(lines.len() <= OBSERVE_LINE_LIMIT, "{} lines", lines.len());
    lines.join("\n")
}

/// Lines the text spends on each section before pointing at `/state`. Chosen so
/// the fullest possible report stays inside `OBSERVE_LINE_LIMIT`: 7 framing
/// lines, 10 position, 12 decision and 5 error lines.
const POSITION_LINES: usize = 4;
const DECISION_LINES: usize = 10;
const ERROR_LINES: usize = 3;

fn on_off(open: bool) -> &'static str {
    if open {
        "open"
    } else {
        "closed"
    }
}

fn state(healthy: bool) -> &'static str {
    if healthy {
        "healthy"
    } else {
        "UNAVAILABLE"
    }
}

fn clip(text: &str, limit: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= limit {
        return text.to_string();
    }
    let mut kept: String = chars[..limit].iter().collect();
    kept.push('…');
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{NaiveDate, TimeZone};
    use lucina_trading_core::{
        OrderStatus, OrderType, RejectionCode, RejectionReason, TimeValidity, TradeCandidate,
    };
    use std::path::Path;

    fn at(hour: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 7, hour, 0, 0).unwrap()
    }

    fn prepared(dir: &Path) -> Paths {
        std::fs::create_dir_all(dir.join("mybook")).unwrap();
        Paths {
            mybook: Some(dir.join("mybook")),
            journal: Some(dir.join("lucina.db")),
        }
    }

    fn summary(cash: f64, equities: f64) -> AccountSummary {
        AccountSummary {
            currency: "EUR".to_string(),
            cash,
            equities,
            total: cash + equities,
            available_cash_to_trade: cash,
            margin_exposure: 0.0,
        }
    }

    fn held(symbol: &str, quantity: f64, average_price: f64, current: f64) -> Position {
        Position {
            symbol: symbol.to_string(),
            quantity,
            average_price,
            current_price: Some(current),
            market_value: quantity * current,
            unrealised_pnl: quantity * (current - average_price),
            currency: "EUR".to_string(),
        }
    }

    fn order(
        symbol: &str,
        side: Side,
        state_value: OrderState,
        created: DateTime<Utc>,
    ) -> OrderStatus {
        OrderStatus {
            order_id: format!("o-{symbol}-{}", created.timestamp()),
            client_order_id: Some("cid".to_string()),
            symbol: symbol.to_string(),
            side,
            order_type: OrderType::Limit,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            requested_quantity: 2.0,
            filled_quantity: if state_value == OrderState::Filled {
                2.0
            } else {
                0.0
            },
            limit_price: Some(112.4),
            stop_price: None,
            average_fill_price: (state_value == OrderState::Filled).then_some(112.4),
            state: state_value,
            status_message: None,
            created_at: created,
            updated_at: created,
        }
    }

    fn candidate(symbol: &str, created: DateTime<Utc>) -> TradeCandidate {
        TradeCandidate {
            candidate_id: format!("c-{symbol}"),
            symbol: symbol.to_string(),
            side: Side::Buy,
            quantity: 1.0,
            limit_price: 180.0,
            expected_notional: 180.0,
            currency: "EUR".to_string(),
            sma: 190.0,
            divergence: -0.05,
            rationale: "dip detected".to_string(),
            created_at: created,
            mode: ExecutionMode::Paper,
        }
    }

    fn observation(
        symbol: &str,
        hour: u32,
        sma: Option<f64>,
        divergence: Option<f64>,
    ) -> MarketObservation {
        MarketObservation {
            symbol: symbol.to_string(),
            observed_at: at(hour),
            last_price: 112.0,
            bid: None,
            ask: None,
            spread_bps: Some(12.0),
            daily_volume: 100_000.0,
            sma,
            divergence,
            mode: ExecutionMode::Paper,
        }
    }

    fn policy_file(dir: &Path, capital: &str) -> PathBuf {
        let path = dir.join("policy.toml");
        std::fs::write(
            &path,
            format!("base_currency = \"EUR\"\nexperimental_capital = {capital}\n"),
        )
        .unwrap();
        path
    }

    fn request(dir: &Path) -> ReportRequest {
        ReportRequest {
            fills: Some(Vec::new()),
            ..ReportRequest::idle(at(10), prepared(dir))
        }
    }

    #[test]
    fn an_empty_room_reports_without_failing() {
        let temp = tempfile::tempdir().unwrap();
        let report = build(&request(temp.path()));
        assert_eq!(report.mode, ExecutionMode::Paper);
        assert!(!report.running);
        // An empty but mounted archive and no journal file are both healthy.
        assert!(report.mybook_healthy);
        assert!(report.journal_healthy);
        assert_eq!(report.positions_source, "none");
        assert!(report.recent_decisions.is_empty());
        assert!(report.recent_errors.is_empty());
        assert_eq!(report.last_activity, None);
        assert_eq!(report.positions, Vec::new());
        // Nothing is invented: no capital, no account, no benchmark.
        assert_eq!(report.account.starting_capital, None);
        assert_eq!(report.account.total, None);
        assert_eq!(report.account.pnl_abs, None);
        assert_eq!(report.account.pnl_pct, None);
        assert_eq!(report.account.benchmark_return_pct, None);
        assert_eq!(report.account.excess_return_pct, None);
        assert_eq!(report.account.realised_pnl, None);
        assert_eq!(
            report.account.capital_basis,
            "unknown: no policy capital and no logged day"
        );
    }

    #[test]
    fn a_disconnected_archive_is_reported_not_panicked_on() {
        let temp = tempfile::tempdir().unwrap();
        // The root the operator named is a file, so the archive is dark.
        std::fs::write(temp.path().join("mybook"), "not a directory").unwrap();
        let request = ReportRequest {
            fills: Some(Vec::new()),
            ..ReportRequest::idle(
                at(10),
                Paths {
                    mybook: Some(temp.path().join("mybook")),
                    journal: Some(temp.path().join("lucina.db")),
                },
            )
        };
        let report = build(&request);
        assert!(!report.mybook_healthy);
        assert_eq!(report.account.benchmark_return_pct, None);
        assert!(report
            .recent_errors
            .iter()
            .any(|error| error.source == "mybook" && error.detail.contains("not a directory")));
    }

    #[test]
    fn profit_is_measured_against_the_policy_capital() {
        let temp = tempfile::tempdir().unwrap();
        let mut request = request(temp.path());
        request.policy_path = Some(policy_file(temp.path(), "1000.0"));
        request.running = true;
        request.account = Some(summary(800.0, 300.0));
        let report = build(&request);
        assert_eq!(report.account.starting_capital, Some(1000.0));
        assert_eq!(report.account.capital_basis, "policy.experimental_capital");
        assert_eq!(report.account.total, Some(1100.0));
        assert_eq!(report.account.pnl_abs, Some(100.0));
        assert_eq!(report.account.pnl_pct, Some(10.0));
        assert_eq!(report.account.currency.as_deref(), Some("EUR"));
        assert!(report.running);
    }

    #[test]
    fn a_broken_policy_degrades_to_the_logbook() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("policy.toml");
        std::fs::write(&path, "base_currency = 42\n").unwrap();
        let mut request = request(temp.path());
        request.policy_path = Some(path);
        let report = build(&request);
        assert_eq!(report.account.starting_capital, None);
        assert!(report
            .recent_errors
            .iter()
            .any(|error| error.source == "policy"));
    }

    #[test]
    fn without_a_policy_the_first_logged_day_is_the_baseline() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_daily_log(
                &DailyLogEntry {
                    day: NaiveDate::from_ymd_opt(2026, 11, 2).unwrap(),
                    mode: ExecutionMode::Paper,
                    starting_capital: 500.0,
                    ending_capital: 480.0,
                    realised_pnl: -20.0,
                    unrealised_pnl: 0.0,
                    commission_total: 0.0,
                    fx_fee_total: 0.0,
                    orders_submitted: 1,
                    orders_filled: 1,
                    candidates_rejected: 0,
                    gpu_window_open_at_log: true,
                    notes: String::new(),
                },
                at(9),
            )
            .unwrap();
        drop(journal);

        let mut request = request(temp.path());
        request.account = Some(summary(440.0, 20.0));
        let report = build(&request);
        assert_eq!(report.account.starting_capital, Some(500.0));
        assert_eq!(
            report.account.capital_basis,
            "journal daily_logbook 2026-11-02"
        );
        assert_eq!(report.account.pnl_abs, Some(-40.0));
        assert_eq!(report.account.pnl_pct, Some(-8.0));
    }

    #[test]
    fn a_lost_account_read_leaves_the_numbers_blank() {
        let temp = tempfile::tempdir().unwrap();
        let mut request = request(temp.path());
        request.policy_path = Some(policy_file(temp.path(), "1000.0"));
        request
            .failures
            .push(ReportError::new("broker", "429 Too Many Requests", at(10)));
        let report = build(&request);
        assert_eq!(report.account.total, None);
        assert_eq!(report.account.pnl_abs, None);
        assert_eq!(report.account.starting_capital, Some(1000.0));
        assert_eq!(report.recent_errors.len(), 1);
        assert_eq!(report.recent_errors[0].source, "broker");

        let text = observe_text(&report);
        assert!(
            text.contains("holdings     no account read this cycle"),
            "{text}"
        );
        assert!(text.contains("since start  unknown"), "{text}");
        assert!(text.contains("429 Too Many Requests"), "{text}");
    }

    #[test]
    fn orders_rejections_and_holds_are_reported_with_their_reasons() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &order("VWCEd_EQ", Side::Buy, OrderState::Filled, at(9)),
                Some("25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR"),
            )
            .unwrap();
        journal
            .record_rejected_candidate(
                &candidate("SAPd_EQ", at(9)),
                &[RejectionReason::new(
                    RejectionCode::SpreadAboveMaximum,
                    "spread 31.2 bps > 25.0 bps max",
                )],
            )
            .unwrap();
        journal
            .record_observation(&observation("ASMLa_EQ", 9, Some(720.0), Some(-0.0278)))
            .unwrap();
        drop(journal);

        let mut request = request(temp.path());
        request.positions = vec![held("VWCEd_EQ", 2.0, 112.4, 113.0)];
        request.positions_source = "journal";
        let report = build(&request);

        let kinds: Vec<&str> = report
            .recent_decisions
            .iter()
            .map(|decision| decision.action.as_str())
            .collect();
        assert_eq!(kinds.len(), 3, "{report:?}");
        assert_eq!(kinds.iter().filter(|kind| **kind == "HOLD").count(), 1);

        let buy = report
            .recent_decisions
            .iter()
            .find(|decision| decision.action == DecisionKind::Buy)
            .unwrap();
        assert_eq!(buy.price, Some(112.4));
        assert_eq!(buy.quantity, Some(2.0));
        assert!(
            buy.reason
                .starts_with("25-day SMA divergence -8.42% <= -8.00% threshold"),
            "{}",
            buy.reason
        );
        assert!(!buy.reason.contains("state "), "a fill needs no suffix");

        let rejected = report
            .recent_decisions
            .iter()
            .find(|decision| decision.action == DecisionKind::Rejected)
            .unwrap();
        assert!(
            rejected
                .reason
                .contains("spread_above_maximum: spread 31.2 bps > 25.0 bps max"),
            "{}",
            rejected.reason
        );

        let hold = report
            .recent_decisions
            .iter()
            .find(|decision| decision.action == DecisionKind::Hold)
            .unwrap();
        assert_eq!(hold.symbol, "ASMLa_EQ");
        assert_eq!(hold.quantity, None);
        assert!(
            hold.reason.contains("25-day SMA 720.0000"),
            "{}",
            hold.reason
        );
        assert!(hold.reason.contains("-2.78%"), "{}", hold.reason);

        assert_eq!(report.positions.len(), 1);
        assert_eq!(
            report.positions[0].entry_rationale.as_deref(),
            Some("25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR")
        );
        assert!((report.positions[0].unrealised_pnl - 1.2).abs() < 1e-9);
        assert_eq!(report.last_activity, Some(at(9)));
    }

    #[test]
    fn a_newer_order_suppresses_the_hold_for_the_same_instrument() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_observation(&observation("VWCEd_EQ", 8, Some(120.0), Some(-0.0667)))
            .unwrap();
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &order("VWCEd_EQ", Side::Buy, OrderState::Filled, at(9)),
                Some("dip bought"),
            )
            .unwrap();
        drop(journal);

        let report = build(&request(temp.path()));
        assert_eq!(
            report.recent_decisions.len(),
            1,
            "{:?}",
            report.recent_decisions
        );
        assert_eq!(report.recent_decisions[0].action, DecisionKind::Buy);
    }

    #[test]
    fn an_observation_without_a_moving_average_says_so() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_observation(&observation("VWCEd_EQ", 8, None, None))
            .unwrap();
        drop(journal);

        let report = build(&request(temp.path()));
        assert_eq!(report.recent_decisions.len(), 1);
        assert_eq!(report.recent_decisions[0].action, DecisionKind::Hold);
        assert!(
            report.recent_decisions[0]
                .reason
                .contains("no 25-day average yet"),
            "{}",
            report.recent_decisions[0].reason
        );
    }

    #[test]
    fn backtest_rows_never_appear_in_the_paper_report() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_order(
                ExecutionMode::Backtest,
                &order("VWCEd_EQ", Side::Sell, OrderState::Filled, at(9)),
            )
            .unwrap();
        drop(journal);

        let report = build(&request(temp.path()));
        assert!(report.recent_decisions.is_empty());
        assert_eq!(report.last_activity, None);
    }

    #[test]
    fn a_legacy_order_without_a_rationale_says_it_is_missing() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        let mut status = order("VWCEd_EQ", Side::Sell, OrderState::PartiallyFilled, at(9));
        status.status_message = Some("partially executed".to_string());
        journal.record_order(ExecutionMode::Paper, &status).unwrap();
        drop(journal);

        let report = build(&request(temp.path()));
        let decision = &report.recent_decisions[0];
        assert_eq!(decision.action, DecisionKind::Sell);
        assert!(
            decision
                .reason
                .starts_with("no rationale recorded for sell"),
            "{}",
            decision.reason
        );
        assert!(
            decision.reason.contains("state partially_filled"),
            "{}",
            decision.reason
        );
        assert!(
            decision.reason.contains("partially executed"),
            "{}",
            decision.reason
        );
    }

    #[test]
    fn the_benchmark_is_the_archived_world_etf_return() {
        let temp = tempfile::tempdir().unwrap();
        let book = MyBook::new(temp.path().join("mybook"));
        book.upsert_bars(
            "VWCEd_EQ",
            &[bar_at("VWCEd_EQ", 1, 100.0), bar_at("VWCEd_EQ", 2, 103.1)],
        )
        .unwrap();
        drop(book);

        let mut request = request(temp.path());
        request.policy_path = Some(policy_file(temp.path(), "1000.0"));
        request.account = Some(summary(800.0, 300.0));
        let report = build(&request);
        assert!((report.account.benchmark_return_pct.unwrap() - 3.1).abs() < 1e-9);
        let excess = report.account.excess_return_pct.unwrap();
        assert!((excess - 6.9).abs() < 1e-9, "{excess}");
    }

    #[test]
    fn a_single_benchmark_bar_quotes_no_return() {
        let temp = tempfile::tempdir().unwrap();
        let book = MyBook::new(temp.path().join("mybook"));
        book.upsert_bars("VWCEd_EQ", &[bar_at("VWCEd_EQ", 1, 100.0)])
            .unwrap();
        drop(book);

        let report = build(&request(temp.path()));
        assert_eq!(report.account.benchmark_return_pct, None);
        assert!(report.recent_errors.is_empty());
    }

    #[test]
    fn realised_pnl_comes_from_the_fills_not_from_a_stored_number() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        for (index, (side, price)) in [(Side::Buy, 100.0), (Side::Sell, 90.0)].iter().enumerate() {
            journal
                .record_fill(
                    ExecutionMode::Paper,
                    &Fill {
                        fill_id: format!("f-{index}"),
                        order_id: "o-1".to_string(),
                        symbol: "VWCEd_EQ".to_string(),
                        side: *side,
                        quantity: 1.0,
                        price: *price,
                        commission: 0.0,
                        fx_fee: 0.0,
                        currency: "EUR".to_string(),
                        timestamp: at(9),
                    },
                )
                .unwrap();
        }
        drop(journal);

        let mut request = request(temp.path());
        request.fills = None;
        request.policy_path = Some(policy_file(temp.path(), "1000.0"));
        request.account = Some(summary(890.0, 0.0));
        let report = build(&request);
        assert_eq!(report.account.realised_pnl, Some(-10.0));
        assert_eq!(report.account.realised_pnl_today, Some(-10.0));
        assert_eq!(report.account.pnl_abs, Some(-110.0));
    }

    #[test]
    fn observe_text_stays_inside_the_line_budget() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        for index in 0..40 {
            journal
                .record_rejected_candidate(
                    &candidate(&format!("SAP{index}_EQ"), at(9)),
                    &[RejectionReason::new(
                        RejectionCode::LiquidityBelowMinimum,
                        "volume 12 < 50000 required",
                    )],
                )
                .unwrap();
        }
        drop(journal);

        let mut request = request(temp.path());
        request.policy_path = Some(policy_file(temp.path(), "1000.0"));
        request.account = Some(summary(800.0, 300.0));
        request.positions = (0..9)
            .map(|index| held(&format!("SYM{index}"), 2.0, 100.0, 101.5))
            .collect();
        request.positions_source = "broker";
        request
            .failures
            .push(ReportError::new("venue", "rate limited", at(10)));
        let report = build(&request);

        let text = observe_text(&report);
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines.len() <= OBSERVE_LINE_LIMIT,
            "{} lines:\n{text}",
            lines.len()
        );
        assert!(text.contains("started 1000.00 EUR"), "{text}");
        assert!(
            text.contains("since start  +100.00 EUR (+10.00%)"),
            "{text}"
        );
        // Four of nine positions, each with its entry reason, then a pointer.
        assert!(text.contains("positions    9"), "{text}");
        assert_eq!(
            text.matches("no entry rationale journaled").count(),
            POSITION_LINES
        );
        assert!(
            text.contains(&format!("+ {} more", 9 - POSITION_LINES)),
            "{text}"
        );
        assert!(text.contains("decisions    last 15"), "{text}");
        assert_eq!(text.matches("REJECTED").count(), DECISION_LINES);
        assert!(
            text.contains(&format!("+ {} more on /explain", 15 - DECISION_LINES)),
            "{text}"
        );
        assert!(text.contains("errors       1"), "{text}");
    }

    #[test]
    fn observe_text_is_crisp_when_there_is_nothing_to_say() {
        let temp = tempfile::tempdir().unwrap();
        let report = build(&request(temp.path()));
        let text = observe_text(&report);
        assert!(text.lines().count() <= OBSERVE_LINE_LIMIT, "{text}");
        assert!(text.contains("LucinaTrading PAPER idle"), "{text}");
        assert!(text.contains("account      unreadable"), "{text}");
        assert!(text.contains("positions    flat"), "{text}");
        assert!(text.contains("decisions    last 0"), "{text}");
        assert!(text.contains("errors       none"), "{text}");
        assert!(text.contains("unpriced — ingest bars"), "{text}");
        // Nothing closed, so the realised line must not print a number.
        assert!(text.contains("realised     nothing closed yet"), "{text}");
    }

    #[test]
    fn a_held_instrument_is_justified_in_the_text() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_order_with_rationale(
                ExecutionMode::Paper,
                &order("VWCEd_EQ", Side::Buy, OrderState::Filled, at(9)),
                Some("25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR"),
            )
            .unwrap();
        drop(journal);

        let mut request = request(temp.path());
        request.account = Some(summary(800.0, 226.0));
        request.positions = vec![held("VWCEd_EQ", 2.0, 112.4, 113.0)];
        request.positions_source = "broker";
        let text = observe_text(&build(&request));
        assert!(
            text.contains("entry      25-day SMA divergence -8.42%"),
            "{text}"
        );
        assert!(text.contains("pnl +1.20"), "{text}");
    }

    #[test]
    fn non_finite_numbers_are_dropped_rather_than_printed() {
        let temp = tempfile::tempdir().unwrap();
        let mut request = request(temp.path());
        request.account = Some(summary(f64::NAN, 300.0));
        request.positions = vec![held("VWCEd_EQ", 2.0, 100.0, f64::INFINITY)];
        let report = build(&request);
        assert_eq!(report.account.cash, None);
        // The broker's own total was cash + equities, so it is unusable too.
        assert_eq!(report.account.total, None);
        assert_eq!(report.account.equities, Some(300.0));
        assert!(report.positions.is_empty(), "{:?}", report.positions);
        assert!(report
            .recent_errors
            .iter()
            .any(|error| error.detail.contains("non-finite")));
    }

    #[test]
    fn the_fullest_report_still_fits_the_budget() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        for index in 0..30 {
            journal
                .record_order_with_rationale(
                    ExecutionMode::Paper,
                    &order(
                        &format!("SYM{index}_EQ"),
                        Side::Buy,
                        OrderState::Pending,
                        at(9),
                    ),
                    Some(&"x".repeat(600)),
                )
                .unwrap();
        }
        for index in 0..20 {
            journal
                .record_observation(&observation(
                    &format!("OBS{index}_EQ"),
                    9,
                    Some(1.0),
                    Some(0.1),
                ))
                .unwrap();
        }
        drop(journal);

        let mut request = request(temp.path());
        request.policy_path = Some(policy_file(temp.path(), "1000.0"));
        request.account = Some(summary(800.0, 300.0));
        request.positions = (0..12)
            .map(|index| held(&format!("SYM{index}_EQ"), 2.0, 100.0, 101.5))
            .collect();
        request.positions_source = "broker";
        request.failures = (0..9)
            .map(|index| ReportError::new("broker", format!("rate limited #{index}"), at(10)))
            .collect();
        let report = build(&request);
        let text = observe_text(&report);
        assert!(
            text.lines().count() <= OBSERVE_LINE_LIMIT,
            "{} lines:\n{text}",
            text.lines().count()
        );
        assert!(text.contains("errors       9"), "{text}");
        assert!(text.contains("+ 6 more"), "{text}");
    }

    #[test]
    fn a_position_without_an_entry_rationale_says_so() {
        let temp = tempfile::tempdir().unwrap();
        let mut request = request(temp.path());
        request.positions = vec![held("NOVOb_EQ", 1.0, 300.0, 305.0)];
        let report = build(&request);
        assert_eq!(report.positions[0].entry_rationale, None);
        assert_eq!(report.positions[0].current_price, Some(305.0));
        let text = observe_text(&report);
        assert!(text.contains("no entry rationale journaled"), "{text}");
    }

    #[test]
    fn a_position_the_journal_only_ever_observed_falls_back_to_the_sight() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Journal::open(temp.path().join("lucina.db")).unwrap();
        journal
            .record_observation(&observation("SAPd_EQ", 8, Some(190.0), Some(-0.05)))
            .unwrap();
        drop(journal);

        let mut request = request(temp.path());
        request.positions = vec![held("SAPd_EQ", 1.0, 180.0, 181.0)];
        let report = build(&request);
        let rationale = report.positions[0].entry_rationale.clone().unwrap();
        assert!(
            rationale.starts_with("no entry rationale recorded;"),
            "{rationale}"
        );
        assert!(rationale.contains("25-day SMA 190.0000"), "{rationale}");
        assert!(rationale.contains("-5.00%"), "{rationale}");
    }

    fn bar_at(symbol: &str, hour: u32, close: f64) -> Bar {
        Bar {
            symbol: symbol.to_string(),
            timestamp: at(hour),
            open: close,
            high: close,
            low: close,
            close,
            volume: 1000.0,
            currency: Some("EUR".to_string()),
        }
    }
}
