//! The rules an operator can select, and the thin tester that judges each one.
//!
//! A rule here is a pure function from a bar prefix to a *stance* on every bar: enter,
//! hold, or stay out. Nothing in this module places an order, sizes a live position or
//! talks to a venue. It exists so the meter can ask every rule it holds what they think
//! of a market, and so `lucina-trading strategies` can show what each one would have done
//! with the archived bars, priced with the operator's own friction.
//!
//! Stances are per-bar and look only backwards, so the same prefix always yields the
//! same answer; the tests assert that directly rather than trusting the code shape.
//! The stateful rules carry their position forward bar by bar, which is how they are
//! actually traded: a rule that is long says hold, not re-enter.
//!
//! The tester is deliberately simpler than [`crate::backtest`], which is the audited
//! engine the pipeline journals and is left untouched. This one models a single long
//! position: a stance formed at bar `t`'s close is filled at bar `t + 1`'s open, with
//! slippage moving the fill against the trade and a venue fee charged on both sides. A
//! rule that sizes its entry commits the fraction it asked for and no more; short and
//! levered books are out of scope by design.

use lucina_trading_core::Bar;
use serde::Serialize;

use crate::backtest::edge::{check_returns, EdgeConfig, EdgeReport};
use crate::backtest::{max_drawdown, periods_per_year_of, sharpe_ratio_annualised};
use crate::bnf::{Action, BnfProfile, BnfStrategy, Holding};
use crate::indicators::{closes, donchian, ema, macd, rsi, sma};
use crate::quant::{
    AzizVwapBreakout, BouchaudOrderFlow, CarteaOfiImpulse, CarverNoTradeBand, CarverVolTrend,
    ChanOuReversion, ChanShortHalflife, ElderTripleScreen, GrinoldIcAlpha, HasbrouckVrRegime,
    IlmanenRegime, IntradayConvexBreakout, IntradayVolExpansion, LopezCusumBarrier,
    OharaInventorySweep, TalebConvexTail, ThorpKellyMomentum, TsayGarchVol,
};

/// Fast average of the trend-following cross.
pub const SMA_CROSS_FAST: usize = 50;
/// Slow average of the trend-following cross: the line the regime vote uses too.
pub const SMA_CROSS_SLOW: usize = 200;
/// Connors' short RSI length.
pub const CONNORS_RSI_PERIOD: usize = 2;
/// Below this the two-bar RSI has sold out enough to be worth buying.
pub const CONNORS_RSI_ENTRY: f64 = 10.0;
/// Connors buys only above this many-bar average, so a dip is a dip and not a collapse.
pub const CONNORS_TREND_WINDOW: usize = 200;
/// Connors takes the profit once the close is back above this short average.
pub const CONNORS_EXIT_WINDOW: usize = 5;
/// Trend filter of the MACD rule.
pub const MACD_TREND_WINDOW: usize = 200;

/// What a rule wants done with the book, read at a bar's close.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Signal {
    /// Be long: open a position, or keep the one held.
    Enter,
    /// No opinion yet — usually not enough history. Changes nothing.
    Hold,
    /// Be flat: release the position, or keep standing aside.
    Exit,
}

impl Signal {
    /// The consensus vote this stance carries in the meter: +1 wanting the trade,
    /// -1 refusing it, 0 sitting on an already-open position.
    pub fn vote(self) -> f64 {
        match self {
            Signal::Enter => 1.0,
            Signal::Hold => 0.0,
            Signal::Exit => -1.0,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Signal::Enter => "enter",
            Signal::Hold => "hold",
            Signal::Exit => "stay out",
        }
    }
}

impl std::fmt::Display for Signal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A rule the operator can select by id.
///
/// Implementations are stateless: everything a rule needs, including the position it
/// believes it holds, is replayed from the bars it is given, so two calls with the same
/// prefix return the same stances.
pub trait Strategy {
    /// Stable id used on the command line, e.g. `sma-cross`.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    /// What the rule does, in one sentence the operator can read.
    fn description(&self) -> &'static str;
    /// Its parameters, for the json output.
    fn params(&self) -> serde_json::Value;
    /// One stance per bar, computed from that bar's prefix only.
    fn signals(&self, bars: &[Bar]) -> Vec<Signal>;
    /// The stance on the most recent bar, which is what the meter quotes.
    fn signal(&self, bars: &[Bar]) -> Signal {
        self.signals(bars).last().copied().unwrap_or(Signal::Hold)
    }
    /// Optional per-bar target capital fraction in `[0.0, 1.0]` used when entering a
    /// position (e.g. volatility targeting, fractional Kelly, or 2% risk budgeting).
    /// `None` means full-capital entry (`1.0`), preserving existing rule behavior.
    /// Must be strictly causal (`bars[..=index]` only).
    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let _ = bars;
        None
    }
}

/// BNF's published baseline, replayed bar by bar so the registry sees its position.
///
/// The rule itself is [`BnfStrategy`] and is not modified: the replay only tracks which
/// side of the trade the baseline believes it is on, filling its pending action at the
/// next bar's open, so a `Hold` here means the same thing it means on the desk.
pub struct BnfRules {
    profile: BnfProfile,
    strategy: BnfStrategy,
}

impl BnfRules {
    /// The wrapper over one BNF profile.
    pub fn new(profile: BnfProfile) -> Self {
        Self {
            profile,
            strategy: BnfStrategy::for_profile(profile),
        }
    }

    /// The profile this rule trades.
    pub fn profile(&self) -> BnfProfile {
        self.profile
    }

    /// The wrapped baseline, for callers that want its parameters.
    pub fn strategy(&self) -> &BnfStrategy {
        &self.strategy
    }
}

impl Strategy for BnfRules {
    fn id(&self) -> &'static str {
        match self.profile {
            BnfProfile::Baseline => "bnf-baseline",
            BnfProfile::Crypto => "bnf-crypto",
        }
    }

    fn name(&self) -> &'static str {
        match self.profile {
            BnfProfile::Baseline => "BNF baseline",
            BnfProfile::Crypto => "BNF crypto starting values",
        }
    }

    fn description(&self) -> &'static str {
        match self.profile {
            BnfProfile::Baseline => {
                "buy a stretch below the average, sell on reversion, the stop or the horizon"
            }
            BnfProfile::Crypto => {
                "the same reversion rule with sigma-scaled triggers, an ATR stop and a trend filter"
            }
        }
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "profile": self.profile.as_str(),
            "rules": serde_json::to_value(self.strategy.params()).unwrap_or(serde_json::Value::Null),
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let mut out = vec![Signal::Exit; bars.len()];
        let mut position: Option<Holding> = None;
        let mut pending: Option<Action> = None;
        for (index, bar) in bars.iter().enumerate() {
            // Yesterday's decision fills at today's open, which is all the future the
            // rule is allowed to know about.
            match pending.take() {
                Some(Action::Enter { .. }) if position.is_none() => {
                    position = Some(Holding {
                        // One nominal unit: the baseline reads the entry price and the
                        // elapsed bars, never the size.
                        quantity: 1.0,
                        average_price: bar.open,
                        opened_at_index: index,
                    });
                }
                Some(Action::Exit { .. }) => position = None,
                _ => {}
            }
            let action = self
                .strategy
                .signal(bars, index, position.as_ref())
                .map(|signal| signal.action);
            out[index] = match (&position, action) {
                (None, Some(Action::Enter { .. })) => Signal::Enter,
                (Some(_), Some(Action::Exit { .. })) => Signal::Exit,
                (Some(_), _) => Signal::Hold,
                (None, _) => Signal::Exit,
            };
            pending = action;
        }
        out
    }
}

/// Long while the fast simple average leads the slow one.
#[derive(Debug, Clone, Copy)]
pub struct SmaCross {
    /// Fast average window.
    pub fast: usize,
    /// Slow average window.
    pub slow: usize,
}

impl Default for SmaCross {
    fn default() -> Self {
        Self {
            fast: SMA_CROSS_FAST,
            slow: SMA_CROSS_SLOW,
        }
    }
}

impl Strategy for SmaCross {
    fn id(&self) -> &'static str {
        "sma-cross"
    }

    fn name(&self) -> &'static str {
        "Moving-average cross"
    }

    fn description(&self) -> &'static str {
        "long while the fast average sits above the slow one, flat while it sits below"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({ "fast": self.fast, "slow": self.slow })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let fast = sma(&prices, self.fast);
        let slow = sma(&prices, self.slow);
        (0..bars.len())
            .map(|index| match (fast[index], slow[index]) {
                (Some(fast), Some(slow)) if fast > slow => Signal::Enter,
                (Some(_), Some(_)) => Signal::Exit,
                _ => Signal::Hold,
            })
            .collect()
    }
}

/// Connors' pattern: buy a two-bar washout that happens above a rising trend, take the
/// first bounce back over the five-day average.
#[derive(Debug, Clone, Copy)]
pub struct Rsi2Reversion {
    /// Length of the short RSI.
    pub rsi_period: usize,
    /// Two-bar RSI below this is a washout.
    pub entry_threshold: f64,
    /// Trend filter window the close must be above.
    pub trend_window: usize,
    /// Exit once the close is back above this average.
    pub exit_window: usize,
}

impl Default for Rsi2Reversion {
    fn default() -> Self {
        Self {
            rsi_period: CONNORS_RSI_PERIOD,
            entry_threshold: CONNORS_RSI_ENTRY,
            trend_window: CONNORS_TREND_WINDOW,
            exit_window: CONNORS_EXIT_WINDOW,
        }
    }
}

impl Strategy for Rsi2Reversion {
    fn id(&self) -> &'static str {
        "rsi2-reversion"
    }

    fn name(&self) -> &'static str {
        "Two-day washout reversion"
    }

    fn description(&self) -> &'static str {
        "buy a two-bar RSI washout above the 200-day average, leave on the first close back over the five-day"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "rsi_period": self.rsi_period,
            "entry_threshold": self.entry_threshold,
            "trend_window": self.trend_window,
            "exit_window": self.exit_window,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let short = rsi(&prices, self.rsi_period);
        let trend = sma(&prices, self.trend_window);
        let exit_line = sma(&prices, self.exit_window);
        let mut long = false;
        let mut out = Vec::with_capacity(bars.len());
        for (index, close) in prices.iter().enumerate() {
            let stance = if long {
                if exit_line[index].is_some_and(|line| *close > line) {
                    long = false;
                    Signal::Exit
                } else {
                    Signal::Hold
                }
            } else if short[index].is_some_and(|value| value < self.entry_threshold)
                && trend[index].is_some_and(|line| *close > line)
            {
                long = true;
                Signal::Enter
            } else {
                Signal::Exit
            };
            out.push(stance);
        }
        out
    }
}

/// Turtle-style breakout: enter on a new 20-bar high, leave on a new 10-bar low.
#[derive(Debug, Clone, Copy)]
pub struct DonchianBreakout {
    /// Bars behind the entry high.
    pub entry: usize,
    /// Bars behind the exit low.
    pub exit: usize,
}

impl Default for DonchianBreakout {
    fn default() -> Self {
        Self {
            entry: crate::indicators::DONCHIAN_ENTRY,
            exit: crate::indicators::DONCHIAN_EXIT,
        }
    }
}

impl Strategy for DonchianBreakout {
    fn id(&self) -> &'static str {
        "donchian"
    }

    fn name(&self) -> &'static str {
        "Donchian breakout"
    }

    fn description(&self) -> &'static str {
        "long after a close beyond the previous 20-bar high, flat after a close below the previous 10-bar low"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({ "entry": self.entry, "exit": self.exit })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let entry_line = donchian(bars, self.entry).upper;
        let exit_line = donchian(bars, self.exit).lower;
        let mut long = false;
        let mut out = Vec::with_capacity(bars.len());
        for (index, close) in prices.iter().enumerate() {
            // The channel is read one bar back, so a close that equals its own high is
            // a genuine break of the previous window rather than a tie with itself.
            let ceiling = index.checked_sub(1).and_then(|prior| entry_line[prior]);
            let floor = index.checked_sub(1).and_then(|prior| exit_line[prior]);
            let stance = if long {
                if floor.is_some_and(|floor| *close < floor) {
                    long = false;
                    Signal::Exit
                } else {
                    Signal::Hold
                }
            } else if ceiling.is_some_and(|ceiling| *close > ceiling) {
                long = true;
                Signal::Enter
            } else {
                Signal::Exit
            };
            out.push(stance);
        }
        out
    }
}

/// Long while the MACD line is above its signal *and* the close is above the long trend
/// average, so momentum is not bought into a downtrend.
#[derive(Debug, Clone, Copy)]
pub struct MacdTrend {
    /// Fast EMA of the MACD pair.
    pub fast: usize,
    /// Slow EMA of the MACD pair.
    pub slow: usize,
    /// Signal length.
    pub signal_period: usize,
    /// Trend filter: an exponential average over this many bars.
    pub trend_window: usize,
}

impl Default for MacdTrend {
    fn default() -> Self {
        Self {
            fast: crate::indicators::MACD_FAST,
            slow: crate::indicators::MACD_SLOW,
            signal_period: crate::indicators::MACD_SIGNAL,
            trend_window: MACD_TREND_WINDOW,
        }
    }
}

impl Strategy for MacdTrend {
    fn id(&self) -> &'static str {
        "macd-trend"
    }

    fn name(&self) -> &'static str {
        "MACD momentum with a trend filter"
    }

    fn description(&self) -> &'static str {
        "long while the MACD line is above its signal and the close is above the 200-bar exponential"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "fast": self.fast,
            "slow": self.slow,
            "signal": self.signal_period,
            "trend_window": self.trend_window,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let pair = macd(&prices, self.fast, self.slow, self.signal_period);
        let trend = ema(&prices, self.trend_window);
        (0..bars.len())
            .map(
                |index| match (pair.line[index], pair.signal[index], trend[index]) {
                    (Some(line), Some(signal), Some(trend))
                        if line > signal && prices[index] > trend =>
                    {
                        Signal::Enter
                    }
                    (Some(_), Some(_), Some(_)) => Signal::Exit,
                    _ => Signal::Hold,
                },
            )
            .collect()
    }
}

/// The rules the CLI and the meter can offer.
pub struct Registry {
    strategies: Vec<Box<dyn Strategy>>,
}

impl Registry {
    /// The built-in set, in the order `lucina-trading strategies` lists it.
    pub fn builtin() -> Self {
        Self {
            strategies: vec![
                Box::new(BnfRules::new(BnfProfile::Baseline)),
                Box::new(BnfRules::new(BnfProfile::Crypto)),
                Box::new(SmaCross::default()),
                Box::new(Rsi2Reversion::default()),
                Box::new(DonchianBreakout::default()),
                Box::new(MacdTrend::default()),
                Box::new(CarverVolTrend),
                Box::new(ChanOuReversion),
                Box::new(TsayGarchVol),
                Box::new(ThorpKellyMomentum),
                Box::new(BouchaudOrderFlow),
                Box::new(GrinoldIcAlpha),
                Box::new(LopezCusumBarrier),
                Box::new(IlmanenRegime),
                Box::new(ElderTripleScreen),
                Box::new(TalebConvexTail),
                Box::new(HasbrouckVrRegime),
                Box::new(CarteaOfiImpulse),
                Box::new(ChanShortHalflife),
                Box::new(CarverNoTradeBand),
                Box::new(OharaInventorySweep),
                Box::new(AzizVwapBreakout),
                Box::new(IntradayConvexBreakout),
                Box::new(IntradayVolExpansion),
            ],
        }
    }

    /// Every rule in the registry.
    pub fn all() -> Self {
        Self::builtin()
    }

    pub fn len(&self) -> usize {
        self.strategies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.strategies.is_empty()
    }

    /// The ids an operator may pass to `--strategies`.
    pub fn ids(&self) -> Vec<&'static str> {
        self.strategies.iter().map(|entry| entry.id()).collect()
    }

    pub fn get(&self, id: &str) -> Option<&dyn Strategy> {
        self.strategies
            .iter()
            .find(|entry| entry.id() == id)
            .map(|entry| entry.as_ref())
    }

    /// The rules named by `ids`, in the order asked for, without repeats. An empty
    /// list means every rule the registry holds, which is the CLI default.
    pub fn select(&self, ids: &[String]) -> Result<Vec<&dyn Strategy>, String> {
        if ids.is_empty() {
            return Ok(self.strategies());
        }
        let mut chosen: Vec<&dyn Strategy> = Vec::with_capacity(ids.len());
        for id in ids {
            let Some(strategy) = self.get(id) else {
                return Err(format!(
                    "unknown strategy {id:?}; the registry holds {}",
                    self.ids().join(", ")
                ));
            };
            if !chosen.iter().any(|known| known.id() == strategy.id()) {
                chosen.push(strategy);
            }
        }
        Ok(chosen)
    }

    /// Every rule as a borrowable list.
    pub fn strategies(&self) -> Vec<&dyn Strategy> {
        self.strategies.iter().map(|entry| entry.as_ref()).collect()
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::builtin()
    }
}

/// Friction the registry's tester charges, in basis points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RuleCosts {
    /// Venue fee on every fill, buy and sell.
    pub fee_bps: f64,
    /// Adverse move applied to every fill, against the trade.
    pub slippage_bps: f64,
}

impl Default for RuleCosts {
    fn default() -> Self {
        Self {
            fee_bps: 0.0,
            slippage_bps: 0.0,
        }
    }
}

impl RuleCosts {
    /// Whether nothing at all is charged, in which case the curve shows the rule alone
    /// rather than anything an account would have ended with.
    pub fn is_frictionless(&self) -> bool {
        self.fee_bps == 0.0 && self.slippage_bps == 0.0
    }
}

/// What one rule would have done with the bars it was given.
#[derive(Debug, Clone, Serialize)]
pub struct RuleBacktest {
    pub strategy: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub params: serde_json::Value,
    pub bars: usize,
    /// Mark-to-market at every bar's close, starting capital included.
    pub equity: Vec<f64>,
    /// Closed round trips.
    pub trades: usize,
    pub total_return: f64,
    pub max_drawdown: f64,
    pub sharpe: f64,
    pub periods_per_year: f64,
    /// The stance on the most recent bar, which is what the meter votes with.
    pub last_signal: Signal,
    pub edge: Option<EdgeReport>,
    /// Why `edge` is absent, in the check's own words.
    pub edge_unavailable: Option<String>,
}

/// The capital fraction the tester deploys on a bar: the whole book when the rule reports no
/// sizing at all, and otherwise the rule's own number for that bar, clamped into `[0.0, 1.0]`.
///
/// A number the series cannot answer for — missing, not finite, or a series shorter than the
/// bars — is no position at all. A rule that sizes its entry has said something about how much
/// it wants, so an unreadable answer must not be read as "all of it".
fn fraction_of(fractions: Option<&Vec<f64>>, index: usize) -> f64 {
    match fractions {
        None => 1.0,
        Some(values) => values
            .get(index)
            .copied()
            .filter(|value| value.is_finite())
            .map(|value| value.clamp(0.0, 1.0))
            .unwrap_or(0.0),
    }
}

/// Play a rule over `bars` with one long position.
///
/// A stance formed at bar `t`'s close is filled at bar `t + 1`'s open, so the curve never
/// contains a profit the rule could not have had. Annualisation, drawdown and the edge
/// check use the cadence the bars themselves show.
///
/// A rule that sizes its entry deploys the fraction it asked for on the bar that formed the
/// stance, not the bar that fills it, so the capital committed is the capital the rule had
/// read at the time. Every rule that does not size anything deploys the whole book, which
/// is what this tester has always done.
pub fn backtest(
    strategy: &dyn Strategy,
    bars: &[Bar],
    starting_capital: f64,
    costs: &RuleCosts,
) -> RuleBacktest {
    let signals = strategy.signals(bars);
    let fractions = strategy.target_fractions(bars);
    let fee = costs.fee_bps / 10_000.0;
    let slip = costs.slippage_bps / 10_000.0;
    let mut cash = starting_capital;
    let mut units = 0.0f64;
    let mut trades = 0usize;
    let mut equity = Vec::with_capacity(bars.len());
    let mut pending: Option<Signal> = None;
    let mut pending_fraction = 1.0;
    for (index, bar) in bars.iter().enumerate() {
        match pending.take() {
            Some(Signal::Enter) if units == 0.0 && bar.open > 0.0 => {
                let price = bar.open * (1.0 + slip);
                let deploy = cash * pending_fraction;
                let next = deploy / (price * (1.0 + fee));
                if next.is_finite() && next > 0.0 {
                    let cost = next * price;
                    cash -= cost + cost * fee;
                    units = next;
                }
            }
            Some(Signal::Exit) if units > 0.0 => {
                let price = bar.open * (1.0 - slip);
                let proceeds = units * price;
                cash += proceeds - proceeds * fee;
                units = 0.0;
                trades += 1;
            }
            _ => {}
        }
        equity.push(cash + units * bar.close);
        // `Hold` carries no intent: it means keep doing what the position is doing.
        pending = match signals.get(index).copied() {
            Some(signal) if signal != Signal::Hold => Some(signal),
            _ => None,
        };
        pending_fraction = match pending {
            Some(Signal::Enter) | Some(Signal::Exit) => fraction_of(fractions.as_ref(), index),
            _ => 1.0,
        };
    }
    let periods_per_year = periods_per_year_of(bars);
    let curve = &equity[..];
    let (edge, edge_unavailable) = match check_returns(
        &period_returns(curve),
        &EdgeConfig {
            periods_per_year,
            ..EdgeConfig::default()
        },
    ) {
        Ok(report) => (Some(report), None),
        Err(error) => (None, Some(error.to_string())),
    };
    RuleBacktest {
        strategy: strategy.id(),
        name: strategy.name(),
        description: strategy.description(),
        params: strategy.params(),
        bars: bars.len(),
        total_return: match curve.last() {
            Some(last) if starting_capital > 0.0 => last / starting_capital - 1.0,
            _ => 0.0,
        },
        max_drawdown: max_drawdown(curve),
        sharpe: sharpe_ratio_annualised(curve, periods_per_year),
        periods_per_year,
        trades,
        last_signal: signals.last().copied().unwrap_or(Signal::Hold),
        edge,
        edge_unavailable,
        equity: curve.to_vec(),
    }
}

/// Period returns of an equity curve, skipping any window that cannot form one.
fn period_returns(curve: &[f64]) -> Vec<f64> {
    curve
        .windows(2)
        .filter(|pair| pair[0] > 0.0 && pair[1].is_finite())
        .map(|pair| pair[1] / pair[0] - 1.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backtest::{ANNUAL_TRADING_DAYS, CALENDAR_DAYS_PER_YEAR};
    use crate::indicators::{
        donchian, ema, macd, DONCHIAN_ENTRY, DONCHIAN_EXIT, MACD_FAST, MACD_SIGNAL, MACD_SLOW,
    };
    use chrono::{TimeZone, Utc};

    const EPS: f64 = 1e-9;

    fn bar(index: usize, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Bar {
        Bar::new(
            "TEST",
            Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap()
                + chrono::Duration::days(index as i64),
            open,
            high,
            low,
            close,
            volume,
            None::<String>,
        )
    }

    /// A bar that trades no range: open, high, low and close are all `price`.
    fn tight(index: usize, price: f64) -> Bar {
        bar(index, price, price, price, price, 10.0)
    }

    /// One bar per calendar day, so the cadence reads as crypto does.
    fn series(prices: &[f64]) -> Vec<Bar> {
        prices
            .iter()
            .enumerate()
            .map(|(index, price)| tight(index, *price))
            .collect()
    }

    /// One bar per trading day, skipping Saturday and Sunday.
    fn weekdays(prices: &[f64]) -> Vec<Bar> {
        let monday = Utc.with_ymd_and_hms(2025, 1, 6, 0, 0, 0).unwrap();
        prices
            .iter()
            .enumerate()
            .map(|(index, price)| {
                let days = (index / 5) * 7 + index % 5;
                Bar::new(
                    "TEST",
                    monday + chrono::Duration::days(days as i64),
                    *price,
                    *price,
                    *price,
                    *price,
                    10.0,
                    None::<String>,
                )
            })
            .collect()
    }

    fn ramp(count: usize) -> Vec<Bar> {
        series(
            &(0..count)
                .map(|index| 100.0 + index as f64)
                .collect::<Vec<f64>>(),
        )
    }

    fn decline(count: usize) -> Vec<Bar> {
        series(
            &(0..count)
                .map(|index| count as f64 - index as f64)
                .collect::<Vec<f64>>(),
        )
    }

    /// A market that drifts up while it swings, so warm-ups finish and stances change.
    fn wiggly(count: usize) -> Vec<Bar> {
        series(
            &(0..count)
                .map(|index| 100.0 + index as f64 * 0.2 + (index as f64 * 0.3).sin() * 8.0)
                .collect::<Vec<f64>>(),
        )
    }

    /// A market with a real range on every bar: the high clears the body, the low sits under
    /// it, the body never closes flat, and the volume moves. The rules that read the range or
    /// the flow therefore have something to read here that [`wiggly`] does not give them.
    fn ranged(count: usize) -> Vec<Bar> {
        let monday = Utc.with_ymd_and_hms(2025, 1, 6, 0, 0, 0).unwrap();
        (0..count)
            .map(|index| {
                let step = index as f64;
                let open = 100.0 + step * 0.15 + (step * 0.11).sin() * 6.0;
                let side = if index % 7 < 4 { 1.0 } else { -1.0 };
                let close = open + side * (1.0 + (step * 0.23).sin().abs() * 3.0);
                let ceiling = open.max(close) + 1.0 + (step * 0.37).sin().abs() * 2.0;
                let floor = open.min(close) - 1.0 - (step * 0.29).cos().abs() * 2.0;
                let volume = 1_000.0 + (step * 0.7).sin().abs() * 5_000.0;
                Bar::new(
                    "TEST",
                    monday + chrono::Duration::days(index as i64),
                    open,
                    ceiling,
                    floor,
                    close,
                    volume,
                    None::<String>,
                )
            })
            .collect()
    }

    fn assert_close(actual: f64, expected: f64, label: &str) {
        assert!(
            (actual - expected).abs() < EPS * expected.abs().max(1.0),
            "{label}: expected {expected}, got {actual}"
        );
    }

    /// A rule that says exactly what the test writes, to drive the tester directly.
    struct Scripted {
        stances: Vec<Signal>,
    }

    impl Strategy for Scripted {
        fn id(&self) -> &'static str {
            "scripted"
        }

        fn name(&self) -> &'static str {
            "Scripted fixture"
        }

        fn description(&self) -> &'static str {
            "takes its stances from the test"
        }

        fn params(&self) -> serde_json::Value {
            serde_json::json!({ "length": self.stances.len() })
        }

        fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
            (0..bars.len())
                .map(|index| self.stances.get(index).copied().unwrap_or(Signal::Exit))
                .collect()
        }
    }

    /// A rule that says exactly what the test writes *and* reports a capital fraction for
    /// every bar, so the tester's sizing path can be driven directly.
    struct SizedScripted {
        stances: Vec<Signal>,
        fractions: Option<Vec<f64>>,
    }

    impl Strategy for SizedScripted {
        fn id(&self) -> &'static str {
            "sized-scripted"
        }

        fn name(&self) -> &'static str {
            "Sized scripted fixture"
        }

        fn description(&self) -> &'static str {
            "takes its stances and its fractions from the test"
        }

        fn params(&self) -> serde_json::Value {
            serde_json::json!({ "length": self.stances.len(), "sized": self.fractions.is_some() })
        }

        fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
            (0..bars.len())
                .map(|index| self.stances.get(index).copied().unwrap_or(Signal::Exit))
                .collect()
        }

        fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
            let _ = bars;
            self.fractions.clone()
        }
    }

    // -- the registry itself ---------------------------------------------------

    #[test]
    fn the_registry_offers_the_twenty_four_documented_rules() {
        let registry = Registry::builtin();
        assert_eq!(
            registry.ids(),
            vec![
                "bnf-baseline",
                "bnf-crypto",
                "sma-cross",
                "rsi2-reversion",
                "donchian",
                "macd-trend",
                "carver-vol-trend",
                "chan-ou-reversion",
                "tsay-garch-vol",
                "thorp-kelly-mom",
                "bouchaud-ofi",
                "grinold-ic-alpha",
                "lopez-cusum-tb",
                "ilmanen-regime",
                "elder-triple",
                "taleb-convex-tail",
                "hasbrouck-vr-regime",
                "cartea-ofi-impulse",
                "chan-short-halflife",
                "carver-notrade-band",
                "ohara-inventory-sweep",
                "aziz-vwap-breakout",
                "intraday-convex-breakout",
                "intraday-vol-expansion",
            ]
        );
        assert_eq!(registry.len(), 24);
        assert!(!registry.is_empty());
        assert!(registry.get("nope").is_none());
    }

    #[test]
    fn the_cadence_rules_are_selectable_and_survive_the_tester() {
        let registry = Registry::builtin();
        let wanted: Vec<String> = vec![
            "intraday-convex-breakout".to_owned(),
            "intraday-vol-expansion".to_owned(),
        ];
        let chosen = registry.select(&wanted).expect("both cadence rules are registered");
        assert_eq!(chosen.len(), 2);
        let bars = ranged(260);
        for strategy in chosen {
            assert!(
                strategy
                    .params()
                    .as_object()
                    .expect("parameters are an object")
                    .keys()
                    .any(|key| key.ends_with("_days")),
                "{} never publishes the day lengths it scales",
                strategy.id()
            );
            let outcome = backtest(&*strategy, &bars, 10_000.0, &RuleCosts::default());
            assert_eq!(outcome.equity.len(), bars.len(), "{}", strategy.id());
            assert!(
                outcome.total_return.is_finite() && outcome.sharpe.is_finite(),
                "{} produced an unusable report: {outcome:?}",
                strategy.id()
            );
        }
    }

    #[test]
    fn every_rule_describes_itself_for_the_listing() {
        let registry = Registry::builtin();
        for strategy in registry.strategies() {
            assert!(!strategy.name().is_empty(), "{} has no name", strategy.id());
            assert!(
                !strategy.description().is_empty(),
                "{} has no description",
                strategy.id()
            );
            assert!(
                strategy.params().is_object(),
                "{} does not report its parameters as an object",
                strategy.id()
            );
        }
    }

    #[test]
    fn selecting_an_unknown_rule_names_the_known_ones() {
        let registry = Registry::builtin();
        let error = match registry.select(&["trend".to_owned()]) {
            Ok(_) => panic!("an unknown id must not silently pass"),
            Err(error) => error,
        };
        assert!(error.contains("unknown strategy \"trend\""), "{error}");
        assert!(error.contains("sma-cross"), "{error}");
    }

    #[test]
    fn selection_keeps_the_order_asked_for_and_drops_repeats() {
        let registry = Registry::builtin();
        let chosen = registry
            .select(&[
                "donchian".to_owned(),
                "sma-cross".to_owned(),
                "donchian".to_owned(),
            ])
            .expect("both ids exist");
        let ids: Vec<&str> = chosen.iter().map(|strategy| strategy.id()).collect();
        assert_eq!(ids, vec!["donchian", "sma-cross"]);
    }

    #[test]
    fn an_empty_selection_is_the_whole_registry() {
        let registry = Registry::builtin();
        assert_eq!(
            registry.select(&[]).expect("nothing to reject").len(),
            registry.len()
        );
    }

    // -- no look-ahead ---------------------------------------------------------

    #[test]
    fn no_rule_needs_a_bar_it_has_not_seen() {
        let registry = Registry::builtin();
        let bars = wiggly(240);
        for strategy in registry.strategies() {
            let whole = strategy.signals(&bars);
            assert_eq!(whole.len(), bars.len(), "{}", strategy.id());
            for index in 0..bars.len() {
                let prefix = strategy.signals(&bars[..=index]);
                assert_eq!(
                    prefix[index],
                    whole[index],
                    "{} changed its stance at bar {index} when the history was cut short",
                    strategy.id()
                );
            }
        }
    }

    #[test]
    fn a_future_bar_never_rewrites_yesterday_stance() {
        let registry = Registry::builtin();
        let history = wiggly(240);
        let before: Vec<Vec<Signal>> = registry
            .strategies()
            .iter()
            .map(|strategy| strategy.signals(&history))
            .collect();
        let mut bars = history;
        for offset in 0..20 {
            bars.push(tight(240 + offset, 1_000.0));
        }
        for (entry, strategy) in registry.strategies().into_iter().enumerate() {
            let after = strategy.signals(&bars);
            for index in 0..240 {
                assert_eq!(
                    before[entry][index],
                    after[index],
                    "{} rewrote bar {index} when a later bar arrived",
                    strategy.id()
                );
            }
        }
    }

    #[test]
    fn no_rule_leaks_future_bars_in_target_fractions() {
        let registry = Registry::builtin();
        let bars = wiggly(240);
        for strategy in registry.strategies() {
            let Some(whole) = strategy.target_fractions(&bars) else {
                continue;
            };
            assert_eq!(whole.len(), bars.len(), "{}", strategy.id());
            for (index, fraction) in whole.iter().enumerate() {
                assert!(fraction.is_finite(), "{} at bar {index}", strategy.id());
                assert!(
                    (0.0..=1.0).contains(fraction),
                    "{} committed {fraction} of the book at bar {index}",
                    strategy.id()
                );
                let prefix = strategy.target_fractions(&bars[..=index]);
                let sized = prefix
                    .as_ref()
                    .and_then(|values| values.get(index))
                    .copied();
                assert_eq!(
                    sized,
                    Some(*fraction),
                    "{} changed its size at bar {index} when the history was cut short",
                    strategy.id()
                );
            }
        }
    }

    #[test]
    fn no_rule_leaks_future_bars_on_ranged_ohlcv_series() {
        let bars = ranged(260);
        for (index, bar) in bars.iter().enumerate() {
            let body_high = bar.open.max(bar.close);
            let body_low = bar.open.min(bar.close);
            assert!(bar.high.is_finite() && bar.high > body_high, "bar {index}");
            assert!(
                body_high > body_low,
                "bar {index} has no body for the range rules to read"
            );
            assert!(body_low > bar.low, "bar {index}");
            assert!(bar.low > 0.0 && bar.high > 0.0, "bar {index}");
            assert!(bar.volume > 0.0, "bar {index}");
        }
        let volumes: Vec<f64> = bars.iter().map(|bar| bar.volume).collect();
        assert!(
            volumes.windows(2).any(|pair| pair[0] != pair[1]),
            "the volume must move for the order-flow rule to have anything to read"
        );

        let registry = Registry::builtin();
        assert_eq!(registry.len(), 24);
        for strategy in registry.strategies() {
            let whole = strategy.signals(&bars);
            assert_eq!(whole.len(), bars.len(), "{}", strategy.id());
            for index in 0..bars.len() {
                let prefix = strategy.signals(&bars[..=index]);
                assert_eq!(
                    prefix[index],
                    whole[index],
                    "{} changed its stance at bar {index} when the history was cut short",
                    strategy.id()
                );
            }
            let Some(whole_fractions) = strategy.target_fractions(&bars) else {
                continue;
            };
            assert_eq!(whole_fractions.len(), bars.len(), "{}", strategy.id());
            for index in 0..bars.len() {
                let sized = strategy
                    .target_fractions(&bars[..=index])
                    .and_then(|values| values.get(index).copied());
                assert_eq!(
                    sized,
                    Some(whole_fractions[index]),
                    "{} changed its size at bar {index} when the history was cut short",
                    strategy.id()
                );
            }
        }
    }

    // -- the rules, one by one -------------------------------------------------

    #[test]
    fn the_cross_is_long_while_the_fast_average_leads() {
        let cross = SmaCross::default();
        assert_eq!(cross.fast, SMA_CROSS_FAST);
        assert_eq!(cross.slow, SMA_CROSS_SLOW);
        assert_eq!(cross.signal(&ramp(400)), Signal::Enter);
        assert_eq!(cross.signal(&decline(400)), Signal::Exit);
    }

    #[test]
    fn the_cross_has_no_opinion_before_its_slow_average_exists() {
        let cross = SmaCross::default();
        let stances = cross.signals(&ramp(199));
        assert!(
            stances.iter().all(|stance| *stance == Signal::Hold),
            "a 199-bar history cannot fill a 200-bar average"
        );
        assert_eq!(
            cross.signals(&ramp(200))[199],
            Signal::Enter,
            "both averages land on the same bar, and the fast one leads a rising market"
        );
    }

    #[test]
    fn connors_buys_a_washout_above_the_trend_and_leaves_on_the_bounce() {
        // Two hundred bars climbing a tenth a day, then a nine-point washout and a
        // bounce back over the five-day average.
        let mut prices: Vec<f64> = (0..200).map(|index| 100.0 + index as f64 * 0.1).collect();
        prices.push(111.0);
        prices.push(130.0);
        let stances = Rsi2Reversion::default().signals(&series(&prices));
        assert_eq!(stances[199], Signal::Exit, "a new high is not a washout");
        assert_eq!(
            stances[200],
            Signal::Enter,
            "the dip is a two-bar collapse that is still above the 200-day average"
        );
        assert_eq!(
            stances[201],
            Signal::Exit,
            "the bounce past the five-day average takes the profit"
        );
        assert_eq!(
            Rsi2Reversion::default().signals(&ramp(240))[239],
            Signal::Exit,
            "a market that never falls is never bought"
        );
    }

    #[test]
    fn donchian_enters_on_a_break_of_the_previous_high() {
        // Thirty bars that trade 99 to 101, then a breakout and a breakdown.
        let mut bars: Vec<Bar> = (0..30)
            .map(|index| bar(index, 100.0, 101.0, 99.0, 100.0, 10.0))
            .collect();
        bars.push(bar(30, 100.0, 102.5, 99.5, 102.0, 10.0));
        bars.push(bar(31, 102.0, 102.0, 97.5, 98.0, 10.0));
        let rule = DonchianBreakout::default();
        assert_eq!(rule.entry, DONCHIAN_ENTRY);
        assert_eq!(rule.exit, DONCHIAN_EXIT);
        let channel = donchian(&bars, 20);
        assert_eq!(
            channel.upper[29],
            Some(101.0),
            "the ceiling bar 30 must clear"
        );
        assert_eq!(
            donchian(&bars, 10).lower[30],
            Some(99.0),
            "the floor a held position is stopped out at"
        );
        let stances = rule.signals(&bars);
        assert_eq!(stances[29], Signal::Exit, "no break before bar 30");
        assert_eq!(stances[30], Signal::Enter, "102 breaks the 101 high");
        assert_eq!(stances[31], Signal::Exit, "98 breaks the 99 low");
    }

    #[test]
    fn the_macd_rule_is_long_only_when_momentum_and_trend_agree() {
        let bars = wiggly(400);
        let prices = closes(&bars);
        let rule = MacdTrend::default();
        let stances = rule.signals(&bars);
        let pair = macd(&prices, MACD_FAST, MACD_SLOW, MACD_SIGNAL);
        let trend = ema(&prices, MACD_TREND_WINDOW);
        for index in 0..bars.len() {
            let warm_up = pair.line[index].is_none()
                || pair.signal[index].is_none()
                || trend[index].is_none();
            if warm_up {
                assert_eq!(stances[index], Signal::Hold, "bar {index} is warming up");
            } else {
                let agrees = pair.line[index] > pair.signal[index]
                    && prices[index] > trend[index].unwrap_or(f64::INFINITY);
                assert_eq!(
                    stances[index],
                    if agrees { Signal::Enter } else { Signal::Exit },
                    "bar {index}"
                );
            }
        }
        assert!(
            stances.contains(&Signal::Enter),
            "a swinging market should give the momentum rule at least one long bar"
        );
    }

    #[test]
    fn the_bnf_wrapper_stays_out_of_a_market_that_never_moves() {
        let bars: Vec<Bar> = (0..300)
            .map(|index| bar(index, 100.0, 101.0, 99.0, 100.0, 10.0))
            .collect();
        for profile in [BnfProfile::Baseline, BnfProfile::Crypto] {
            let stances = BnfRules::new(profile).signals(&bars);
            assert_eq!(stances.len(), bars.len());
            assert!(
                stances.iter().all(|stance| *stance == Signal::Exit),
                "{profile} found a trade in a market that never moved"
            );
        }
    }

    #[test]
    fn the_bnf_wrapper_replays_the_entry_the_baseline_asks_for() {
        // Three hundred bars at 100, then a 15% gap down: past the baseline's -8%
        // divergence, and nothing that trips its reversion or 7% stop yet.
        let mut bars: Vec<Bar> = (0..300)
            .map(|index| bar(index, 100.0, 101.0, 99.0, 100.0, 10.0))
            .collect();
        bars.push(bar(300, 100.0, 100.0, 84.0, 85.0, 10.0));
        bars.push(bar(301, 86.0, 88.0, 85.0, 87.0, 10.0));
        let rule = BnfRules::new(BnfProfile::Baseline);
        let stances = rule.signals(&bars);
        assert_eq!(stances[299], Signal::Exit, "no divergence at bar 299");
        assert_eq!(stances[300], Signal::Enter, "the gap is worth buying");
        assert_eq!(
            stances[301],
            Signal::Hold,
            "the fill happened at this open, so the position is held, not re-entered"
        );
        assert_eq!(
            rule.signal(&bars),
            stances[301],
            "the last bar is the quote"
        );
        let outcome = backtest(&rule, &bars, 1000.0, &RuleCosts::default());
        assert_eq!(
            outcome.equity[300], 1000.0,
            "nothing is owned before the fill"
        );
        assert_eq!(outcome.trades, 0, "the position is still open");
        assert_close(
            outcome.equity[301],
            1000.0 * 87.0 / 86.0,
            "the dip filled at bar 301's open of 86",
        );
        assert_eq!(outcome.last_signal, Signal::Hold);
    }

    #[test]
    fn bnf_ids_and_parameters_name_the_profile_they_wrap() {
        let baseline = BnfRules::new(BnfProfile::Baseline);
        let crypto = BnfRules::new(BnfProfile::Crypto);
        assert_eq!(baseline.id(), "bnf-baseline");
        assert_eq!(crypto.id(), "bnf-crypto");
        assert_eq!(baseline.params()["profile"], serde_json::json!("baseline"));
        assert_eq!(
            crypto.params()["rules"]["sma_window"],
            serde_json::json!(crate::bnf::CRYPTO_SMA_WINDOW),
            "the wrapped parameters travel with the profile"
        );
        assert_eq!(crypto.profile(), BnfProfile::Crypto);
        assert_eq!(
            crypto.strategy().params().sma_window,
            crate::bnf::CRYPTO_SMA_WINDOW
        );
    }

    // -- the tester ------------------------------------------------------------

    #[test]
    fn a_stance_is_filled_at_the_next_open_not_the_bar_that_formed_it() {
        let bars = vec![
            bar(0, 100.0, 100.0, 100.0, 100.0, 10.0),
            bar(1, 100.0, 100.0, 100.0, 110.0, 10.0),
            bar(2, 110.0, 110.0, 110.0, 110.0, 10.0),
            bar(3, 110.0, 110.0, 110.0, 110.0, 10.0),
        ];
        let rule = Scripted {
            stances: vec![Signal::Enter, Signal::Exit, Signal::Exit, Signal::Exit],
        };
        let outcome = backtest(&rule, &bars, 1000.0, &RuleCosts::default());
        // Ten units bought at bar 1's open of 100, marked at that bar's close of 110:
        // the bar that decided the trade earns nothing, because it was not owned then.
        assert_eq!(outcome.equity, vec![1000.0, 1100.0, 1100.0, 1100.0]);
        assert_eq!(outcome.trades, 1);
        assert_close(
            outcome.total_return,
            0.1,
            "the whole profit is the one held bar",
        );
    }

    #[test]
    fn the_tester_charges_the_declared_fee_and_slippage_on_both_sides() {
        // An absurd 25% charge each way, chosen so every step is exact: 1250 buys 8 units
        // at 125 (100's open plus slippage) with a 250 fee, and the 75 sale of 8 units
        // returns 600 less a 150 fee.
        let bars: Vec<Bar> = (0..3).map(|index| tight(index, 100.0)).collect();
        let rule = Scripted {
            stances: vec![Signal::Enter, Signal::Exit, Signal::Exit],
        };
        let costs = RuleCosts {
            fee_bps: 2_500.0,
            slippage_bps: 2_500.0,
        };
        assert!(!costs.is_frictionless());
        let outcome = backtest(&rule, &bars, 1_250.0, &costs);
        assert_eq!(outcome.equity[0], 1_250.0, "nothing is owned yet");
        assert_eq!(
            outcome.equity[1], 800.0,
            "8 units marked at 100, no cash left"
        );
        assert_eq!(
            outcome.equity[2], 450.0,
            "the round trip's cash after both fees"
        );
        assert_close(
            outcome.total_return,
            -0.64,
            "64% of the capital is friction",
        );
        assert_eq!(outcome.trades, 1);
    }

    #[test]
    fn hold_carries_no_intent_so_a_stateful_rule_keeps_its_position() {
        let bars: Vec<Bar> = (0..5).map(|index| tight(index, 100.0)).collect();
        let rule = Scripted {
            stances: vec![
                Signal::Enter,
                Signal::Hold,
                Signal::Hold,
                Signal::Exit,
                Signal::Exit,
            ],
        };
        let outcome = backtest(&rule, &bars, 1_000.0, &RuleCosts::default());
        assert_eq!(
            outcome.trades, 1,
            "the two holds are one position, not three trades"
        );
        assert_close(outcome.total_return, 0.0, "a flat market cannot pay");
        assert!(
            outcome.equity.iter().all(|value| *value == 1_000.0),
            "{:?}",
            outcome.equity
        );
    }

    #[test]
    fn sized_rule_deploys_only_its_requested_fraction_and_fails_closed() {
        // A fill bar that closes 20% above its own open, so the share that was deployed is
        // readable straight off the equity curve.
        let rising: Vec<Bar> = vec![
            bar(0, 100.0, 100.0, 100.0, 100.0, 10.0),
            bar(1, 100.0, 120.0, 100.0, 120.0, 10.0),
            bar(2, 120.0, 120.0, 120.0, 120.0, 10.0),
            bar(3, 120.0, 120.0, 120.0, 120.0, 10.0),
        ];
        let one_way = || vec![Signal::Enter, Signal::Exit, Signal::Exit, Signal::Exit];

        // Half the book asked for: half the capital never leaves cash, so only half of the
        // fill bar's rise reaches the curve.
        let half = SizedScripted {
            stances: one_way(),
            fractions: Some(vec![0.5; 4]),
        };
        let outcome = backtest(&half, &rising, 1_000.0, &RuleCosts::default());
        assert_eq!(
            outcome.equity[0], 1_000.0,
            "nothing is owned before the fill"
        );
        assert_close(
            outcome.equity[1],
            1_100.0,
            "500 deployed rode a 20% rise, the other 500 stayed in cash",
        );
        assert_close(
            outcome.equity[2],
            1_100.0,
            "the sale returns what was spent",
        );
        assert_eq!(outcome.trades, 1);

        // A rule that reports no sizing at all deploys the whole book, which is what the six
        // rules that do not size anything have always done.
        let all_in = SizedScripted {
            stances: one_way(),
            fractions: None,
        };
        let full = backtest(&all_in, &rising, 1_000.0, &RuleCosts::default());
        assert_close(
            full.equity[1],
            1_200.0,
            "the whole book rides the same rise",
        );

        // The fraction is the one the signal bar reported, not the fill bar's: bar 0 asks for
        // a quarter and bar 1 would ask for everything, and only the quarter is deployed.
        let read_at_signal = SizedScripted {
            stances: one_way(),
            fractions: Some(vec![0.25, 1.0, 1.0, 1.0]),
        };
        let outcome = backtest(&read_at_signal, &rising, 1_000.0, &RuleCosts::default());
        assert_close(
            outcome.equity[1],
            1_050.0,
            "250 deployed at bar 0's fraction, not bar 1's",
        );

        // A fraction the series cannot answer for is no position at all: an empty series, a
        // number that is not finite, or a series shorter than the signal bar.
        let unreadable = [
            (one_way(), Some(vec![])),
            (one_way(), Some(vec![f64::NAN; 4])),
            (
                vec![Signal::Exit, Signal::Enter, Signal::Exit, Signal::Exit],
                Some(vec![0.5]),
            ),
        ];
        for (stances, fractions) in unreadable {
            let rule = SizedScripted { stances, fractions };
            let outcome = backtest(&rule, &rising, 1_000.0, &RuleCosts::default());
            assert!(
                outcome
                    .equity
                    .iter()
                    .all(|value| (value - 1_000.0).abs() < EPS),
                "an unreadable fraction deployed the book: {:?}",
                outcome.equity
            );
            assert_eq!(outcome.trades, 0);
        }

        // Over one is clamped down to the whole book, never levered.
        let levered = SizedScripted {
            stances: one_way(),
            fractions: Some(vec![1.5; 4]),
        };
        let outcome = backtest(&levered, &rising, 1_000.0, &RuleCosts::default());
        assert_close(outcome.equity[1], 1_200.0, "1.5 clamps to the whole book");
    }

    #[test]
    fn a_market_that_never_moves_never_trades_and_never_earns() {
        let registry = Registry::default();
        let bars: Vec<Bar> = (0..300)
            .map(|index| bar(index, 100.0, 100.0, 100.0, 100.0, 10.0))
            .collect();
        for strategy in registry.strategies() {
            let outcome = backtest(strategy, &bars, 1_000.0, &RuleCosts::default());
            assert_eq!(outcome.equity.len(), bars.len(), "{}", strategy.id());
            assert!(
                outcome
                    .equity
                    .iter()
                    .all(|value| (value - 1_000.0).abs() < EPS),
                "{} earned money in a market that never moved: {:?}",
                strategy.id(),
                outcome.equity.last()
            );
            assert_eq!(outcome.trades, 0, "{}", strategy.id());
            assert_close(
                outcome.max_drawdown,
                0.0,
                &format!("{} in a market that never moved", strategy.id()),
            );
        }
    }

    #[test]
    fn the_curve_is_marked_at_every_close_and_repeats_exactly() {
        let registry = Registry::builtin();
        let bars = wiggly(300);
        let strategy = registry.get("donchian").expect("in the registry");
        let costs = RuleCosts {
            fee_bps: 10.0,
            slippage_bps: 5.0,
        };
        let first = serde_json::to_string(&backtest(strategy, &bars, 10_000.0, &costs))
            .expect("serialisable");
        let second = serde_json::to_string(&backtest(strategy, &bars, 10_000.0, &costs))
            .expect("serialisable");
        assert_eq!(first, second, "the same bars must give the same report");
        let outcome = backtest(strategy, &bars, 10_000.0, &costs);
        assert_eq!(outcome.equity.len(), bars.len());
        assert_eq!(outcome.bars, bars.len());
        assert_eq!(outcome.last_signal, strategy.signal(&bars));
    }

    #[test]
    fn the_tester_annualises_with_the_bars_own_cadence() {
        let rule = Scripted {
            stances: vec![Signal::Exit; 300],
        };
        let every_day = backtest(&rule, &ramp(300), 1_000.0, &RuleCosts::default());
        assert_eq!(every_day.periods_per_year, CALENDAR_DAYS_PER_YEAR);
        let prices: Vec<f64> = (0..300).map(|index| 100.0 + index as f64).collect();
        let trading_days = backtest(&rule, &weekdays(&prices), 1_000.0, &RuleCosts::default());
        assert_eq!(trading_days.periods_per_year, ANNUAL_TRADING_DAYS);
    }

    #[test]
    fn an_edge_is_reported_when_the_curve_is_long_enough_to_judge() {
        let registry = Registry::builtin();
        let strategy = registry.get("sma-cross").expect("in the registry");
        let thin = backtest(strategy, &ramp(4), 1_000.0, &RuleCosts::default());
        assert!(thin.edge.is_none());
        assert!(
            thin.edge_unavailable
                .as_deref()
                .is_some_and(|reason| reason.contains("too few")),
            "{:?}",
            thin.edge_unavailable
        );
        let thick = backtest(strategy, &ramp(400), 1_000.0, &RuleCosts::default());
        let edge = thick.edge.expect("399 returns are enough to judge");
        assert_eq!(edge.n_obs, 399);
        assert_eq!(
            edge.n_trials, 1,
            "the registry tester claims no trial count"
        );
        assert!(!edge.verdict.as_str().is_empty());
    }

    #[test]
    fn no_bars_is_a_report_of_nothing_rather_than_a_crash() {
        let rule = Scripted { stances: vec![] };
        let outcome = backtest(&rule, &[], 1_000.0, &RuleCosts::default());
        assert_eq!(outcome.bars, 0);
        assert!(outcome.equity.is_empty());
        assert_close(outcome.total_return, 0.0, "nothing happened");
        assert_eq!(
            outcome.last_signal,
            Signal::Hold,
            "no bar to have a stance on"
        );
        assert!(outcome.edge_unavailable.is_some());
    }

    #[test]
    fn a_rule_that_never_enters_holds_cash_at_the_starting_capital() {
        let rule = Scripted {
            stances: vec![Signal::Exit; 260],
        };
        let outcome = backtest(&rule, &ramp(260), 1_000.0, &RuleCosts::default());
        assert!(
            outcome
                .equity
                .iter()
                .all(|value| (value - 1_000.0).abs() < EPS),
            "{:?}",
            outcome.equity.last()
        );
        assert_eq!(outcome.trades, 0);
        assert_close(
            outcome.sharpe,
            0.0,
            "a curve that never moves has no Sharpe",
        );
    }
}
