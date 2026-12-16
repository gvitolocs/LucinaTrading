//! Reversion and microstructure rules from the quant literature.
//!
//! Both rules here replay the bars the way [`crate::registry::BnfRules`] does: the stance a
//! bar's close forms is filled at the *next* bar's open, and the position the rule believes
//! it holds is carried forward bar by bar. Neither rule sizes its entry: they leave the
//! `Strategy::target_fractions` default in place and trade the whole capital.

use lucina_trading_core::Bar;

use crate::indicators::{atr, closes, ema, sma, volumes, ATR_PERIOD};
use crate::quant::helpers::{
    log_returns, rolling_mean, rolling_ols_slopes, rolling_sum, standardized, z_score, Intent,
    Position,
};
use crate::registry::{Signal, Strategy};

// ---------------------------------------------------------------------------
// Chan's half-life Ornstein-Uhlenbeck reversion
// ---------------------------------------------------------------------------

/// Bars the half-life regression is fitted over.
const CHAN_REGRESSION_WINDOW: usize = 60;
/// A slope this close to zero is not mean-reverting at all.
const CHAN_LAMBDA_FLOOR: f64 = -1e-4;
/// The shortest half-life worth trading.
const CHAN_HALF_LIFE_MIN: f64 = 5.0;
/// The longest half-life worth trading.
const CHAN_HALF_LIFE_MAX: f64 = 45.0;
/// Buy this far below the window's mean.
const CHAN_Z_ENTRY: f64 = -1.65;
/// Take the profit once the price is back this close to the mean.
const CHAN_Z_EXIT: f64 = -0.20;
/// Bars of the trend the price has to stay above.
const CHAN_TREND_WINDOW: usize = 200;
/// How far below that trend a dip may still be bought.
const CHAN_TREND_FLOOR: f64 = 0.85;
/// A close this far below the entry ends the trade.
const CHAN_STOP_DRAWDOWN: f64 = 0.90;
/// The longest a position is held, whatever the half-life says.
const CHAN_MAX_HOLDING: usize = 45;
/// Bars the rule needs before the trend average is filled.
const CHAN_WARMUP: usize = 200;

/// The log of every close, zero for a price that is not positive so that no window can
/// produce a non-finite number.
fn log_prices(prices: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; prices.len()];
    for (index, price) in prices.iter().enumerate() {
        if *price > 0.0 && price.is_finite() {
            out[index] = price.ln();
        }
    }
    out
}

/// The bar-to-bar log change paired with the level it started from, one pair shorter than
/// the price series because the first bar has no predecessor to regress on.
fn regression_pairs(logs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let capacity = logs.len().saturating_sub(1);
    let mut changes = Vec::with_capacity(capacity);
    let mut levels = Vec::with_capacity(capacity);
    for pair in logs.windows(2) {
        changes.push(pair[1] - pair[0]);
        levels.push(pair[0]);
    }
    (changes, levels)
}

/// The half-life of the fitted process in bars, or `None` when the regression does not
/// describe a mean-reverting market: a slope near zero, or a half-life outside the range a
/// trader can actually hold, means there is no reversion to trade.
fn adaptive_window(slope: Option<f64>) -> Option<usize> {
    let lambda = slope?;
    if lambda >= CHAN_LAMBDA_FLOOR {
        return None;
    }
    let half_life = -std::f64::consts::LN_2 / lambda;
    if !half_life.is_finite() || half_life < CHAN_HALF_LIFE_MIN || half_life > CHAN_HALF_LIFE_MAX {
        return None;
    }
    Some(half_life.round() as usize)
}

/// Chan's half-life reversion: the log price is regressed on its own change to measure how
/// fast this market reverts, the window that half-life implies is used to score a z-score,
/// and a stretch below it is bought while the long trend still holds.
#[derive(Debug, Clone, Copy)]
pub struct ChanOuReversion;

impl Default for ChanOuReversion {
    fn default() -> Self {
        Self
    }
}

impl Strategy for ChanOuReversion {
    fn id(&self) -> &'static str {
        "chan-ou-reversion"
    }

    fn name(&self) -> &'static str {
        "Chan half-life OU reversion"
    }

    fn description(&self) -> &'static str {
        "buy a stretch below the mean of a market whose measured half-life says it reverts"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "regression_window": CHAN_REGRESSION_WINDOW,
            "lambda_floor": CHAN_LAMBDA_FLOOR,
            "half_life_min": CHAN_HALF_LIFE_MIN,
            "half_life_max": CHAN_HALF_LIFE_MAX,
            "z_entry": CHAN_Z_ENTRY,
            "z_exit": CHAN_Z_EXIT,
            "trend_window": CHAN_TREND_WINDOW,
            "trend_floor": CHAN_TREND_FLOOR,
            "stop_drawdown": CHAN_STOP_DRAWDOWN,
            "max_holding": CHAN_MAX_HOLDING,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let logs = log_prices(&prices);
        let (changes, levels) = regression_pairs(&logs);
        let slopes = rolling_ols_slopes(&changes, &levels, CHAN_REGRESSION_WINDOW);
        let trend = sma(&prices, CHAN_TREND_WINDOW);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < CHAN_WARMUP {
                out.push(Signal::Hold);
                continue;
            }
            match pending.take() {
                Some(Intent::Enter) if position.is_none() && bar.open > 0.0 => {
                    position = Some(Position::new(bar.open, index, bar.close, bar.high));
                }
                Some(Intent::Exit) => position = None,
                _ => {}
            }
            // The slope is the one fitted to the window ending at the previous change: this
            // bar's own change is not known until the next bar's close exists.
            let slope = index
                .checked_sub(1)
                .and_then(|prior| slopes.get(prior).copied().flatten());
            let window = adaptive_window(slope);
            // The score of this bar's close against the window the half-life implies: `None`
            // while the regression has not fitted, so there is nothing stretched to buy.
            let stretch = window.and_then(|width| z_score(&prices, index, width));
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let reverted = stretch.is_some_and(|score| score >= CHAN_Z_EXIT);
                    let held_long = held.held(index) >= window.unwrap_or(CHAN_MAX_HOLDING);
                    let stopped = bar.close <= held.price * CHAN_STOP_DRAWDOWN;
                    if reverted || held_long || stopped {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let stretched = stretch.is_some_and(|score| score <= CHAN_Z_ENTRY);
                    let floor = trend[index].unwrap_or(f64::INFINITY) * CHAN_TREND_FLOOR;
                    if stretched && bar.close > floor {
                        Signal::Enter
                    } else {
                        Signal::Exit
                    }
                }
            };
            pending = match stance {
                Signal::Enter => Some(Intent::Enter),
                Signal::Exit => Some(Intent::Exit),
                Signal::Hold => None,
            };
            out.push(stance);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Bouchaud's order-flow imbalance
// ---------------------------------------------------------------------------

/// Bars the order-flow imbalance is accumulated over.
const BOUCHAUD_FLOW_WINDOW: usize = 10;
/// Bars the accumulated imbalance is standardised over.
const BOUCHAUD_STANDARD_WINDOW: usize = 60;
/// Bars the impact ratio is measured over.
const BOUCHAUD_IMPACT_WINDOW: usize = 60;
/// How far above its own average a bar's impact may sit before the flow is noise.
const BOUCHAUD_IMPACT_TOLERANCE: f64 = 3.0;
/// Bars the volume the imbalance is weighted by is measured over.
const BOUCHAUD_VOLUME_WINDOW: usize = 20;
/// A bar never counts for more than this many times its average volume.
const BOUCHAUD_VOLUME_CAP: f64 = 5.0;
/// The imbalance never counts for more than this many standard deviations.
const BOUCHAUD_IMBALANCE_CAP: f64 = 20.0;
/// Buy once the standardised imbalance is at least this high.
const BOUCHAUD_ENTRY_IMBALANCE: f64 = 1.35;
/// Leave once the standardised imbalance falls to this.
const BOUCHAUD_EXIT_IMBALANCE: f64 = -0.50;
/// The trailing stop, as a multiple of the ATR below the best close since the entry.
const BOUCHAUD_STOP_ATR: f64 = 2.5;
/// Bars of the trend the close must sit above.
const BOUCHAUD_TREND_WINDOW: usize = 50;
/// Bars the rule needs before the imbalance is standardised against its own history.
const BOUCHAUD_WARMUP: usize = 69;

/// Bouchaud's order-flow imbalance of every bar: where the close sat inside the bar's range,
/// weighted by how unusual that bar's volume was. A bar that never traded a range carries no
/// flow at all, so a market with nothing happening reports nothing to trade.
fn order_flow(bars: &[Bar]) -> Vec<f64> {
    let measured = volumes(bars);
    let average = ema(&measured, BOUCHAUD_VOLUME_WINDOW);
    let mut out = Vec::with_capacity(bars.len());
    for (bar, average) in bars.iter().zip(average.iter()) {
        let span = bar.high - bar.low;
        let placement = if span > 0.0 {
            ((bar.close - bar.low) - (bar.high - bar.close)) / span
        } else {
            0.0
        };
        let weight = match *average {
            Some(value) if value > 0.0 => (bar.volume / value).clamp(0.0, BOUCHAUD_VOLUME_CAP),
            _ => 0.0,
        };
        out.push(placement * weight);
    }
    out
}

/// Amihud's impact ratio: how far a bar's return moved per unit of traded value. A high
/// ratio means the flow behind it was expensive to trade, so the imbalance is noise rather
/// than information.
fn impact_ratios(prices: &[f64], measured: &[f64]) -> Vec<f64> {
    let returns = log_returns(prices);
    (0..prices.len())
        .map(|index| {
            let value = prices[index] * measured[index];
            let traded = if value.is_finite() && value > 1.0 {
                value
            } else {
                1.0
            };
            returns[index].abs() / traded
        })
        .collect()
}

/// Bouchaud's order-flow imbalance: the range position of recent bars, weighted by volume,
/// standardised against its own history, bought only while the trend agrees and the flow was
/// cheap enough to have moved the market.
#[derive(Debug, Clone, Copy)]
pub struct BouchaudOrderFlow;

impl Default for BouchaudOrderFlow {
    fn default() -> Self {
        Self
    }
}

impl Strategy for BouchaudOrderFlow {
    fn id(&self) -> &'static str {
        "bouchaud-ofi"
    }

    fn name(&self) -> &'static str {
        "Bouchaud-Hasbrouck order-flow imbalance"
    }

    fn description(&self) -> &'static str {
        "buy a volume-weighted push through the range while the trend agrees and the flow is liquid"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "flow_window": BOUCHAUD_FLOW_WINDOW,
            "standard_window": BOUCHAUD_STANDARD_WINDOW,
            "impact_window": BOUCHAUD_IMPACT_WINDOW,
            "impact_tolerance": BOUCHAUD_IMPACT_TOLERANCE,
            "volume_window": BOUCHAUD_VOLUME_WINDOW,
            "volume_cap": BOUCHAUD_VOLUME_CAP,
            "entry_imbalance": BOUCHAUD_ENTRY_IMBALANCE,
            "exit_imbalance": BOUCHAUD_EXIT_IMBALANCE,
            "stop_atr": BOUCHAUD_STOP_ATR,
            "trend_window": BOUCHAUD_TREND_WINDOW,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let measured = volumes(bars);
        let flows = order_flow(bars);
        let imbalance = rolling_sum(&flows, BOUCHAUD_FLOW_WINDOW);
        let standard = standardized(&imbalance, BOUCHAUD_STANDARD_WINDOW, BOUCHAUD_IMBALANCE_CAP);
        let impact = impact_ratios(&prices, &measured);
        let impact_mean = rolling_mean(&impact, BOUCHAUD_IMPACT_WINDOW);
        let trend = ema(&prices, BOUCHAUD_TREND_WINDOW);
        let stops = atr(bars, ATR_PERIOD);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < BOUCHAUD_WARMUP {
                out.push(Signal::Hold);
                continue;
            }
            match pending.take() {
                Some(Intent::Enter) if position.is_none() && bar.open > 0.0 => {
                    position = Some(Position::new(bar.open, index, bar.close, bar.high));
                }
                Some(Intent::Exit) => position = None,
                _ => {}
            }
            let flow = standard[index].unwrap_or(f64::NEG_INFINITY);
            let liquid = match impact_mean[index] {
                Some(average) if average > 0.0 => {
                    impact[index] <= BOUCHAUD_IMPACT_TOLERANCE * average
                }
                _ => true,
            };
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let stop = stops[index].unwrap_or(f64::INFINITY) * BOUCHAUD_STOP_ATR;
                    let stopped = bar.close <= held.peak_close - stop;
                    let exhausted = flow <= BOUCHAUD_EXIT_IMBALANCE;
                    if exhausted || stopped {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let above = bar.close > trend[index].unwrap_or(f64::INFINITY);
                    if flow >= BOUCHAUD_ENTRY_IMBALANCE && above && liquid {
                        Signal::Enter
                    } else {
                        Signal::Exit
                    }
                }
            };
            pending = match stance {
                Signal::Enter => Some(Intent::Enter),
                Signal::Exit => Some(Intent::Exit),
                Signal::Hold => None,
            };
            out.push(stance);
        }
        out
    }
}
