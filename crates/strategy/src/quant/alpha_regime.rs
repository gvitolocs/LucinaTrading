//! Alpha construction and regime rules from the quant literature.
//!
//! The three rules here differ in what they weigh before they trade. Grinold's composite
//! scores four factors and weights each one by how well it has recently predicted the
//! market, Lopez de Prado's triple barrier puts a profit target, a stop and an expiry on
//! every entry, and Ilmanen's regime decides how much capital a position is bought with
//! from the trend and the volatility around it.
//!
//! Every stance is replayed the way [`crate::registry::BnfRules`] replays one: the bar a
//! close forms is filled at the next bar's open, and the position is carried forward bar by
//! bar. Grinold's composite and Ilmanen's regime both size their entry, so only Lopez de
//! Prado's barrier rule trades the whole capital.

use lucina_trading_core::Bar;

use crate::indicators::{atr, closes, ema, rsi, sma, ATR_PERIOD, RSI_PERIOD};
use crate::quant::helpers::{
    correlation, efficiency_ratio, ewma_vol, log_gap, log_returns, percentile_rank_opt,
    rolling_std, standardized, unit_fraction, z_score, Intent, Position,
};
use crate::registry::{Signal, Strategy};

// ---------------------------------------------------------------------------
// Grinold's information-coefficient composite
// ---------------------------------------------------------------------------

/// Bars of the mean the displacement factor measures from.
const GRINOLD_FAST_WINDOW: usize = 20;
/// Bars of the mean a reversal is only allowed to sit above.
const GRINOLD_TREND_WINDOW: usize = 50;
/// Bars of the short mean the reversal factor measures from.
const GRINOLD_REVERSAL_WINDOW: usize = 5;
/// Bars of the return the momentum factor reads.
const GRINOLD_MOMENTUM_WINDOW: usize = 60;
/// Bars the short volatility of the momentum and compression factors is measured over.
const GRINOLD_SHORT_VOL_WINDOW: usize = 10;
/// Bars the long volatility the compression factor compares against.
const GRINOLD_LONG_VOL_WINDOW: usize = 60;
/// Bars the risk scaling of a position is measured over.
const GRINOLD_VOL_WINDOW: usize = 20;
/// Bars a factor is standardised over before the composite weighs it.
const GRINOLD_SCORE_WINDOW: usize = 60;
/// How far a standardised factor may sit from its own mean.
const GRINOLD_SCORE_LIMIT: f64 = 3.0;
/// Pairs the information coefficient is measured over.
const GRINOLD_IC_WINDOW: usize = 40;
/// Bars ahead the information coefficient scores a factor's signal.
const GRINOLD_IC_HORIZON: usize = 5;
/// Buy once the composite alpha reaches this.
const GRINOLD_ENTRY_ALPHA: f64 = 0.55;
/// Leave once the composite alpha falls to this.
const GRINOLD_EXIT_ALPHA: f64 = -0.20;
/// The trailing stop, as a multiple of the ATR below the best close since the entry.
const GRINOLD_STOP_ATR: f64 = 3.0;
/// The alpha a full-sized position is sized for.
const GRINOLD_CONVICTION_ALPHA: f64 = 1.5;
/// The weakest conviction a sized position carries.
const GRINOLD_MIN_CONVICTION: f64 = 0.25;
/// The smallest share of the volatility budget a sized position carries.
const GRINOLD_MIN_SCALE: f64 = 0.30;
/// The daily volatility a sized position is held to.
const GRINOLD_TARGET_VOL: f64 = 0.018;
/// The smallest capital fraction the rule ever asks for.
const GRINOLD_MIN_FRACTION: f64 = 0.15;
/// The weight a factor still carries while its information coefficient is unmeasured.
const GRINOLD_WEIGHT_FLOOR: f64 = 0.25;
/// How much more weight a perfect information coefficient earns over the floor.
const GRINOLD_WEIGHT_SPAN: f64 = 0.75;
/// Bars the rule needs before its slowest window is filled.
const GRINOLD_WARMUP: usize = 120;

/// `numerator` over `denominator`, `None` when the denominator is not a positive number or
/// the quotient is not finite: no factor may carry an infinite score into a correlation.
fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    if !(denominator.is_finite() && denominator > 0.0) || !numerator.is_finite() {
        return None;
    }
    let value = numerator / denominator;
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

/// How far each close sits above its mean, as a share of that mean, and `None` wherever the
/// mean is not a positive number.
fn displacement(prices: &[f64], means: &[Option<f64>]) -> Vec<Option<f64>> {
    prices
        .iter()
        .zip(means)
        .map(|(price, mean)| mean.and_then(|base| ratio(*price - base, base)))
        .collect()
}

/// The reversal factor: a stretch below the short mean is bought, but only while the price
/// still sits above its long mean, so the dip is a dip and not a collapse.
fn reversal_of(price: f64, mean: f64, trend: f64) -> f64 {
    if price > trend {
        (mean - price) / mean
    } else {
        0.0
    }
}

/// The reversal of every bar, `None` wherever either mean is missing or not positive.
fn reversal(prices: &[f64], short: &[Option<f64>], long: &[Option<f64>]) -> Vec<Option<f64>> {
    prices
        .iter()
        .zip(short.iter())
        .zip(long)
        .map(|((price, mean), trend)| match (mean, trend) {
            (Some(mean), Some(trend)) if *mean > 0.0 && *trend > 0.0 => {
                Some(reversal_of(*price, *mean, *trend))
            }
            _ => None,
        })
        .collect()
}

/// The contraction of short volatility against long volatility, so a market that has
/// quietened scores high and one that has excited scores low.
fn compression(short: &[Option<f64>], long: &[Option<f64>]) -> Vec<Option<f64>> {
    short
        .iter()
        .zip(long)
        .map(|(quiet, loud)| match (quiet, loud) {
            (Some(quiet), Some(loud)) => ratio(*loud - *quiet, *loud),
            _ => None,
        })
        .collect()
}

/// The four raw factor scores of every bar, in the order the composite weighs them: a
/// displacement from the short mean, a volatility-adjusted momentum, a reversal that only
/// counts above the long mean, and the contraction of short volatility. Each is `None`
/// wherever it cannot be measured, so nothing partial can be standardised into a signal.
fn raw_factors(prices: &[f64], returns: &[f64]) -> Vec<Vec<Option<f64>>> {
    let fast = sma(prices, GRINOLD_FAST_WINDOW);
    let trend = sma(prices, GRINOLD_TREND_WINDOW);
    let short_mean = sma(prices, GRINOLD_REVERSAL_WINDOW);
    let momentum = log_gap(prices, GRINOLD_MOMENTUM_WINDOW);
    let quiet = rolling_std(returns, GRINOLD_SHORT_VOL_WINDOW);
    let loud = rolling_std(returns, GRINOLD_LONG_VOL_WINDOW);
    let volatility = rolling_std(returns, GRINOLD_VOL_WINDOW);
    let adjusted: Vec<Option<f64>> = momentum
        .iter()
        .zip(volatility.iter())
        .map(|(gap, vol)| vol.and_then(|vol| ratio(*gap, vol)))
        .collect();
    vec![
        displacement(prices, &fast),
        adjusted,
        reversal(prices, &short_mean, &trend),
        compression(&quiet, &loud),
    ]
}

/// Each factor standardised against its own history and clamped, so a single wild bar
/// cannot dominate the composite.
fn standardised_factors(raw: &[Vec<Option<f64>>]) -> Vec<Vec<Option<f64>>> {
    raw.iter()
        .map(|factor| standardized(factor, GRINOLD_SCORE_WINDOW, GRINOLD_SCORE_LIMIT))
        .collect()
}

/// Grinold's information coefficient: the correlation between a factor's standardised score
/// and the return the market went on to make over the next five bars. The window of pairs ends
/// five bars before the bar being scored, so the score leg runs up to `end - 5` while the
/// forward-return leg runs up to `end` itself — five bars back from it, which is still the
/// past. Every pair is therefore measured, and a factor with no measured skill reports `None`
/// rather than a correlation it cannot support.
fn information_coefficient(signal: &[Option<f64>], prices: &[f64], end: usize) -> Option<f64> {
    let last = end.checked_sub(GRINOLD_IC_HORIZON)?;
    let first = last.checked_sub(GRINOLD_IC_WINDOW - 1)?;
    let mut scores = Vec::with_capacity(GRINOLD_IC_WINDOW);
    let mut forwards = Vec::with_capacity(GRINOLD_IC_WINDOW);
    for index in first..=last {
        let score = signal.get(index).copied().flatten()?;
        let from = prices.get(index)?;
        let to = prices.get(index + GRINOLD_IC_HORIZON)?;
        scores.push(score);
        forwards.push(ratio(*to - *from, *from)?);
    }
    let value = correlation(&scores, &forwards);
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

/// The weight one factor carries: the floor, plus everything its information coefficient
/// earns on top of it. A negative or unmeasured coefficient earns nothing but the floor.
fn weight_of(coefficient: f64) -> f64 {
    GRINOLD_WEIGHT_FLOOR + GRINOLD_WEIGHT_SPAN * coefficient.max(0.0)
}

/// The normalised weights of every factor, so the composite stays a weighted average rather
/// than a sum that grows with the number of factors.
fn weights(coefficients: &[f64]) -> Vec<f64> {
    let earned: Vec<f64> = coefficients.iter().copied().map(weight_of).collect();
    let total: f64 = earned.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return vec![0.0; earned.len()];
    }
    earned.iter().map(|value| value / total).collect()
}

/// The composite alpha of one bar: the weighted sum of its standardised factor scores, or
/// `None` while any factor is not measured, so a partial reading never becomes a signal.
fn composite(scores: &[Vec<Option<f64>>], weight: &[f64], index: usize) -> Option<f64> {
    let mut total = 0.0f64;
    for (score, share) in scores.iter().zip(weight) {
        let value = score.get(index).copied().flatten()?;
        total += value * share;
    }
    if total.is_finite() {
        Some(total)
    } else {
        None
    }
}

/// The IC-weighted composite alpha of every bar: each factor's standardised score times the
/// weight its recent information coefficient earns. The coefficient of a bar is measured
/// over the pairs that end five bars before it, so no weight ever reads a future bar.
fn composite_alpha(prices: &[f64], scores: &[Vec<Option<f64>>]) -> Vec<Option<f64>> {
    (0..prices.len())
        .map(|index| {
            let earned: Vec<f64> = scores
                .iter()
                .map(|score| {
                    let measured = information_coefficient(score, prices, index);
                    measured.unwrap_or(0.0)
                })
                .collect();
            let weight = weights(&earned);
            composite(scores, &weight, index)
        })
        .collect()
}

/// The capital fraction a position is bought with: the whole book while the market is quiet
/// and the alpha is strong, scaled down as volatility rises and as the reading weakens, and
/// no position at all while either is unmeasured.
fn position_fraction(alpha: Option<f64>, volatility: Option<f64>) -> f64 {
    let (Some(alpha), Some(vol)) = (alpha, volatility) else {
        return 0.0;
    };
    if vol <= 0.0 {
        return 0.0;
    }
    let conviction = (alpha / GRINOLD_CONVICTION_ALPHA).clamp(GRINOLD_MIN_CONVICTION, 1.0);
    let scale = (GRINOLD_TARGET_VOL / vol).clamp(GRINOLD_MIN_SCALE, 1.0);
    unit_fraction((conviction * scale).clamp(GRINOLD_MIN_FRACTION, 1.0))
}

/// Grinold and Kahn's composite: four factors are scored against their own history, each is
/// weighted by how well it has recently predicted the five-bar return, and the weighted sum
/// is bought while it is high and left while it is low.
#[derive(Debug, Clone, Copy)]
pub struct GrinoldIcAlpha;

impl Default for GrinoldIcAlpha {
    fn default() -> Self {
        Self
    }
}

impl Strategy for GrinoldIcAlpha {
    fn id(&self) -> &'static str {
        "grinold-ic-alpha"
    }

    fn name(&self) -> &'static str {
        "Grinold information-coefficient composite"
    }

    fn description(&self) -> &'static str {
        "buy the weighted sum of four factors while their measured skill is high"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "fast_window": GRINOLD_FAST_WINDOW,
            "trend_window": GRINOLD_TREND_WINDOW,
            "reversal_window": GRINOLD_REVERSAL_WINDOW,
            "momentum_window": GRINOLD_MOMENTUM_WINDOW,
            "short_vol_window": GRINOLD_SHORT_VOL_WINDOW,
            "long_vol_window": GRINOLD_LONG_VOL_WINDOW,
            "vol_window": GRINOLD_VOL_WINDOW,
            "score_window": GRINOLD_SCORE_WINDOW,
            "score_limit": GRINOLD_SCORE_LIMIT,
            "ic_window": GRINOLD_IC_WINDOW,
            "ic_horizon": GRINOLD_IC_HORIZON,
            "entry_alpha": GRINOLD_ENTRY_ALPHA,
            "exit_alpha": GRINOLD_EXIT_ALPHA,
            "stop_atr": GRINOLD_STOP_ATR,
            "conviction_alpha": GRINOLD_CONVICTION_ALPHA,
            "target_vol": GRINOLD_TARGET_VOL,
            "min_fraction": GRINOLD_MIN_FRACTION,
            "weight_floor": GRINOLD_WEIGHT_FLOOR,
            "weight_span": GRINOLD_WEIGHT_SPAN,
            "warmup": GRINOLD_WARMUP,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let returns = log_returns(&prices);
        let raw = raw_factors(&prices, &returns);
        let scores = standardised_factors(&raw);
        let alphas = composite_alpha(&prices, &scores);
        let stops = atr(bars, ATR_PERIOD);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < GRINOLD_WARMUP {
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
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let trailing = stops[index].unwrap_or(f64::INFINITY) * GRINOLD_STOP_ATR;
                    let stopped = bar.close <= held.peak_close - trailing;
                    let faded = alphas[index].is_some_and(|value| value <= GRINOLD_EXIT_ALPHA);
                    if faded || stopped {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let strong = alphas[index].is_some_and(|value| value >= GRINOLD_ENTRY_ALPHA);
                    if strong {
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

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let prices = closes(bars);
        let returns = log_returns(&prices);
        let raw = raw_factors(&prices, &returns);
        let scores = standardised_factors(&raw);
        let alphas = composite_alpha(&prices, &scores);
        let volatility = rolling_std(&returns, GRINOLD_VOL_WINDOW);
        let mut out = Vec::with_capacity(alphas.len());
        for (alpha, vol) in alphas.iter().zip(&volatility) {
            out.push(position_fraction(*alpha, *vol));
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// Lopez de Prado's CUSUM filter with a triple barrier
// ---------------------------------------------------------------------------

/// Bars the CUSUM threshold's volatility is measured over.
const LOPEZ_VOL_WINDOW: usize = 20;
/// How many of that volatility's standard deviations the threshold sits at.
const LOPEZ_THRESHOLD_SCALE: f64 = 1.5;
/// The threshold never falls below this, so a market that has gone quiet still has to move.
const LOPEZ_THRESHOLD_FLOOR: f64 = 0.015;
/// The volatility an entry's barriers are anchored to, never below this.
const LOPEZ_ENTRY_VOL_FLOOR: f64 = 0.01;
/// Bars of the trend average the meta filter reads.
const LOPEZ_META_WINDOW: usize = 50;
/// Bars the efficiency ratio of the path is measured over.
const LOPEZ_PATH_WINDOW: usize = 20;
/// The efficiency ratio the path has to show before a break is worth buying.
const LOPEZ_PATH_FLOOR: f64 = 0.22;
/// The RSI above which the trend is too stretched to chase.
const LOPEZ_RSI_CEILING: f64 = 78.0;
/// Bars the time barrier is set at.
const LOPEZ_TIME_BARRIER: usize = 20;
/// The profit target, as a multiple of the entry volatility over the horizon.
const LOPEZ_TAKE_PROFIT: f64 = 3.0;
/// The stop, as a multiple of the entry volatility over the horizon.
const LOPEZ_STOP_LOSS: f64 = 2.0;
/// How far below the entry price the stop may sit.
const LOPEZ_STOP_FLOOR: f64 = 0.70;
/// Bars the rule needs before its slowest window is filled.
const LOPEZ_WARMUP: usize = 50;

/// The price walls of an open position: where the profit is taken and where the loss is.
#[derive(Debug, Clone, Copy)]
struct Barrier {
    /// Close at or above this takes the profit.
    upper: f64,
    /// Close at or below this takes the loss.
    lower: f64,
}

impl Barrier {
    /// Whether this bar's close has reached either wall.
    fn touched(&self, close: f64) -> bool {
        close >= self.upper || close <= self.lower
    }
}

/// The barriers around one entry: a target and a stop both scaled by the volatility at the
/// entry and by the square root of the horizon the position is given, with the stop never
/// allowed further below the entry than a fixed share of it.
fn barriers_for(price: f64, volatility: f64) -> Barrier {
    let spread = (LOPEZ_TIME_BARRIER as f64).sqrt();
    let anchored = volatility.max(LOPEZ_ENTRY_VOL_FLOOR) * spread;
    Barrier {
        upper: price * (1.0 + LOPEZ_TAKE_PROFIT * anchored),
        lower: (price * (1.0 - LOPEZ_STOP_LOSS * anchored)).max(price * LOPEZ_STOP_FLOOR),
    }
}

/// Lopez de Prado's triple barrier: a CUSUM of returns marks the bar the market has moved
/// far enough to be worth buying, the meta filter refuses a break that is not a trend, and
/// every entry carries a profit target, a stop and an expiry.
#[derive(Debug, Clone, Copy)]
pub struct LopezCusumBarrier;

impl Default for LopezCusumBarrier {
    fn default() -> Self {
        Self
    }
}

impl Strategy for LopezCusumBarrier {
    fn id(&self) -> &'static str {
        "lopez-cusum-tb"
    }

    fn name(&self) -> &'static str {
        "CUSUM filter with a triple barrier"
    }

    fn description(&self) -> &'static str {
        "buy a cumulative move past its own volatility while the trend agrees, and leave on the target, the stop or the expiry"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "vol_window": LOPEZ_VOL_WINDOW,
            "threshold_scale": LOPEZ_THRESHOLD_SCALE,
            "threshold_floor": LOPEZ_THRESHOLD_FLOOR,
            "entry_vol_floor": LOPEZ_ENTRY_VOL_FLOOR,
            "meta_window": LOPEZ_META_WINDOW,
            "path_window": LOPEZ_PATH_WINDOW,
            "path_floor": LOPEZ_PATH_FLOOR,
            "rsi_ceiling": LOPEZ_RSI_CEILING,
            "time_barrier": LOPEZ_TIME_BARRIER,
            "take_profit": LOPEZ_TAKE_PROFIT,
            "stop_loss": LOPEZ_STOP_LOSS,
            "stop_floor": LOPEZ_STOP_FLOOR,
            "warmup": LOPEZ_WARMUP,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let returns = log_returns(&prices);
        let volatility = ewma_vol(&returns, LOPEZ_VOL_WINDOW);
        let trend = ema(&prices, LOPEZ_META_WINDOW);
        let path = efficiency_ratio(&prices, LOPEZ_PATH_WINDOW);
        let stretched = rsi(&prices, RSI_PERIOD);
        let mut position: Option<Position> = None;
        let mut walls: Option<Barrier> = None;
        let mut pending: Option<Intent> = None;
        let mut climbing = 0.0f64;
        let mut slumping = 0.0f64;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < LOPEZ_WARMUP {
                out.push(Signal::Hold);
                continue;
            }
            match pending.take() {
                Some(Intent::Enter) if position.is_none() && bar.open > 0.0 => {
                    position = Some(Position::new(bar.open, index, bar.close, bar.high));
                    walls = Some(barriers_for(bar.open, volatility[index]));
                }
                Some(Intent::Exit) => {
                    position = None;
                    walls = None;
                }
                _ => {}
            }
            // The CUSUM of this bar's return: the moves that have not yet been claimed by a
            // break, carried forward and reset the moment one is.
            let change = returns[index];
            climbing = (climbing + change).max(0.0);
            slumping = (slumping + change).min(0.0);
            let scaled = LOPEZ_THRESHOLD_SCALE * volatility[index];
            let threshold = scaled.max(LOPEZ_THRESHOLD_FLOOR);
            let climbed = climbing >= threshold;
            let slumped = slumping <= -threshold;
            if climbed {
                climbing = 0.0;
            }
            if slumped {
                slumping = 0.0;
            }
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let expired = held.held(index) >= LOPEZ_TIME_BARRIER;
                    let walled = walls.is_some_and(|walls| walls.touched(bar.close));
                    let lost = slumped && trend[index].is_some_and(|line| bar.close < line);
                    if expired || walled || lost {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let above = trend[index].is_some_and(|line| bar.close > line);
                    let trending = path[index].is_some_and(|value| value >= LOPEZ_PATH_FLOOR);
                    let room = stretched[index].is_some_and(|value| value < LOPEZ_RSI_CEILING);
                    if climbed && above && trending && room {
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
// Ilmanen's regime allocation
// ---------------------------------------------------------------------------

/// Bars the regime volatility is measured over.
const ILMANEN_VOL_WINDOW: usize = 20;
/// Bars a bar's volatility is ranked against its own history over.
const ILMANEN_RANK_WINDOW: usize = 120;
/// Bars of the long average the regime is read against.
const ILMANEN_TREND_WINDOW: usize = 200;
/// Bars the long average is compared against to say whether it rises.
const ILMANEN_TREND_LAG: usize = 20;
/// Bars of the short average a trend position is bought over.
const ILMANEN_ENTRY_WINDOW: usize = 20;
/// Bars the range score is measured over.
const ILMANEN_RANGE_WINDOW: usize = 50;
/// The volatility rank above which the market is too stressed to own.
const ILMANEN_WILD_RANK: f64 = 0.85;
/// The volatility rank at or below which the market is calm enough to own.
const ILMANEN_CALM_RANK: f64 = 0.80;
/// The range score a dip has to reach before it is bought.
const ILMANEN_RANGE_BUY: f64 = -1.50;
/// The range score a dip is taken profit at.
const ILMANEN_RANGE_SELL: f64 = 0.20;
/// How far below the long average a range buy may still sit.
const ILMANEN_RANGE_FLOOR: f64 = 0.90;
/// How far below the entry price a range position is stopped out.
const ILMANEN_RANGE_STOP: f64 = 0.91;
/// The trailing stop of a trend position, as a multiple of the ATR below its best close.
const ILMANEN_TREND_STOP_ATR: f64 = 3.5;
/// The capital fraction a trend position is bought with.
const ILMANEN_TREND_FRACTION: f64 = 1.0;
/// The capital fraction a range position is bought with.
const ILMANEN_RANGE_FRACTION: f64 = 0.65;
/// The capital fraction a market the rule will not own is left with.
const ILMANEN_ASIDE_FRACTION: f64 = 0.0;
/// Bars the rule needs before its slowest window is filled.
const ILMANEN_WARMUP: usize = 200;

/// Which book the rule trades at a bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Regime {
    /// Above a rising long average with volatility in its normal range.
    Trend,
    /// A dip the long average still supports, bought for the revert.
    Range,
    /// Volatility in the top of its own history with the price below the long average.
    Stressed,
    /// Nothing yet: the long average has not filled, or none of the three agrees.
    Quiet,
}

/// What the rule reads at a bar: the book it belongs to, and the range score the exits use.
#[derive(Debug, Clone, Copy)]
struct Reading {
    /// The book this bar's close belongs to.
    regime: Regime,
    /// How stretched the close is against its own range, `None` while the window has not
    /// filled.
    score: Option<f64>,
}

/// Every bar's reading: the regime it sits in, decided by the long average, whether that
/// average rises, where the bar's volatility sits in its own history, and how stretched the
/// close is against its own range.
fn readings(bars: &[Bar]) -> Vec<Reading> {
    let prices = closes(bars);
    let returns = log_returns(&prices);
    let volatility = rolling_std(&returns, ILMANEN_VOL_WINDOW);
    let trend = sma(&prices, ILMANEN_TREND_WINDOW);
    let entry = sma(&prices, ILMANEN_ENTRY_WINDOW);
    (0..prices.len())
        .map(|index| {
            let close = prices[index];
            let score = z_score(&prices, index, ILMANEN_RANGE_WINDOW);
            let rank = percentile_rank_opt(&volatility, index, ILMANEN_RANK_WINDOW);
            let earlier = index
                .checked_sub(ILMANEN_TREND_LAG)
                .and_then(|prior| trend.get(prior).copied().flatten());
            let long = trend[index];
            let rising = long.is_some_and(|now| earlier.is_some_and(|then| now > then));
            let wild = rank.is_some_and(|value| value > ILMANEN_WILD_RANK);
            let calm = rank.is_some_and(|value| value <= ILMANEN_CALM_RANK);
            let above = long.is_some_and(|value| close > value);
            let below = long.is_some_and(|value| close < value);
            let stretched = score.is_some_and(|value| value <= ILMANEN_RANGE_BUY);
            let floor = long.unwrap_or(f64::INFINITY) * ILMANEN_RANGE_FLOOR;
            let trigger = entry[index].is_some_and(|value| close > value);
            let regime = if wild && below {
                Regime::Stressed
            } else if above && rising && calm && trigger {
                Regime::Trend
            } else if stretched && close >= floor {
                Regime::Range
            } else {
                Regime::Quiet
            };
            Reading { regime, score }
        })
        .collect()
}

/// Ilmanen's regime allocation: the long average and the volatility around it decide which
/// book a bar belongs to, how much capital the book is bought with, and which exits it
/// answers to. A stressed market is stood aside from entirely.
#[derive(Debug, Clone, Copy)]
pub struct IlmanenRegime;

impl Default for IlmanenRegime {
    fn default() -> Self {
        Self
    }
}

impl Strategy for IlmanenRegime {
    fn id(&self) -> &'static str {
        "ilmanen-regime"
    }

    fn name(&self) -> &'static str {
        "Regime allocation"
    }

    fn description(&self) -> &'static str {
        "ride the long trend at full size, buy the dips below it at reduced size, and stand aside while volatility is stressed"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "vol_window": ILMANEN_VOL_WINDOW,
            "rank_window": ILMANEN_RANK_WINDOW,
            "trend_window": ILMANEN_TREND_WINDOW,
            "trend_lag": ILMANEN_TREND_LAG,
            "entry_window": ILMANEN_ENTRY_WINDOW,
            "range_window": ILMANEN_RANGE_WINDOW,
            "wild_rank": ILMANEN_WILD_RANK,
            "calm_rank": ILMANEN_CALM_RANK,
            "range_buy": ILMANEN_RANGE_BUY,
            "range_sell": ILMANEN_RANGE_SELL,
            "range_floor": ILMANEN_RANGE_FLOOR,
            "range_stop": ILMANEN_RANGE_STOP,
            "trend_stop_atr": ILMANEN_TREND_STOP_ATR,
            "trend_fraction": ILMANEN_TREND_FRACTION,
            "range_fraction": ILMANEN_RANGE_FRACTION,
            "aside_fraction": ILMANEN_ASIDE_FRACTION,
            "warmup": ILMANEN_WARMUP,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let books = readings(bars);
        let stops = atr(bars, ATR_PERIOD);
        let mut position: Option<Position> = None;
        let mut riding = false;
        let mut pending: Option<Intent> = None;
        let mut pending_book = Regime::Quiet;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < ILMANEN_WARMUP {
                out.push(Signal::Hold);
                continue;
            }
            match pending.take() {
                Some(Intent::Enter) if position.is_none() && bar.open > 0.0 => {
                    position = Some(Position::new(bar.open, index, bar.close, bar.high));
                    riding = pending_book == Regime::Trend;
                }
                Some(Intent::Exit) => {
                    position = None;
                    riding = false;
                }
                _ => {}
            }
            let book = books[index].regime;
            let reverted = books[index]
                .score
                .is_some_and(|value| value >= ILMANEN_RANGE_SELL);
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let trailing = stops[index].unwrap_or(f64::INFINITY) * ILMANEN_TREND_STOP_ATR;
                    let stopped = bar.close <= held.peak_close - trailing;
                    // A stressed market is stood aside from entirely: a trend position does
                    // not ride through a deleveraging regime, and neither does a range one.
                    let stressed = book == Regime::Stressed;
                    let gave_back = reverted || bar.close <= held.price * ILMANEN_RANGE_STOP;
                    let ended = stopped || stressed || (!riding && gave_back);
                    if ended {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    if book == Regime::Trend || book == Regime::Range {
                        Signal::Enter
                    } else {
                        Signal::Exit
                    }
                }
            };
            pending_book = book;
            pending = match stance {
                Signal::Enter => Some(Intent::Enter),
                Signal::Exit => Some(Intent::Exit),
                Signal::Hold => None,
            };
            out.push(stance);
        }
        out
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let books = readings(bars);
        let mut out = Vec::with_capacity(books.len());
        for reading in &books {
            let fraction = match reading.regime {
                Regime::Trend => ILMANEN_TREND_FRACTION,
                Regime::Range => ILMANEN_RANGE_FRACTION,
                Regime::Stressed | Regime::Quiet => ILMANEN_ASIDE_FRACTION,
            };
            out.push(unit_fraction(fraction));
        }
        Some(out)
    }
}
