//! Trend and volatility rules from the quant literature.
//!
//! Every rule here replays the bars the way [`crate::registry::BnfRules`] does: the stance
//! a bar's close forms is filled at the *next* bar's open, and the position the rule
//! believes it holds is carried forward bar by bar. Nothing reads a bar it has not seen, so
//! a prefix of the same series always yields the same stances, and a market that never
//! moves never finds a trade.
//!
//! The rules that size their entry implement `Strategy::target_fractions`; the rest are
//! all-in/all-out and leave the trait default in place.

use lucina_trading_core::Bar;

use crate::indicators::{
    atr, closes, donchian, ema, macd, ATR_PERIOD, MACD_FAST, MACD_SIGNAL, MACD_SLOW,
};
use crate::quant::helpers::{
    ewma_vol, garch_variance, log_gap, log_returns, mean_and_std, parkinson_vol, rolling_skewness,
    unit_fraction, variance_widening, Intent, Position,
};
use crate::registry::{Signal, Strategy};

/// The short range volatility against the long one, so a breakout can be judged against
/// the range the market has been trading. One when the long window has no range to compare
/// with: a market that never moved is neither quiet nor loud.
fn range_ratio(short: f64, long: f64) -> f64 {
    if long > 0.0 {
        short / long
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// Carver's volatility-targeted trend
// ---------------------------------------------------------------------------

/// The three crossovers Carver averages: fast window, slow window, volatility multiple.
const CARVER_HORIZONS: [(usize, usize, f64); 3] = [(8, 32, 3.2), (16, 64, 2.2), (32, 128, 1.5)];
/// Bars the volatility the forecasts are scaled by is measured over.
const CARVER_VOL_WINDOW: usize = 36;
/// A single horizon never counts for more than this many volatility units.
const CARVER_CAP: f64 = 20.0;
/// The averaged forecast is scaled by this before the cap, so three weak horizons can
/// still add up to a trade.
const CARVER_DISCOVERY: f64 = 1.15;
/// Buy once the combined forecast is at least this many volatility units.
const CARVER_ENTRY: f64 = 3.0;
/// Leave once the forecast stops pointing up.
const CARVER_EXIT: f64 = 0.0;
/// A trailing stop this many ATR below the best close seen since the entry.
const CARVER_STOP_ATR: f64 = 3.0;
/// The daily volatility the position is sized to carry.
const CARVER_TARGET_DAILY_VOL: f64 = 0.016;
/// Never deploy less than this share of the capital, however quiet the market is.
const CARVER_MIN_FRACTION: f64 = 0.15;
/// Bars the rule needs before its slowest horizon is filled.
const CARVER_WARMUP: usize = 128;

/// The averaged forecast at every bar: each horizon contributes the distance between its
/// two exponentials in units of the market's own volatility, and the bar reports a number
/// only once all three horizons have something to say.
fn combined_forecast(prices: &[f64]) -> Vec<f64> {
    let volatility = ewma_vol(&log_returns(prices), CARVER_VOL_WINDOW);
    let horizons = CARVER_HORIZONS.len() as f64;
    let mut totals = vec![0.0f64; prices.len()];
    let mut counted = vec![0usize; prices.len()];
    for (fast_window, slow_window, scalar) in CARVER_HORIZONS {
        let fast = ema(prices, fast_window);
        let slow = ema(prices, slow_window);
        for index in 0..prices.len() {
            let (Some(fast), Some(slow)) = (fast[index], slow[index]) else {
                continue;
            };
            let vol = volatility[index];
            if !vol.is_finite() || vol <= 0.0 {
                continue;
            }
            let term = ((fast - slow) / vol * scalar).clamp(-CARVER_CAP, CARVER_CAP);
            totals[index] += term;
            counted[index] += 1;
        }
    }
    (0..prices.len())
        .map(|index| {
            if counted[index] != CARVER_HORIZONS.len() {
                return 0.0;
            }
            let blended = totals[index] / horizons * CARVER_DISCOVERY;
            blended.clamp(-CARVER_CAP, CARVER_CAP)
        })
        .collect()
}

/// Carver's trend follower: three exponential crossovers measured in units of the market's
/// own volatility, averaged into one forecast, and sized so the position carries a constant
/// share of risk rather than a constant share of the capital.
#[derive(Debug, Clone, Copy)]
pub struct CarverVolTrend;

impl Default for CarverVolTrend {
    fn default() -> Self {
        Self
    }
}

impl Strategy for CarverVolTrend {
    fn id(&self) -> &'static str {
        "carver-vol-trend"
    }

    fn name(&self) -> &'static str {
        "Carver volatility-targeted trend"
    }

    fn description(&self) -> &'static str {
        "long while volatility-scaled crossovers agree, sized to a constant share of risk"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "vol_window": CARVER_VOL_WINDOW,
            "entry_forecast": CARVER_ENTRY,
            "exit_forecast": CARVER_EXIT,
            "stop_atr": CARVER_STOP_ATR,
            "target_daily_vol": CARVER_TARGET_DAILY_VOL,
            "min_fraction": CARVER_MIN_FRACTION,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let forecasts = combined_forecast(&prices);
        let stops = atr(bars, ATR_PERIOD);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < CARVER_WARMUP {
                out.push(Signal::Hold);
                continue;
            }
            // Yesterday's decision fills at today's open, which is all the future the rule
            // is allowed to know about.
            match pending.take() {
                Some(Intent::Enter) if position.is_none() && bar.open > 0.0 => {
                    position = Some(Position::new(bar.open, index, bar.close, bar.high));
                }
                Some(Intent::Exit) => position = None,
                _ => {}
            }
            let forecast = forecasts[index];
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let trail = stops[index].unwrap_or(f64::INFINITY) * CARVER_STOP_ATR;
                    if forecast <= CARVER_EXIT || bar.close <= held.peak_close - trail {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    if forecast >= CARVER_ENTRY {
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

    /// The share of the capital the position carries: the volatility target divided by the
    /// volatility the market is actually moving, softened by how strongly the forecast
    /// points, and floored so a quiet market still gets a position rather than none.
    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let prices = closes(bars);
        let volatility = ewma_vol(&log_returns(&prices), CARVER_VOL_WINDOW);
        let forecasts = combined_forecast(&prices);
        Some(
            (0..bars.len())
                .map(|index| {
                    let vol = volatility[index];
                    let scale = if vol > 0.0 {
                        (CARVER_TARGET_DAILY_VOL / vol).min(1.0)
                    } else {
                        0.0
                    };
                    let conviction = (forecasts[index].abs() / CARVER_ENTRY).clamp(0.0, 1.0);
                    let stake = scale * conviction;
                    unit_fraction(stake.clamp(CARVER_MIN_FRACTION, 1.0))
                })
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------------
// Tsay's GARCH volatility regime
// ---------------------------------------------------------------------------

/// GARCH(1,1) persistence of the shock term.
const TSAY_ARCH: f64 = 0.08;
/// GARCH(1,1) persistence of the conditional variance.
const TSAY_GARCH: f64 = 0.88;
/// The share of the unconditional variance the recursion is anchored to.
const TSAY_OMEGA: f64 = 0.04;
/// Returns the recursion is seeded with before it starts updating.
const TSAY_SEED_WINDOW: usize = 20;
/// Bars the anchor variance is measured over.
const TSAY_ANCHOR_WINDOW: usize = 60;
/// Bars the short range volatility is measured over.
const TSAY_PARKINSON_SHORT: usize = 10;
/// Bars the long range volatility is measured over.
const TSAY_PARKINSON_LONG: usize = 60;
/// Below this share of the long range volatility the market counts as quiet.
const TSAY_QUIET_RATIO: f64 = 0.92;
/// Below this share of the long-run variance the recursion counts as quiet.
const TSAY_QUIET_GARCH: f64 = 0.95;
/// A return this many conditional sigmas up wakes the market.
const TSAY_WAKE_SIGMAS: f64 = 0.8;
/// Bars behind the breakout high the close must reach.
const TSAY_BREAKOUT_WINDOW: usize = 15;
/// How close to that high counts as the break.
const TSAY_BREAKOUT_TOLERANCE: f64 = 0.985;
/// Bars of the trend the close must sit above to be bought.
const TSAY_TREND_WINDOW: usize = 20;
/// Bars of the trend whose loss ends the trade.
const TSAY_EXIT_TREND_WINDOW: usize = 50;
/// Above this many long-run sigmas the conditional variance means stress, not calm.
const TSAY_STRESS_SIGMAS: f64 = 2.2;
/// The stop, as a multiple of the conditional volatility.
const TSAY_STOP_ATR: f64 = 2.8;
/// The stop is never tighter than this share of the price.
const TSAY_STOP_FLOOR: f64 = 0.05;
/// Nor wider than this.
const TSAY_STOP_CEILING: f64 = 0.22;
/// The daily volatility the position is sized to carry.
const TSAY_TARGET_DAILY_VOL: f64 = 0.018;
/// The conditional volatility is never divided by less than this.
const TSAY_VOL_FLOOR: f64 = 0.005;
/// Never deploy less than this share of the capital.
const TSAY_MIN_FRACTION: f64 = 0.20;
/// Bars the rule needs before its slowest window is filled.
const TSAY_WARMUP: usize = 60;

/// The volatility behind a variance series: the square root of each estimate, floored at
/// zero so a recursion that undershoots cannot produce a non-finite number.
fn volatility_of(variance: &[f64]) -> Vec<f64> {
    variance.iter().map(|value| value.max(0.0).sqrt()).collect()
}

/// Realised volatility over `window` bars, widening to every return seen so far while the
/// window is still filling, so the comparison has a number from the first bar.
fn expanding_volatility(returns: &[f64], window: usize) -> Vec<f64> {
    volatility_of(&variance_widening(returns, window))
}

/// The conditional volatility of a return series: the square root of the GARCH recursion.
fn garch_volatility(returns: &[f64]) -> Vec<f64> {
    let variance = garch_variance(
        returns,
        TSAY_SEED_WINDOW,
        TSAY_ANCHOR_WINDOW,
        TSAY_ARCH,
        TSAY_GARCH,
        TSAY_OMEGA,
    );
    volatility_of(&variance)
}

/// Tsay's volatility-regime breakout: the conditional variance is read against the realised
/// range volatility, and a market that was quiet and then wakes up with a range breakout is
/// bought while the trend still agrees.
#[derive(Debug, Clone, Copy)]
pub struct TsayGarchVol;

impl Default for TsayGarchVol {
    fn default() -> Self {
        Self
    }
}

impl Strategy for TsayGarchVol {
    fn id(&self) -> &'static str {
        "tsay-garch-vol"
    }

    fn name(&self) -> &'static str {
        "Tsay GARCH volatility regime"
    }

    fn description(&self) -> &'static str {
        "long a quiet market that wakes up on a range break, sized to its conditional variance"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "arch": TSAY_ARCH,
            "garch": TSAY_GARCH,
            "omega": TSAY_OMEGA,
            "seed_window": TSAY_SEED_WINDOW,
            "anchor_window": TSAY_ANCHOR_WINDOW,
            "quiet_ratio": TSAY_QUIET_RATIO,
            "wake_sigmas": TSAY_WAKE_SIGMAS,
            "breakout_window": TSAY_BREAKOUT_WINDOW,
            "trend_window": TSAY_TREND_WINDOW,
            "stress_sigmas": TSAY_STRESS_SIGMAS,
            "stop_atr": TSAY_STOP_ATR,
            "target_daily_vol": TSAY_TARGET_DAILY_VOL,
            "min_fraction": TSAY_MIN_FRACTION,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let returns = log_returns(&prices);
        let conditional = garch_volatility(&returns);
        let realised = expanding_volatility(&returns, TSAY_ANCHOR_WINDOW);
        let short_range = parkinson_vol(bars, TSAY_PARKINSON_SHORT);
        let long_range = parkinson_vol(bars, TSAY_PARKINSON_LONG);
        let trend = ema(&prices, TSAY_TREND_WINDOW);
        let exit_trend = ema(&prices, TSAY_EXIT_TREND_WINDOW);
        let ceiling = donchian(bars, TSAY_BREAKOUT_WINDOW).upper;
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < TSAY_WARMUP {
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
            let quiet = range_ratio(short_range[index], long_range[index]) < TSAY_QUIET_RATIO
                || conditional[index] < realised[index] * TSAY_QUIET_GARCH;
            let awake = returns[index] > TSAY_WAKE_SIGMAS * conditional[index];
            let reach = ceiling[index].unwrap_or(f64::INFINITY);
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let stress = conditional[index] > TSAY_STRESS_SIGMAS * realised[index]
                        && returns[index] < 0.0;
                    let stop = (TSAY_STOP_ATR * conditional[index])
                        .clamp(TSAY_STOP_FLOOR, TSAY_STOP_CEILING);
                    let stopped = bar.close <= held.peak_close * (1.0 - stop);
                    let trend_lost = bar.close < exit_trend[index].unwrap_or(f64::NEG_INFINITY);
                    if stress || stopped || trend_lost {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let breakout = bar.close >= TSAY_BREAKOUT_TOLERANCE * reach;
                    let above = bar.close > trend[index].unwrap_or(f64::INFINITY);
                    if quiet && awake && breakout && above {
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

    /// The share of the capital the position carries: the volatility target over the
    /// conditional variance the recursion reports, floored so a collapsed estimate still
    /// buys something rather than nothing.
    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let conditional = garch_volatility(&log_returns(&closes(bars)));
        Some(
            conditional
                .iter()
                .map(|vol| {
                    let scaled = TSAY_TARGET_DAILY_VOL / vol.max(TSAY_VOL_FLOOR);
                    unit_fraction(scaled.clamp(TSAY_MIN_FRACTION, 1.0))
                })
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------------
// Thorp's shrinkage Kelly momentum
// ---------------------------------------------------------------------------

/// Bars of the fast momentum the entry needs.
const THORP_FAST: usize = 63;
/// Bars of the slow momentum the entry needs.
const THORP_SLOW: usize = 126;
/// Returns the Kelly stake is measured over.
const THORP_STAT_WINDOW: usize = 90;
/// How far the estimate is shrunk toward zero, as a share of its standard error.
const THORP_SHRINKAGE: f64 = 0.5;
/// The fraction of full Kelly the rule is allowed to bet.
const THORP_KELLY_FRACTION: f64 = 0.25;
/// Below this the stake is too small to be worth the friction.
const THORP_ENTRY_KELLY: f64 = 0.05;
/// A close this far below the best close since the entry ends the trade.
const THORP_EXIT_DRAWDOWN: f64 = 0.88;
/// Never deploy less than this share of the capital.
const THORP_MIN_FRACTION: f64 = 0.15;
/// A variance this small is treated as no variance at all.
const THORP_VARIANCE_FLOOR: f64 = 1e-6;
/// Bars the rule needs before the slow momentum is covered.
const THORP_WARMUP: usize = 127;

/// Fractional Kelly at every bar: the growth-optimal share of the capital, shrunk by the
/// standard error of the sample mean so a short history bets small, and clamped so no
/// leverage is implied however good the sample looks.
fn kelly_fractions(returns: &[f64]) -> Vec<f64> {
    (0..returns.len())
        .map(|index| {
            let Some((centre, spread)) = mean_and_std(returns, index, THORP_STAT_WINDOW) else {
                return 0.0;
            };
            let samples = (index + 1).min(THORP_STAT_WINDOW) as f64;
            let edge = (centre - THORP_SHRINKAGE * spread / samples.sqrt()).max(0.0);
            let variance = (spread * spread).max(THORP_VARIANCE_FLOOR);
            let stake = THORP_KELLY_FRACTION * edge / variance;
            unit_fraction(stake)
        })
        .collect()
}

/// Thorp's shrinkage Kelly momentum: the growth-optimal share of the capital, discounted
/// until the sample is long enough to trust it, traded on a two-speed momentum signal.
#[derive(Debug, Clone, Copy)]
pub struct ThorpKellyMomentum;

impl Default for ThorpKellyMomentum {
    fn default() -> Self {
        Self
    }
}

impl Strategy for ThorpKellyMomentum {
    fn id(&self) -> &'static str {
        "thorp-kelly-mom"
    }

    fn name(&self) -> &'static str {
        "Thorp shrinkage Kelly momentum"
    }

    fn description(&self) -> &'static str {
        "long while two-speed momentum holds and the shrunk Kelly stake is worth betting"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "fast": THORP_FAST,
            "slow": THORP_SLOW,
            "stat_window": THORP_STAT_WINDOW,
            "shrinkage": THORP_SHRINKAGE,
            "kelly_fraction": THORP_KELLY_FRACTION,
            "entry_kelly": THORP_ENTRY_KELLY,
            "exit_drawdown": THORP_EXIT_DRAWDOWN,
            "min_fraction": THORP_MIN_FRACTION,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let returns = log_returns(&prices);
        let stakes = kelly_fractions(&returns);
        let fast = log_gap(&prices, THORP_FAST);
        let slow = log_gap(&prices, THORP_SLOW);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < THORP_WARMUP {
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
                    let drawdown = bar.close <= held.peak_close * THORP_EXIT_DRAWDOWN;
                    if fast[index] <= 0.0 || stakes[index] <= 0.0 || drawdown {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let momentum = fast[index] > 0.0 && slow[index] > 0.0;
                    if momentum && stakes[index] >= THORP_ENTRY_KELLY {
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

    /// The share of the capital the position carries: the shrunk Kelly stake itself,
    /// floored so a thin edge still gets a position rather than none.
    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let stakes = kelly_fractions(&log_returns(&closes(bars)));
        let mut out = Vec::with_capacity(stakes.len());
        for stake in stakes {
            out.push(unit_fraction(stake.clamp(THORP_MIN_FRACTION, 1.0)));
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// Elder's triple screen
// ---------------------------------------------------------------------------

/// Bars of the long exponential that reads the tide.
const ELDER_TIDE_WINDOW: usize = 26;
/// Bars back the tide is compared with, so it has to be rising.
const ELDER_TIDE_LAG: usize = 5;
/// Bars of the short exponential the wave is measured against.
const ELDER_WAVE_WINDOW: usize = 10;
/// Bars behind the breakout high the close must reach.
const ELDER_BREAKOUT_WINDOW: usize = 20;
/// How close to that high counts as the wave turning up.
const ELDER_BREAKOUT_TOLERANCE: f64 = 0.97;
/// The trailing stop, as a multiple of the ATR below the best high since the entry.
const ELDER_STOP_ATR: f64 = 2.5;
/// Below this share of the tide the position is abandoned.
const ELDER_TIDE_EXIT_TOLERANCE: f64 = 0.97;
/// The share of the capital a trade is allowed to put at risk.
const ELDER_RISK_BUDGET: f64 = 0.02;
/// The stop is never tighter than this share of the price.
const ELDER_STOP_FLOOR: f64 = 0.02;
/// Nor wider than this.
const ELDER_STOP_CEILING: f64 = 0.25;
/// Never deploy less than this share of the capital.
const ELDER_MIN_FRACTION: f64 = 0.15;
/// Bars the rule needs before the tide and the histogram are both measurable.
const ELDER_WARMUP: usize = 35;

/// Elder-Livermore's triple screen: the tide is a rising long exponential with a widening
/// MACD histogram, the wave is a short-term turn up through the recent high, and the risk
/// is whatever the stop allows the position to carry.
#[derive(Debug, Clone, Copy)]
pub struct ElderTripleScreen;

impl Default for ElderTripleScreen {
    fn default() -> Self {
        Self
    }
}

impl Strategy for ElderTripleScreen {
    fn id(&self) -> &'static str {
        "elder-triple"
    }

    fn name(&self) -> &'static str {
        "Elder-Livermore triple screen"
    }

    fn description(&self) -> &'static str {
        "buy the wave only while the tide rises, sized so the stop risks a fixed share"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "tide_window": ELDER_TIDE_WINDOW,
            "tide_lag": ELDER_TIDE_LAG,
            "wave_window": ELDER_WAVE_WINDOW,
            "breakout_window": ELDER_BREAKOUT_WINDOW,
            "breakout_tolerance": ELDER_BREAKOUT_TOLERANCE,
            "stop_atr": ELDER_STOP_ATR,
            "tide_exit_tolerance": ELDER_TIDE_EXIT_TOLERANCE,
            "risk_budget": ELDER_RISK_BUDGET,
            "min_fraction": ELDER_MIN_FRACTION,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let tide = ema(&prices, ELDER_TIDE_WINDOW);
        let wave = ema(&prices, ELDER_WAVE_WINDOW);
        let histogram = macd(&prices, MACD_FAST, MACD_SLOW, MACD_SIGNAL).histogram;
        let ceiling = donchian(bars, ELDER_BREAKOUT_WINDOW).upper;
        let stops = atr(bars, ATR_PERIOD);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < ELDER_WARMUP {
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
            let tide_now = tide[index].unwrap_or(f64::NEG_INFINITY);
            let tide_before = index
                .checked_sub(ELDER_TIDE_LAG)
                .and_then(|prior| tide[prior])
                .unwrap_or(f64::INFINITY);
            let histogram_now = histogram[index].unwrap_or(f64::NEG_INFINITY);
            let histogram_before = index
                .checked_sub(1)
                .and_then(|prior| histogram[prior])
                .unwrap_or(f64::INFINITY);
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let stop = stops[index].unwrap_or(f64::INFINITY) * ELDER_STOP_ATR;
                    let stopped = bar.close <= held.peak_high - stop;
                    let tide_lost = bar.close < tide_now * ELDER_TIDE_EXIT_TOLERANCE;
                    if stopped || tide_lost {
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let tide_up = tide_now > tide_before && histogram_now > histogram_before;
                    let wave_up = bar.close > wave[index].unwrap_or(f64::INFINITY);
                    let reach = ceiling[index].unwrap_or(f64::INFINITY);
                    let turning = bar.close >= ELDER_BREAKOUT_TOLERANCE * reach;
                    if tide_up && wave_up && turning {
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

    /// The share of the capital the position carries: the risk budget divided by the stop
    /// distance, so a tight stop buys more and a wide one buys less, and the two together
    /// never risk more than the budget.
    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        let prices = closes(bars);
        let stops = atr(bars, ATR_PERIOD);
        Some(
            (0..bars.len())
                .map(|index| {
                    let close = prices[index];
                    let reach = if close > 0.0 {
                        ELDER_STOP_ATR * stops[index].unwrap_or(0.0) / close
                    } else {
                        ELDER_STOP_CEILING
                    };
                    let distance = reach.clamp(ELDER_STOP_FLOOR, ELDER_STOP_CEILING);
                    let stake = ELDER_RISK_BUDGET / distance;
                    unit_fraction(stake.clamp(ELDER_MIN_FRACTION, 1.0))
                })
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------------
// Taleb's convex tail harvester
// ---------------------------------------------------------------------------

/// Bars behind the breakout high the close must clear.
const TALEB_BREAKOUT_WINDOW: usize = 55;
/// Bars the short range volatility is measured over.
const TALEB_PARKINSON_SHORT: usize = 10;
/// Bars the long range volatility is measured over.
const TALEB_PARKINSON_LONG: usize = 30;
/// Below this share of the long range volatility the breakout is not worth chasing.
const TALEB_PARKINSON_FLOOR: f64 = 0.90;
/// A window this negatively skewed is a crash rather than a convexity.
const TALEB_SKEW_FLOOR: f64 = -0.25;
/// The initial stop sits this many ATR below the entry.
const TALEB_INITIAL_ATR: f64 = 1.5;
/// This many ATR of profit turn the initial stop into a ratchet.
const TALEB_RATCHET_ATR: f64 = 2.0;
/// The ratchet trails the best close by this many ATR.
const TALEB_TRAILING_ATR: f64 = 4.0;
/// Bars the rule waits after a stop before it looks for another breakout.
const TALEB_COOLDOWN_BARS: usize = 3;
/// Bars the rule needs before a breakout can be judged against the channel.
const TALEB_WARMUP: usize = 56;

/// Taleb's convex tail harvester: buy a range breakout only while the range is expanding and
/// the recent returns are not negatively skewed, then let the winner run behind a ratchet
/// that only ever moves up. The payoff is asymmetric by construction, a tight initial stop
/// against an uncapped trail, so the entry is full capital and no fraction is reported.
#[derive(Debug, Clone, Copy)]
pub struct TalebConvexTail;

impl Default for TalebConvexTail {
    fn default() -> Self {
        Self
    }
}

impl Strategy for TalebConvexTail {
    fn id(&self) -> &'static str {
        "taleb-convex-tail"
    }

    fn name(&self) -> &'static str {
        "Taleb-Wilmott convex tail harvester"
    }

    fn description(&self) -> &'static str {
        "buy a range-expanding breakout and ride it behind a ratcheting stop, no profit cap"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "breakout_window": TALEB_BREAKOUT_WINDOW,
            "parkinson_short": TALEB_PARKINSON_SHORT,
            "parkinson_long": TALEB_PARKINSON_LONG,
            "parkinson_floor": TALEB_PARKINSON_FLOOR,
            "skew_floor": TALEB_SKEW_FLOOR,
            "initial_atr": TALEB_INITIAL_ATR,
            "ratchet_atr": TALEB_RATCHET_ATR,
            "trailing_atr": TALEB_TRAILING_ATR,
            "cooldown_bars": TALEB_COOLDOWN_BARS,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        let prices = closes(bars);
        let ceiling = donchian(bars, TALEB_BREAKOUT_WINDOW).upper;
        let short_range = parkinson_vol(bars, TALEB_PARKINSON_SHORT);
        let long_range = parkinson_vol(bars, TALEB_PARKINSON_LONG);
        let skew = rolling_skewness(&log_returns(&prices), TALEB_PARKINSON_SHORT);
        let stops = atr(bars, ATR_PERIOD);
        let mut position: Option<Position> = None;
        let mut pending: Option<Intent> = None;
        let mut ready_at = 0usize;
        let mut entry_range = 0.0f64;
        let mut stop = f64::NEG_INFINITY;
        let mut out = Vec::with_capacity(bars.len());
        for (index, bar) in bars.iter().enumerate() {
            if index + 1 < TALEB_WARMUP {
                out.push(Signal::Hold);
                continue;
            }
            match pending.take() {
                Some(Intent::Enter) if position.is_none() && bar.open > 0.0 => {
                    entry_range = stops[index].unwrap_or(0.0);
                    stop = bar.open - TALEB_INITIAL_ATR * entry_range;
                    position = Some(Position::new(bar.open, index, bar.close, bar.high));
                }
                Some(Intent::Exit) => {
                    position = None;
                    stop = f64::NEG_INFINITY;
                }
                _ => {}
            }
            let stance = match &mut position {
                Some(held) => {
                    held.mark(bar.close, bar.high);
                    let reward = held.price + TALEB_RATCHET_ATR * entry_range;
                    if held.peak_close >= reward {
                        let trail = stops[index].unwrap_or(f64::INFINITY) * TALEB_TRAILING_ATR;
                        stop = stop.max(held.peak_close - trail);
                    }
                    if bar.close <= stop {
                        ready_at = index + TALEB_COOLDOWN_BARS;
                        Signal::Exit
                    } else {
                        Signal::Hold
                    }
                }
                None => {
                    let reach = index
                        .checked_sub(1)
                        .and_then(|prior| ceiling[prior])
                        .unwrap_or(f64::INFINITY);
                    let range = range_ratio(short_range[index], long_range[index]);
                    let expanded = range >= TALEB_PARKINSON_FLOOR;
                    let calm_tail = skew[index].unwrap_or(0.0) > TALEB_SKEW_FLOOR;
                    if index >= ready_at && bar.close > reach && expanded && calm_tail {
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
