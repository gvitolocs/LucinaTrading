//! Pure, deterministic technical indicators over a bar series.
//!
//! Every function here is a *series* function: it returns one value per input bar,
//! aligned by index, and the value at index `i` is computed from `bars[..=i]` only.
//! That is what makes look-ahead impossible rather than merely discouraged — there is
//! no call site that could reach into the future, because no function is handed the
//! future. A prefix of the same series yields byte-identical values, so appending
//! tomorrow's bar cannot rewrite today's.
//!
//! Until a window is filled the series yields `None`, never a plausible-looking
//! number. `None` is the honest answer for "the 200-bar average of three bars", and the
//! meter counts it as missing evidence instead of silent agreement.
//!
//! # The zero-range tie-break
//!
//! A normalised oscillator divides by a range that a flat market collapses to zero.
//! Rather than invent an extreme, such an oscillator reads its own midpoint: 50 on the
//! 0..100 scales, -50 for Williams %R, 0 for CCI, 0.5 for an Ultimate-Oscillator ratio.
//! Two indicators deliberately break the pattern because a midpoint would lie: ADX reads
//! 0 when there is no directional movement at all (that is exactly what "no trend"
//! means), and VWMA reads `None` when no volume traded (there is no average to take, and
//! 50 is not a price).
//!
//! Input prices are expected to be finite; `Bar::validate` and the meter's own refusal
//! are the boundary that guarantees it. Nothing here re-checks, because a NaN in a
//! recursive average propagates visibly and a local guard would only hide it.

use lucina_trading_core::Bar;

/// Windows the meter's moving-average group votes over, as TradingView lists them.
pub const MA_WINDOWS: [usize; 6] = [10, 20, 30, 50, 100, 200];
/// Ichimoku conversion-line length.
pub const ICHIMOKU_CONVERSION: usize = 9;
/// Ichimoku base-line length.
pub const ICHIMOKU_BASE: usize = 26;
/// Ichimoku leading span B length.
pub const ICHIMOKU_SPAN_B: usize = 52;
/// How many bars the Ichimoku cloud is plotted forward by.
pub const ICHIMOKU_DISPLACEMENT: usize = 26;
/// RSI length the meter votes on.
pub const RSI_PERIOD: usize = 14;
/// Lookback of the stochastic raw %K line.
pub const STOCH_LENGTH: usize = 14;
/// %K smoothing of the stochastic.
pub const STOCH_SMOOTH: usize = 3;
/// %D smoothing of the stochastic.
pub const STOCH_D: usize = 3;
/// Stochastic-RSI %K smoothing.
pub const STOCH_RSI_K: usize = 3;
/// Stochastic-RSI %D smoothing.
pub const STOCH_RSI_D: usize = 3;
/// Stochastic-RSI lookback over the RSI series.
pub const STOCH_RSI_LENGTH: usize = 14;
/// RSI length the stochastics are taken of.
pub const STOCH_RSI_RSI_PERIOD: usize = 14;
/// CCI length.
pub const CCI_PERIOD: usize = 20;
/// ADX, +DI and -DI length (Wilder).
pub const ADX_PERIOD: usize = 14;
/// Awesome Oscillator fast median-price average.
pub const AO_FAST: usize = 5;
/// Awesome Oscillator slow median-price average.
pub const AO_SLOW: usize = 34;
/// Momentum lookback in bars.
pub const MOMENTUM_PERIOD: usize = 10;
/// MACD fast EMA.
pub const MACD_FAST: usize = 12;
/// MACD slow EMA.
pub const MACD_SLOW: usize = 26;
/// MACD signal line.
pub const MACD_SIGNAL: usize = 9;
/// Williams %R lookback.
pub const WILLIAMS_PERIOD: usize = 14;
/// Bull/Bear Power EMA period.
pub const BBP_PERIOD: usize = 13;
/// Ultimate Oscillator short window.
pub const UO_SHORT: usize = 7;
/// Ultimate Oscillator middle window.
pub const UO_MID: usize = 14;
/// Ultimate Oscillator long window.
pub const UO_LONG: usize = 28;
/// ATR length the meter votes on.
pub const ATR_PERIOD: usize = 14;
/// Donchian entry channel.
pub const DONCHIAN_ENTRY: usize = 20;
/// Donchian exit channel.
pub const DONCHIAN_EXIT: usize = 10;
/// Volume-weighted moving average length.
pub const VWMA_PERIOD: usize = 20;
/// Hull moving average length.
pub const HMA_PERIOD: usize = 9;

// ---------------------------------------------------------------------------
// series helpers
// ---------------------------------------------------------------------------

/// Closes, in bar order.
pub fn closes(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|bar| bar.close).collect()
}

/// Opens, in bar order.
pub fn opens(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|bar| bar.open).collect()
}

/// Highs, in bar order.
pub fn highs(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|bar| bar.high).collect()
}

/// Lows, in bar order.
pub fn lows(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|bar| bar.low).collect()
}

/// Volumes, in bar order.
pub fn volumes(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|bar| bar.volume).collect()
}

/// (high + low) / 2, the series the Awesome Oscillator averages.
pub fn median_prices(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|bar| (bar.high + bar.low) / 2.0).collect()
}

/// (high + low + close) / 3, the series CCI averages.
pub fn typical_prices(bars: &[Bar]) -> Vec<f64> {
    bars.iter()
        .map(|bar| (bar.high + bar.low + bar.close) / 3.0)
        .collect()
}

/// The `window` entries ending at `end`, inclusive, or `None` while it is not filled.
///
/// Every windowed indicator is built from this, so the "reads bars[..=i] only" property
/// is a property of one function rather than of thirty.
fn win<T>(values: &[T], end: usize, window: usize) -> Option<&[T]> {
    if window == 0 || end >= values.len() || end + 1 < window {
        return None;
    }
    Some(&values[end + 1 - window..=end])
}

/// Fixed-order sum, so the result does not depend on any iterator choice.
fn sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0f64, |acc, value| acc + value)
}

fn mean(values: &[f64]) -> f64 {
    sum(values) / values.len() as f64
}

/// Element-wise map over the bars where both series have a value.
fn zip_map<F>(left: &[Option<f64>], right: &[Option<f64>], mut f: F) -> Vec<Option<f64>>
where
    F: FnMut(f64, f64) -> f64,
{
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| match (left, right) {
            (Some(left), Some(right)) => Some(f(*left, *right)),
            _ => None,
        })
        .collect()
}

/// Lift a plain series into the aligned, optional form the stages below compose on.
fn optional(values: &[f64]) -> Vec<Option<f64>> {
    values.iter().copied().map(Some).collect()
}

/// Values a series actually has, in bar order.
fn compact(series: &[Option<f64>]) -> Vec<f64> {
    series.iter().flatten().copied().collect()
}

/// Apply a second-stage average to the values a series actually has, returning the
/// result to the original indices.
///
/// Without the compaction a warm-up of `None`s would shift the second window by the
/// length of the first, which is not what any of these indicators means.
fn dense<F>(source: &[Option<f64>], stage: F) -> Vec<Option<f64>>
where
    F: Fn(&[f64]) -> Vec<Option<f64>>,
{
    let mut slots = Vec::new();
    let mut values = Vec::new();
    for (index, value) in source.iter().enumerate() {
        if let Some(value) = value {
            slots.push(index);
            values.push(*value);
        }
    }
    let computed = stage(&values);
    let mut out = vec![None; source.len()];
    for (slot, value) in slots.iter().zip(computed) {
        out[*slot] = value;
    }
    out
}

/// Shift a series `by` bars forward: the value plotted at `i` is the one computed at
/// `i - by`. Used by the Ichimoku cloud, and look-ahead free because the value moved
/// forward was already knowable at the earlier bar.
fn displaced(series: &[Option<f64>], by: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; series.len()];
    for (index, value) in series.iter().enumerate() {
        if let Some(slot) = index.checked_add(by).and_then(|target| out.get_mut(target)) {
            *slot = *value;
        }
    }
    out
}

/// Highest value in the window ending at `end`.
fn highest(values: &[f64], end: usize, window: usize) -> Option<f64> {
    win(values, end, window).map(|slice| slice.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)))
}

/// Lowest value in the window ending at `end`.
fn lowest(values: &[f64], end: usize, window: usize) -> Option<f64> {
    win(values, end, window).map(|slice| slice.iter().fold(f64::INFINITY, |a, b| a.min(*b)))
}

/// The `window` values ending at `end`, but only when every one of them exists: a
/// second-stage lookback over a series still warming up has no answer yet.
fn win_present(series: &[Option<f64>], end: usize, window: usize) -> Option<&[Option<f64>]> {
    let slice = win(series, end, window)?;
    slice.iter().all(Option::is_some).then_some(slice)
}

/// Whether the value at `index` is above the one on the bar before it.
///
/// The meter's "and rising" conditions mean exactly this: today against yesterday, the
/// only comparison available without reading the future.
pub fn rises(series: &[Option<f64>], index: usize) -> bool {
    match (
        series.get(index),
        index.checked_sub(1).and_then(|i| series.get(i)),
    ) {
        (Some(Some(now)), Some(Some(then))) => now > then,
        _ => false,
    }
}

/// Whether the value at `index` is below the one on the bar before it.
pub fn falls(series: &[Option<f64>], index: usize) -> bool {
    match (
        series.get(index),
        index.checked_sub(1).and_then(|i| series.get(i)),
    ) {
        (Some(Some(now)), Some(Some(then))) => now < then,
        _ => false,
    }
}

/// Where `value` sits inside `bottom..=top`, as a percentage, or the midpoint 50 when
/// the range has collapsed.
fn range_position(value: f64, bottom: f64, top: f64) -> f64 {
    let range = top - bottom;
    if range.is_finite() && range > 0.0 {
        100.0 * (value - bottom) / range
    } else {
        50.0
    }
}

// ---------------------------------------------------------------------------
// moving averages
// ---------------------------------------------------------------------------

/// Simple moving average: the unweighted mean of the last `window` values.
pub fn sma(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|index| win(values, index, window).map(mean))
        .collect()
}

/// Weighted (linear) moving average: the last `window` values weighted 1, 2, .. window.
pub fn wma(values: &[f64], window: usize) -> Vec<Option<f64>> {
    let denominator = (1..=window).fold(0.0f64, |acc, weight| acc + weight as f64);
    if denominator <= 0.0 {
        return vec![None; values.len()];
    }
    (0..values.len())
        .map(|index| {
            let slice = win(values, index, window)?;
            let weighted = slice
                .iter()
                .enumerate()
                .fold(0.0f64, |acc, (offset, value)| {
                    acc + value * (offset as f64 + 1.0)
                });
            Some(weighted / denominator)
        })
        .collect()
}

/// Exponential moving average, seeded with the simple average of the first `period`
/// values and then damped by `alpha = 2 / (period + 1)`.
///
/// Seeding with the mean, rather than with the first price, is what makes the series
/// comparable with the published averages on the same chart, and it means EMA(10) at bar
/// 9 is the average of those ten bars exactly.
pub fn ema(values: &[f64], period: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; values.len()];
    if period == 0 {
        return out;
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut previous = 0.0f64;
    for index in 0..values.len() {
        if index + 1 == period {
            let seed = mean(&values[..=index]);
            out[index] = Some(seed);
            previous = seed;
        } else if index >= period {
            let next = alpha * values[index] + (1.0 - alpha) * previous;
            out[index] = Some(next);
            previous = next;
        }
    }
    out
}

/// Wilder's moving average: the exponential average with `alpha = 1 / period`, which is
/// what RSI, ATR and ADX are built from.
pub fn rma(values: &[f64], period: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; values.len()];
    if period == 0 {
        return out;
    }
    let n = period as f64;
    let mut previous = 0.0f64;
    for index in 0..values.len() {
        if index + 1 == period {
            let seed = mean(&values[..=index]);
            out[index] = Some(seed);
            previous = seed;
        } else if index >= period {
            let next = (previous * (n - 1.0) + values[index]) / n;
            out[index] = Some(next);
            previous = next;
        }
    }
    out
}

/// Hull moving average: `WMA(2 * WMA(n / 2) - WMA(n), round(sqrt(n)))`, which tracks a
/// turning price with far less lag than the plain average of the same length.
pub fn hma(values: &[f64], period: usize) -> Vec<Option<f64>> {
    if period == 0 {
        return vec![None; values.len()];
    }
    let half = (period / 2).max(1);
    let root = ((period as f64).sqrt().round() as usize).max(1);
    let raw = zip_map(&wma(values, half), &wma(values, period), |fast, slow| {
        2.0 * fast - slow
    });
    dense(&raw, |values| wma(values, root))
}

/// Volume-weighted moving average: `sum(close * volume) / sum(volume)` over the window.
/// A price move nobody traded has little say. `None` when the window traded nothing,
/// because there is then no average to report at all.
pub fn vwma(bars: &[Bar], period: usize) -> Vec<Option<f64>> {
    (0..bars.len())
        .map(|index| {
            let slice = win(bars, index, period)?;
            let notional = slice
                .iter()
                .fold(0.0f64, |acc, bar| acc + bar.close * bar.volume);
            let volume = slice.iter().fold(0.0f64, |acc, bar| acc + bar.volume);
            (volume > 0.0).then(|| notional / volume)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Ichimoku
// ---------------------------------------------------------------------------

/// The five Ichimoku lines, aligned to the bars they were computed on.
///
/// `span_a` and `span_b` are the cloud *as computed* on each bar; `cloud_a` and
/// `cloud_b` are those same values displaced forward, which is what a chart plots as the
/// cloud and therefore what a rule about "the cloud" should read.
#[derive(Debug, Clone, PartialEq)]
pub struct Ichimoku {
    /// Tenkan-sen: midpoint of the conversion window.
    pub conversion: Vec<Option<f64>>,
    /// Kijun-sen: midpoint of the base window.
    pub base: Vec<Option<f64>>,
    /// Leading span A as computed: (conversion + base) / 2.
    pub span_a: Vec<Option<f64>>,
    /// Leading span B as computed: midpoint of the span-B window.
    pub span_b: Vec<Option<f64>>,
    /// Leading span A plotted `displacement` bars forward.
    pub cloud_a: Vec<Option<f64>>,
    /// Leading span B plotted `displacement` bars forward.
    pub cloud_b: Vec<Option<f64>>,
}

/// Midpoint of the highest high and the lowest low over `period` bars.
fn channel_midpoint(bars: &[Bar], period: usize) -> Vec<Option<f64>> {
    let high = highs(bars);
    let low = lows(bars);
    (0..bars.len())
        .map(
            |index| match (highest(&high, index, period), lowest(&low, index, period)) {
                (Some(top), Some(bottom)) => Some((top + bottom) / 2.0),
                _ => None,
            },
        )
        .collect()
}

/// Ichimoku Kinko Hyo on the given lengths.
pub fn ichimoku(
    bars: &[Bar],
    conversion: usize,
    base: usize,
    span_b: usize,
    displacement: usize,
) -> Ichimoku {
    let conversion = channel_midpoint(bars, conversion);
    let base = channel_midpoint(bars, base);
    let span_a = zip_map(&conversion, &base, |conversion, base| {
        (conversion + base) / 2.0
    });
    let span_b = channel_midpoint(bars, span_b);
    Ichimoku {
        conversion,
        base,
        cloud_a: displaced(&span_a, displacement),
        span_a,
        cloud_b: displaced(&span_b, displacement),
        span_b,
    }
}

/// Ichimoku on the published lengths: 9 / 26 / 52, displaced 26.
pub fn ichimoku_default(bars: &[Bar]) -> Ichimoku {
    ichimoku(
        bars,
        ICHIMOKU_CONVERSION,
        ICHIMOKU_BASE,
        ICHIMOKU_SPAN_B,
        ICHIMOKU_DISPLACEMENT,
    )
}

// ---------------------------------------------------------------------------
// oscillators
// ---------------------------------------------------------------------------

/// Relative Strength Index with Wilder's smoothing.
///
/// A series that only ever rose reads 100, one that only ever fell reads 0. A series
/// that never moved at all reads 50: there is no gain and no loss to weigh, and the
/// midpoint is the least misleading answer (see the module header).
pub fn rsi(values: &[f64], period: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; values.len()];
    if period == 0 || values.len() <= period {
        return out;
    }
    let n = period as f64;
    let mut gain = 0.0f64;
    let mut loss = 0.0f64;
    for index in 1..=period {
        let change = values[index] - values[index - 1];
        if change > 0.0 {
            gain += change;
        } else {
            loss -= change;
        }
    }
    gain /= n;
    loss /= n;
    out[period] = Some(rsi_from_averages(gain, loss));
    for index in (period + 1)..values.len() {
        let change = values[index] - values[index - 1];
        let (up, down) = if change > 0.0 {
            (change, 0.0)
        } else {
            (0.0, -change)
        };
        gain = (gain * (n - 1.0) + up) / n;
        loss = (loss * (n - 1.0) + down) / n;
        out[index] = Some(rsi_from_averages(gain, loss));
    }
    out
}

fn rsi_from_averages(gain: f64, loss: f64) -> f64 {
    if gain <= 0.0 && loss <= 0.0 {
        50.0
    } else if loss <= 0.0 {
        100.0
    } else if gain <= 0.0 {
        0.0
    } else {
        100.0 - 100.0 / (1.0 + gain / loss)
    }
}

/// Stochastic oscillator: raw %K over a lookback, smoothed into %K, averaged into %D.
#[derive(Debug, Clone, PartialEq)]
pub struct Stochastic {
    /// Smoothed %K.
    pub k: Vec<Option<f64>>,
    /// %K's simple average over the %D window.
    pub d: Vec<Option<f64>>,
}

/// The 14 / 3 / 3 stochastic: raw %K is where the close sits inside the `length`-bar
/// range, %K smooths that by `smooth`, %D smooths %K by `d_period`.
pub fn stochastic(bars: &[Bar], length: usize, smooth: usize, d_period: usize) -> Stochastic {
    let closes = closes(bars);
    let high = highs(bars);
    let low = lows(bars);
    let raw: Vec<Option<f64>> = (0..bars.len())
        .map(|index| {
            let top = highest(&high, index, length)?;
            let bottom = lowest(&low, index, length)?;
            Some(range_position(closes[index], bottom, top))
        })
        .collect();
    let k = dense(&raw, |values| sma(values, smooth.max(1)));
    let d = dense(&k, |values| sma(values, d_period.max(1)));
    Stochastic { k, d }
}

/// Stochastic RSI: the stochastic applied to the RSI series instead of to price.
#[derive(Debug, Clone, PartialEq)]
pub struct StochRsi {
    /// Smoothed stochastics-of-RSI %K.
    pub k: Vec<Option<f64>>,
    /// %K's simple average over the %D window.
    pub d: Vec<Option<f64>>,
}

/// Stochastic RSI on the published lengths (3, 3, 14, 14) in %K, %D, stochastics, RSI
/// order: `stochastic_rsi(closes, RSI_PERIOD, STOCH_RSI_LENGTH, STOCH_RSI_K, STOCH_RSI_D)`.
pub fn stochastic_rsi(
    values: &[f64],
    rsi_period: usize,
    length: usize,
    k_period: usize,
    d_period: usize,
) -> StochRsi {
    let rsi_series = rsi(values, rsi_period);
    let raw: Vec<Option<f64>> = (0..rsi_series.len())
        .map(|index| {
            let window = win_present(&rsi_series, index, length)?;
            let values = compact(window);
            let top = values.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
            let bottom = values.iter().fold(f64::INFINITY, |a, b| a.min(*b));
            Some(range_position(values[values.len() - 1], bottom, top))
        })
        .collect();
    let k = dense(&raw, |values| sma(values, k_period.max(1)));
    let d = dense(&k, |values| sma(values, d_period.max(1)));
    StochRsi { k, d }
}

/// Commodity Channel Index: how far the typical price sits from its own average, in
/// units of the mean absolute deviation over the same window.
pub fn cci(bars: &[Bar], period: usize) -> Vec<Option<f64>> {
    let typical = typical_prices(bars);
    let average = sma(&typical, period);
    (0..typical.len())
        .map(|index| {
            let slice = win(&typical, index, period)?;
            let centre = average[index]?;
            let deviation = sum(&slice
                .iter()
                .map(|value| (value - centre).abs())
                .collect::<Vec<f64>>())
                / slice.len() as f64;
            if deviation > 0.0 {
                Some((typical[index] - centre) / (0.015 * deviation))
            } else {
                Some(0.0)
            }
        })
        .collect()
}

/// Average Directional Index, with the two directional lines it averages.
#[derive(Debug, Clone, PartialEq)]
pub struct Adx {
    /// +DI, percent.
    pub plus_di: Vec<Option<f64>>,
    /// -DI, percent.
    pub minus_di: Vec<Option<f64>>,
    /// ADX: Wilder's average of the directional index.
    pub adx: Vec<Option<f64>>,
}

/// True range per bar: the bar's own range, or the gap from the previous close.
pub fn true_ranges(bars: &[Bar]) -> Vec<f64> {
    bars.iter()
        .enumerate()
        .map(|(index, bar)| {
            if index == 0 {
                bar.high - bar.low
            } else {
                let previous = bars[index - 1].close;
                (bar.high - bar.low)
                    .max((bar.high - previous).abs())
                    .max((bar.low - previous).abs())
            }
        })
        .collect()
}

/// Directional movement on bar `index`: the part of the bar's reach the previous bar did
/// not already cover, in the requested direction. Bar 0 has no previous bar, so it
/// contributes no movement.
fn directional(bars: &[Bar], index: usize, up: bool) -> f64 {
    if index == 0 {
        return 0.0;
    }
    let up_move = bars[index].high - bars[index - 1].high;
    let down_move = bars[index - 1].low - bars[index].low;
    if up && up_move > down_move && up_move > 0.0 {
        up_move
    } else if !up && down_move > up_move && down_move > 0.0 {
        down_move
    } else {
        0.0
    }
}

/// Wilder's DMI: directional movement and true range smoothed the same way, the two
/// directional indexes, and ADX as the smoothed directional index.
///
/// ADX needs two full lengths of bars — one to start the directional lines, one to
/// average them — which is why a short history reports `None` here and a meter reading
/// over it reports missing evidence instead of a trend.
pub fn adx(bars: &[Bar], period: usize) -> Adx {
    let mut adx = Adx {
        plus_di: vec![None; bars.len()],
        minus_di: vec![None; bars.len()],
        adx: vec![None; bars.len()],
    };
    if period == 0 || bars.len() <= period {
        return adx;
    }
    let ranges = true_ranges(bars);
    let n = period as f64;
    let fold = |series: &[f64]| sum(&series[1..=period]) / n;
    let mut range_avg = fold(&ranges);
    let up: Vec<f64> = (0..bars.len())
        .map(|index| directional(bars, index, true))
        .collect();
    let down: Vec<f64> = (0..bars.len())
        .map(|index| directional(bars, index, false))
        .collect();
    let mut plus_avg = fold(&up);
    let mut minus_avg = fold(&down);
    let mut dx = vec![None; bars.len()];
    for index in period..bars.len() {
        if index > period {
            range_avg = (range_avg * (n - 1.0) + ranges[index]) / n;
            plus_avg = (plus_avg * (n - 1.0) + up[index]) / n;
            minus_avg = (minus_avg * (n - 1.0) + down[index]) / n;
        }
        if range_avg <= 0.0 {
            // A bar range of nothing is the clearest possible statement that no trend
            // exists: the directional lines read zero rather than being withheld.
            adx.plus_di[index] = Some(0.0);
            adx.minus_di[index] = Some(0.0);
            dx[index] = Some(0.0);
            continue;
        }
        let plus = 100.0 * plus_avg / range_avg;
        let minus = 100.0 * minus_avg / range_avg;
        adx.plus_di[index] = Some(plus);
        adx.minus_di[index] = Some(minus);
        // No directional movement at all is a trendless market, not a midpoint.
        dx[index] = Some(if plus + minus > 0.0 {
            100.0 * (plus - minus).abs() / (plus + minus)
        } else {
            0.0
        });
    }
    adx.adx = dense(&dx, |values| rma(values, period));
    adx
}

/// Awesome Oscillator: the fast median-price average less the slow one.
pub fn awesome_oscillator(bars: &[Bar], fast: usize, slow: usize) -> Vec<Option<f64>> {
    let median = median_prices(bars);
    zip_map(&sma(&median, fast), &sma(&median, slow), |fast, slow| {
        fast - slow
    })
}

/// Momentum: the price now, less the price `period` bars ago.
pub fn momentum(values: &[f64], period: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|index| (index >= period).then(|| values[index] - values[index - period]))
        .collect()
}

/// MACD line, signal line and histogram.
#[derive(Debug, Clone, PartialEq)]
pub struct Macd {
    /// Fast EMA less slow EMA.
    pub line: Vec<Option<f64>>,
    /// EMA of the line.
    pub signal: Vec<Option<f64>>,
    /// Line less signal.
    pub histogram: Vec<Option<f64>>,
}

/// MACD on the given lengths; the published set is 12 / 26 / 9.
pub fn macd(values: &[f64], fast: usize, slow: usize, signal_period: usize) -> Macd {
    let line = zip_map(&ema(values, fast), &ema(values, slow), |fast, slow| {
        fast - slow
    });
    let signal = dense(&line, |values| ema(values, signal_period.max(1)));
    let histogram = zip_map(&line, &signal, |line, signal| line - signal);
    Macd {
        line,
        signal,
        histogram,
    }
}

/// Williams %R: where the close sits in the range, on a scale of -100 (bottom) to 0
/// (top).
pub fn williams_r(bars: &[Bar], period: usize) -> Vec<Option<f64>> {
    let closes = closes(bars);
    let high = highs(bars);
    let low = lows(bars);
    (0..bars.len())
        .map(|index| {
            let top = highest(&high, index, period)?;
            let bottom = lowest(&low, index, period)?;
            let range = top - bottom;
            if range.is_finite() && range > 0.0 {
                Some(-100.0 * (top - closes[index]) / range)
            } else {
                Some(-50.0)
            }
        })
        .collect()
}

/// Elder's Bull/Bear Power: how far each end of the bar reached past its own average.
#[derive(Debug, Clone, PartialEq)]
pub struct BullBear {
    /// high - EMA: the buyers' reach.
    pub bull: Vec<Option<f64>>,
    /// low - EMA: the sellers' reach, normally negative.
    pub bear: Vec<Option<f64>>,
}

/// Bull/Bear Power against the `period`-bar EMA of the close.
pub fn bull_bear_power(bars: &[Bar], period: usize) -> BullBear {
    let average = ema(&closes(bars), period);
    let bull = zip_map(&optional(&highs(bars)), &average, |high, average| {
        high - average
    });
    let bear = zip_map(&optional(&lows(bars)), &average, |low, average| {
        low - average
    });
    BullBear { bull, bear }
}

/// One of the three Ultimate-Oscillator ratios: buying pressure over the window as a
/// share of the range over the same window. Index 0 has no previous bar, so a window
/// that reaches back to it has no answer yet.
fn uo_ratio(pressure: &[f64], range: &[f64], end: usize, window: usize) -> Option<f64> {
    if window == 0 || end < window {
        return None;
    }
    let numerator = sum(&pressure[end + 1 - window..=end]);
    let denominator = sum(&range[end + 1 - window..=end]);
    if denominator > 0.0 {
        Some(numerator / denominator)
    } else {
        Some(0.5)
    }
}

/// Ultimate Oscillator: a 4 / 2 / 1 weighted blend of buying pressure over three
/// windows, so one spike cannot by itself make a market look exhausted.
pub fn ultimate_oscillator(
    bars: &[Bar],
    short: usize,
    mid: usize,
    long: usize,
) -> Vec<Option<f64>> {
    let mut pressure = vec![0.0f64; bars.len()];
    let mut range = vec![0.0f64; bars.len()];
    for index in 1..bars.len() {
        let floor = bars[index - 1].low.min(bars[index - 1].close);
        let ceiling = bars[index - 1].close.max(bars[index - 1].high);
        pressure[index] = bars[index].close - floor;
        range[index] = ceiling - floor;
    }
    (0..bars.len())
        .map(|index| {
            let fast = uo_ratio(&pressure, &range, index, short)?;
            let middle = uo_ratio(&pressure, &range, index, mid)?;
            let slow = uo_ratio(&pressure, &range, index, long)?;
            Some(100.0 * (4.0 * fast + 2.0 * middle + slow) / 7.0)
        })
        .collect()
}

/// Average True Range, smoothed Wilder-style: the size of a bar, gaps included.
pub fn atr(bars: &[Bar], period: usize) -> Vec<Option<f64>> {
    rma(&true_ranges(bars), period)
}

/// Donchian channel: the extremes of the last `period` bars.
#[derive(Debug, Clone, PartialEq)]
pub struct Donchian {
    /// Highest high of the window.
    pub upper: Vec<Option<f64>>,
    /// Lowest low of the window.
    pub lower: Vec<Option<f64>>,
    /// Midpoint of the two.
    pub middle: Vec<Option<f64>>,
}

/// The channel over `period` bars, the current bar included: `upper[i]` is the highest
/// high of bars `i + 1 - period ..= i`, so a close that reaches it is a new window high
/// and nothing later than bar `i` was consulted.
pub fn donchian(bars: &[Bar], period: usize) -> Donchian {
    let high = highs(bars);
    let low = lows(bars);
    let upper: Vec<Option<f64>> = (0..bars.len())
        .map(|index| highest(&high, index, period))
        .collect();
    let lower: Vec<Option<f64>> = (0..bars.len())
        .map(|index| lowest(&low, index, period))
        .collect();
    let middle = zip_map(&upper, &lower, |upper, lower| (upper + lower) / 2.0);
    Donchian {
        upper,
        lower,
        middle,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    /// A market that never moves: every bar 100, every volume 10.
    fn flat(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| bar(index, 100.0, 100.0, 100.0, 100.0, 10.0))
            .collect()
    }

    /// A market that climbs one unit a bar and never looks back.
    fn ramp(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let price = index as f64 + 1.0;
                bar(index, price, price, price, price, 10.0)
            })
            .collect()
    }

    /// A market that falls one unit a bar and never looks back.
    fn decline(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let price = count as f64 - index as f64;
                bar(index, price, price, price, price, 10.0)
            })
            .collect()
    }

    /// A market that oscillates between 1 and 2, with a half-unit wick either side.
    fn alternating(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let close = if index % 2 == 0 { 1.0 } else { 2.0 };
                bar(index, close, close + 0.5, close - 0.5, close, 10.0)
            })
            .collect()
    }

    fn got(series: &[Option<f64>], index: usize) -> f64 {
        series[index].unwrap_or_else(|| panic!("expected a value at bar {index}"))
    }

    fn assert_close(actual: f64, expected: f64, label: &str) {
        assert!(
            (actual - expected).abs() < EPS,
            "{label}: expected {expected}, got {actual}"
        );
    }

    /// Every bar in `range` must still withhold its reading: an indicator may not
    /// invent a number before its window is full.
    fn assert_withheld(series: &[Option<f64>], range: std::ops::Range<usize>, what: &str) {
        for (offset, value) in series[range.clone()].iter().enumerate() {
            assert!(
                value.is_none(),
                "{what} should withhold bar {}, found {value:?}",
                range.start + offset
            );
        }
    }

    /// Every bar in `range` must report a number.
    fn assert_reported(series: &[Option<f64>], range: std::ops::Range<usize>, what: &str) {
        for (offset, value) in series[range.clone()].iter().enumerate() {
            assert!(
                value.is_some(),
                "{what} should report bar {}",
                range.start + offset
            );
        }
    }

    // -- the no-look-ahead property, over every indicator in the module --------

    /// One indicator, named as the tests list it, run over the bars given.
    fn series(name: &str, bars: &[Bar]) -> Vec<Option<f64>> {
        let prices = closes(bars);
        match name {
            "sma(20)" => sma(&prices, 20),
            "wma(20)" => wma(&prices, 20),
            "ema(20)" => ema(&prices, 20),
            "rma(20)" => rma(&prices, 20),
            "hma(9)" => hma(&prices, 9),
            "vwma(20)" => vwma(bars, 20),
            "rsi(14)" => rsi(&prices, 14),
            "cci(20)" => cci(bars, 20),
            "ao" => awesome_oscillator(bars, AO_FAST, AO_SLOW),
            "momentum(10)" => momentum(&prices, MOMENTUM_PERIOD),
            "williams(14)" => williams_r(bars, 14),
            "uo" => ultimate_oscillator(bars, UO_SHORT, UO_MID, UO_LONG),
            "atr(14)" => atr(bars, 14),
            "donchian.upper" => donchian(bars, 20).upper,
            "donchian.lower" => donchian(bars, 20).lower,
            "donchian.middle" => donchian(bars, 20).middle,
            "ichimoku.conversion" => ichimoku_default(bars).conversion,
            "ichimoku.base" => ichimoku_default(bars).base,
            "ichimoku.span_a" => ichimoku_default(bars).span_a,
            "ichimoku.span_b" => ichimoku_default(bars).span_b,
            "ichimoku.cloud_a" => ichimoku_default(bars).cloud_a,
            "ichimoku.cloud_b" => ichimoku_default(bars).cloud_b,
            "stochastic.k" => stochastic(bars, 14, 3, 3).k,
            "stochastic.d" => stochastic(bars, 14, 3, 3).d,
            "stochrsi.k" => stochastic_rsi(&prices, 14, 14, 3, 3).k,
            "stochrsi.d" => stochastic_rsi(&prices, 14, 14, 3, 3).d,
            "adx.value" => adx(bars, 14).adx,
            "adx.plus_di" => adx(bars, 14).plus_di,
            "adx.minus_di" => adx(bars, 14).minus_di,
            "macd.line" => macd(&prices, 12, 26, 9).line,
            "macd.signal" => macd(&prices, 12, 26, 9).signal,
            "macd.histogram" => macd(&prices, 12, 26, 9).histogram,
            "bbp.bull" => bull_bear_power(bars, 13).bull,
            "bbp.bear" => bull_bear_power(bars, 13).bear,
            "true_range" => rma(&true_ranges(bars), 14),
            other => panic!("unhandled indicator {other} in the look-ahead sweep"),
        }
    }

    const INDICATORS: [&str; 35] = [
        "sma(20)",
        "wma(20)",
        "ema(20)",
        "rma(20)",
        "hma(9)",
        "vwma(20)",
        "rsi(14)",
        "cci(20)",
        "ao",
        "momentum(10)",
        "williams(14)",
        "uo",
        "atr(14)",
        "donchian.upper",
        "donchian.lower",
        "donchian.middle",
        "ichimoku.conversion",
        "ichimoku.base",
        "ichimoku.span_a",
        "ichimoku.span_b",
        "ichimoku.cloud_a",
        "ichimoku.cloud_b",
        "stochastic.k",
        "stochastic.d",
        "stochrsi.k",
        "stochrsi.d",
        "adx.value",
        "adx.plus_di",
        "adx.minus_di",
        "macd.line",
        "macd.signal",
        "macd.histogram",
        "bbp.bull",
        "bbp.bear",
        "true_range",
    ];

    #[test]
    fn no_indicator_ever_needs_a_bar_it_has_not_seen() {
        let bars = alternating(140);
        for name in INDICATORS {
            let whole = series(name, &bars);
            assert_eq!(whole.len(), bars.len(), "{name} lost its alignment");
            assert!(
                whole.iter().any(Option::is_some),
                "{name} never produced a value"
            );
            for index in 0..bars.len() {
                let prefix = series(name, &bars[..=index]);
                assert_eq!(
                    *prefix.last().unwrap_or(&None),
                    whole[index],
                    "{name} changed at bar {index} when the later bars were hidden"
                );
            }
        }
    }

    #[test]
    fn appending_a_future_bar_never_rewrites_a_past_one() {
        let history = ramp(120);
        let extended: Vec<Bar> = history
            .iter()
            .cloned()
            .chain((120..140).map(|index| bar(index, 500.0, 900.0, 10.0, 500.0, 10.0)))
            .collect();
        for name in INDICATORS {
            let before = series(name, &history);
            let after = series(name, &extended);
            for index in 0..history.len() {
                assert_eq!(
                    before[index], after[index],
                    "{name} at bar {index} moved when a later bar arrived"
                );
            }
        }
    }

    // -- simple moving average ------------------------------------------------

    #[test]
    fn sma_of_a_flat_market_is_the_price_and_needs_its_full_window() {
        let bars = flat(12);
        let series = sma(&closes(&bars), 10);
        assert_withheld(&series, 0..9, "sma(10)");
        assert_eq!(got(&series, 9), 100.0);
        assert_eq!(got(&series, 11), 100.0);
    }

    #[test]
    fn sma_of_a_rising_series_is_the_middle_bar() {
        let bars = ramp(12);
        let series = sma(&closes(&bars), 3);
        assert_eq!(series[0], None);
        assert_eq!(series[1], None);
        assert_eq!(got(&series, 2), 2.0);
        assert_eq!(got(&series, 5), 5.0);
        assert_eq!(got(&series, 11), 11.0);
    }

    #[test]
    fn sma_of_an_alternating_series_sits_between_the_two_prices() {
        let bars = alternating(6);
        let series = sma(&closes(&bars), 4);
        assert_eq!(got(&series, 3), 1.5);
        assert_eq!(got(&series, 5), 1.5);
    }

    #[test]
    fn a_window_of_zero_cannot_average_anything() {
        let bars = ramp(4);
        assert_eq!(sma(&closes(&bars), 0), vec![None; 4]);
        assert_eq!(
            sma(&closes(&bars), 1),
            vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)]
        );
    }

    // -- weighted moving average ----------------------------------------------

    #[test]
    fn wma_biases_a_rising_series_above_its_simple_average() {
        let bars = ramp(4);
        let series = wma(&closes(&bars), 3);
        assert_eq!(series[1], None);
        // (1*1 + 2*2 + 3*3) / 6
        assert_close(got(&series, 2), 14.0 / 6.0, "wma(3) at bar 2");
        // (1*2 + 2*3 + 3*4) / 6
        assert_close(got(&series, 3), 20.0 / 6.0, "wma(3) at bar 3");
        assert!(
            got(&series, 3) > 3.0,
            "the weighting must favour the newer bars"
        );
    }

    #[test]
    fn wma_of_a_flat_market_is_the_price() {
        let bars = flat(5);
        assert_eq!(got(&wma(&closes(&bars), 3), 4), 100.0);
    }

    #[test]
    fn wma_prefers_the_newer_end_of_an_alternating_series() {
        let bars = alternating(4);
        // Weights 1,2,3,4 over closes 1,2,1,2: (1 + 4 + 3 + 8) / 10 = 1.6.
        assert_close(got(&wma(&closes(&bars), 4), 3), 16.0 / 10.0, "wma(4)");
        assert!(
            got(&wma(&closes(&bars), 4), 3) > 1.5,
            "the newer bar closed higher"
        );
    }

    // -- exponential moving average -------------------------------------------

    #[test]
    fn ema_starts_at_the_simple_average_and_then_damps() {
        let bars = ramp(6);
        let series = ema(&closes(&bars), 3);
        assert_eq!(series[1], None, "a length 3 average needs three bars");
        assert_eq!(
            got(&series, 2),
            2.0,
            "the seed is the mean of the first window"
        );
        // alpha = 2 / (3 + 1) = 0.5, so bar 3's close of 4 halves the distance: 3.
        assert_close(got(&series, 3), 3.0, "the first damped value");
        // On a straight climb the exponential average settles one bar behind the price.
        assert_close(got(&series, 5), 5.0, "the lag of a damped average");
    }

    #[test]
    fn ema_of_a_flat_market_never_moves() {
        let bars = flat(9);
        let series = ema(&closes(&bars), 4);
        for index in 3..9 {
            assert_eq!(got(&series, index), 100.0);
        }
    }

    #[test]
    fn ema_of_length_one_tracks_the_price() {
        let bars = ramp(4);
        assert_eq!(
            ema(&closes(&bars), 1),
            vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)]
        );
    }

    // -- Wilder's moving average ----------------------------------------------

    #[test]
    fn rma_seeds_on_the_mean_then_moves_one_period_th_at_a_time() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let series = rma(&values, 2);
        assert_eq!(series[0], None, "a length 2 average needs two bars");
        assert_close(
            got(&series, 1),
            1.5,
            "the seed is the mean of the first window",
        );
        assert_close(got(&series, 2), 2.25, "half the gap to 3 closes");
        // 1.5 -> 2.25 -> 3.125 -> 4.0625: one half of each new value is carried forward.
        assert_close(got(&series, 4), 65.0 / 16.0, "the last reading by hand");
    }

    #[test]
    fn rma_of_a_flat_market_is_the_level() {
        let values = vec![7.0; 6];
        assert_eq!(got(&rma(&values, 3), 5), 7.0);
    }

    // -- Hull moving average ---------------------------------------------------

    #[test]
    fn hma_of_a_flat_market_is_the_price() {
        let bars = flat(20);
        assert_eq!(got(&hma(&closes(&bars), HMA_PERIOD), 19), 100.0);
    }

    #[test]
    fn hma_removes_the_lag_a_plain_average_has_on_a_straight_trend() {
        // Hull's construction is meant to track a trend without the usual lag. On a
        // series that rises one unit a bar, WMA(4) lands two bars behind the close and
        // WMA(9) five, so 2 * fast - slow lands one bar ahead of it, and the final WMA(3)
        // over those values lands on the close itself.
        let bars = ramp(30);
        assert_close(
            got(&hma(&closes(&bars), HMA_PERIOD), 29),
            30.0,
            "hma(9) on a ramp",
        );
    }

    // -- volume-weighted moving average ----------------------------------------

    #[test]
    fn vwma_weighs_the_heavier_bar_more() {
        let bars = vec![
            bar(0, 10.0, 10.0, 10.0, 10.0, 1.0),
            bar(1, 20.0, 20.0, 20.0, 20.0, 3.0),
        ];
        // (10*1 + 20*3) / 4
        assert_eq!(got(&vwma(&bars, 2), 1), 17.5);
    }

    #[test]
    fn vwma_of_a_flat_market_is_the_price_and_of_a_dead_one_nothing() {
        let bars = flat(4);
        assert_eq!(got(&vwma(&bars, 3), 3), 100.0);
        let dead: Vec<Bar> = (0..4)
            .map(|index| bar(index, 100.0, 100.0, 100.0, 100.0, 0.0))
            .collect();
        assert_eq!(vwma(&dead, 3), vec![None; 4]);
    }

    // -- Ichimoku --------------------------------------------------------------

    #[test]
    fn ichimoku_midpoints_of_a_ramp_are_hand_computable() {
        let bars = ramp(60);
        let cloud = ichimoku(&bars, 9, 26, 52, 26);
        // Bars 0..=8 are prices 1..=9: midpoint (1 + 9) / 2.
        assert_eq!(got(&cloud.conversion, 8), 5.0);
        // Bars 0..=25: (1 + 26) / 2.
        assert_eq!(got(&cloud.base, 25), 13.5);
        // Span B needs 52 bars: (1 + 52) / 2.
        assert_eq!(got(&cloud.span_b, 51), 26.5);
        // Span A at bar 51: conversion (44 + 52) / 2 = 48, base (27 + 52) / 2 = 39.5.
        assert_eq!(got(&cloud.span_a, 51), 43.75);
    }

    #[test]
    fn the_cloud_is_the_span_moved_forward_not_a_new_number() {
        let bars = ramp(60);
        let cloud = ichimoku(&bars, 9, 26, 52, 26);
        for index in 26..bars.len() {
            assert_eq!(
                cloud.cloud_a[index],
                cloud.span_a[index - 26],
                "cloud A at bar {index} is not span A from 26 bars back"
            );
            assert_eq!(
                cloud.cloud_b[index],
                cloud.span_b[index - 26],
                "cloud B at bar {index} is not span B from 26 bars back"
            );
        }
        assert_withheld(&cloud.cloud_b, 0..26, "the displaced span B");
    }

    #[test]
    fn ichimoku_of_a_flat_market_is_the_price_on_every_line() {
        let bars = flat(80);
        let cloud = ichimoku_default(&bars);
        assert_eq!(got(&cloud.conversion, 79), 100.0);
        assert_eq!(got(&cloud.base, 79), 100.0);
        assert_eq!(got(&cloud.span_a, 79), 100.0);
        assert_eq!(got(&cloud.cloud_b, 79), 100.0);
    }

    // -- RSI -------------------------------------------------------------------

    #[test]
    fn rsi_needs_one_more_bar_than_its_period() {
        let bars = ramp(20);
        let series = rsi(&closes(&bars), 14);
        assert_withheld(&series, 0..14, "rsi(14)");
        assert_reported(&series, 14..20, "rsi(14)");
    }

    #[test]
    fn rsi_of_a_strictly_rising_series_is_one_hundred() {
        let series = rsi(&closes(&ramp(40)), 14);
        for index in 14..40 {
            assert_eq!(got(&series, index), 100.0);
        }
    }

    #[test]
    fn rsi_of_a_strictly_falling_series_is_zero() {
        let series = rsi(&closes(&decline(40)), 14);
        for index in 14..40 {
            assert_eq!(got(&series, index), 0.0);
        }
    }

    #[test]
    fn rsi_of_a_flat_market_is_neutral() {
        assert_eq!(got(&rsi(&closes(&flat(40)), 14), 39), 50.0);
    }

    #[test]
    fn rsi_of_length_two_follows_wilder_smoothing_by_hand() {
        let bars = alternating(12);
        let series = rsi(&closes(&bars), 2);
        // Seed over bars 0..=2: one gain of 1, one loss of 1 -> 0.5 / 0.5 -> RS 1 -> 50.
        assert_close(got(&series, 2), 50.0, "seed");
        // Bar 3 gains 1: avg_gain (0.5 + 1) / 2 = 0.75, avg_loss 0.25 -> RS 3 -> 75.
        assert_close(got(&series, 3), 75.0, "bar 3");
        // Bar 4 loses 1: 0.375 / 0.625 -> RS 0.6 -> 37.5.
        assert_close(got(&series, 4), 37.5, "bar 4");
        // Bar 5 gains again: 0.6875 / 0.3125 -> RS 2.2 -> 68.75.
        assert_close(got(&series, 5), 68.75, "bar 5");
    }

    #[test]
    fn rsi_stays_on_its_scale() {
        for bars in [flat(60), ramp(60), decline(60), alternating(60)] {
            for value in rsi(&closes(&bars), 14).iter().flatten() {
                assert!((0.0..=100.0).contains(value), "RSI left [0,100]: {value}");
            }
        }
    }

    // -- stochastic ------------------------------------------------------------

    #[test]
    fn stochastic_reads_the_top_of_the_range_on_a_ramp() {
        let stoch = stochastic(&ramp(40), STOCH_LENGTH, STOCH_SMOOTH, STOCH_D);
        for index in 15..40 {
            assert_eq!(
                got(&stoch.k, index),
                100.0,
                "a new high every bar reads 100"
            );
        }
        assert_eq!(got(&stoch.d, 17), 100.0);
    }

    #[test]
    fn stochastic_reads_zero_on_a_falling_market_and_the_midpoint_on_a_flat_one() {
        let falling = stochastic(&decline(40), 14, 3, 3);
        for index in 15..40 {
            assert_eq!(got(&falling.k, index), 0.0);
        }
        let flat = stochastic(&flat(40), 14, 3, 3);
        assert_eq!(
            got(&flat.k, 39),
            50.0,
            "a collapsed range reads the midpoint"
        );
        assert_eq!(got(&flat.d, 39), 50.0);
    }

    #[test]
    fn stochastic_waits_for_its_range_and_then_its_smoothing() {
        let stoch = stochastic(&ramp(20), 14, 3, 3);
        // Raw %K starts at bar 13, and three of them are needed before the smoothed
        // line exists at all.
        assert_withheld(&stoch.k, 0..15, "the smoothed %K");
        assert_reported(&stoch.k, 15..20, "the smoothed %K");
        // %D averages three smoothed %K values, so it starts two bars later still.
        assert_withheld(&stoch.d, 0..17, "%D");
        assert_reported(&stoch.d, 17..20, "%D");
    }

    #[test]
    fn stochastic_never_leaves_its_scale() {
        for bars in [flat(120), ramp(120), decline(120), alternating(120)] {
            let stoch = stochastic(&bars, 14, 3, 3);
            for value in stoch.k.iter().flatten().chain(stoch.d.iter().flatten()) {
                assert!(
                    (0.0..=100.0).contains(value),
                    "stochastic left [0,100]: {value}"
                );
            }
        }
    }

    #[test]
    fn stochastic_k_is_the_close_position_in_a_three_bar_example() {
        let bars = vec![
            bar(0, 1.0, 3.0, 1.0, 2.0, 10.0),
            bar(1, 2.0, 4.0, 2.0, 3.0, 10.0),
            bar(2, 3.0, 5.0, 3.0, 4.0, 10.0),
        ];
        // Range 1..5, close 4: (4 - 1) / 4 = 75, and one value is not enough to smooth.
        let stoch = stochastic(&bars, 3, 1, 1);
        assert_eq!(got(&stoch.k, 2), 75.0);
        assert_eq!(got(&stoch.d, 2), 75.0);
    }

    // -- stochastic rsi ---------------------------------------------------------

    #[test]
    fn stoch_rsi_reads_the_midpoint_when_rsi_refuses_to_move() {
        let stoch = stochastic_rsi(&closes(&ramp(60)), 14, 14, 3, 3);
        // RSI is pinned at 100 on a straight ramp, so the stochastics of it have no range.
        assert_eq!(got(&stoch.k, 59), 50.0);
        assert_eq!(got(&stoch.d, 59), 50.0);
    }

    #[test]
    fn stoch_rsi_pins_to_both_ends_of_its_scale_on_a_saw_tooth() {
        // RSI(14) of a 1/2 saw tooth settles into an oscillation between two levels, so
        // the unsmoothed stochastics of it read the top and the bottom of that range on
        // alternate bars.
        let stoch = stochastic_rsi(&closes(&alternating(140)), 14, 14, 1, 1);
        let values: Vec<f64> = stoch.k.iter().flatten().copied().collect();
        assert!(
            values.len() > 100,
            "a 140-bar run should fill the stochastics"
        );
        assert!(
            values.iter().any(|value| *value > 99.0),
            "the top of the RSI range never appeared: {values:?}"
        );
        assert!(values.iter().any(|value| *value < 1.0));
    }

    #[test]
    fn stoch_rsi_smoothing_keeps_the_lines_inside_their_scale() {
        let stoch = stochastic_rsi(&closes(&alternating(140)), 14, 14, 3, 3);
        let values: Vec<f64> = stoch.k.iter().flatten().copied().collect();
        assert!(values.len() > 60);
        for value in values.iter().chain(stoch.d.iter().flatten()) {
            assert!(
                (-EPS..=100.0 + EPS).contains(value),
                "stochastic RSI left [0,100]: {value}"
            );
        }
        let mut distinct = values.clone();
        distinct.dedup();
        assert!(
            distinct.len() > 1,
            "the saw-tooth should move %K: {values:?}"
        );
    }

    #[test]
    fn stoch_rsi_waits_for_both_lengths() {
        let stoch = stochastic_rsi(&closes(&alternating(40)), 14, 14, 3, 3);
        // RSI starts at bar 14, a 14-value lookback over it needs bar 27, then 3 values
        // of smoothing need bar 29.
        assert_withheld(&stoch.k, 0..29, "stochRSI %K");
        assert_reported(&stoch.k, 29..40, "stochRSI %K");
        // %D averages three %K values, so it lands two bars later still.
        assert_withheld(&stoch.d, 0..31, "stochRSI %D");
        assert_reported(&stoch.d, 31..40, "stochRSI %D");
    }

    // -- CCI --------------------------------------------------------------------

    #[test]
    fn cci_of_a_flat_market_is_zero() {
        assert_eq!(got(&cci(&flat(30), 20), 29), 0.0);
    }

    #[test]
    fn cci_of_a_ramp_is_the_deviation_ratio_by_hand() {
        // Typical price climbs one a bar. Over the five bars ending at bar 9 (prices
        // 5..9) the mean is 7, the mean deviation is (2 + 1 + 0 + 1 + 2) / 5 = 1.2 and the
        // last price sits 2 above the mean, so CCI = 2 / (0.015 * 1.2).
        let series = cci(&ramp(10), 5);
        assert_close(
            got(&series, 9),
            2.0 / (0.015 * 1.2),
            "cci(5) on a straight ramp",
        );
        // The same arithmetic applies at bar 4, where the window is prices 1..5.
        assert_close(got(&series, 4), 2.0 / (0.015 * 1.2), "cci(5) at bar 4");
        assert!(
            got(&series, 9) > 100.0,
            "a straight trend is a persistent CCI outlier"
        );
    }

    #[test]
    fn cci_needs_its_window() {
        let series = cci(&ramp(20), 20);
        assert_withheld(&series, 0..19, "cci(20)");
        assert_reported(&series, 19..20, "cci(20)");
    }

    // -- ADX --------------------------------------------------------------------

    #[test]
    fn adx_of_a_flat_market_reports_no_trend_at_all() {
        let adx = adx(&flat(60), 14);
        assert_eq!(got(&adx.plus_di, 30), 0.0);
        assert_eq!(got(&adx.minus_di, 30), 0.0);
        assert_eq!(
            got(&adx.adx, 59),
            0.0,
            "no movement is not a midpoint, it is no trend"
        );
    }

    #[test]
    fn a_ramp_has_plus_di_alone_and_an_adx_inside_its_scale() {
        let adx = adx(&ramp(60), 14);
        assert_eq!(got(&adx.minus_di, 40), 0.0);
        assert!(got(&adx.plus_di, 40) > 0.0);
        // TR and +DM are both constant on a straight ramp, so +DI is constant at 100,
        // DX is constant at 100 and its smoothed average must be 100 exactly.
        assert_eq!(got(&adx.plus_di, 40), 100.0);
        assert_eq!(got(&adx.adx, 27), 100.0);
        assert_eq!(got(&adx.adx, 59), 100.0);
    }

    #[test]
    fn a_decline_mirrors_the_ramp() {
        let adx = adx(&decline(60), 14);
        assert_eq!(got(&adx.plus_di, 40), 0.0);
        assert_eq!(got(&adx.minus_di, 40), 100.0);
        assert_eq!(got(&adx.adx, 59), 100.0);
    }

    #[test]
    fn adx_needs_two_lengths_before_it_answers() {
        let adx = adx(&ramp(40), 14);
        assert_eq!(adx.plus_di[13], None);
        assert!(adx.plus_di[14].is_some());
        assert_withheld(&adx.adx, 0..27, "ADX(14)");
        assert_reported(&adx.adx, 27..40, "ADX(14)");
    }

    #[test]
    fn adx_directional_lines_stay_on_scale() {
        for bars in [flat(120), ramp(120), decline(120), alternating(120)] {
            let adx = adx(&bars, 14);
            for value in adx
                .plus_di
                .iter()
                .flatten()
                .chain(adx.minus_di.iter().flatten())
                .chain(adx.adx.iter().flatten())
            {
                assert!(
                    (-EPS..=100.0 + EPS).contains(value),
                    "directional movement out of [0,100]: {value}"
                );
            }
        }
    }

    // -- Awesome Oscillator -----------------------------------------------------

    #[test]
    fn awesome_oscillator_of_a_ramp_is_the_gap_between_the_two_averages() {
        let series = awesome_oscillator(&ramp(40), AO_FAST, AO_SLOW);
        // Median price equals the close on these bars, and the mean of k consecutive
        // integers sits (k - 1) / 2 behind the last one, so 5 against 34 differs by 14.5.
        assert_eq!(got(&series, 39), 14.5);
        assert_eq!(got(&series, 33), 14.5);
        assert_eq!(
            got(&awesome_oscillator(&flat(40), AO_FAST, AO_SLOW), 39),
            0.0
        );
    }

    #[test]
    fn awesome_oscillator_needs_the_slow_window() {
        let series = awesome_oscillator(&ramp(40), AO_FAST, AO_SLOW);
        assert_withheld(&series, 0..33, "the awesome oscillator");
        assert_reported(&series, 33..40, "the awesome oscillator");
    }

    // -- Momentum ---------------------------------------------------------------

    #[test]
    fn momentum_is_the_change_over_its_lookback() {
        let series = momentum(&closes(&ramp(12)), 10);
        assert_withheld(&series, 0..10, "momentum(10)");
        assert_eq!(got(&series, 10), 10.0);
        assert_eq!(got(&series, 11), 10.0);
        assert_eq!(got(&momentum(&closes(&flat(12)), 10), 11), 0.0);
        assert_eq!(got(&momentum(&closes(&decline(12)), 10), 11), -10.0);
        // Ten bars is an even number of saw teeth, so the close lands on its own level.
        assert_eq!(got(&momentum(&closes(&alternating(12)), 10), 11), 0.0);
        assert_eq!(got(&momentum(&closes(&alternating(12)), 9), 11), 1.0);
    }

    // -- MACD -------------------------------------------------------------------

    #[test]
    fn macd_of_a_flat_market_is_zero_everywhere() {
        let macd = macd(&closes(&flat(60)), 12, 26, 9);
        for index in 0..60 {
            assert_eq!(macd.line[index].unwrap_or(0.0), 0.0);
            assert_eq!(macd.signal[index].unwrap_or(0.0), 0.0);
            assert_eq!(macd.histogram[index].unwrap_or(0.0), 0.0);
        }
        assert!(
            macd.signal[33].is_some(),
            "the signal line is alive by bar 33"
        );
    }

    #[test]
    fn macd_is_positive_in_a_rising_market_and_negative_in_a_falling_one() {
        let rising = macd(&closes(&ramp(80)), 12, 26, 9);
        assert!(got(&rising.line, 79) > 0.0);
        let falling = macd(&closes(&decline(80)), 12, 26, 9);
        assert!(got(&falling.line, 79) < 0.0);
    }

    #[test]
    fn a_straight_trend_gives_a_flat_macd_line_so_the_histogram_reads_zero() {
        // Both averages lag a constant-price-per-bar trend by the same distance, so their
        // difference stops moving and the signal line sits exactly on it. The histogram
        // measures acceleration, and a straight line has none.
        let rising = macd(&closes(&ramp(80)), 12, 26, 9);
        assert_close(
            got(&rising.histogram, 79),
            0.0,
            "histogram on a straight ramp",
        );
    }

    #[test]
    fn the_histogram_turns_up_with_an_accelerating_market_and_down_with_a_slowing_one() {
        let accelerating: Vec<f64> = (1..=80).map(|index| (index * index) as f64).collect();
        assert!(got(&macd(&accelerating, 12, 26, 9).histogram, 79) > 0.0);
        let decelerating: Vec<f64> = (1..=80).map(|index| (index as f64).sqrt() * 10.0).collect();
        let macd_slow = macd(&decelerating, 12, 26, 9);
        assert!(got(&macd_slow.line, 79) > 0.0, "the price still rises");
        assert!(
            got(&macd_slow.histogram, 79) < 0.0,
            "but it rises less each bar, so the line falls"
        );
    }

    #[test]
    fn macd_waits_for_the_slow_average_then_nine_more_bars() {
        let macd = macd(&closes(&ramp(40)), 12, 26, 9);
        assert_withheld(&macd.line, 0..25, "the MACD line");
        assert_reported(&macd.line, 25..40, "the MACD line");
        // The signal is a nine-bar exponential of the line, so it needs eight more.
        assert_withheld(&macd.signal, 0..33, "the MACD signal");
        assert_reported(&macd.signal, 33..40, "the MACD signal");
    }

    #[test]
    fn the_macd_histogram_is_the_line_less_the_signal() {
        let macd = macd(&closes(&alternating(80)), 12, 26, 9);
        for index in 0..80 {
            if let (Some(line), Some(signal), Some(histogram)) =
                (macd.line[index], macd.signal[index], macd.histogram[index])
            {
                assert_close(histogram, line - signal, "histogram at bar {index}");
            }
        }
    }

    // -- Williams %R ------------------------------------------------------------

    #[test]
    fn williams_r_reads_zero_at_the_top_and_minus_one_hundred_at_the_bottom() {
        let rising = williams_r(&ramp(40), 14);
        for index in 13..40 {
            assert_eq!(
                got(&rising, index),
                0.0,
                "a new high is the top of the range"
            );
        }
        let falling = williams_r(&decline(40), 14);
        for index in 13..40 {
            assert_eq!(got(&falling, index), -100.0);
        }
        assert_eq!(got(&williams_r(&flat(40), 14), 39), -50.0);
    }

    #[test]
    fn williams_r_never_leaves_its_scale() {
        for bars in [flat(120), ramp(120), decline(120), alternating(120)] {
            for value in williams_r(&bars, 14).iter().flatten() {
                assert!(
                    *value >= -100.0 - EPS && *value <= 0.0 + EPS,
                    "Williams %R out of [-100, 0]: {value}"
                );
            }
        }
    }

    #[test]
    fn williams_r_of_a_known_three_bar_window() {
        let bars = vec![
            bar(0, 1.0, 3.0, 1.0, 2.0, 10.0),
            bar(1, 2.0, 4.0, 2.0, 3.0, 10.0),
            bar(2, 3.0, 5.0, 3.0, 4.0, 10.0),
        ];
        // Top 5, bottom 1, close 4: -100 * (5 - 4) / 4 = -25.
        assert_eq!(got(&williams_r(&bars, 3), 2), -25.0);
    }

    // -- Bull / Bear Power ------------------------------------------------------

    #[test]
    fn bull_bear_power_of_a_flat_market_is_zero() {
        let bbp = bull_bear_power(&flat(40), 13);
        assert_eq!(got(&bbp.bull, 39), 0.0);
        assert_eq!(got(&bbp.bear, 39), 0.0);
    }

    #[test]
    fn bull_bear_power_measures_each_bar_against_its_own_average() {
        // A ramp whose high and low equal the close: EMA(13) seeded on bars 0..=12 is 7,
        // so bar 12 (price 13) reaches 6 above it on both sides.
        let bbp = bull_bear_power(&ramp(20), 13);
        assert_eq!(got(&bbp.bull, 12), 6.0);
        assert_eq!(got(&bbp.bear, 12), 6.0);
        assert_eq!(bbp.bull[11], None);
    }

    #[test]
    fn bear_power_is_negative_when_the_bar_closes_below_its_average() {
        let mut bars = ramp(20);
        let last = bars.len() - 1;
        bars[last] = bar(last, 1.0, 1.0, 0.5, 0.5, 10.0);
        let bbp = bull_bear_power(&bars, 13);
        assert!(
            got(&bbp.bear, last) < 0.0,
            "the low reached under the average"
        );
        assert!(got(&bbp.bull, last) < 0.0);
    }

    // -- Ultimate Oscillator ----------------------------------------------------

    #[test]
    fn ultimate_oscillator_reads_the_midpoint_of_a_market_that_never_moved() {
        let series = ultimate_oscillator(&flat(60), UO_SHORT, UO_MID, UO_LONG);
        for index in 28..60 {
            assert_eq!(got(&series, index), 50.0);
        }
    }

    #[test]
    fn ultimate_oscillator_is_full_when_every_bar_closes_at_the_top_of_its_range() {
        // Each bar trades 1..2 and closes at 2. Pressure is 2 - min(1, 2) = 1 and the
        // range is max(2, 2) - 1 = 1, so every ratio is 1 and the blend is 100.
        let bars: Vec<Bar> = (0..60)
            .map(|index| bar(index, 1.0, 2.0, 1.0, 2.0, 10.0))
            .collect();
        assert_eq!(
            got(&ultimate_oscillator(&bars, UO_SHORT, UO_MID, UO_LONG), 59),
            100.0
        );
    }

    #[test]
    fn ultimate_oscillator_needs_its_longest_window_plus_the_previous_bar() {
        let series = ultimate_oscillator(&ramp(40), UO_SHORT, UO_MID, UO_LONG);
        assert_withheld(&series, 0..28, "the ultimate oscillator");
        assert_reported(&series, 28..40, "the ultimate oscillator");
        for value in series.iter().flatten() {
            assert!(*value >= 0.0 && *value <= 100.0, "UO out of scale: {value}");
        }
    }

    #[test]
    fn ultimate_oscillator_of_a_bar_that_never_trades_a_range_reads_the_midpoint() {
        // A ramp whose bars are single ticks has no range at all, so no ratio can be
        // formed and the blend reads its own middle rather than 0 or 100.
        let series = ultimate_oscillator(&ramp(40), UO_SHORT, UO_MID, UO_LONG);
        assert_eq!(got(&series, 39), 50.0);
        assert_eq!(
            got(
                &ultimate_oscillator(&decline(40), UO_SHORT, UO_MID, UO_LONG),
                39
            ),
            50.0
        );
    }

    #[test]
    fn ultimate_oscillator_is_empty_when_every_bar_closes_at_the_bottom_of_its_range() {
        // Bars trade 1..2 and close at 1: pressure is 1 - min(1, 1) = 0 against a range
        // of max(1, 2) - 1 = 1, so every ratio is 0 and the blend is 0.
        let bars: Vec<Bar> = (0..60)
            .map(|index| bar(index, 2.0, 2.0, 1.0, 1.0, 10.0))
            .collect();
        assert_eq!(
            got(&ultimate_oscillator(&bars, UO_SHORT, UO_MID, UO_LONG), 59),
            0.0
        );
    }

    // -- ATR --------------------------------------------------------------------

    #[test]
    fn atr_counts_the_gap_the_body_cannot_see() {
        let gapped = vec![
            bar(0, 100.0, 101.0, 99.0, 100.0, 10.0),
            bar(1, 90.0, 91.0, 89.0, 90.0, 10.0),
        ];
        let ranges = true_ranges(&gapped);
        assert_eq!(ranges[0], 2.0);
        // The gap from 100 down to 91 is wider than the bar's own 2-unit range.
        assert_eq!(ranges[1], 11.0);
    }

    #[test]
    fn atr_of_a_flat_market_is_zero_and_of_a_ramp_is_the_step() {
        assert_eq!(got(&atr(&flat(20), 14), 19), 0.0);
        // A ramp's bars trade no range of their own: the whole true range is the step to
        // the previous close, and bar 0 has no previous close to step from.
        let ranges = true_ranges(&ramp(20));
        assert_close(ranges[0], 0.0, "bar 0 has no gap to measure");
        assert!(
            ranges[1..].iter().all(|range| *range == 1.0),
            "every later bar ranges exactly one"
        );
        let series = atr(&ramp(20), 14);
        assert_close(
            got(&series, 13),
            13.0 / 14.0,
            "the seed averages thirteen steps and bar 0's nothing",
        );
        // Wilder smoothing carries thirteen fourteenths of the previous reading, so the
        // number climbs toward the step without ever quite reaching it.
        let last = got(&series, 19);
        assert!(
            last > 0.93 && last < 1.0,
            "atr should approach the step, got {last}"
        );
    }

    #[test]
    fn atr_needs_its_period() {
        let series = atr(&ramp(20), 14);
        assert_withheld(&series, 0..13, "atr(14)");
        assert_reported(&series, 13..20, "atr(14)");
    }

    // -- Donchian ---------------------------------------------------------------

    #[test]
    fn donchian_reports_the_extremes_of_its_own_window() {
        let channel = donchian(&alternating(6), 4);
        // Closes 1,2,1,2 with a half-unit wick: highs 1.5,2.5,1.5,2.5, lows 0.5,1.5,0.5,1.5.
        assert_eq!(got(&channel.upper, 3), 2.5);
        assert_eq!(got(&channel.lower, 3), 0.5);
        assert_eq!(got(&channel.middle, 3), 1.5);
        assert_withheld(&channel.upper, 0..3, "donchian(4)");
    }

    #[test]
    fn a_ramp_makes_a_new_window_high_on_every_bar() {
        let bars = ramp(30);
        let channel = donchian(&bars, 20);
        for (index, bar) in bars.iter().enumerate().take(30).skip(19) {
            assert_eq!(got(&channel.upper, index), bar.close, "bar {index}");
        }
        assert_eq!(got(&channel.lower, 19), 1.0);
        assert_eq!(
            got(&channel.lower, 29),
            11.0,
            "the exit channel follows the trend: bars 10..=29 traded 11 to 30"
        );
    }

    #[test]
    fn donchian_of_a_flat_market_is_the_price_on_all_three_lines() {
        let channel = donchian(&flat(10), 5);
        assert_eq!(got(&channel.upper, 9), 100.0);
        assert_eq!(got(&channel.lower, 9), 100.0);
        assert_eq!(got(&channel.middle, 9), 100.0);
    }

    // -- series helpers ---------------------------------------------------------

    #[test]
    fn rising_and_falling_compare_only_with_the_previous_bar() {
        let series: Vec<Option<f64>> = vec![None, Some(1.0), Some(2.0), Some(2.0), Some(1.0)];
        assert!(!rises(&series, 0));
        assert!(!rises(&series, 1), "the bar before it is None");
        assert!(rises(&series, 2));
        assert!(
            !rises(&series, 3) && !falls(&series, 3),
            "an equal bar is flat"
        );
        assert!(falls(&series, 4));
        assert!(!rises(&series, 99), "a bar past the end is not rising");
    }

    #[test]
    fn helpers_return_the_series_they_claim() {
        let bars = vec![
            bar(0, 10.0, 20.0, 5.0, 15.0, 2.0),
            bar(1, 15.0, 25.0, 9.0, 21.0, 3.0),
        ];
        assert_eq!(closes(&bars), vec![15.0, 21.0]);
        assert_eq!(opens(&bars), vec![10.0, 15.0]);
        assert_eq!(highs(&bars), vec![20.0, 25.0]);
        assert_eq!(lows(&bars), vec![5.0, 9.0]);
        assert_eq!(volumes(&bars), vec![2.0, 3.0]);
        assert_eq!(median_prices(&bars), vec![12.5, 17.0]);
        assert_eq!(
            typical_prices(&bars),
            vec![40.0 / 3.0, 55.0 / 3.0],
            "typical price is high + low + close over 3"
        );
    }

    #[test]
    fn every_series_is_aligned_with_its_bars() {
        for count in [0usize, 1, 5, 40] {
            let bars = ramp(count);
            let prices = closes(&bars);
            let cloud = ichimoku(&bars, 2, 3, 4, 2);
            let adx = adx(&bars, 3);
            let macd = macd(&prices, 2, 3, 2);
            let stoch = stochastic(&bars, 3, 2, 2);
            let stoch_rsi = stochastic_rsi(&prices, 3, 3, 2, 2);
            let bbp = bull_bear_power(&bars, 3);
            let channel = donchian(&bars, 3);
            let lengths = [
                sma(&prices, 3).len(),
                ema(&prices, 3).len(),
                wma(&prices, 3).len(),
                rma(&prices, 3).len(),
                hma(&prices, 3).len(),
                vwma(&bars, 3).len(),
                rsi(&prices, 3).len(),
                momentum(&prices, 3).len(),
                cci(&bars, 3).len(),
                williams_r(&bars, 3).len(),
                atr(&bars, 3).len(),
                awesome_oscillator(&bars, 2, 3).len(),
                ultimate_oscillator(&bars, 2, 3, 4).len(),
                cloud.conversion.len(),
                cloud.cloud_b.len(),
                adx.adx.len(),
                macd.line.len(),
                stoch.k.len(),
                stoch_rsi.d.len(),
                bbp.bull.len(),
                channel.middle.len(),
            ];
            assert!(
                lengths.iter().all(|length| *length == count),
                "a series lost its length at {count} bars: {lengths:?}"
            );
        }
    }

    #[test]
    fn results_repeat_exactly() {
        let bars = alternating(200);
        let prices = closes(&bars);
        let once = (
            rsi(&prices, 14),
            adx(&bars, 14).adx,
            macd(&prices, 12, 26, 9).histogram,
            ultimate_oscillator(&bars, UO_SHORT, UO_MID, UO_LONG),
        );
        let twice = (
            rsi(&prices, 14),
            adx(&bars, 14).adx,
            macd(&prices, 12, 26, 9).histogram,
            ultimate_oscillator(&bars, UO_SHORT, UO_MID, UO_LONG),
        );
        assert_eq!(once, twice, "the same bars must give the same numbers");
    }
}
