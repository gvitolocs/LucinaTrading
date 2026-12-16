//! Strictly causal arithmetic the quant rules share.
//!
//! Every function here is a series function: the value it reports at index `i` is built
//! from `values[..=i]` and nothing else. A prefix of the same input therefore yields the
//! same number, and a later bar cannot rewrite an earlier one — the property the
//! registry's look-ahead tests assert over every rule, and the reason it holds here is
//! that no function is ever handed the future.
//!
//! Degenerate input is answered rather than feared. A series that never moved has no
//! spread to standardise by, so a z-score reads zero instead of inventing an extreme; a
//! volatility that collapses to nothing is floored before anything divides by it; and a
//! capital fraction that comes out non-finite is reported as no position at all.

use lucina_trading_core::Bar;

/// A position the replay is tracking: what it cost, when it opened, and the best close and
/// high it has seen since.
#[derive(Debug, Clone, Copy)]
pub struct Position {
    /// The price the position was opened at.
    pub price: f64,
    /// The bar the position was opened on.
    pub opened_at: usize,
    /// The highest close seen since the entry.
    pub peak_close: f64,
    /// The highest high seen since the entry.
    pub peak_high: f64,
}

impl Position {
    /// A position opened at `price` on bar `index`, marked with that bar's close and high.
    pub fn new(price: f64, index: usize, close: f64, high: f64) -> Self {
        Self {
            price,
            opened_at: index,
            peak_close: close,
            peak_high: high,
        }
    }

    /// Carry the best close and high seen so far forward to a later bar.
    pub fn mark(&mut self, close: f64, high: f64) {
        self.peak_close = self.peak_close.max(close);
        self.peak_high = self.peak_high.max(high);
    }

    /// Bars held, counting the entry bar as the first.
    pub fn held(&self, index: usize) -> usize {
        index.saturating_sub(self.opened_at)
    }
}

/// The intent one bar's close forms, filled at the next bar's open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// Buy at the next bar's open.
    Enter,
    /// Sell at the next bar's open.
    Exit,
}

/// Fixed-order sum, so no iteration order can change the result.
fn sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0f64, |acc, value| acc + value)
}

/// The `window` values ending at `end`, or `None` while the window is not filled.
fn win<T>(values: &[T], end: usize, window: usize) -> Option<&[T]> {
    if window == 0 || end + 1 < window {
        return None;
    }
    Some(&values[end + 1 - window..=end])
}

/// The `window` values ending at `end`, but only when every one of them exists.
fn windowed(series: &[Option<f64>], end: usize, window: usize) -> Option<Vec<f64>> {
    let slice = win(series, end, window)?;
    if !slice.iter().all(Option::is_some) {
        return None;
    }
    Some(slice.iter().flatten().copied().collect())
}

/// Mean of a slice, zero when it is empty.
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    sum(values) / values.len() as f64
}

/// Population variance of a slice, zero when it is empty.
pub fn variance(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let centre = mean(values);
    let mut acc = 0.0f64;
    for value in values {
        let deviation = value - centre;
        acc += deviation * deviation;
    }
    acc / values.len() as f64
}

/// Rolling mean over `window` bars, `None` while the window is not filled.
pub fn rolling_mean(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|index| win(values, index, window).map(mean))
        .collect()
}

/// Rolling population variance over `window` bars, `None` while it is not filled.
pub fn rolling_variance(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|index| win(values, index, window).map(variance))
        .collect()
}

/// Rolling standard deviation over `window` bars, `None` while it is not filled.
pub fn rolling_std(values: &[f64], window: usize) -> Vec<Option<f64>> {
    rolling_variance(values, window)
        .iter()
        .map(|value| value.map(f64::sqrt))
        .collect()
}

/// Rolling sum over `window` bars, `None` while the window is not filled.
pub fn rolling_sum(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|index| win(values, index, window).map(sum))
        .collect()
}

/// Variance over `window` bars, widening to every value seen so far while the window is
/// still filling.
///
/// A recursive filter needs an anchor from its first bar, and an expanding estimate is the
/// only honest one before the window is full: it is the same series the full window reads
/// once the window has bars to read.
pub fn variance_widening(values: &[f64], window: usize) -> Vec<f64> {
    (0..values.len())
        .map(|index| {
            let width = window.max(1).min(index + 1);
            variance(&values[index + 1 - width..=index])
        })
        .collect()
}

/// Exponentially weighted variance of a series, damped by `2 / (period + 1)`.
pub fn ewma_variance(values: &[f64], period: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; values.len()];
    if period == 0 || values.is_empty() {
        return out;
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut previous = 0.0f64;
    for (index, value) in values.iter().enumerate() {
        let squared = value * value;
        previous = if index == 0 {
            squared
        } else {
            alpha * squared + (1.0 - alpha) * previous
        };
        out[index] = previous;
    }
    out
}

/// Exponentially weighted volatility: the square root of [`ewma_variance`].
pub fn ewma_vol(values: &[f64], period: usize) -> Vec<f64> {
    ewma_variance(values, period)
        .iter()
        .map(|value| value.max(0.0).sqrt())
        .collect()
}

/// Log returns of a close series. Bar 0 has no previous close, so it reports zero, and a
/// price that is not positive reports zero rather than a non-finite number.
pub fn log_returns(prices: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; prices.len()];
    for index in 1..prices.len() {
        let previous = prices[index - 1];
        let current = prices[index];
        if previous.is_finite() && current.is_finite() && previous > 0.0 && current > 0.0 {
            out[index] = (current / previous).ln();
        }
    }
    out
}

/// The log distance between a price and the one `lag` bars before it, zero while the lag
/// is not covered or either price is not positive.
pub fn log_gap(prices: &[f64], lag: usize) -> Vec<f64> {
    (0..prices.len())
        .map(|index| match index.checked_sub(lag) {
            Some(prior) if prices[prior] > 0.0 && prices[index] > 0.0 => {
                (prices[index] / prices[prior]).ln()
            }
            _ => 0.0,
        })
        .collect()
}

/// Parkinson range volatility over `window` bars: the high-low range carries variance a
/// close-only measure cannot see. A bar with no range contributes nothing.
pub fn parkinson_vol(bars: &[Bar], window: usize) -> Vec<f64> {
    (0..bars.len())
        .map(|index| {
            let Some(slice) = win(bars, index, window) else {
                return 0.0;
            };
            let mut acc = 0.0f64;
            let mut counted = 0usize;
            for bar in slice {
                if bar.high.is_finite() && bar.low.is_finite() && bar.high > 0.0 && bar.low > 0.0 {
                    acc += (bar.high / bar.low).ln().powi(2);
                    counted += 1;
                }
            }
            if counted == 0 {
                return 0.0;
            }
            (acc / (counted as f64 * 4.0 * 2.0_f64.ln())).sqrt()
        })
        .collect()
}

/// Recursive GARCH(1,1) conditional variance of a return series.
///
/// The recursion is seeded with the variance of the first `seed` returns and then damped
/// by `beta`, shocked by `alpha` times the previous return squared, and anchored by
/// `omega_scale` times the `window`-bar variance — which makes the unconditional variance
/// of the recursion the very variance it is anchored to. Before the anchor window is full
/// the anchor widens to every return seen so far, so the recursion has a number from its
/// first bar instead of collapsing toward zero.
pub fn garch_variance(
    returns: &[f64],
    seed: usize,
    window: usize,
    alpha: f64,
    beta: f64,
    omega_scale: f64,
) -> Vec<f64> {
    let anchor = variance_widening(returns, window);
    let mut out = vec![0.0f64; returns.len()];
    let mut sigma = 0.0f64;
    let mut seeded = false;
    for index in 0..returns.len() {
        let next = if !seeded {
            if index + 1 >= seed {
                sigma = variance(&returns[index + 1 - seed..=index]);
                seeded = true;
                sigma
            } else {
                0.0
            }
        } else {
            let shock = if index >= 1 { returns[index - 1] } else { 0.0 };
            omega_scale * anchor[index] + alpha * shock * shock + beta * sigma
        };
        out[index] = next;
    }
    out
}

/// Least-squares slope and intercept of `y` regressed on `x`, or `None` when the pair
/// cannot be fitted: too few points, no spread in `x`, or a slope that is not finite.
pub fn ols_slope(y: &[f64], x: &[f64]) -> Option<(f64, f64)> {
    if y.len() != x.len() || y.len() < 2 {
        return None;
    }
    let mean_x = mean(x);
    let mean_y = mean(y);
    let mut covariance = 0.0f64;
    let mut spread = 0.0f64;
    for (x_value, y_value) in x.iter().zip(y) {
        let dx = x_value - mean_x;
        let dy = y_value - mean_y;
        covariance += dx * dy;
        spread += dx * dx;
    }
    if !spread.is_finite() || spread <= 0.0 {
        return None;
    }
    let slope = covariance / spread;
    if !slope.is_finite() {
        return None;
    }
    Some((slope, mean_y - slope * mean_x))
}

/// Least-squares slope over every window of `window` pairs ending at each index, `None`
/// while the window is not filled.
pub fn rolling_ols_slopes(y: &[f64], x: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..y.len())
        .map(|index| {
            let end = index + 1;
            if end < window {
                return None;
            }
            let start = end - window;
            ols_slope(&y[start..end], &x[start..end]).map(|(slope, _)| slope)
        })
        .collect()
}

/// Pearson correlation of two equal-length samples, zero when either has no spread.
pub fn correlation(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.len() < 2 {
        return 0.0;
    }
    let mean_x = mean(x);
    let mean_y = mean(y);
    let mut covariance = 0.0f64;
    let mut spread_x = 0.0f64;
    let mut spread_y = 0.0f64;
    for (left, right) in x.iter().zip(y) {
        let dx = left - mean_x;
        let dy = right - mean_y;
        covariance += dx * dy;
        spread_x += dx * dx;
        spread_y += dy * dy;
    }
    if !spread_x.is_finite() || spread_x <= 0.0 || !spread_y.is_finite() || spread_y <= 0.0 {
        return 0.0;
    }
    let value = covariance / (spread_x.sqrt() * spread_y.sqrt());
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

/// Rolling skewness over `window` bars, zero when the window has no spread.
pub fn rolling_skewness(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|index| win(values, index, window).map(skewness))
        .collect()
}

/// Skewness of a slice: the third moment over the cube of the second.
fn skewness(values: &[f64]) -> f64 {
    let centre = mean(values);
    let mut second = 0.0f64;
    let mut third = 0.0f64;
    for value in values {
        let deviation = value - centre;
        second += deviation * deviation;
        third += deviation * deviation * deviation;
    }
    let count = values.len() as f64;
    if !second.is_finite() || second <= 0.0 || count <= 0.0 {
        return 0.0;
    }
    let spread = (second / count).sqrt();
    let value = third / count / (spread * spread * spread);
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

/// Where `values[end]` sits inside the `window` values ending at `end`, as the share of
/// them that are not above it. Ties count as below, so a market that never moved reads 1.
pub fn percentile_rank(values: &[f64], end: usize, window: usize) -> Option<f64> {
    let slice = win(values, end, window)?;
    let current = values[end];
    let below = slice.iter().filter(|other| **other <= current).count();
    Some(below as f64 / slice.len() as f64)
}

/// [`percentile_rank`] over a series with bars it could not measure.
///
/// Bars that were never measured are skipped rather than counted, so the rank is reported
/// once at least `window / 2` of the window — and never fewer than two — were measured, and
/// the bar being ranked was measured itself. Only `values[..=end]` is read.
pub fn percentile_rank_opt(values: &[Option<f64>], end: usize, window: usize) -> Option<f64> {
    let current = values.get(end).copied().flatten()?;
    if !current.is_finite() {
        return None;
    }
    let slice = win(values, end, window)?;
    let mut measured = 0usize;
    let mut below = 0usize;
    for value in slice.iter().flatten().copied() {
        if value.is_finite() {
            measured += 1;
            if value <= current {
                below += 1;
            }
        }
    }
    if measured < (window / 2).max(2) {
        return None;
    }
    Some(below as f64 / measured as f64)
}

/// Kaufman's efficiency ratio: how much of the path travelled is net displacement.
pub fn efficiency_ratio(prices: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..prices.len())
        .map(|index| {
            let slice = win(prices, index, window)?;
            let mut path = 0.0f64;
            for pair in slice.windows(2) {
                path += (pair[1] - pair[0]).abs();
            }
            if !path.is_finite() || path <= 0.0 {
                return Some(0.0);
            }
            let ratio = (slice[slice.len() - 1] - slice[0]).abs() / path;
            if ratio.is_finite() {
                Some(ratio)
            } else {
                Some(0.0)
            }
        })
        .collect()
}

/// Mean and standard deviation of the `window` values ending at `end`.
pub fn mean_and_std(values: &[f64], end: usize, window: usize) -> Option<(f64, f64)> {
    let slice = win(values, end, window)?;
    Some((mean(slice), variance(slice).sqrt()))
}

/// The distance of `values[end]` from its window's mean, in window standard deviations.
///
/// Zero when the window has no spread: a market that never moved is not stretched, and
/// inventing an extreme there would be a lie the rule would trade on.
pub fn z_score(values: &[f64], end: usize, window: usize) -> Option<f64> {
    let (centre, spread) = mean_and_std(values, end, window)?;
    if !spread.is_finite() || spread <= 0.0 {
        return Some(0.0);
    }
    let scaled = (values[end] - centre) / spread;
    Some(if scaled.is_finite() { scaled } else { 0.0 })
}

/// Standardise an optional series over its own rolling window: each value's distance from
/// the window's mean in window standard deviations, clamped to `limit`.
///
/// A window with no spread reads zero, and a window that is not yet full reports `None`
/// rather than a plausible-looking number.
pub fn standardized(series: &[Option<f64>], window: usize, limit: f64) -> Vec<Option<f64>> {
    (0..series.len())
        .map(|index| {
            let values = windowed(series, index, window)?;
            let value = series[index]?;
            let centre = mean(&values);
            let spread = variance(&values).sqrt();
            if !spread.is_finite() || spread <= 0.0 {
                return Some(0.0);
            }
            let scaled = (value - centre) / spread;
            Some(if scaled.is_finite() {
                scaled.clamp(-limit, limit)
            } else {
                0.0
            })
        })
        .collect()
}

/// Clamp a capital fraction into `[0.0, 1.0]`; anything not finite is no position at all.
///
/// Every rule that sizes its entry goes through here, so no leverage and no NaN can reach
/// the tester no matter what the bars did.
pub fn unit_fraction(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
