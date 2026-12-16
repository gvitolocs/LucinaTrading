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

    /// Bars elapsed since the entry, `index - opened_at`: the entry bar itself reads zero and
    /// every bar after it adds one.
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

/// Where `values[end]` sits inside the `window` values ending at `end`: the share of them it
/// is strictly below, with ties counted half. A market that never moved therefore reads 0.5
/// rather than 1, so a calm flat series is never mistaken for an extreme one.
pub fn percentile_rank(values: &[f64], end: usize, window: usize) -> Option<f64> {
    let slice = win(values, end, window)?;
    let current = values[end];
    let below = slice.iter().filter(|other| **other < current).count();
    let equal = slice.iter().filter(|other| **other == current).count();
    Some((below as f64 + 0.5 * equal as f64) / slice.len() as f64)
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
    let mut equal = 0usize;
    for value in slice.iter().flatten().copied() {
        if value.is_finite() {
            measured += 1;
            if value < current {
                below += 1;
            } else if value == current {
                equal += 1;
            }
        }
    }
    if measured < (window / 2).max(2) {
        return None;
    }
    Some((below as f64 + 0.5 * equal as f64) / measured as f64)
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

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    const EPS: f64 = 1e-9;

    fn bar(open: f64, high: f64, low: f64, close: f64) -> Bar {
        Bar::new(
            "TEST",
            Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap(),
            open,
            high,
            low,
            close,
            10.0,
            None::<String>,
        )
    }

    fn assert_close(actual: f64, expected: f64, label: &str) {
        assert!(
            (actual - expected).abs() < EPS * expected.abs().max(1.0),
            "{label}: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn parkinson_vol_reads_the_range_and_nothing_else() {
        // Every bar trades 100 to 110, so the window is twenty copies of one range.
        let wide: Vec<Bar> = (0..20).map(|_| bar(100.0, 110.0, 100.0, 105.0)).collect();
        let vol = parkinson_vol(&wide, 20);
        assert_eq!(vol[0], 0.0, "the window is not filled at bar 0");
        assert_close(
            vol[19],
            (110.0_f64 / 100.0).ln() / (2.0 * 2.0_f64.ln().sqrt()),
            "ln(high/low) over 4 ln 2 per bar",
        );

        // A bar that never traded a range says nothing, and a window of them says nothing.
        let flat: Vec<Bar> = (0..20).map(|_| bar(100.0, 100.0, 100.0, 100.0)).collect();
        assert_eq!(
            parkinson_vol(&flat, 20)[19],
            0.0,
            "a market with no range has no range volatility"
        );

        // A price that is not positive is not a measurement at all.
        let zeroed: Vec<Bar> = (0..20).map(|_| bar(0.0, 0.0, 0.0, 0.0)).collect();
        assert_eq!(parkinson_vol(&zeroed, 20)[19], 0.0);
    }

    #[test]
    fn garch_variance_settles_on_the_variance_it_is_anchored_to() {
        // Returns that alternate by a fixed amount have a known unconditional variance, and
        // the anchored recursion is built to settle on exactly that.
        let returns: Vec<f64> = (0..400)
            .map(|index| if index % 2 == 0 { 0.02 } else { -0.02 })
            .collect();
        let garch = garch_variance(&returns, 20, 100, 0.05, 0.90, 0.05);
        let settled = mean(&garch[300..]);
        let unconditional = variance(&returns);
        assert!(settled.is_finite() && settled > 0.0, "{settled}");
        assert!(
            (settled - unconditional).abs() < unconditional * 0.01,
            "the recursion settled on {settled}, anchored to {unconditional}"
        );
        assert!(
            variance(&garch[300..]).sqrt() < unconditional * 1e-6,
            "a settled recursion should stop moving: {}",
            variance(&garch[300..])
        );
    }

    #[test]
    fn ols_slope_recovers_a_line_and_reads_a_reverting_path() {
        // y = 3 - 0.5x exactly: the fit must give back both numbers.
        let x: Vec<f64> = (0..20).map(|index| index as f64).collect();
        let y: Vec<f64> = x.iter().map(|value| 3.0 - 0.5 * value).collect();
        let (slope, intercept) = ols_slope(&y, &x).expect("a line fits a line");
        assert_close(slope, -0.5, "the drift");
        assert_close(intercept, 3.0, "the level");

        // A path that decays toward its level falls, and the fit flattens as it settles.
        let path: Vec<f64> = (0..40)
            .map(|index| 100.0 + 20.0 * 0.85_f64.powi(index as i32))
            .collect();
        let time: Vec<f64> = (0..40).map(|index| index as f64).collect();
        let (whole, _) = ols_slope(&path, &time).expect("a path fits a line");
        assert!(whole < 0.0, "a path decaying to its level falls: {whole}");
        assert!(
            whole.abs() < 2.0,
            "the decay is over quickly, so the fit is shallow: {whole}"
        );
        let windows = rolling_ols_slopes(&path, &time, 20);
        let measured: Vec<f64> = windows.iter().filter_map(|value| *value).collect();
        let first = measured.first().copied().expect("a filled window");
        let last = measured.last().copied().expect("a filled window");
        assert!(
            last.abs() < first.abs(),
            "the fit flattens as the path settles: {first} then {last}"
        );

        // Degenerate input is answered rather than fitted.
        let flat_x = vec![2.0; 20];
        assert!(
            ols_slope(&y, &flat_x).is_none(),
            "no spread in x means no fit"
        );
        assert!(
            ols_slope(&[1.0], &[1.0]).is_none(),
            "one point is not a fit"
        );
        assert!(ols_slope(&[], &[]).is_none(), "nothing to fit");
        assert!(
            ols_slope(&y, &[0.0; 19]).is_none(),
            "the lengths must agree"
        );
    }

    #[test]
    fn a_flat_series_reads_half_rather_than_top_of_its_own_history() {
        let flat = vec![0.01_f64; 120];
        let ranked = percentile_rank(&flat, 119, 120);
        assert_close(ranked.expect("a filled window"), 0.5, "a constant series");

        let optional: Vec<Option<f64>> = vec![Some(0.01); 120];
        let ranked = percentile_rank_opt(&optional, 119, 120);
        assert_close(ranked.expect("a filled window"), 0.5, "a constant series");

        // The window has to be mostly measured before a rank is reported at all.
        let thin: Vec<Option<f64>> = (0..120)
            .map(|index| if index < 100 { None } else { Some(0.01) })
            .collect();
        assert!(percentile_rank_opt(&thin, 119, 120).is_none());
        assert!(percentile_rank_opt(&optional, 1, 120).is_none());

        // A series that rises through its window ranks just under the top: the mid-rank never
        // claims a bar is above every other when one of them is itself.
        let rising: Vec<Option<f64>> = (0..120).map(|index| Some(index as f64)).collect();
        assert_close(
            percentile_rank_opt(&rising, 119, 120).expect("a filled window"),
            119.5 / 120.0,
            "the highest bar sits above 119 of 120 and ties with itself",
        );
    }
}
