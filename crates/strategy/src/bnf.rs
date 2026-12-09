//! Unmodified BNF mean-reversion baseline.
//!
//! Buy when the close has fallen a fixed fraction below its simple moving
//! average, sell when it recovers back towards the average, and never hold the
//! position longer than the configured horizon. The rules are deliberately
//! boring: they are the reference every later experiment is compared against.
//!
//! Two properties are load-bearing and tested:
//!   * **No look-ahead.** A signal for bar `t` reads `bars[..=t]` only, and the
//!     order it produces can only be filled from bar `t + 1` onwards.
//!   * **Determinism.** Same bars in, same decisions out, independent of any
//!     clock, random source or collection ordering.
//!
//! # The opt-in crypto profile
//!
//! A 7% stop and an 8% dip are sized for a global equity ETF. Bitcoin moves in
//! multiples of that, so the same rules with volatility-scaled thresholds are
//! offered as an opt-in profile (`--profile crypto`). `BnfParams::default()` and
//! every constant above stay exactly as they are: the profile is additive, and
//! each new field is `None` — off — until a profile sets it.
//!
//! The profile's values are **starting values, not tuned results**. Nothing here
//! has been optimised on any series, and none of it should be read as a claim
//! that bitcoin mean-reverts at two standard deviations. They are a first set of
//! numbers a real experiment can be run against and then changed:
//!   * entry: divergence at or below `-2.0` times the standard deviation of the
//!     divergence over the same (`sma_window` = 20) window, replacing the fixed
//!     percentage trigger;
//!   * exit: divergence back above `-0.5` times that deviation, or above the
//!     unchanged fixed exit divergence, whichever is reached first;
//!   * protective stop: `3.0` average true ranges of `ATR(14)` below the fill,
//!     measured at the bar the position was opened, instead of a flat 7%;
//!   * trend filter: enter only while the close is above its own 200-bar average;
//!     a history shorter than 200 bars means no entry;
//!   * time stop: unchanged, 10 bars.

use lucina_trading_core::Bar;
use serde::{Deserialize, Serialize};

/// Reference window length used by the published baseline.
pub const DEFAULT_SMA_WINDOW: usize = 25;
/// A close 8% under the average is the entry trigger.
pub const DEFAULT_ENTRY_DIVERGENCE: f64 = -0.08;
/// Exit once the close is within 1% under the average.
pub const DEFAULT_EXIT_DIVERGENCE: f64 = -0.01;
/// Protective stop measured from the fill price.
pub const DEFAULT_STOP_LOSS_PCT: f64 = 0.07;
/// Time stop, in bars.
pub const DEFAULT_MAX_HOLDING_DAYS: usize = 10;

/// Length of the true-range average a volatility stop is measured over.
pub const ATR_WINDOW: usize = 14;

/// Moving-average window the crypto profile starts from.
pub const CRYPTO_SMA_WINDOW: usize = 20;
/// Standard deviations below the average the crypto profile starts an entry at.
pub const CRYPTO_ENTRY_SIGMA: f64 = 2.0;
/// Standard deviations above the trough the crypto profile exits at.
pub const CRYPTO_EXIT_SIGMA: f64 = 0.5;
/// Average true ranges below the fill the crypto profile stops out at.
pub const CRYPTO_ATR_STOP_MULTIPLE: f64 = 3.0;
/// Trend-filter window the crypto profile starts from.
pub const CRYPTO_TREND_WINDOW: usize = 200;

/// What the baseline decided to do about a bar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "action")]
pub enum Action {
    /// Stay flat, or keep the position for now.
    Nothing,
    /// Buy at `limit_price` on the next bar.
    Enter { limit_price: f64 },
    /// Sell the whole position at `limit_price` on the next bar.
    Exit {
        reason: ExitReason,
        limit_price: f64,
    },
}

impl Action {
    pub fn is_actionable(&self) -> bool {
        !matches!(self, Action::Nothing)
    }
}

/// Why a held position was released.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitReason {
    /// Price reverted to within the exit divergence of the average.
    Reversion,
    /// Price fell through the protective stop.
    StopLoss,
    /// The holding horizon elapsed.
    MaxHolding,
}

impl ExitReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExitReason::Reversion => "reversion",
            ExitReason::StopLoss => "stop-loss",
            ExitReason::MaxHolding => "max-holding",
        }
    }
}

impl std::fmt::Display for ExitReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The position the baseline believes it holds, as understood at the signal bar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Holding {
    /// Units held.
    pub quantity: f64,
    /// Average acquisition price, fees included, instrument currency.
    pub average_price: f64,
    /// Index of the bar the position was opened on.
    pub opened_at_index: usize,
}

/// Which set of optional rules a run asks for. The baseline is the published
/// reference and must stay reachable unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BnfProfile {
    /// The published baseline: every optional rule off.
    Baseline,
    /// The crypto starting values documented at the top of this module.
    Crypto,
}

/// Tunable rules of the baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BnfParams {
    pub sma_window: usize,
    pub entry_divergence: f64,
    pub exit_divergence: f64,
    pub stop_loss_pct: f64,
    pub max_holding_days: usize,
    /// Below this traded volume the bar is not investable.
    pub min_volume: f64,
    /// Entry at or below `-entry_sigma` standard deviations of the divergence over
    /// the same window. When set it replaces the fixed `entry_divergence` trigger;
    /// while the deviation cannot be measured there is no entry.
    pub entry_sigma: Option<f64>,
    /// Exit once the divergence is back above `-exit_sigma` standard deviations, or
    /// above the fixed `exit_divergence`, whichever is reached first.
    pub exit_sigma: Option<f64>,
    /// Protective stop this many average true ranges below the fill instead of the
    /// fixed `stop_loss_pct` fraction. A position opened before `ATR_WINDOW` bars
    /// have a measurable range keeps the fixed stop.
    pub atr_stop_multiple: Option<f64>,
    /// Enter only while the close is above its own average over this many bars. A
    /// history shorter than the window means no entry.
    pub trend_sma_window: Option<usize>,
}

impl BnfProfile {
    /// Which parameter set a name on the command line selects.
    pub fn params(self) -> BnfParams {
        match self {
            BnfProfile::Baseline => BnfParams::default(),
            BnfProfile::Crypto => BnfParams {
                sma_window: CRYPTO_SMA_WINDOW,
                entry_sigma: Some(CRYPTO_ENTRY_SIGMA),
                exit_sigma: Some(CRYPTO_EXIT_SIGMA),
                atr_stop_multiple: Some(CRYPTO_ATR_STOP_MULTIPLE),
                trend_sma_window: Some(CRYPTO_TREND_WINDOW),
                ..BnfParams::default()
            },
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            BnfProfile::Baseline => "baseline",
            BnfProfile::Crypto => "crypto",
        }
    }
}

impl std::fmt::Display for BnfProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for BnfProfile {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name.trim().to_ascii_lowercase().as_str() {
            "baseline" => Ok(Self::Baseline),
            "crypto" => Ok(Self::Crypto),
            other => Err(format!(
                "unknown profile {other:?}; expected baseline or crypto"
            )),
        }
    }
}

impl Default for BnfParams {
    fn default() -> Self {
        Self {
            sma_window: DEFAULT_SMA_WINDOW,
            entry_divergence: DEFAULT_ENTRY_DIVERGENCE,
            exit_divergence: DEFAULT_EXIT_DIVERGENCE,
            stop_loss_pct: DEFAULT_STOP_LOSS_PCT,
            max_holding_days: DEFAULT_MAX_HOLDING_DAYS,
            min_volume: 0.0,
            entry_sigma: None,
            exit_sigma: None,
            atr_stop_multiple: None,
            trend_sma_window: None,
        }
    }
}

impl BnfParams {
    /// Rejects parameter sets that would make the rules meaningless.
    pub fn validate(&self) -> Result<(), String> {
        if self.sma_window < 2 {
            return Err(format!(
                "sma_window must be at least 2, got {}",
                self.sma_window
            ));
        }
        if !self.entry_divergence.is_finite() || self.entry_divergence >= 0.0 {
            return Err(format!(
                "entry_divergence must be a finite negative fraction, got {}",
                self.entry_divergence
            ));
        }
        if !self.exit_divergence.is_finite() || self.exit_divergence <= self.entry_divergence {
            return Err(format!(
                "exit_divergence ({}) must be finite and above entry_divergence ({})",
                self.exit_divergence, self.entry_divergence
            ));
        }
        if !self.stop_loss_pct.is_finite() || self.stop_loss_pct <= 0.0 || self.stop_loss_pct >= 1.0
        {
            return Err(format!(
                "stop_loss_pct must be a finite fraction strictly inside (0, 1), got {}",
                self.stop_loss_pct
            ));
        }
        if self.max_holding_days == 0 {
            return Err("max_holding_days must be at least 1".to_string());
        }
        if !self.min_volume.is_finite() || self.min_volume < 0.0 {
            return Err(format!(
                "min_volume must be finite and non-negative, got {}",
                self.min_volume
            ));
        }
        for (name, value) in [
            ("entry_sigma", self.entry_sigma),
            ("exit_sigma", self.exit_sigma),
            ("atr_stop_multiple", self.atr_stop_multiple),
        ] {
            if value.is_some_and(|multiple| !multiple.is_finite() || multiple <= 0.0) {
                return Err(format!(
                    "{name} must be a finite positive multiple, got {}",
                    value.unwrap_or_default()
                ));
            }
        }
        if self.sma_window < 2 && (self.entry_sigma.is_some() || self.exit_sigma.is_some()) {
            return Err("a volatility trigger needs a window of at least 2 bars".to_string());
        }
        if self.trend_sma_window.is_some_and(|window| window < 2) {
            return Err(format!(
                "trend_sma_window must be at least 2, got {}",
                self.trend_sma_window.unwrap_or_default()
            ));
        }
        Ok(())
    }

    /// Simple moving average of the closes ending at `index`, inclusive.
    pub fn moving_average(&self, closes: &[f64], index: usize) -> Option<f64> {
        Self::average_over(closes, index, self.sma_window)
    }

    fn average_over(closes: &[f64], index: usize, window: usize) -> Option<f64> {
        if window < 2 || index + 1 < window {
            return None;
        }
        let start = index + 1 - window;
        let sum: f64 = closes[start..=index].iter().sum();
        Some(sum / window as f64)
    }

    /// Standard deviation of the divergence from the moving average over the same
    /// window, as measured up to and including `index`. `None` while there are not
    /// yet `sma_window` divergences to measure, which needs a window twice over.
    pub fn divergence_deviation(&self, closes: &[f64], index: usize) -> Option<f64> {
        let window = self.sma_window;
        let start = index.checked_add(1)?.checked_sub(window)?;
        if start < window - 1 {
            return None;
        }
        let mut values = Vec::with_capacity(window);
        for at in start..=index {
            let average = self.moving_average(closes, at)?;
            if average <= 0.0 {
                return None;
            }
            values.push(closes[at] / average - 1.0);
        }
        let mean = values.iter().sum::<f64>() / window as f64;
        let variance = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / window as f64;
        Some(variance.max(0.0).sqrt())
    }

    /// Simple average of the last `ATR_WINDOW` true ranges ending at `index`. The
    /// true range of a bar is its own range widened to the previous close.
    pub fn true_range_average(&self, bars: &[Bar], index: usize) -> Option<f64> {
        if index < ATR_WINDOW {
            return None;
        }
        let mut total = 0.0;
        for at in (index + 1 - ATR_WINDOW)..=index {
            let bar = bars.get(at)?;
            let previous = bars.get(at - 1)?;
            let range = (bar.high - bar.low)
                .max((bar.high - previous.close).abs())
                .max((bar.low - previous.close).abs());
            if !range.is_finite() {
                return None;
            }
            total += range;
        }
        Some(total / ATR_WINDOW as f64)
    }

    /// The long-window average the trend filter compares the close against.
    pub fn trend_average(&self, closes: &[f64], index: usize) -> Option<f64> {
        Self::average_over(closes, index, self.trend_sma_window?)
    }

    /// Divergence at or below which an entry fires, or `None` when the entry is
    /// volatility-scaled and the deviation is not measurable yet.
    pub fn entry_trigger(&self, deviation: Option<f64>) -> Option<f64> {
        match (self.entry_sigma, deviation) {
            (Some(multiple), Some(deviation)) => Some(-multiple * deviation),
            (Some(_), None) => None,
            (None, _) => Some(self.entry_divergence),
        }
    }

    /// Divergence at or above which a held position counts as reverted: the fixed
    /// rule, or the volatility-scaled one, whichever a recovering price reaches first.
    pub fn exit_trigger(&self, deviation: Option<f64>) -> f64 {
        match (self.exit_sigma, deviation) {
            (Some(multiple), Some(deviation)) => self.exit_divergence.min(-multiple * deviation),
            _ => self.exit_divergence,
        }
    }

    /// Protective stop for an entry price.
    pub fn stop_price(&self, entry_price: f64) -> f64 {
        entry_price * (1.0 - self.stop_loss_pct)
    }

    /// Protective stop for a position, measured from the fill. With
    /// `atr_stop_multiple` set the distance is that many average true ranges at the
    /// bar the position was opened; otherwise, or when the range is not measurable
    /// there, the fixed `stop_loss_pct` fraction applies.
    pub fn protective_stop(&self, bars: &[Bar], holding: &Holding) -> f64 {
        if self.atr_stop_multiple.is_some() {
            if let (Some(multiple), Some(range)) = (
                self.atr_stop_multiple,
                self.true_range_average(bars, holding.opened_at_index),
            ) {
                return holding.average_price - multiple * range;
            }
        }
        self.stop_price(holding.average_price)
    }
}

/// A single, explainable decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Signal {
    pub action: Action,
    pub close: f64,
    pub sma: Option<f64>,
    pub divergence: Option<f64>,
    /// Human-readable justification, journalled verbatim.
    pub rationale: String,
}

/// The baseline itself. Stateless apart from its parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct BnfStrategy {
    params: BnfParams,
}

impl BnfStrategy {
    /// Build the baseline from parameters. Panics on a parameter set that cannot
    /// produce meaningful rules.
    pub fn new(params: BnfParams) -> Self {
        match params.validate() {
            Ok(()) => Self { params },
            Err(reason) => panic!("invalid BNF parameters: {reason}"),
        }
    }

    /// The published baseline.
    pub fn baseline() -> Self {
        Self::new(BnfParams::default())
    }

    /// The crypto starting values, as close to `baseline()` as the profile gets.
    pub fn crypto() -> Self {
        Self::new(BnfProfile::Crypto.params())
    }

    /// The strategy a profile name on the command line selects.
    pub fn for_profile(profile: BnfProfile) -> Self {
        Self::new(profile.params())
    }

    pub fn params(&self) -> &BnfParams {
        &self.params
    }

    /// Decide what to do after seeing bar `index`.
    ///
    /// `bars` may be the full history; only `bars[..=index]` is read. Returns
    /// `None` while the moving average has too little data to mean anything.
    pub fn signal(&self, bars: &[Bar], index: usize, holding: Option<&Holding>) -> Option<Signal> {
        let bar = bars.get(index)?;
        let closes: Vec<f64> = bars[..=index].iter().map(|entry| entry.close).collect();
        let sma = self.params.moving_average(&closes, index)?;
        let divergence = if sma > 0.0 {
            bar.close / sma - 1.0
        } else {
            return None;
        };

        if bar.volume < self.params.min_volume {
            return Some(Signal {
                action: Action::Nothing,
                close: bar.close,
                sma: Some(sma),
                divergence: Some(divergence),
                rationale: format!(
                    "volume {:.0} below the {:.0} floor, ignoring the {:.2}% divergence",
                    bar.volume,
                    self.params.min_volume,
                    divergence * 100.0
                ),
            });
        }

        let deviation = if self.params.entry_sigma.is_some() || self.params.exit_sigma.is_some() {
            self.params.divergence_deviation(&closes, index)
        } else {
            None
        };
        let stop = holding
            .filter(|position| position.quantity > 0.0)
            .map(|position| self.params.protective_stop(&bars[..=index], position));

        let action = match holding {
            Some(position) if position.quantity > 0.0 => {
                let held_bars = index.saturating_sub(position.opened_at_index);
                if stop.is_some_and(|stop| bar.close <= stop) {
                    Action::Exit {
                        reason: ExitReason::StopLoss,
                        limit_price: bar.close,
                    }
                } else if divergence >= self.params.exit_trigger(deviation) {
                    Action::Exit {
                        reason: ExitReason::Reversion,
                        limit_price: bar.close,
                    }
                } else if held_bars >= self.params.max_holding_days {
                    Action::Exit {
                        reason: ExitReason::MaxHolding,
                        limit_price: bar.close,
                    }
                } else {
                    Action::Nothing
                }
            }
            _ if self.entry_allowed(&closes, index, bar, divergence, deviation) => Action::Enter {
                limit_price: bar.close,
            },
            _ => Action::Nothing,
        };

        let scale = match (self.params.entry_sigma, deviation) {
            (Some(multiple), Some(deviation)) => {
                format!(", {:.2} times the {:.4} deviation", multiple, deviation)
            }
            _ => String::new(),
        };
        let rationale = match action {
            Action::Enter { limit_price } => format!(
                "close {:.4} is {:.2}% below the {}-bar average {:.4}{}: buying the dip at {:.4}",
                bar.close,
                divergence * 100.0,
                self.params.sma_window,
                sma,
                scale,
                limit_price
            ),
            Action::Exit {
                reason,
                limit_price,
            } => match reason {
                ExitReason::StopLoss => format!(
                    "close {:.4} fell through the stop {:.4}: exiting at {:.4}",
                    bar.close,
                    stop.unwrap_or_else(|| self
                        .params
                        .stop_price(holding.map_or(bar.close, |entry| entry.average_price))),
                    limit_price
                ),
                ExitReason::Reversion => format!(
                    "close {:.4} recovered to {:.2}% of the average {:.4}: taking the reversion",
                    bar.close,
                    divergence * 100.0,
                    sma
                ),
                ExitReason::MaxHolding => format!(
                    "held for {} bars, the horizon is {}: releasing at {:.4}",
                    index.saturating_sub(holding.map_or(0, |entry| entry.opened_at_index)),
                    self.params.max_holding_days,
                    limit_price
                ),
            },
            Action::Nothing => format!(
                "close {:.4} is {:.2}% from the {}-bar average {:.4}, inside the rules{}",
                bar.close,
                divergence * 100.0,
                self.params.sma_window,
                sma,
                self.trend_note(&closes, index, bar)
            ),
        };

        Some(Signal {
            action,
            close: bar.close,
            sma: Some(sma),
            divergence: Some(divergence),
            rationale,
        })
    }

    /// Whether the flat-side rules ask for an entry here: the trigger, then the
    /// trend gate.
    fn entry_allowed(
        &self,
        closes: &[f64],
        index: usize,
        bar: &Bar,
        divergence: f64,
        deviation: Option<f64>,
    ) -> bool {
        match self.params.entry_trigger(deviation) {
            Some(trigger) if divergence <= trigger => self.trend_allowed(closes, index, bar),
            _ => false,
        }
    }

    /// A profile without a trend window is always allowed; one with a window needs
    /// a history long enough to average and a close above that average.
    fn trend_allowed(&self, closes: &[f64], index: usize, bar: &Bar) -> bool {
        if self.params.trend_sma_window.is_none() {
            return true;
        }
        self.params
            .trend_average(closes, index)
            .is_some_and(|average| bar.close > average)
    }

    /// Why the trend gate kept the strategy flat, in the journal's words.
    fn trend_note(&self, closes: &[f64], index: usize, bar: &Bar) -> String {
        let Some(window) = self.params.trend_sma_window else {
            return String::new();
        };
        match self.params.trend_average(closes, index) {
            None => format!(", the {window}-bar trend average needs {window} bars"),
            Some(average) if bar.close <= average => {
                format!(", under the {window}-bar trend average {average:.4}")
            }
            Some(_) => String::new(),
        }
    }
}

impl Default for BnfStrategy {
    fn default() -> Self {
        Self::baseline()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    fn series(closes: &[f64]) -> Vec<Bar> {
        series_with_volume(closes, 1_000_000.0)
    }

    fn series_with_volume(closes: &[f64], volume: f64) -> Vec<Bar> {
        closes
            .iter()
            .enumerate()
            .map(|(index, close)| {
                Bar::new(
                    "VWCEd_EQ",
                    Utc.with_ymd_and_hms(2026, 1, index as u32 % 28 + 1, 9, 0, 0)
                        .unwrap()
                        + chrono::Duration::days(index as i64 / 28),
                    close * 0.99,
                    close * 1.02,
                    close * 0.97,
                    *close,
                    volume,
                    None::<String>,
                )
            })
            .collect()
    }

    fn flat(count: usize, price: f64) -> Vec<f64> {
        vec![price; count]
    }

    #[test]
    fn the_baseline_matches_the_published_parameters() {
        let params = BnfParams::default();
        assert_eq!(params.sma_window, 25);
        assert_eq!(params.entry_divergence, -0.08);
        assert_eq!(params.exit_divergence, -0.01);
        assert_eq!(params.stop_loss_pct, 0.07);
        assert_eq!(params.max_holding_days, 10);
        assert_eq!(params.min_volume, 0.0);
        assert_eq!(BnfStrategy::default(), BnfStrategy::baseline());
        assert_eq!(params.stop_price(100.0), 93.0);
    }

    #[test]
    fn nonsense_parameters_are_refused() {
        for bad in [
            BnfParams {
                sma_window: 1,
                ..BnfParams::default()
            },
            BnfParams {
                entry_divergence: 0.0,
                ..BnfParams::default()
            },
            BnfParams {
                entry_divergence: f64::NAN,
                ..BnfParams::default()
            },
            BnfParams {
                exit_divergence: -0.20,
                ..BnfParams::default()
            },
            BnfParams {
                stop_loss_pct: 0.0,
                ..BnfParams::default()
            },
            BnfParams {
                stop_loss_pct: 1.0,
                ..BnfParams::default()
            },
            BnfParams {
                max_holding_days: 0,
                ..BnfParams::default()
            },
            BnfParams {
                min_volume: -1.0,
                ..BnfParams::default()
            },
        ] {
            assert!(bad.validate().is_err(), "accepted {bad:?}");
        }
        assert!(BnfParams {
            sma_window: 2,
            entry_divergence: -0.5,
            exit_divergence: -0.1,
            stop_loss_pct: 0.01,
            max_holding_days: 1,
            min_volume: 1.0,
            entry_sigma: None,
            exit_sigma: None,
            atr_stop_multiple: None,
            trend_sma_window: None,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn the_average_needs_the_whole_window() {
        let params = BnfParams::default();
        let closes = flat(30, 100.0);
        assert_eq!(params.moving_average(&closes, 23), None);
        assert_eq!(params.moving_average(&closes, 24), Some(100.0));
        // Only the last 25 closes count, so bar 0 drops out at index 25.
        let mut skewed = closes.clone();
        skewed[0] = 1.0;
        assert_eq!(params.moving_average(&skewed, 24), Some(96.04));
        assert_eq!(params.moving_average(&skewed, 25), Some(100.0));
        let windowed = BnfStrategy::new(BnfParams {
            sma_window: 2,
            ..BnfParams::default()
        });
        let closes = [100.0, 110.0, 120.0];
        assert_eq!(windowed.params().moving_average(&closes, 2), Some(115.0));
        assert_eq!(windowed.params().moving_average(&closes, 1), Some(105.0));
        assert_eq!(windowed.params().moving_average(&closes, 0), None);
    }

    #[test]
    fn no_signal_before_the_window_is_full() {
        let strategy = BnfStrategy::baseline();
        let bars = series(&flat(24, 50.0));
        for index in 0..24 {
            assert_eq!(strategy.signal(&bars, index, None), None);
        }
        let bars = series(&flat(25, 50.0));
        let signal = strategy.signal(&bars, 24, None).expect("25 bars");
        assert_eq!(signal.action, Action::Nothing);
        assert_eq!(signal.sma, Some(50.0));
        assert_eq!(signal.divergence, Some(0.0));
    }

    /// A four-bar window plus a preceding hundred make the arithmetic exact:
    /// `(100 + 104 + 104 + close) / 4` is a round average for any `close`.
    fn short_window() -> BnfStrategy {
        BnfStrategy::new(BnfParams {
            sma_window: 4,
            ..BnfParams::default()
        })
    }

    fn ending_at(close: f64) -> Vec<Bar> {
        series(&[100.0, 104.0, 104.0, close])
    }

    #[test]
    fn an_eight_percent_dip_triggers_an_entry_and_nothing_else_does() {
        let strategy = short_window();
        for (close, average, expected) in [
            (92.01, 100.0025, false),
            (91.5, 99.875, true),
            (80.0, 97.0, true),
            (100.0, 102.0, false),
            (110.0, 104.5, false),
        ] {
            let bars = ending_at(close);
            let signal = strategy.signal(&bars, 3, None).unwrap();
            assert_eq!(signal.sma, Some(average), "close {close}");
            assert_eq!(
                matches!(signal.action, Action::Enter { .. }),
                expected,
                "close {close}: {signal:?}"
            );
            if expected {
                assert_eq!(signal.action, Action::Enter { limit_price: close });
                assert!(signal.rationale.contains("buying the dip"));
            }
        }
        // The trigger is inclusive: a threshold equal to the divergence enters.
        let depth = strategy
            .signal(&ending_at(88.0), 3, None)
            .unwrap()
            .divergence
            .unwrap();
        assert!(depth < -0.08, "{depth}");
        let exact = BnfStrategy::new(BnfParams {
            sma_window: 4,
            entry_divergence: depth,
            ..BnfParams::default()
        });
        assert!(matches!(
            exact.signal(&ending_at(88.0), 3, None).unwrap().action,
            Action::Enter { .. }
        ));
        // The index past the end of the series is not a bar.
        let bars = ending_at(92.0);
        assert_eq!(strategy.signal(&bars, bars.len(), None), None);
    }

    #[test]
    fn a_rebound_to_the_exit_divergence_closes_the_position() {
        let strategy = BnfStrategy::baseline();
        let holding = Holding {
            quantity: 4.0,
            average_price: 92.0,
            opened_at_index: 25,
        };
        let mut closes = flat(24, 100.0);
        closes.push(100.0);
        let bars = series(&closes);
        for (close, expected) in [
            (92.5, Action::Nothing),
            (
                99.1,
                Action::Exit {
                    reason: ExitReason::Reversion,
                    limit_price: 99.1,
                },
            ),
            (
                100.4,
                Action::Exit {
                    reason: ExitReason::Reversion,
                    limit_price: 100.4,
                },
            ),
        ] {
            closes[24] = close;
            let bars = series(&closes);
            let signal = strategy.signal(&bars, 24, Some(&holding)).unwrap();
            assert_eq!(signal.action, expected, "close {close}: {signal:?}");
            assert!(bars.len() == 25);
        }
        let signal = strategy.signal(&bars, 24, Some(&holding)).unwrap();
        assert!(signal.rationale.contains("taking the reversion"));
    }

    #[test]
    fn the_stop_comes_first_and_is_measured_from_the_fill_price() {
        let strategy = short_window();
        let holding = Holding {
            quantity: 4.0,
            average_price: 100.0,
            opened_at_index: 0,
        };
        // The stop is 93. A crash far under the average cannot be read as a
        // reversion, so only the stop can fire.
        let bars = series(&[100.0, 100.0, 100.0, 60.0]);
        let signal = strategy.signal(&bars, 3, Some(&holding)).unwrap();
        assert_eq!(
            signal.action,
            Action::Exit {
                reason: ExitReason::StopLoss,
                limit_price: 60.0
            }
        );
        assert!(signal.rationale.contains("stop"), "{signal:?}");

        // Above the stop, the reversion rule takes over: 94 equals its own
        // average, so the position is released even though 94 is far below 100.
        let bars = series(&[94.0, 94.0, 94.0, 94.0]);
        assert_eq!(
            strategy.signal(&bars, 3, Some(&holding)).unwrap().action,
            Action::Exit {
                reason: ExitReason::Reversion,
                limit_price: 94.0
            },
            "stop 93 was not touched"
        );
        // Exactly on the stop it fires, because the rule is `<=`.
        let bars = series(&[130.0, 130.0, 130.0, 93.0]);
        assert_eq!(
            strategy.signal(&bars, 3, Some(&holding)).unwrap().action,
            Action::Exit {
                reason: ExitReason::StopLoss,
                limit_price: 93.0
            }
        );
        // Just above the stop, with the average far away, the position is kept.
        let bars = series(&[130.0, 130.0, 130.0, 93.01]);
        assert_eq!(
            strategy.signal(&bars, 3, Some(&holding)).unwrap().action,
            Action::Nothing
        );
    }

    #[test]
    fn the_time_stop_releases_a_stagnant_position() {
        // A wide stop keeps the horizon as the only exit that can fire.
        let strategy = BnfStrategy::new(BnfParams {
            sma_window: 4,
            stop_loss_pct: 0.5,
            max_holding_days: 2,
            ..BnfParams::default()
        });
        let closes = [104.0, 104.0, 104.0, 94.0, 92.0, 90.0, 88.0];
        let bars = series(&closes);
        let opened_at_index = 3;
        for (index, close) in closes.iter().enumerate().skip(opened_at_index) {
            let holding = Holding {
                quantity: 4.0,
                average_price: 100.0,
                opened_at_index,
            };
            let held = index - opened_at_index;
            let signal = strategy.signal(&bars, index, Some(&holding)).unwrap();
            let expected = if held < 2 {
                Action::Nothing
            } else {
                Action::Exit {
                    reason: ExitReason::MaxHolding,
                    limit_price: *close,
                }
            };
            assert_eq!(signal.action, expected, "index {index}");
            if held >= 2 {
                assert!(signal.rationale.contains("horizon"), "{signal:?}");
            }
        }
    }

    #[test]
    fn illiquid_bars_are_ignored_even_on_a_deep_dip() {
        let strategy = BnfStrategy::new(BnfParams {
            min_volume: 500_000.0,
            ..BnfParams::default()
        });
        let mut closes = flat(25, 100.0);
        closes[24] = 80.0;
        let thin = series_with_volume(&closes, 100.0);
        let signal = strategy.signal(&thin, 24, None).unwrap();
        assert_eq!(signal.action, Action::Nothing);
        assert!(signal.rationale.contains("below"), "{signal:?}");
        // The divergence is still reported so the journal keeps the context.
        assert!((signal.divergence.unwrap() - 0.0208333).abs() > 0.1);

        let liquid = series_with_volume(&closes, 500_000.0);
        assert_eq!(
            strategy.signal(&liquid, 24, None).unwrap().action,
            Action::Enter { limit_price: 80.0 },
            "exactly the floor is tradable"
        );
    }

    #[test]
    fn an_empty_position_is_treated_as_flat() {
        let strategy = BnfStrategy::baseline();
        let mut closes = flat(25, 100.0);
        closes[24] = 80.0;
        let bars = series(&closes);
        let emptied = Holding {
            quantity: 0.0,
            average_price: 80.0,
            opened_at_index: 20,
        };
        assert_eq!(
            strategy.signal(&bars, 24, Some(&emptied)).unwrap().action,
            Action::Enter { limit_price: 80.0 }
        );
    }

    #[test]
    fn a_signal_never_reads_the_bar_it_is_asked_about_later() {
        let strategy = BnfStrategy::baseline();
        let mut closes = flat(40, 100.0);
        closes[30] = 60.0;
        let bars = series(&closes);
        let holding = Holding {
            quantity: 4.0,
            average_price: 99.0,
            opened_at_index: 26,
        };

        for index in 24..40 {
            // Truncating the future must not change the present.
            let truncated = bars[..=index].to_vec();
            assert_eq!(
                strategy.signal(&truncated, index, Some(&holding)),
                strategy.signal(&bars, index, Some(&holding)),
                "bar {index} changed when later bars were removed"
            );

            // Corrupting every later bar must not change the present either.
            let mut poisoned = closes.clone();
            for later in poisoned.iter_mut().skip(index + 1) {
                *later = 10_000.0;
            }
            let poisoned = series(&poisoned);
            assert_eq!(
                strategy.signal(&poisoned, index, Some(&holding)),
                strategy.signal(&bars, index, Some(&holding)),
                "bar {index} read the future"
            );
        }
    }

    #[test]
    fn decisions_are_repeatable() {
        let closes = flat(30, 100.0)
            .into_iter()
            .chain([70.0, 96.0, 99.5])
            .collect::<Vec<_>>();
        let bars = series(&closes);
        let run = || {
            let strategy = BnfStrategy::baseline();
            (0..bars.len())
                .map(|index| {
                    let holding = if (30..32).contains(&index) {
                        Some(Holding {
                            quantity: 4.0,
                            average_price: bars[30].close,
                            opened_at_index: 30,
                        })
                    } else {
                        None
                    };
                    strategy.signal(&bars, index, holding.as_ref())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn signals_serialise_for_the_journal() {
        let strategy = BnfStrategy::baseline();
        let mut closes = flat(25, 100.0);
        closes[24] = 80.0;
        let bars = series(&closes);
        let signal = strategy.signal(&bars, 24, None).unwrap();
        let json = serde_json::to_value(&signal).unwrap();
        assert_eq!(json["action"]["action"], "enter");
        assert_eq!(json["action"]["limit_price"], 80.0);
        assert!(json["rationale"]
            .as_str()
            .unwrap()
            .contains("buying the dip"));
        let round: Signal = serde_json::from_value(json).unwrap();
        assert_eq!(round, signal);

        let exit = serde_json::to_value(Action::Exit {
            reason: ExitReason::MaxHolding,
            limit_price: 10.0,
        })
        .unwrap();
        assert_eq!(exit["reason"], "max_holding");
        assert!(!Action::Nothing.is_actionable());
        assert!(Action::Enter { limit_price: 1.0 }.is_actionable());
        assert_eq!(ExitReason::StopLoss.to_string(), "stop-loss");
    }

    /// Twenty alternating bars: the divergence from the average swings by 1/11,
    /// which makes the deviation of the divergence easy to state exactly.
    fn swinging() -> Vec<f64> {
        (0..40)
            .map(|index| if index % 2 == 0 { 100.0 } else { 120.0 })
            .collect()
    }

    /// The crypto profile with its trend gate off, so a test can watch one rule.
    fn crypto_without_trend() -> BnfStrategy {
        BnfStrategy::new(BnfParams {
            trend_sma_window: None,
            ..BnfProfile::Crypto.params()
        })
    }

    #[test]
    fn the_baseline_is_the_same_parameters_it_always_was() {
        let params = BnfParams::default();
        assert_eq!(params.sma_window, DEFAULT_SMA_WINDOW);
        assert_eq!(params.entry_divergence, DEFAULT_ENTRY_DIVERGENCE);
        assert_eq!(params.exit_divergence, DEFAULT_EXIT_DIVERGENCE);
        assert_eq!(params.stop_loss_pct, DEFAULT_STOP_LOSS_PCT);
        assert_eq!(params.max_holding_days, DEFAULT_MAX_HOLDING_DAYS);
        assert_eq!(
            (params.entry_sigma, params.exit_sigma),
            (None, None),
            "the profile fields are off unless a profile sets them"
        );
        assert_eq!(
            (params.atr_stop_multiple, params.trend_sma_window),
            (None, None)
        );
        assert_eq!(BnfProfile::Baseline.params(), params);
        assert_eq!(
            BnfStrategy::for_profile(BnfProfile::Baseline),
            BnfStrategy::baseline()
        );
        // Unset by name, the old thresholds are the only rules there are.
        assert_eq!(
            params.entry_trigger(Some(0.5)),
            Some(DEFAULT_ENTRY_DIVERGENCE)
        );
        assert_eq!(params.exit_trigger(Some(0.5)), DEFAULT_EXIT_DIVERGENCE);
    }

    #[test]
    fn the_crypto_profile_starts_from_the_documented_numbers() {
        let params = BnfProfile::Crypto.params();
        assert_eq!(params.sma_window, CRYPTO_SMA_WINDOW);
        assert_eq!(params.entry_sigma, Some(CRYPTO_ENTRY_SIGMA));
        assert_eq!(params.exit_sigma, Some(CRYPTO_EXIT_SIGMA));
        assert_eq!(params.atr_stop_multiple, Some(CRYPTO_ATR_STOP_MULTIPLE));
        assert_eq!(params.trend_sma_window, Some(CRYPTO_TREND_WINDOW));
        assert_eq!(ATR_WINDOW, 14);
        assert_eq!(params.max_holding_days, DEFAULT_MAX_HOLDING_DAYS);
        assert_eq!(params.entry_divergence, DEFAULT_ENTRY_DIVERGENCE);
        assert_eq!(params.exit_divergence, DEFAULT_EXIT_DIVERGENCE);
        assert_eq!(params.stop_loss_pct, DEFAULT_STOP_LOSS_PCT);
        assert_eq!(BnfStrategy::crypto().params(), &params);
        assert!(params.validate().is_ok());

        assert_eq!(
            "baseline".parse::<BnfProfile>().unwrap(),
            BnfProfile::Baseline
        );
        assert_eq!(
            " Crypto ".parse::<BnfProfile>().unwrap(),
            BnfProfile::Crypto
        );
        assert_eq!(BnfProfile::Crypto.to_string(), "crypto");
        assert!("momentum".parse::<BnfProfile>().is_err());

        // A config file may turn one rule on and leave the rest of the baseline.
        let partial: BnfParams = serde_json::from_value(serde_json::json!({"entry_sigma": 2.0}))
            .expect("unknown fields are refused, absent ones defaulted");
        assert_eq!(partial.entry_sigma, Some(2.0));
        assert_eq!(partial.sma_window, DEFAULT_SMA_WINDOW);
        assert_eq!(partial.trend_sma_window, None);
    }

    #[test]
    fn nonsense_profile_parameters_are_refused() {
        for bad in [
            BnfParams {
                entry_sigma: Some(0.0),
                ..BnfParams::default()
            },
            BnfParams {
                entry_sigma: Some(-1.0),
                ..BnfParams::default()
            },
            BnfParams {
                exit_sigma: Some(f64::NAN),
                ..BnfParams::default()
            },
            BnfParams {
                atr_stop_multiple: Some(0.0),
                ..BnfParams::default()
            },
            BnfParams {
                trend_sma_window: Some(1),
                ..BnfParams::default()
            },
        ] {
            assert!(bad.validate().is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn the_volatility_triggers_are_arithmetic_not_vibes() {
        let crypto = BnfProfile::Crypto.params();
        let closes = swinging();
        // Ten divergences at +1/11 and ten at -1/11: mean zero, deviation 1/11.
        let deviation = crypto
            .divergence_deviation(&closes, 39)
            .expect("two windows of history");
        assert!((deviation - 10.0 / 110.0).abs() < 1e-12, "{deviation}");
        assert_eq!(
            crypto.divergence_deviation(&closes, 37),
            None,
            "the deviation needs a whole window of divergences"
        );
        assert!((crypto.entry_trigger(Some(deviation)).unwrap() + 2.0 * deviation).abs() < 1e-12);
        assert_eq!(
            crypto.entry_trigger(None),
            None,
            "unmeasurable means no entry"
        );
        assert!(
            (crypto.exit_trigger(Some(deviation)) + 0.5 * deviation).abs() < 1e-12,
            "half a deviation is reached before the fixed -1%"
        );
        assert_eq!(
            crypto.exit_trigger(Some(0.001)),
            -0.01,
            "a quiet series keeps the fixed exit"
        );
        assert_eq!(crypto.exit_trigger(None), -0.01);
    }

    #[test]
    fn a_crypto_entry_needs_the_dip_to_be_two_deviations_deep() {
        let strategy = crypto_without_trend();
        // Back at 100 the close is 9% under the average: the fixed rule would buy
        // it, but for this profile it is only one deviation of a series that has
        // been swinging twice that wide.
        let mut shallow = swinging();
        shallow.push(100.0);
        let bars = series(&shallow);
        let index = shallow.len() - 1;
        assert_eq!(
            BnfStrategy::baseline()
                .signal(&bars, index, None)
                .unwrap()
                .action,
            Action::Enter { limit_price: 100.0 },
            "the baseline still sees a dip"
        );
        assert_eq!(
            strategy.signal(&bars, index, None).unwrap().action,
            Action::Nothing,
            "the profile replaces the fixed trigger, it does not add to it"
        );

        // 70 is more than two deviations under: that one is an entry.
        let mut deep = swinging();
        deep.push(70.0);
        let bars = series(&deep);
        let signal = strategy.signal(&bars, deep.len() - 1, None).unwrap();
        assert_eq!(
            signal.action,
            Action::Enter { limit_price: 70.0 },
            "{signal:?}"
        );
        assert!(signal.rationale.contains("times the"), "{signal:?}");
        assert!(signal.rationale.contains("buying the dip"));
    }

    #[test]
    fn a_crypto_exit_releases_on_the_first_rule_that_fits() {
        let strategy = crypto_without_trend();
        // A rebound to 108 is 2.2% under the average, short of the fixed -1% exit,
        // but half a deviation of this series is only 4.4% under: volatility first.
        let mut closes = swinging();
        closes.push(108.0);
        let bars = series(&closes);
        let index = closes.len() - 1;
        let holding = Holding {
            quantity: 4.0,
            average_price: 100.0,
            opened_at_index: 39,
        };
        assert_eq!(
            strategy
                .signal(&bars, index, Some(&holding))
                .unwrap()
                .action,
            Action::Exit {
                reason: ExitReason::Reversion,
                limit_price: 108.0
            },
            "the volatility exit is reached first"
        );
        assert_eq!(
            BnfStrategy::baseline()
                .signal(&bars, index, Some(&holding))
                .unwrap()
                .action,
            Action::Nothing,
            "and the baseline is still waiting for its fixed threshold"
        );
    }

    #[test]
    fn the_crypto_stop_is_three_average_true_ranges_below_the_fill() {
        let crypto = BnfProfile::Crypto.params();
        let closes = swinging();
        let bars = series(&closes);
        // A 100 bar after a 120 close has a true range of 23, a 120 bar after a 100
        // close 22.4, and the fourteen ending at bar 20 are seven of each.
        let range = crypto.true_range_average(&bars, 20).expect("a full window");
        assert!((range - (23.0 + 22.4) / 2.0).abs() < 1e-12, "{range}");
        assert_eq!(
            crypto.true_range_average(&bars, ATR_WINDOW - 1),
            None,
            "the window needs a previous close for every bar in it"
        );

        let holding = Holding {
            quantity: 4.0,
            average_price: 100.0,
            opened_at_index: 20,
        };
        assert!(
            (crypto.protective_stop(&bars, &holding) - (100.0 - 3.0 * 22.7)).abs() < 1e-9,
            "3 x ATR(14) under the fill: {}",
            crypto.protective_stop(&bars, &holding)
        );
        assert!(
            (BnfParams::default().protective_stop(&bars, &holding) - 93.0).abs() < 1e-12,
            "the baseline keeps the flat 7%"
        );
        let early = Holding {
            quantity: 4.0,
            average_price: 100.0,
            opened_at_index: 5,
        };
        assert!(
            (crypto.protective_stop(&bars, &early) - 93.0).abs() < 1e-12,
            "a fill before the range is measurable falls back to the fixed stop"
        );

        // At 90 the fixed stop has already fired; the volatility stop has not.
        let mut closes = swinging();
        closes.push(90.0);
        let bars = series(&closes);
        let index = closes.len() - 1;
        let held = Holding {
            quantity: 4.0,
            average_price: 100.0,
            opened_at_index: 39,
        };
        assert_eq!(
            BnfStrategy::baseline()
                .signal(&bars, index, Some(&held))
                .unwrap()
                .action,
            Action::Exit {
                reason: ExitReason::StopLoss,
                limit_price: 90.0
            }
        );
        assert_eq!(
            crypto_without_trend()
                .signal(&bars, index, Some(&held))
                .unwrap()
                .action,
            Action::Nothing,
            "the crash the 7% stop would have taken is ordinary noise at 3 ATR"
        );
    }

    #[test]
    fn the_crypto_time_stop_is_still_ten_bars() {
        let strategy = crypto_without_trend();
        assert_eq!(strategy.params().max_holding_days, 10);
        // A sustained slide keeps the divergence under every exit rule, so only the
        // horizon can release the position.
        let mut closes = swinging();
        for step in 1..=14 {
            closes.push(100.0 - 3.0 * step as f64);
        }
        let bars = series(&closes);
        let holding = Holding {
            quantity: 4.0,
            average_price: 97.0,
            opened_at_index: 40,
        };
        assert_eq!(
            strategy
                .signal(&bars, 49, Some(&holding))
                .expect("bar 49")
                .action,
            Action::Nothing,
            "nine bars is inside the horizon"
        );
        assert_eq!(
            strategy
                .signal(&bars, 50, Some(&holding))
                .expect("bar 50")
                .action,
            Action::Exit {
                reason: ExitReason::MaxHolding,
                limit_price: 67.0
            }
        );
    }

    #[test]
    fn the_trend_filter_needs_the_whole_history_and_a_close_above_it() {
        let strategy = BnfStrategy::crypto();
        // A 150-bar history cannot measure a 200-bar average at all.
        let rising = (0..150)
            .map(|index| 100.0 + index as f64)
            .collect::<Vec<_>>();
        let bars = series(&rising);
        let signal = strategy.signal(&bars, 149, None).expect("bar 149");
        assert_eq!(signal.action, Action::Nothing);
        assert!(signal.rationale.contains("needs 200 bars"), "{signal:?}");

        let after_plateau = |last: f64| -> Vec<f64> {
            let mut closes = (0..199)
                .map(|index| 100.0 + 1.5 * index as f64)
                .collect::<Vec<_>>();
            closes.extend((0..20).map(|_| 400.0));
            closes.push(last);
            closes
        };
        // 350 is over three deviations under its own average, and still above the
        // 200-bar one: the gate lets it through.
        let closes = after_plateau(350.0);
        let bars = series(&closes);
        assert!(matches!(
            strategy.signal(&bars, 219, None).expect("bar 219").action,
            Action::Enter { .. }
        ));

        // The same profile, with the dip far below the long average: refused, and
        // saying so. Without the gate the identical series is an entry.
        let closes = after_plateau(150.0);
        let bars = series(&closes);
        let signal = strategy.signal(&bars, 219, None).expect("bar 219");
        assert_eq!(signal.action, Action::Nothing, "{signal:?}");
        assert!(
            signal.rationale.contains("under the 200-bar trend"),
            "{signal:?}"
        );
        assert_eq!(
            crypto_without_trend()
                .signal(&bars, 219, None)
                .expect("bar 219")
                .action,
            Action::Enter { limit_price: 150.0 },
            "the gate is what refused it"
        );
    }

    #[test]
    fn crypto_signals_never_read_the_bar_they_are_asked_about_later() {
        let strategy = BnfStrategy::crypto();
        let mut closes = (0..199)
            .map(|index| 100.0 + 1.5 * index as f64)
            .collect::<Vec<_>>();
        closes.extend((0..41).map(|index| 400.0 - index as f64));
        let bars = series(&closes);
        let holding = Holding {
            quantity: 2.0,
            average_price: 380.0,
            opened_at_index: 205,
        };
        for index in 200..closes.len() {
            // Truncating the future must not change the present, including the
            // true-range stop and the trend average.
            let truncated = bars[..=index].to_vec();
            assert_eq!(
                strategy.signal(&truncated, index, Some(&holding)),
                strategy.signal(&bars, index, Some(&holding)),
                "bar {index} changed when later bars were removed"
            );
            assert_eq!(
                strategy.signal(&truncated, index, None),
                strategy.signal(&bars, index, None),
                "bar {index} read ahead while flat"
            );

            let mut poisoned = closes.clone();
            for later in poisoned.iter_mut().skip(index + 1) {
                *later = 100_000.0;
            }
            let poisoned = series(&poisoned);
            assert_eq!(
                strategy.signal(&poisoned, index, Some(&holding)),
                strategy.signal(&bars, index, Some(&holding)),
                "bar {index} read the future"
            );
        }
    }

    #[test]
    fn crypto_decisions_are_repeatable() {
        let closes = (0..199)
            .map(|index| 100.0 + 1.5 * index as f64)
            .chain((0..41).map(|index| 400.0 - 3.0 * index as f64))
            .collect::<Vec<_>>();
        let bars = series(&closes);
        let run = || {
            let strategy = BnfStrategy::crypto();
            (0..bars.len())
                .map(|index| {
                    let holding = if (200..215).contains(&index) {
                        Some(Holding {
                            quantity: 2.0,
                            average_price: 400.0,
                            opened_at_index: 200,
                        })
                    } else {
                        None
                    };
                    strategy.signal(&bars, index, holding.as_ref())
                })
                .collect::<Vec<_>>()
        };
        let first = run();
        assert_eq!(run(), first);
        assert_eq!(BnfStrategy::crypto().params(), &BnfProfile::Crypto.params());
        assert!(
            first
                .iter()
                .flatten()
                .any(|signal| signal.action.is_actionable()),
            "the fixture must actually reach a decision"
        );
    }
}
