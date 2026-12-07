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
        Ok(())
    }

    /// Simple moving average of the closes ending at `index`, inclusive.
    pub fn moving_average(&self, closes: &[f64], index: usize) -> Option<f64> {
        if index + 1 < self.sma_window {
            return None;
        }
        let start = index + 1 - self.sma_window;
        let sum: f64 = closes[start..=index].iter().sum();
        Some(sum / self.sma_window as f64)
    }

    /// Protective stop for an entry price.
    pub fn stop_price(&self, entry_price: f64) -> f64 {
        entry_price * (1.0 - self.stop_loss_pct)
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

        let action = match holding {
            Some(position) if position.quantity > 0.0 => {
                let stop = self.params.stop_price(position.average_price);
                let held_bars = index.saturating_sub(position.opened_at_index);
                if bar.close <= stop {
                    Action::Exit {
                        reason: ExitReason::StopLoss,
                        limit_price: bar.close,
                    }
                } else if divergence >= self.params.exit_divergence {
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
            _ if divergence <= self.params.entry_divergence => Action::Enter {
                limit_price: bar.close,
            },
            _ => Action::Nothing,
        };

        let rationale = match action {
            Action::Enter { limit_price } => format!(
                "close {:.4} is {:.2}% below the {}-bar average {:.4}: buying the dip at {:.4}",
                bar.close,
                divergence * 100.0,
                self.params.sma_window,
                sma,
                limit_price
            ),
            Action::Exit {
                reason,
                limit_price,
            } => match reason {
                ExitReason::StopLoss => format!(
                    "close {:.4} fell through the stop {:.4}: exiting at {:.4}",
                    bar.close,
                    self.params
                        .stop_price(holding.map_or(bar.close, |entry| entry.average_price)),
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
                "close {:.4} is {:.2}% from the {}-bar average {:.4}, inside the rules",
                bar.close,
                divergence * 100.0,
                self.params.sma_window,
                sma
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
}
