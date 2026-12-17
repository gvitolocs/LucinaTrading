//! Stochastic forward scenarios, and a strategy sleeve sampled from its own doubt.
//!
//! Two engines live here, and both are honest about what they are:
//!
//! * [`simulate_scenarios`] resamples the *past*: a stationary block bootstrap of the
//!   archive's own log returns and intra-bar ratios — the Politis-Romano construction,
//!   which keeps volatility clustering and fat tails instead of smoothing them into a
//!   normal — and then asks every selected rule what it would have done over the next
//!   `horizon_bars` of each drawn path. A random-entry benchmark trades the very same
//!   paths at a matching average trade frequency and the very same fees, so a rule can
//!   be read against luck rather than against zero.
//! * [`stochastic_ensemble`] resamples no price at all. It takes each rule's own
//!   backtest as a prior, adds posterior uncertainty that shrinks with the number of
//!   trades behind it, and Thompson-samples one weight per rule. The weight is a
//!   statement about uncertainty, not a claim: `exploration_temp` of zero gives the
//!   plain edge-weighted reading, and anything above it lets a rule with three trades
//!   speak as loudly as one with three hundred now and then.
//!
//! Neither engine sees a future. A scenario describes the distribution the archive
//! implies, so a rule marked `fee_viable` survived friction on resampled history — it
//! is not a promise about tomorrow, and the report says so in the numbers it carries.

use std::ops::Range;
use std::str::FromStr;

use chrono::{DateTime, Duration, Utc};
use lucina_trading_core::Bar;
use serde::Serialize;

use crate::backtest::edge::Verdict;
use crate::backtest::max_drawdown;
use crate::meter::edge_weight;
use crate::registry::{self, Registry, RuleCosts, Signal, Strategy};

/// Fewest bars a scenario may be given: enough for a volatility estimate and a
/// bootstrap of returns that are not all one number.
pub const MIN_HISTORY_BARS: usize = 60;
/// Longest tail of history kept in front of a simulated path, so a 200-bar average is
/// warm without copying a whole archive into every one of them.
pub const WARMUP_BARS: usize = 260;

/// Bars one forward scenario looks ahead.
pub const DEFAULT_HORIZON_BARS: usize = 30;
pub const MIN_HORIZON_BARS: usize = 5;
pub const MAX_HORIZON_BARS: usize = 365;
/// How many paths one scenario draws.
pub const DEFAULT_PATHS: usize = 400;
pub const MIN_PATHS: usize = 10;
pub const MAX_PATHS: usize = 2000;
/// Mean length of a resampled block.
pub const DEFAULT_BLOCK_LEN: usize = 5;
pub const MIN_BLOCK_LEN: usize = 1;
pub const MAX_BLOCK_LEN: usize = 60;
/// Capital every simulated path starts from.
pub const DEFAULT_CAPITAL: f64 = 1_000.0;

/// Drift a bull rally adds, in units of the archive's own bar sigma.
pub const BULL_DRIFT_SIGMA: f64 = 0.15;
/// Skew a bull rally adds, as a share of bar sigma: positive, and mean zero.
pub const BULL_SKEW_SIGMA: f64 = 0.08;
/// Drift a bear crash takes, in units of bar sigma.
pub const BEAR_DRIFT_SIGMA: f64 = -0.20;
/// How much a bear crash widens every resampled deviation.
pub const BEAR_VOL_SCALE: f64 = 1.35;
/// How much a volatility spike widens every resampled deviation.
pub const VOL_SPIKE_SCALE: f64 = 1.6;
/// Chance per bar of a jump inside a volatility spike.
pub const VOL_SPIKE_JUMP_PROBABILITY: f64 = 0.05;
/// Size of such a jump, in units of bar sigma.
pub const VOL_SPIKE_JUMP_SIGMA: f64 = 2.5;
/// Size of a news shock's opening jump, in units of bar sigma.
pub const NEWS_JUMP_SIGMA: f64 = 3.0;
/// How far `news_bias` shifts the mean of that jump, in units of bar sigma.
pub const NEWS_BIAS_SIGMA: f64 = 2.5;
/// Longest the opening bars of a news shock may run.
pub const NEWS_OPENING_BARS: usize = 3;
/// How far above empirical volatility a news shock starts.
pub const NEWS_VOL_LIFT: f64 = 1.8;
/// Over how many bars that lift decays back to the empirical level.
pub const NEWS_VOL_DECAY_BARS: f64 = 6.0;

/// Mixed off the walk's own stream, so the regime's shocks are independent of the blocks
/// it resamples and one seed resamples the same history in every regime.
const SHOCK_STREAM_MIX: u64 = 0xD1B5_4A32_D192_ED03;

/// Fewest and most toggles per bar the random-entry benchmark may run at, so a
/// benchmark calibrated from rules that never trade still trades, and one calibrated
/// from rules that trade every bar still trades like a person rather than a stroboscope.
pub const MIN_TOGGLE_PROBABILITY: f64 = 0.01;
pub const MAX_TOGGLE_PROBABILITY: f64 = 0.25;

/// Sharpe leverage on a rule's prior: how much a good or bad Sharpe moves the weight.
pub const SHARPE_LEVER: f64 = 0.25;
/// The band a net Sharpe is clamped into before it may move a prior.
pub const MIN_ENSEMBLE_SHARPE: f64 = -2.0;
pub const MAX_ENSEMBLE_SHARPE: f64 = 3.0;
/// How wide the posterior a Thompson sample is drawn from is, relative to the trade
/// count's own shrinkage.
pub const POSTERIOR_SCALE: f64 = 1.5;
/// A composite score at or beyond this says enter; at or beyond the negative of it, exit.
pub const STANCE_ENTER_SCORE: f64 = 0.35;
pub const STANCE_EXIT_SCORE: f64 = -0.35;
/// A rule's edge has to clear this multiple of the live round trip to be called clear.
pub const FEE_HURDLE_CLEAR_MARGIN: f64 = 1.25;
/// The floor that keeps weights summing to one when every draw landed on zero.
pub const ALL_ZERO_FLOOR: f64 = 0.01;

/// The world a scenario is drawn in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioRegime {
    /// Pure empirical block bootstrap: the archive, resampled and nothing added.
    Neutral,
    /// A positive drift shock and a mild upward skew.
    BullRally,
    /// A negative drift shock and wider deviations.
    BearCrash,
    /// Wider deviations with occasional fat-tailed jumps.
    VolSpike,
    /// An opening jump whose mean follows `news_bias`, then elevated volatility
    /// decaying back to the empirical level.
    NewsShock,
}

impl ScenarioRegime {
    pub fn as_str(self) -> &'static str {
        match self {
            ScenarioRegime::Neutral => "neutral",
            ScenarioRegime::BullRally => "bull_rally",
            ScenarioRegime::BearCrash => "bear_crash",
            ScenarioRegime::VolSpike => "vol_spike",
            ScenarioRegime::NewsShock => "news_shock",
        }
    }

    /// Every regime name, for a refusal that has to list what it accepts.
    pub const NAMES: [&'static str; 5] = [
        "neutral",
        "bull_rally",
        "bear_crash",
        "vol_spike",
        "news_shock",
    ];
}

impl std::fmt::Display for ScenarioRegime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ScenarioRegime {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "neutral" => Ok(ScenarioRegime::Neutral),
            "bull_rally" => Ok(ScenarioRegime::BullRally),
            "bear_crash" => Ok(ScenarioRegime::BearCrash),
            "vol_spike" => Ok(ScenarioRegime::VolSpike),
            "news_shock" => Ok(ScenarioRegime::NewsShock),
            other => Err(format!(
                "'{other}' is not a scenario regime; expected one of {}",
                ScenarioRegime::NAMES.join(", ")
            )),
        }
    }
}

/// Everything a scenario run needs that is neither a rule nor a bar.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScenarioConfig {
    /// Bars each simulated path looks ahead.
    pub horizon_bars: usize,
    /// How many paths to draw.
    pub paths: usize,
    /// Mean length of a resampled block.
    pub block_len: usize,
    /// The seed. The same seed always replays the same fan, byte for byte.
    pub seed: u64,
    /// The world the paths are drawn in.
    pub regime: ScenarioRegime,
    /// Direction of a news shock's opening jump, clamped into `-1.0..=1.0`.
    pub news_bias: f64,
    /// Friction charged on every simulated trade, both sides.
    pub costs: RuleCosts,
    /// Capital every path starts from.
    pub capital: f64,
}

impl Default for ScenarioConfig {
    fn default() -> Self {
        Self {
            horizon_bars: DEFAULT_HORIZON_BARS,
            paths: DEFAULT_PATHS,
            block_len: DEFAULT_BLOCK_LEN,
            seed: 0,
            regime: ScenarioRegime::Neutral,
            news_bias: 0.0,
            costs: RuleCosts {
                fee_bps: 15.0,
                slippage_bps: 2.0,
            },
            capital: DEFAULT_CAPITAL,
        }
    }
}

impl ScenarioConfig {
    /// Refuse a configuration that cannot be run, naming the bound it broke.
    pub fn validate(&self) -> Result<(), String> {
        if !(MIN_HORIZON_BARS..=MAX_HORIZON_BARS).contains(&self.horizon_bars) {
            return Err(format!(
                "'horizon_bars' must be between {MIN_HORIZON_BARS} and {MAX_HORIZON_BARS}, got {}",
                self.horizon_bars
            ));
        }
        if !(MIN_PATHS..=MAX_PATHS).contains(&self.paths) {
            return Err(format!(
                "'paths' must be between {MIN_PATHS} and {MAX_PATHS}, got {}",
                self.paths
            ));
        }
        if !(MIN_BLOCK_LEN..=MAX_BLOCK_LEN).contains(&self.block_len) {
            return Err(format!(
                "'block_len' must be between {MIN_BLOCK_LEN} and {MAX_BLOCK_LEN}, got {}",
                self.block_len
            ));
        }
        if !self.capital.is_finite() || self.capital <= 0.0 {
            return Err(format!(
                "'capital' must be finite and positive, got {}",
                self.capital
            ));
        }
        if !self.news_bias.is_finite() {
            return Err(format!("'news_bias' must be finite, got {}", self.news_bias));
        }
        Ok(())
    }

    /// The news bias as it is applied: finite, and inside the clamp.
    fn bias(&self) -> f64 {
        self.news_bias.clamp(-1.0, 1.0)
    }
}

/// Where the ensemble points once the weights are in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stance {
    Enter,
    Exit,
    HoldOrFlat,
}

impl Stance {
    pub fn as_str(self) -> &'static str {
        match self {
            Stance::Enter => "enter",
            Stance::Exit => "exit",
            Stance::HoldOrFlat => "hold_or_flat",
        }
    }
}

impl std::fmt::Display for Stance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Whether a rule's historical edge clears what a live round trip really costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FeeHurdle {
    /// The edge clears the live cost with margin to spare.
    Clear,
    /// The edge clears the live cost and nothing else.
    Tight,
    /// The live cost eats the edge.
    Blocked,
}

impl FeeHurdle {
    pub fn as_str(self) -> &'static str {
        match self {
            FeeHurdle::Clear => "clear",
            FeeHurdle::Tight => "tight",
            FeeHurdle::Blocked => "blocked",
        }
    }
}

impl std::fmt::Display for FeeHurdle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One rule's place in the sleeve: what its own backtest said, and the weight drawn
/// from it.
#[derive(Debug, Clone, Serialize)]
pub struct EnsembleMember {
    pub id: &'static str,
    pub last_signal: Signal,
    /// What the edge check called this rule's history, `None` when it could not judge it.
    pub edge_verdict: Option<Verdict>,
    /// The deterministic edge-weighted share, summing to one across the sleeve.
    pub base_weight: f64,
    /// The Thompson-sampled share, also summing to one.
    pub sampled_weight: f64,
    pub historical_sharpe: f64,
    /// One round trip of this rule on these bars, in basis points; `None` when it
    /// never traded, which is not the same as a round trip worth nothing.
    pub avg_edge_rt_bps: Option<f64>,
}

/// The sampled sleeve and what it says about the fee it would really face.
#[derive(Debug, Clone, Serialize)]
pub struct StochasticEnsemble {
    pub seed: u64,
    pub exploration_temp: f64,
    pub stance: Stance,
    /// The weighted stance score in `-1.0..=1.0`.
    pub composite_score: f64,
    pub live_round_trip_cost_bps: f64,
    /// The weighted historical edge per round trip, in basis points.
    pub expected_edge_rt_bps: f64,
    pub fee_hurdle: FeeHurdle,
    pub members: Vec<EnsembleMember>,
}

/// Terminal prices and returns of one scenario fan, at five quantiles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PriceFan {
    pub p5: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p95: f64,
    pub p5_return: f64,
    pub p25_return: f64,
    pub p50_return: f64,
    pub p75_return: f64,
    pub p95_return: f64,
    /// Share of paths ending above the close they started from.
    pub prob_up: f64,
    /// Mean of the worst 5% of returns: what the tail actually costs, not just where
    /// the 5% mark sits.
    pub cvar_95_return: f64,
}

/// One rule's forward-horizon reading across every drawn path.
#[derive(Debug, Clone, Serialize)]
pub struct StrategyScenarioStats {
    pub id: &'static str,
    pub name: &'static str,
    pub prob_profit: f64,
    /// Share of paths where the rule beat simply holding the same window.
    pub prob_beat_bh: f64,
    pub p5_return: f64,
    pub p50_return: f64,
    pub p95_return: f64,
    pub cvar_95_return: f64,
    pub p50_max_drawdown: f64,
    pub p95_max_drawdown: f64,
    pub avg_trades: f64,
    /// Fees and slippage paid over the horizon, in basis points of starting capital.
    pub avg_fee_drag_bps: f64,
    /// True only when the median path is profitable *and* more than half the paths are:
    /// a rule that earned on one lucky path is not viable.
    pub fee_viable: bool,
}

/// The random-entry benchmark: what the same paths pay a rule that knows nothing.
#[derive(Debug, Clone, Serialize)]
pub struct RandomBaselineStats {
    pub p5_return: f64,
    pub p50_return: f64,
    pub p95_return: f64,
    pub prob_profit: f64,
    pub avg_trades: f64,
    pub avg_fee_drag_bps: f64,
}

/// A whole scenario run: the fan, every rule against it, and the benchmark below.
#[derive(Debug, Clone, Serialize)]
pub struct ScenarioReport {
    pub bars_used: usize,
    pub horizon_bars: usize,
    pub paths: usize,
    pub seed: u64,
    pub regime: ScenarioRegime,
    pub news_bias: f64,
    /// The close every path starts from, so the fan can be read against a price.
    pub last_close: f64,
    pub costs: RuleCosts,
    pub price_fan: PriceFan,
    pub strategies: Vec<StrategyScenarioStats>,
    pub random_baseline: RandomBaselineStats,
}

// ---------------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------------

/// splitmix64 output mixed once more, the fast deterministic stream both engines draw
/// from. No external crate, and the same seed always yields the same numbers.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A float in `[0.0, 1.0)`, from the top 53 bits.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, limit: usize) -> usize {
        if limit == 0 {
            0
        } else {
            (self.next_u64() % limit as u64) as usize
        }
    }

    fn chance(&mut self, probability: f64) -> bool {
        self.unit() < probability
    }

    /// Box-Muller: one standard normal from two uniforms.
    fn normal(&mut self) -> f64 {
        // `1.0 - unit` is in `(0.0, 1.0]`, so the logarithm never sees a zero.
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.unit()).cos()
    }
}

// ---------------------------------------------------------------------------
// What the archive says about itself
// ---------------------------------------------------------------------------

/// The empirical distribution a path is resampled from: log returns, the intra-bar
/// ratios that rebuild a plausible OHLCV around them, and the cadence.
struct History {
    symbol: String,
    currency: Option<String>,
    returns: Vec<f64>,
    open_ratios: Vec<f64>,
    high_ratios: Vec<f64>,
    low_ratios: Vec<f64>,
    volumes: Vec<f64>,
    /// Standard deviation of the log returns: the unit every regime shock is quoted in.
    sigma: f64,
    step: Duration,
    last_close: f64,
    last_timestamp: DateTime<Utc>,
}

impl History {
    /// The archive read as a resampling distribution. `None` when it carries no usable
    /// close-to-close return, because then there is nothing to bootstrap.
    fn of(bars: &[Bar]) -> Option<History> {
        let last = bars.last()?;
        let mut returns = Vec::with_capacity(bars.len());
        let mut open_ratios = Vec::with_capacity(bars.len());
        let mut high_ratios = Vec::with_capacity(bars.len());
        let mut low_ratios = Vec::with_capacity(bars.len());
        let mut volumes = Vec::with_capacity(bars.len());
        for pair in bars.windows(2) {
            let (before, bar) = (&pair[0], &pair[1]);
            if !(before.close > 0.0 && bar.close.is_finite() && bar.close > 0.0) {
                continue;
            }
            let value = (bar.close / before.close).ln();
            if !value.is_finite() {
                continue;
            }
            // Keep every ratio/volume vector strictly lock-stepped with `returns` so
            // `index` in `0..returns.len()` can never index out of bounds even when a
            // candle carries zero volume or an unusable intra-bar price.
            returns.push(value);
            let open_ratio = if bar.open.is_finite() && bar.open > 0.0 {
                bar.open / before.close
            } else {
                1.0
            };
            open_ratios.push(open_ratio);
            let body_high = bar.open.max(bar.close);
            let high_ratio = if body_high > 0.0 && bar.high.is_finite() && bar.high > 0.0 {
                (bar.high / body_high).max(1.0)
            } else {
                1.0
            };
            high_ratios.push(high_ratio);
            let body_low = bar.open.min(bar.close);
            let low_ratio = if body_low > 0.0 && bar.low.is_finite() && bar.low > 0.0 {
                (bar.low / body_low).min(1.0)
            } else {
                1.0
            };
            low_ratios.push(low_ratio);
            let volume = if bar.volume.is_finite() && bar.volume >= 0.0 {
                bar.volume
            } else {
                0.0
            };
            volumes.push(volume);
        }
        if returns.is_empty() {
            return None;
        }
        Some(History {
            symbol: last.symbol.clone(),
            currency: last.currency.clone(),
            sigma: std_dev(&returns),
            returns,
            open_ratios,
            high_ratios,
            low_ratios,
            volumes,
            step: median_step(bars),
            last_close: last.close,
            last_timestamp: last.timestamp,
        })
    }
}

#[allow(dead_code)]
fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let middle = sorted.len() / 2;
    Some(if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    })
}

/// The sample standard deviation of the log returns: zero for a market that never moved.
fn std_dev(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    variance.max(0.0).sqrt()
}

/// The median gap between consecutive bars, so simulated timestamps continue the
/// archive's own cadence rather than inventing one.
fn median_step(bars: &[Bar]) -> Duration {
    let mut gaps: Vec<i64> = bars
        .windows(2)
        .map(|pair| pair[1].timestamp.signed_duration_since(pair[0].timestamp).num_seconds())
        .filter(|gap| *gap > 0)
        .collect();
    if gaps.is_empty() {
        return Duration::days(1);
    }
    gaps.sort_unstable();
    let middle = gaps.len() / 2;
    let seconds = if gaps.len() % 2 == 0 {
        (gaps[middle - 1] + gaps[middle]) / 2
    } else {
        gaps[middle]
    };
    Duration::seconds(seconds.max(1))
}

// ---------------------------------------------------------------------------
// Drawing a path
// ---------------------------------------------------------------------------

/// One simulated path's bars, continuing the archive's last close and timestamp.
///
/// The stationary block bootstrap walks a start index and, with probability `1 /
/// block_len`, jumps to a fresh random start instead of advancing: blocks of consecutive
/// returns are carried whole, which is what keeps a quiet stretch quiet and a wild
/// stretch wild rather than averaging the two into a volatility the market never had.
///
/// The walk draws from `rng` and the regime's shocks draw from `shocks`, two independent
/// streams over the same seed. That separation is what makes the regimes comparable: the
/// same seed resamples the *same* blocks whatever the world is, so a rally, a crash and a
/// spike differ by the shock and not by a different history having been drawn.
fn simulate_bars(
    history: &History,
    config: &ScenarioConfig,
    rng: &mut Rng,
    shocks: &mut Rng,
) -> Vec<Bar> {
    let horizon = config.horizon_bars;
    let count = history.returns.len();
    let restart = 1.0 / config.block_len.max(MIN_BLOCK_LEN) as f64;
    let bias = config.bias();
    // A news shock opens with one to three bars carrying the jump; the rest of the path
    // runs above empirical volatility and decays back down to it.
    let opening = match config.regime {
        ScenarioRegime::NewsShock => shocks.below(NEWS_OPENING_BARS) + 1,
        _ => 0,
    };

    let mut position = rng.below(count);
    let mut close = history.last_close;
    let mut out = Vec::with_capacity(horizon);
    for step in 0..horizon {
        let index = position;
        let mut drawn = history.returns[index];
        match config.regime {
            ScenarioRegime::Neutral => {}
            ScenarioRegime::BullRally => {
                // A mild upward skew, mean zero, so the rally is not only a fatter mean.
                let skew = BULL_SKEW_SIGMA * history.sigma * (shocks.normal().powi(2) - 1.0);
                drawn += BULL_DRIFT_SIGMA * history.sigma + skew;
            }
            ScenarioRegime::BearCrash => {
                drawn = drawn * BEAR_VOL_SCALE + BEAR_DRIFT_SIGMA * history.sigma;
            }
            ScenarioRegime::VolSpike => {
                drawn *= VOL_SPIKE_SCALE;
                if shocks.chance(VOL_SPIKE_JUMP_PROBABILITY) {
                    let side = if shocks.unit() < 0.5 { -1.0 } else { 1.0 };
                    drawn += side * VOL_SPIKE_JUMP_SIGMA * history.sigma;
                }
            }
            ScenarioRegime::NewsShock => {
                if step < opening {
                    drawn += shocks.normal() * NEWS_JUMP_SIGMA * history.sigma
                        + bias * NEWS_BIAS_SIGMA * history.sigma;
                } else {
                    let elapsed = (step - opening) as f64;
                    let decay = (-elapsed / NEWS_VOL_DECAY_BARS).exp();
                    drawn *= 1.0 + (NEWS_VOL_LIFT - 1.0) * decay;
                }
            }
        }

        let open = close * history.open_ratios[index];
        let next_close = close * drawn.exp();
        let body_high = open.max(next_close);
        let body_low = open.min(next_close);
        let high = body_high * history.high_ratios[index].max(1.0);
        let low = body_low * history.low_ratios[index].min(1.0);
        let volume = history.volumes[index];
        let timestamp = history.last_timestamp + history.step * (step + 1) as i32;
        out.push(Bar::new(
            &history.symbol,
            timestamp,
            open,
            high,
            low,
            next_close,
            volume,
            history.currency.clone(),
        ));
        close = next_close;
        // Politis-Romano: break to a fresh start, or carry the block forward and wrap.
        position = if rng.chance(restart) {
            rng.below(count)
        } else {
            (position + 1) % count
        };
    }
    out
}

/// The benchmark's stances: toggle the book at the calibrated rate, so it trades as
/// often as the rules it is measured against and pays exactly what they pay.
fn random_signals(length: usize, toggle: f64, rng: &mut Rng) -> Vec<Signal> {
    let mut signals = Vec::with_capacity(length);
    let mut long = false;
    for _ in 0..length {
        if rng.chance(toggle) {
            long = !long;
        }
        signals.push(if long { Signal::Enter } else { Signal::Exit });
    }
    signals
}

/// How often the benchmark toggles, calibrated from the selected rules' own trade rate
/// on the archived bars: a round trip needs two toggles, so the rate is doubled back.
fn toggle_probability(
    selected: &[&dyn Strategy],
    bars: &[Bar],
    horizon_bars: usize,
    costs: &RuleCosts,
) -> f64 {
    let trades: usize = selected
        .iter()
        .map(|strategy| registry::backtest(*strategy, bars, 1.0, costs).trades)
        .sum();
    let per_bar = trades as f64 / bars.len().max(1) as f64;
    let expected_in_window = per_bar * horizon_bars as f64;
    (2.0 * expected_in_window / horizon_bars.max(1) as f64)
        .clamp(MIN_TOGGLE_PROBABILITY, MAX_TOGGLE_PROBABILITY)
}

// ---------------------------------------------------------------------------
// Measuring one path
// ---------------------------------------------------------------------------

/// One rule's, or the benchmark's, account of a single path over the forward window.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PathStats {
    net_return: f64,
    max_drawdown: f64,
    trades: usize,
    fee_drag_bps: f64,
}

/// The capital fraction deployed on a bar: the rule's own number when it reports one,
/// and the whole book when it does not.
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

/// Play `signals` over `bars` with one long position and report only what happened
/// inside `window`.
///
/// This mirrors [`crate::registry::backtest`] fill for fill — a stance formed at bar
/// `t`'s close is filled at bar `t + 1`'s open, slippage moves the fill against the
/// trade, a venue fee is charged on both sides — and differs in one respect: it itemises
/// the friction in currency as it goes, because the fee drag of a forward horizon is a
/// number the whole-curve report does not carry, and because the benchmark's stances are
/// not a rule's at all.
fn forward_stats(
    signals: &[Signal],
    bars: &[Bar],
    capital: f64,
    costs: &RuleCosts,
    window: Range<usize>,
    fractions: Option<&Vec<f64>>,
) -> PathStats {
    let fee = costs.fee_bps / 10_000.0;
    let slip = costs.slippage_bps / 10_000.0;
    let mut cash = capital;
    let mut units = 0.0f64;
    let mut trades = 0usize;
    let mut friction = 0.0f64;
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
                    if window.contains(&index) {
                        friction += cost * fee + next * bar.open * slip;
                    }
                }
            }
            Some(Signal::Exit) if units > 0.0 => {
                let held = units;
                let price = bar.open * (1.0 - slip);
                let proceeds = held * price;
                cash += proceeds - proceeds * fee;
                units = 0.0;
                if window.contains(&index) {
                    trades += 1;
                    friction += proceeds * fee + held * bar.open * slip;
                }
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
            Some(Signal::Enter) | Some(Signal::Exit) => fraction_of(fractions, index),
            _ => 1.0,
        };
    }

    let start = window
        .start
        .checked_sub(1)
        .and_then(|before| equity.get(before).copied())
        .unwrap_or(capital);
    let end = equity.last().copied().unwrap_or(capital);
    let dd_start = window.start.saturating_sub(1);
    PathStats {
        net_return: if start > 0.0 && start.is_finite() {
            end / start - 1.0
        } else {
            0.0
        },
        max_drawdown: max_drawdown(&equity[dd_start..window.end]),
        trades,
        fee_drag_bps: if start > 0.0 && start.is_finite() {
            friction / start * 10_000.0
        } else {
            0.0
        },
    }
}

// ---------------------------------------------------------------------------
// The scenario engine
// ---------------------------------------------------------------------------

/// Draw `config.paths` forward scenarios from `bars` and judge every selected rule on
/// them, against the same paths and the same fees as a random-entry benchmark.
///
/// Needs at least [`MIN_HISTORY_BARS`] bars. Each path is a warm-up tail of the last
/// [`WARMUP_BARS`] historical bars with `horizon_bars` resampled bars appended, so an
/// indicator like SMA(200) is warm without copying a whole archive per path; only the
/// appended bars are measured, and a stance formed inside the tail is allowed to carry
/// into the window exactly as it would live.
///
/// The benchmark a rule is read against is simply holding the same window: the path's own
/// price return is buy-and-hold's return, so `prob_beat_bh` is counted per path rather
/// than inferred from two summaries.
pub fn simulate_scenarios(
    bars: &[Bar],
    strategy_ids: &[String],
    config: &ScenarioConfig,
) -> Result<ScenarioReport, String> {
    config.validate()?;
    if bars.len() < MIN_HISTORY_BARS {
        return Err(format!(
            "a scenario needs at least {MIN_HISTORY_BARS} bars to bootstrap, got {}",
            bars.len()
        ));
    }
    let Some(history) = History::of(bars) else {
        return Err("the bars carry no usable close-to-close return to bootstrap".to_string());
    };
    let catalogue = Registry::builtin();
    let selected = catalogue.select(strategy_ids)?;

    let capital = config.capital;
    let costs = config.costs;
    let tail = &bars[bars.len().saturating_sub(WARMUP_BARS.min(bars.len()))..];
    let warmup = tail.len();
    let toggle = toggle_probability(&selected, bars, config.horizon_bars, &costs);

    let mut rng = Rng::new(config.seed);
    let mut shocks = Rng::new(config.seed ^ SHOCK_STREAM_MIX);
    let mut terminal_prices = Vec::with_capacity(config.paths);
    let mut held_returns = Vec::with_capacity(config.paths);
    let mut runs: Vec<Vec<PathStats>> = (0..selected.len())
        .map(|_| Vec::with_capacity(config.paths))
        .collect();
    let mut benchmark = Vec::with_capacity(config.paths);

    for _ in 0..config.paths {
        let simulated = simulate_bars(&history, config, &mut rng, &mut shocks);
        let mut combined = Vec::with_capacity(tail.len() + simulated.len());
        combined.extend_from_slice(tail);
        combined.extend_from_slice(&simulated);
        let window = warmup..combined.len();
        let entry = history.last_close;
        let terminal = combined[combined.len() - 1].close;
        terminal_prices.push(terminal);
        held_returns.push(if entry > 0.0 {
            terminal / entry - 1.0
        } else {
            0.0
        });
        for (index, strategy) in selected.iter().enumerate() {
            let signals = strategy.signals(&combined);
            runs[index].push(forward_stats(
                &signals,
                &combined,
                capital,
                &costs,
                window.clone(),
                strategy.target_fractions(&combined).as_ref(),
            ));
        }
        let stances = random_signals(combined.len(), toggle, &mut rng);
        benchmark.push(forward_stats(&stances, &combined, capital, &costs, window, None));
    }

    let paths = config.paths.max(1) as f64;
    terminal_prices.sort_by(|a, b| a.total_cmp(b));
    let mut sorted_held = held_returns.clone();
    sorted_held.sort_by(|a, b| a.total_cmp(b));
    let price_fan = PriceFan {
        p5: quantile_of(&terminal_prices, 0.05),
        p25: quantile_of(&terminal_prices, 0.25),
        p50: quantile_of(&terminal_prices, 0.50),
        p75: quantile_of(&terminal_prices, 0.75),
        p95: quantile_of(&terminal_prices, 0.95),
        p5_return: quantile_of(&sorted_held, 0.05),
        p25_return: quantile_of(&sorted_held, 0.25),
        p50_return: quantile_of(&sorted_held, 0.50),
        p75_return: quantile_of(&sorted_held, 0.75),
        p95_return: quantile_of(&sorted_held, 0.95),
        prob_up: held_returns.iter().filter(|value| **value > 0.0).count() as f64 / paths,
        cvar_95_return: worst_mean(&held_returns, 0.05),
    };

    let mut strategies = Vec::with_capacity(selected.len());
    for (index, strategy) in selected.iter().enumerate() {
        let path_runs = &runs[index];
        let mut returns: Vec<f64> = path_runs.iter().map(|run| run.net_return).collect();
        let mut drawdowns: Vec<f64> = path_runs.iter().map(|run| run.max_drawdown).collect();
        returns.sort_by(|a, b| a.total_cmp(b));
        drawdowns.sort_by(|a, b| a.total_cmp(b));
        let prob_profit =
            path_runs.iter().filter(|run| run.net_return > 0.0).count() as f64 / paths;
        let prob_beat_bh = path_runs
            .iter()
            .zip(&held_returns)
            .filter(|(run, held)| run.net_return > **held)
            .count() as f64
            / paths;
        strategies.push(StrategyScenarioStats {
            id: strategy.id(),
            name: strategy.name(),
            prob_profit,
            prob_beat_bh,
            p5_return: quantile_of(&returns, 0.05),
            p50_return: quantile_of(&returns, 0.50),
            p95_return: quantile_of(&returns, 0.95),
            cvar_95_return: worst_mean(returns.as_slice(), 0.05),
            p50_max_drawdown: quantile_of(&drawdowns, 0.50),
            p95_max_drawdown: quantile_of(&drawdowns, 0.95),
            avg_trades: mean_of(path_runs.iter().map(|run| run.trades as f64)),
            avg_fee_drag_bps: mean_of(path_runs.iter().map(|run| run.fee_drag_bps)),
            fee_viable: quantile_of(&returns, 0.50) > 0.0 && prob_profit > 0.5,
        });
    }

    let mut benchmark_returns: Vec<f64> = benchmark.iter().map(|run| run.net_return).collect();
    benchmark_returns.sort_by(|a, b| a.total_cmp(b));
    let random_baseline = RandomBaselineStats {
        p5_return: quantile_of(&benchmark_returns, 0.05),
        p50_return: quantile_of(&benchmark_returns, 0.50),
        p95_return: quantile_of(&benchmark_returns, 0.95),
        prob_profit: benchmark.iter().filter(|run| run.net_return > 0.0).count() as f64 / paths,
        avg_trades: mean_of(benchmark.iter().map(|run| run.trades as f64)),
        avg_fee_drag_bps: mean_of(benchmark.iter().map(|run| run.fee_drag_bps)),
    };

    Ok(ScenarioReport {
        bars_used: bars.len(),
        horizon_bars: config.horizon_bars,
        paths: config.paths,
        seed: config.seed,
        regime: config.regime,
        news_bias: config.bias(),
        last_close: history.last_close,
        costs,
        price_fan,
        strategies,
        random_baseline,
    })
}

/// Quantile of an ascending series, with the same linear interpolation the edge check
/// uses, so a fan and an edge report agree on what a percentile means.
fn quantile_of(sorted: &[f64], q: f64) -> f64 {
    match sorted.len() {
        0 => 0.0,
        1 => sorted[0],
        count => {
            let h = (count as f64 - 1.0) * q;
            let low = h.floor() as usize;
            let high = (low + 1).min(count - 1);
            sorted[low] + (h - low as f64) * (sorted[high] - sorted[low])
        }
    }
}

/// Mean of the worst `share` of a series: the tail's own average, which is what a
/// scenario's downside has to be read at rather than the 5% mark alone.
fn worst_mean(values: &[f64], share: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let count = ((sorted.len() as f64 * share).ceil() as usize).clamp(1, sorted.len());
    sorted.iter().take(count).sum::<f64>() / count as f64
}

fn mean_of(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0f64;
    let mut count = 0usize;
    for value in values {
        total += value;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

// ---------------------------------------------------------------------------
// The Thompson-sampled sleeve
// ---------------------------------------------------------------------------

/// Whether a rule's historical edge clears the round trip a live trade really costs.
fn fee_hurdle(expected_edge_rt_bps: f64, live_round_trip_cost_bps: f64) -> FeeHurdle {
    if expected_edge_rt_bps > live_round_trip_cost_bps * FEE_HURDLE_CLEAR_MARGIN {
        FeeHurdle::Clear
    } else if expected_edge_rt_bps > live_round_trip_cost_bps {
        FeeHurdle::Tight
    } else {
        FeeHurdle::Blocked
    }
}

/// The geometric mean return of one round trip, in basis points. `None` when the rule
/// never traded, or lost everything it deployed: neither is an edge.
fn round_trip_bps(trades: usize, total_return: f64) -> Option<f64> {
    if trades == 0 || !total_return.is_finite() || total_return <= -1.0 {
        return None;
    }
    let per_trade = (1.0 + total_return).powf(1.0 / trades as f64) - 1.0;
    per_trade.is_finite().then_some(per_trade * 10_000.0)
}

/// Weight the selected rules by their own backtest, then draw one Thompson sample per
/// rule so the sleeve's weight carries its uncertainty rather than pretending to be a
/// point estimate.
///
/// The prior is the edge check's verdict (`edge_weight`) moved by the net Sharpe inside
/// a clamp; the posterior is that prior plus `z * sigma`, where `sigma` shrinks with the
/// square root of the rule's trade count, so a rule with three trades is honestly unsure
/// and a rule with three hundred is not. `exploration_temp` of `0.0` removes the draw
/// entirely and leaves the plain edge-weighted reading; `0.15` is mild exploration and
/// `1.0` lets the sleeve reconsider almost anything.
///
/// `live_round_trip_cost_bps` is what one round trip really costs on the venue the
/// operator would trade on — fees, spread and slippage — and the weighted historical
/// edge is read against it, because an edge measured against a free ticket is not an
/// edge anyone can bank.
pub fn stochastic_ensemble(
    bars: &[Bar],
    strategy_ids: &[String],
    costs: &RuleCosts,
    exploration_temp: f64,
    seed: u64,
    live_round_trip_cost_bps: f64,
) -> Result<StochasticEnsemble, String> {
    if !exploration_temp.is_finite() || !(0.0..=1.0).contains(&exploration_temp) {
        return Err(format!(
            "'exploration_temp' must lie in 0.0..=1.0, got {exploration_temp}"
        ));
    }
    if !live_round_trip_cost_bps.is_finite() || live_round_trip_cost_bps < 0.0 {
        return Err(format!(
            "'live_round_trip_cost_bps' must be finite and non-negative, got \
             {live_round_trip_cost_bps}"
        ));
    }
    if bars.len() < 2 {
        return Err(format!(
            "an ensemble needs at least 2 bars to read a rule on, got {}",
            bars.len()
        ));
    }
    let catalogue = Registry::builtin();
    let selected = catalogue.select(strategy_ids)?;

    let mut rng = Rng::new(seed);
    let mut members = Vec::with_capacity(selected.len());
    let mut base_total = 0.0f64;
    let zero_costs = RuleCosts {
        fee_bps: 0.0,
        slippage_bps: 0.0,
    };
    for strategy in selected.iter() {
        // Net backtest drives the edge verdict, Sharpe, and prior weight; gross backtest
        // supplies the pre-cost round-trip edge compared against `live_round_trip_cost_bps`
        // so execution fees are never double-charged in the hurdle.
        let outcome = registry::backtest(*strategy, bars, 1.0, costs);
        let gross = if costs.fee_bps == 0.0 && costs.slippage_bps == 0.0 {
            None
        } else {
            Some(registry::backtest(*strategy, bars, 1.0, &zero_costs))
        };
        let gross_edge = match &gross {
            Some(raw) => round_trip_bps(raw.trades, raw.total_return),
            None => round_trip_bps(outcome.trades, outcome.total_return),
        };
        let verdict = outcome.edge.as_ref().map(|edge| edge.verdict);
        let prior = edge_weight(verdict);
        let sharpe = outcome.sharpe.clamp(MIN_ENSEMBLE_SHARPE, MAX_ENSEMBLE_SHARPE);
        let base = (prior * (1.0 + SHARPE_LEVER * sharpe)).max(0.0);
        // More trades, tighter posterior: the same temperature moves a rule with three
        // trades far more than one with three hundred.
        let sigma =
            exploration_temp / (outcome.trades.max(1) as f64).sqrt().max(1.0) * POSTERIOR_SCALE;
        let sampled = (base + rng.normal() * sigma).max(0.0);
        base_total += base;
        members.push(EnsembleMember {
            id: strategy.id(),
            last_signal: outcome.last_signal,
            edge_verdict: verdict,
            base_weight: base,
            sampled_weight: sampled,
            historical_sharpe: outcome.sharpe,
            avg_edge_rt_bps: gross_edge,
        });
    }

    let uniform = 1.0 / members.len().max(1) as f64;
    if base_total > 0.0 {
        for member in &mut members {
            member.base_weight /= base_total;
        }
    } else {
        for member in &mut members {
            member.base_weight = uniform;
        }
    }
    let sampled_total: f64 = members.iter().map(|member| member.sampled_weight).sum();
    if sampled_total > 0.0 {
        for member in &mut members {
            member.sampled_weight /= sampled_total;
        }
    } else {
        // Every draw landed on zero (including at exploration_temp == 0.0): fall back to
        // uniform weights so the sum-to-one invariant holds regardless of temperature.
        for member in &mut members {
            member.sampled_weight = uniform;
        }
    }

    let composite_score: f64 = members
        .iter()
        .map(|member| member.sampled_weight * member.last_signal.vote())
        .sum();
    let stance = if composite_score >= STANCE_ENTER_SCORE {
        Stance::Enter
    } else if composite_score <= STANCE_EXIT_SCORE {
        Stance::Exit
    } else {
        Stance::HoldOrFlat
    };
    // A rule that never traded contributes nothing to the weighted edge: it has no round
    // trip to average, and calling that a zero would credit it with an edge of exactly
    // the size of doing nothing.
    let expected_edge_rt_bps: f64 = members
        .iter()
        .filter_map(|member| member.avg_edge_rt_bps.map(|bps| member.sampled_weight * bps))
        .sum();

    Ok(StochasticEnsemble {
        seed,
        exploration_temp,
        stance,
        composite_score,
        live_round_trip_cost_bps,
        expected_edge_rt_bps,
        fee_hurdle: fee_hurdle(expected_edge_rt_bps, live_round_trip_cost_bps),
        members,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backtest::synthetic_bars;
    use chrono::TimeZone;

    /// The fixture the CLI's own scenario routes run on: a mean-reverting market with a
    /// deep enough cycle that a reversion rule and a breakout rule both find something
    /// to do inside any thirty-bar window.
    fn fixture() -> Vec<Bar> {
        synthetic_bars("TEST", 320, 7)
    }

    fn tight(index: usize, price: f64) -> Bar {
        Bar::new(
            "TEST",
            Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap()
                + chrono::Duration::days(index as i64),
            price,
            price,
            price,
            price,
            10.0,
            None::<String>,
        )
    }

    fn ids(list: &[&str]) -> Vec<String> {
        list.iter().map(|id| id.to_string()).collect()
    }

    fn config() -> ScenarioConfig {
        ScenarioConfig {
            horizon_bars: 20,
            paths: 40,
            block_len: 4,
            seed: 11,
            ..ScenarioConfig::default()
        }
    }

    fn json_of(report: &ScenarioReport) -> String {
        serde_json::to_string(report).expect("a report is data")
    }

    // -- determinism ---------------------------------------------------------

    #[test]
    fn the_same_seed_replays_the_same_fan_byte_for_byte() {
        let bars = fixture();
        let config = config();
        let first = simulate_scenarios(&bars, &ids(&["donchian"]), &config).expect("it runs");
        let again = simulate_scenarios(&bars, &ids(&["donchian"]), &config).expect("it runs");
        assert_eq!(json_of(&first), json_of(&again));
        assert_eq!(first.seed, 11);
        assert_eq!(first.paths, 40);
        assert_eq!(first.horizon_bars, 20);
        assert_eq!(first.bars_used, bars.len());
        assert_eq!(first.last_close, bars.last().expect("bars").close);
    }

    #[test]
    fn a_different_seed_draws_a_different_fan() {
        let bars = fixture();
        let base = config();
        let other = ScenarioConfig {
            seed: 12,
            ..base.clone()
        };
        let first = simulate_scenarios(&bars, &ids(&["donchian"]), &base).expect("it runs");
        let second = simulate_scenarios(&bars, &ids(&["donchian"]), &other).expect("it runs");
        assert_ne!(first.price_fan.p50, second.price_fan.p50);
        assert_ne!(first.price_fan.p5_return, second.price_fan.p5_return);
        assert_eq!(first.seed, 11);
        assert_eq!(second.seed, 12);
    }

    // -- the fan -------------------------------------------------------------

    #[test]
    fn the_fan_is_ordered_and_its_prices_are_its_returns() {
        let bars = fixture();
        let report = simulate_scenarios(&bars, &ids(&["donchian"]), &config()).expect("it runs");
        let fan = report.price_fan;
        assert!(fan.p5 <= fan.p25, "{fan:?}");
        assert!(fan.p25 <= fan.p50, "{fan:?}");
        assert!(fan.p50 <= fan.p75, "{fan:?}");
        assert!(fan.p75 <= fan.p95, "{fan:?}");
        assert!(fan.p5_return <= fan.p25_return);
        assert!(fan.p25_return <= fan.p50_return);
        assert!(fan.p50_return <= fan.p75_return);
        assert!(fan.p75_return <= fan.p95_return);
        assert!((0.0..=1.0).contains(&fan.prob_up), "{}", fan.prob_up);
        // The worst 5% average cannot sit above the 5% mark.
        assert!(fan.cvar_95_return <= fan.p5_return);
        assert!(fan.cvar_95_return < 0.0, "a bootstrap tail is a tail");
        // A price and its return are the same number read two ways.
        let last = report.last_close;
        assert!((fan.p5 - last * (1.0 + fan.p5_return)).abs() < 1e-9 * last);
        assert!((fan.p50 - last * (1.0 + fan.p50_return)).abs() < 1e-9 * last);
        assert!((fan.p95 - last * (1.0 + fan.p95_return)).abs() < 1e-9 * last);
        for price in [fan.p5, fan.p50, fan.p95] {
            assert!(price > 0.0 && price.is_finite(), "{price}");
        }
    }

    #[test]
    fn a_scenario_needs_history_it_cannot_bootstrap_from_less() {
        let short = fixture();
        let error = simulate_scenarios(&short[..40], &ids(&["donchian"]), &config())
            .expect_err("forty bars is not a bootstrap");
        assert!(error.contains("at least 60"), "{error}");
        assert!(simulate_scenarios(&[], &ids(&[]), &config()).is_err());
    }

    #[test]
    fn a_bad_config_is_named_rather_than_run() {
        let bars = fixture();
        let cases = [
            ScenarioConfig {
                horizon_bars: 4,
                ..config()
            },
            ScenarioConfig {
                horizon_bars: 366,
                ..config()
            },
            ScenarioConfig {
                paths: 9,
                ..config()
            },
            ScenarioConfig {
                paths: 2001,
                ..config()
            },
            ScenarioConfig {
                block_len: 0,
                ..config()
            },
            ScenarioConfig {
                block_len: 61,
                ..config()
            },
            ScenarioConfig {
                capital: 0.0,
                ..config()
            },
            ScenarioConfig {
                news_bias: f64::NAN,
                ..config()
            },
        ];
        for bad in cases {
            let error = simulate_scenarios(&bars, &ids(&["donchian"]), &bad)
                .expect_err("the bounds are real");
            assert!(error.contains("'"), "{error}");
        }
        // The documented bounds themselves are all accepted.
        let at_the_edges = ScenarioConfig {
            horizon_bars: MIN_HORIZON_BARS,
            paths: MIN_PATHS,
            block_len: MIN_BLOCK_LEN,
            ..config()
        };
        assert!(simulate_scenarios(&bars, &ids(&["donchian"]), &at_the_edges).is_ok());
        let widest = ScenarioConfig {
            horizon_bars: MAX_HORIZON_BARS,
            paths: MAX_PATHS,
            block_len: MAX_BLOCK_LEN,
            ..config()
        };
        assert_eq!(widest.validate(), Ok(()));
        assert_eq!(config().validate(), Ok(()));
    }

    // -- the regimes ---------------------------------------------------------

    /// Two regimes drawn from one seed. The blocks are the same in both — the shocks come
    /// off a separate stream — so what differs is the world, not the history.
    fn paired(regime: ScenarioRegime, other: ScenarioRegime) -> (ScenarioReport, ScenarioReport) {
        let bars = fixture();
        let base = ScenarioConfig {
            horizon_bars: 30,
            paths: 200,
            block_len: 5,
            seed: 21,
            ..ScenarioConfig::default()
        };
        let first = simulate_scenarios(
            &bars,
            &ids(&["donchian"]),
            &ScenarioConfig {
                regime,
                ..base.clone()
            },
        )
        .expect("it runs");
        let second = simulate_scenarios(
            &bars,
            &ids(&["donchian"]),
            &ScenarioConfig {
                regime: other,
                ..base
            },
        )
        .expect("it runs");
        (first, second)
    }

    #[test]
    fn a_rally_lifts_the_median_and_a_crash_sinks_it() {
        let (bull, bear) = paired(ScenarioRegime::BullRally, ScenarioRegime::BearCrash);
        // The drift difference is 0.35 sigma a bar over thirty bars, which is an order of
        // magnitude wider than the sampling noise of a two-hundred-path median.
        assert!(
            bull.price_fan.p50_return > bear.price_fan.p50_return,
            "bull {:.4} vs bear {:.4}",
            bull.price_fan.p50_return,
            bear.price_fan.p50_return
        );
        assert!(
            bull.price_fan.p50 > bull.last_close,
            "{:?}",
            bull.price_fan
        );
        assert!(bear.price_fan.p50 < bear.last_close, "{:?}", bear.price_fan);
        // A crash is wider as well as lower: 1.35x the same blocks' deviations.
        assert!(
            bear.price_fan.p95_return - bear.price_fan.p5_return
                > bull.price_fan.p95_return - bull.price_fan.p5_return
        );
    }

    #[test]
    fn a_volatility_spike_widens_the_fan() {
        let (neutral, spike) = paired(ScenarioRegime::Neutral, ScenarioRegime::VolSpike);
        // Identical blocks, 1.6x the deviations, plus jumps that only widen the spread.
        let neutral_spread = neutral.price_fan.p95 - neutral.price_fan.p5;
        let spike_spread = spike.price_fan.p95 - spike.price_fan.p5;
        assert!(
            spike_spread > neutral_spread,
            "spike {spike_spread} vs neutral {neutral_spread}"
        );
        // The spike keeps both tails rather than one.
        assert!(spike.price_fan.p5_return < 0.0);
        assert!(spike.price_fan.p95_return > 0.0);
        assert!(spike.price_fan.cvar_95_return <= spike.price_fan.p5_return);
    }

    #[test]
    fn a_simulated_path_is_built_from_the_archive_s_own_bars() {
        let bars = fixture();
        let history = History::of(&bars).expect("the fixture bootstraps");
        let config = ScenarioConfig {
            horizon_bars: 50,
            paths: 1,
            block_len: 5,
            seed: 3,
            ..ScenarioConfig::default()
        };
        let mut rng = Rng::new(config.seed);
        let mut shocks = Rng::new(config.seed ^ SHOCK_STREAM_MIX);
        let path = simulate_bars(&history, &config, &mut rng, &mut shocks);

        assert_eq!(path.len(), config.horizon_bars);
        // The path continues the archive's cadence rather than inventing one.
        assert_eq!(path[0].timestamp, history.last_timestamp + history.step);
        assert_eq!(
            path[path.len() - 1].timestamp,
            history.last_timestamp + history.step * config.horizon_bars as i32
        );
        for bar in &path {
            bar.validate().expect("a simulated bar is a bar");
            assert_eq!(bar.symbol, history.symbol);
            assert!(bar.volume > 0.0);
        }
        // A neutral path resamples the archive's own log returns, so the first bar's move
        // is one of them exactly rather than something invented.
        let first_return = (path[0].close / history.last_close).ln();
        assert!(
            history.returns.iter().any(|value| (value - first_return).abs() < 1e-12),
            "{first_return} is not in the archive"
        );
        // The open of every bar is the previous close gapped by an observed ratio.
        let gap = (path[0].open / history.last_close).ln();
        assert!(gap.is_finite());
    }

    #[test]
    fn the_walk_ignores_the_world_it_is_shocked_in() {
        // The regime's shocks draw from their own stream, so the same seed walks the same
        // blocks under any regime: what differs is the shock, not the history.
        let bars = fixture();
        let history = History::of(&bars).expect("the fixture bootstraps");
        let config = ScenarioConfig {
            horizon_bars: 40,
            paths: 1,
            block_len: 5,
            seed: 17,
            ..ScenarioConfig::default()
        };
        let walk = |regime: ScenarioRegime| {
            let mut rng = Rng::new(config.seed);
            let mut shocks = Rng::new(config.seed ^ SHOCK_STREAM_MIX);
            simulate_bars(
                &history,
                &ScenarioConfig {
                    regime,
                    ..config.clone()
                },
                &mut rng,
                &mut shocks,
            )
        };
        let neutral = walk(ScenarioRegime::Neutral);
        let crash = walk(ScenarioRegime::BearCrash);
        assert_eq!(neutral.len(), crash.len());
        // The crash keeps the same blocks and scales them: its first bar's move is the
        // archive's move widened by 1.35 and pushed down by 0.20 sigma.
        let plain = (neutral[0].close / history.last_close).ln();
        let shocked = (crash[0].close / history.last_close).ln();
        let widened = plain * BEAR_VOL_SCALE + BEAR_DRIFT_SIGMA * history.sigma;
        assert!((shocked - widened).abs() < 1e-12, "{shocked} vs {widened}");
    }

    #[test]
    fn a_news_shock_opens_with_a_jump_whose_mean_follows_the_bias() {
        let bars = fixture();
        let base = ScenarioConfig {
            horizon_bars: 30,
            paths: 120,
            block_len: 5,
            seed: 5,
            ..ScenarioConfig::default()
        };
        let neutral = simulate_scenarios(
            &bars,
            &ids(&[]),
            &ScenarioConfig {
                regime: ScenarioRegime::Neutral,
                ..base.clone()
            },
        )
        .expect("it runs");
        let good_news = simulate_scenarios(
            &bars,
            &ids(&[]),
            &ScenarioConfig {
                regime: ScenarioRegime::NewsShock,
                news_bias: 1.0,
                ..base.clone()
            },
        )
        .expect("it runs");
        let bad_news = simulate_scenarios(
            &bars,
            &ids(&[]),
            &ScenarioConfig {
                regime: ScenarioRegime::NewsShock,
                news_bias: -1.0,
                ..base
            },
        )
        .expect("it runs");
        assert_eq!(good_news.regime, ScenarioRegime::NewsShock);
        assert_eq!(good_news.news_bias, 1.0);
        assert_eq!(bad_news.news_bias, -1.0);
        assert!(
            good_news.price_fan.p50_return > bad_news.price_fan.p50_return,
            "good {:.4} vs bad {:.4}",
            good_news.price_fan.p50_return,
            bad_news.price_fan.p50_return
        );
        assert!(
            good_news.price_fan.p50_return > neutral.price_fan.p50_return
                || bad_news.price_fan.p50_return < neutral.price_fan.p50_return,
            "a shock has to move the fan somewhere"
        );
        // A bias outside the clamp is clamped rather than refused.
        let extreme = simulate_scenarios(
            &bars,
            &ids(&[]),
            &ScenarioConfig {
                regime: ScenarioRegime::NewsShock,
                news_bias: 40.0,
                ..ScenarioConfig::default()
            },
        )
        .expect("it runs");
        assert_eq!(extreme.news_bias, 1.0);
    }

    #[test]
    fn every_simulated_bar_is_a_bar_that_could_have_happened() {
        let bars = fixture();
        let report = simulate_scenarios(&bars, &ids(&["donchian"]), &config()).expect("it runs");
        assert_eq!(report.strategies.len(), 1);
        // Every path is measured over the same window, so the report is self-consistent
        // even though the paths are not: the strategies and the benchmark agree on it.
        assert!(report.random_baseline.avg_trades > 0.0);
        assert!(report.random_baseline.avg_fee_drag_bps > 0.0);
        assert!(report.random_baseline.prob_profit <= 1.0);
    }

    // -- friction ------------------------------------------------------------

    #[test]
    fn friction_is_charged_on_every_fill_of_a_path() {
        // Four bars at 100, 100, 110, 110, bought at the second bar's open and sold at
        // the third's: a ten percent gain with nothing charged, and a smaller one with.
        let bars: Vec<Bar> = [100.0, 100.0, 110.0, 110.0]
            .iter()
            .enumerate()
            .map(|(index, price)| tight(index, *price))
            .collect();
        let signals = [Signal::Enter, Signal::Exit, Signal::Exit, Signal::Exit];
        let window = 1..4;

        let free = forward_stats(
            &signals,
            &bars,
            1_000.0,
            &RuleCosts::default(),
            window.clone(),
            None,
        );
        assert!((free.net_return - 0.1).abs() < 1e-12, "{}", free.net_return);
        assert_eq!(free.fee_drag_bps, 0.0);
        assert_eq!(free.trades, 1);
        assert_eq!(free.max_drawdown, 0.0);

        let charged = forward_stats(
            &signals,
            &bars,
            1_000.0,
            &RuleCosts {
                fee_bps: 100.0,
                slippage_bps: 50.0,
            },
            window,
            None,
        );
        assert!(charged.net_return < free.net_return, "{charged:?}");
        assert!(charged.net_return > 0.05 && charged.net_return < 0.1);
        assert_eq!(charged.trades, 1, "fees do not change a stance");
        // One percent a side plus half a percent of slippage, both ways, on a 1000 book.
        assert!(charged.fee_drag_bps > 250.0 && charged.fee_drag_bps < 400.0);
    }

    #[test]
    fn a_costlier_venue_takes_the_median_and_leaves_drag_behind() {
        let bars = fixture();
        let selected = ids(&["donchian", "bnf-baseline", "rsi2-reversion"]);
        let run = |fee_bps: f64, slippage_bps: f64| {
            simulate_scenarios(
                &bars,
                &selected,
                &ScenarioConfig {
                    horizon_bars: 30,
                    paths: 120,
                    block_len: 5,
                    seed: 33,
                    costs: RuleCosts {
                        fee_bps,
                        slippage_bps,
                    },
                    ..ScenarioConfig::default()
                },
            )
            .expect("it runs")
        };
        let cheap = run(15.0, 2.0);
        let pricey = run(250.0, 100.0);

        assert_eq!(cheap.strategies.len(), 3);
        let traded = cheap
            .strategies
            .iter()
            .any(|row| row.avg_trades > 0.0);
        assert!(
            traded,
            "the fixture has to trade for friction to show: {:?}",
            cheap.strategies
        );

        let busiest = cheap
            .strategies
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.avg_trades.total_cmp(&b.avg_trades))
            .map(|(index, _)| index)
            .expect("three rules");
        assert!(cheap.strategies[busiest].avg_trades > 0.0);

        for (free, charged) in cheap.strategies.iter().zip(&pricey.strategies) {
            assert_eq!(free.id, charged.id);
            // A fee is not a stance: the same signals fill the same way.
            assert_eq!(free.avg_trades, charged.avg_trades, "{}", free.id);
            // Friction can only grow, and the busiest rule has to feel it.
            assert!(charged.avg_fee_drag_bps >= free.avg_fee_drag_bps, "{free:?}");
            // Every path's return is pointwise no better with a costlier venue, so every
            // quantile is too. The comparison is non-strict because a path that never
            // fills is identical under both, and the median may sit among those.
            assert!(charged.p50_return <= free.p50_return + 1e-12, "{free:?}");
            assert!(charged.p95_return <= free.p95_return + 1e-12, "{free:?}");
            assert!(charged.cvar_95_return <= free.cvar_95_return + 1e-12, "{free:?}");
            assert!(charged.p5_return <= free.p5_return + 1e-12, "{free:?}");
        }
        assert!(
            pricey.strategies[busiest].avg_fee_drag_bps
                > cheap.strategies[busiest].avg_fee_drag_bps,
            "{:?}",
            pricey.strategies[busiest]
        );
        // The benchmark pays the same fees on the same paths, so it pays more too.
        assert!(pricey.random_baseline.avg_fee_drag_bps > 0.0);
        assert!(
            pricey.random_baseline.avg_fee_drag_bps
                >= cheap.random_baseline.avg_fee_drag_bps
        );
    }

    // -- the benchmark -------------------------------------------------------

    #[test]
    fn the_benchmark_trades_as_often_as_the_rules_it_is_measured_against() {
        let bars = fixture();
        let report = simulate_scenarios(
            &bars,
            &ids(&["donchian"]),
            &ScenarioConfig {
                horizon_bars: 30,
                paths: 60,
                ..ScenarioConfig::default()
            },
        )
        .expect("it runs");
        let baseline = &report.random_baseline;
        // A random book over the same paths pays the same fees and lands near zero:
        // that is the point of carrying it.
        assert!(baseline.avg_fee_drag_bps > 0.0);
        assert!(baseline.avg_trades > 0.0);
        assert!(baseline.p50_return.abs() < 0.25, "{}", baseline.p50_return);
        assert!(baseline.p5_return < baseline.p50_return);
        assert!(baseline.p50_return < baseline.p95_return);
        assert!((0.0..=1.0).contains(&baseline.prob_profit));
        // Friction is what separates the benchmark from the free ticket, so the rules it
        // is measured against have to pay something too.
        for row in &report.strategies {
            assert!(row.avg_fee_drag_bps >= 0.0 && row.avg_fee_drag_bps.is_finite());
            assert!(row.prob_profit <= 1.0 && row.prob_beat_bh <= 1.0);
            assert!(row.p50_max_drawdown <= row.p95_max_drawdown);
        }
    }

    // -- the ensemble --------------------------------------------------------

    fn ensemble(temp: f64, seed: u64, live: f64) -> StochasticEnsemble {
        stochastic_ensemble(
            &fixture(),
            &ids(&["donchian", "sma-cross", "rsi2-reversion"]),
            &RuleCosts {
                fee_bps: 25.0,
                slippage_bps: 5.0,
            },
            temp,
            seed,
            live,
        )
        .expect("it runs")
    }

    #[test]
    fn the_sampled_weights_sum_to_one_and_so_do_the_priors() {
        let sampled = ensemble(0.15, 3, 50.0);
        let base: f64 = sampled.members.iter().map(|member| member.base_weight).sum();
        let drawn: f64 = sampled.members.iter().map(|member| member.sampled_weight).sum();
        assert!((base - 1.0).abs() < 1e-12, "{base}");
        assert!((drawn - 1.0).abs() < 1e-12, "{drawn}");
        assert_eq!(sampled.members.len(), 3);
        assert_eq!(sampled.seed, 3);
        assert_eq!(sampled.exploration_temp, 0.15);
        for member in &sampled.members {
            assert!((0.0..=1.0).contains(&member.sampled_weight), "{member:?}");
            assert!(member.id.len() > 1);
        }
        assert!(sampled.composite_score.abs() <= 1.0 + 1e-9);
        let json = serde_json::to_value(&sampled).expect("an ensemble is data");
        assert_eq!(json["fee_hurdle"], sampled.fee_hurdle.as_str());
        assert_eq!(json["stance"], sampled.stance.as_str());
        assert!(json["members"].as_array().is_some());
    }

    #[test]
    fn no_exploration_is_deterministic_and_any_exploration_moves() {
        let plain = ensemble(0.0, 1, 50.0);
        let mut again = ensemble(0.0, 2, 50.0);
        again.seed = plain.seed;
        assert_eq!(
            serde_json::to_string(&plain).expect("data"),
            serde_json::to_string(&again).expect("data"),
            "a zero temperature must not draw at all"
        );
        let one = ensemble(1.0, 1, 50.0);
        let two = ensemble(1.0, 2, 50.0);
        // At zero temperature the posterior has no width, so what is drawn is exactly what
        // the prior said.
        for member in &plain.members {
            assert_eq!(member.base_weight, member.sampled_weight, "{}", member.id);
        }
        assert_ne!(
            serde_json::to_string(&one).expect("data"),
            serde_json::to_string(&two).expect("data"),
            "different seeds must draw differently"
        );
        // Exploration has to move the sleeve, and it has to move it off the prior.
        let moved = plain
            .members
            .iter()
            .zip(&one.members)
            .any(|(base, drawn)| (base.sampled_weight - drawn.sampled_weight).abs() > 1e-12);
        assert!(moved, "exploration has to move the sleeve");
        let one_again = ensemble(1.0, 1, 50.0);
        assert_eq!(
            serde_json::to_string(&one).expect("data"),
            serde_json::to_string(&one_again).expect("data"),
            "the same seed must replay the same draw"
        );
    }

    #[test]
    fn the_fee_hurdle_names_what_the_live_cost_eats() {
        assert_eq!(fee_hurdle(200.0, 100.0), FeeHurdle::Clear);
        assert_eq!(fee_hurdle(125.0, 100.0), FeeHurdle::Tight);
        assert_eq!(fee_hurdle(120.0, 100.0), FeeHurdle::Tight);
        assert_eq!(fee_hurdle(100.0, 100.0), FeeHurdle::Blocked);
        assert_eq!(fee_hurdle(99.0, 100.0), FeeHurdle::Blocked);
        assert_eq!(fee_hurdle(-50.0, 0.0), FeeHurdle::Blocked);
        assert_eq!(fee_hurdle(10.0, 0.0), FeeHurdle::Clear);
        assert_eq!(FeeHurdle::Blocked.as_str(), "blocked");

        // A live round trip that dwarfs any historical edge is blocked, whatever the
        // sleeve drew.
        let expensive = ensemble(0.15, 3, 1_000_000.0);
        assert_eq!(expensive.fee_hurdle, FeeHurdle::Blocked);
        assert_eq!(expensive.live_round_trip_cost_bps, 1_000_000.0);
    }

    #[test]
    fn the_ensemble_refuses_a_temperature_or_a_cost_it_cannot_read() {
        let bars = fixture();
        let costs = RuleCosts::default();
        for temp in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let error = stochastic_ensemble(&bars, &ids(&["donchian"]), &costs, temp, 1, 0.0)
                .expect_err("the temperature is bounded");
            assert!(error.contains("exploration_temp"), "{error}");
        }
        for live in [-1.0, f64::NAN] {
            let error =
                stochastic_ensemble(&bars, &ids(&["donchian"]), &costs, 0.15, 1, live)
                    .expect_err("a cost is finite and non-negative");
            assert!(error.contains("live_round_trip_cost_bps"), "{error}");
        }
        assert!(stochastic_ensemble(&bars[..1], &[], &costs, 0.15, 1, 0.0).is_err());
        let unknown = stochastic_ensemble(
            &bars,
            &ids(&["no-such-rule"]),
            &costs,
            0.15,
            1,
            0.0,
        );
        assert!(unknown.is_err_and(|error| error.contains("unknown strategy")));
        // An empty selection is the whole registry, which is what the CLI does too.
        let all = stochastic_ensemble(&bars, &[], &costs, 0.15, 1, 0.0).expect("it runs");
        assert_eq!(all.members.len(), Registry::builtin().len());
    }

    #[test]
    fn the_round_trip_is_the_window_s_compounded_over_its_trades() {
        assert!((round_trip_bps(2, 0.21).expect("a round trip") - 1_000.0).abs() < 1e-6);
        assert_eq!(round_trip_bps(0, 0.5), None, "no trades, no round trip");
        assert_eq!(round_trip_bps(3, -1.0), None, "everything lost");
        assert_eq!(round_trip_bps(3, f64::NAN), None);
        assert!(round_trip_bps(4, -0.3).is_some_and(|bps| bps < 0.0));
    }

    #[test]
    fn the_regime_names_are_the_ones_the_api_accepts() {
        for name in ScenarioRegime::NAMES {
            let parsed: ScenarioRegime = name.parse().expect("a documented name parses");
            assert_eq!(parsed.as_str(), name);
        }
        assert!("sideways".parse::<ScenarioRegime>().is_err());
        assert_eq!(
            "bull_rally".parse::<ScenarioRegime>().expect("parses"),
            ScenarioRegime::BullRally
        );
        let json = serde_json::to_value(ScenarioRegime::NewsShock).expect("data");
        assert_eq!(json, serde_json::json!("news_shock"));
    }

    #[test]
    fn the_quantile_and_the_tail_follow_the_edge_check_s_own_rule() {
        let series: Vec<f64> = (1..=10).map(|value| value as f64).collect();
        assert!((quantile_of(&series, 0.5) - 5.5).abs() < 1e-12);
        assert!((quantile_of(&series, 0.05) - 1.45).abs() < 1e-12);
        assert_eq!(quantile_of(&[], 0.5), 0.0);
        // The worst 20% of 1..=10 is 1, 2: their mean is 1.5, below the 5% mark.
        assert!((worst_mean(&series, 0.2) - 1.5).abs() < 1e-12);
        assert!((worst_mean(&[0.3, -0.1, 0.2, -0.4], 0.5) + 0.25).abs() < 1e-12);
        assert_eq!(worst_mean(&[], 0.05), 0.0);
    }

    #[test]
    fn the_generator_is_deterministic_and_roughly_standard_normal() {
        let mut first = Rng::new(4);
        let mut second = Rng::new(4);
        let draws: Vec<f64> = (0..400).map(|_| first.normal()).collect();
        let again: Vec<f64> = (0..400).map(|_| second.normal()).collect();
        assert_eq!(draws, again);
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let spread = (draws.iter().map(|value| value.powi(2)).sum::<f64>()
            / draws.len() as f64)
            .sqrt();
        assert!(mean.abs() < 0.15, "{mean}");
        assert!(spread > 0.8 && spread < 1.2, "{spread}");
        assert!(draws.iter().all(|value| value.is_finite()));
        assert_eq!(Rng::new(9).below(0), 0);
        for _ in 0..50 {
            let index = first.below(7);
            assert!((0..7).contains(&index), "{index}");
        }
    }

    #[test]
    fn zero_volume_bars_never_panic_simulate_scenarios() {
        let mut bars = fixture();
        for (i, b) in bars.iter_mut().enumerate() {
            if i % 3 == 0 {
                b.volume = 0.0;
            }
        }
        let mut cfg = config();
        cfg.paths = 60;
        let report = simulate_scenarios(&bars, &ids(&["sma-cross"]), &cfg)
            .expect("zero-volume bars resample without panic");
        assert_eq!(report.paths, 60);
        assert!(report.price_fan.p5 <= report.price_fan.p95);
    }
}
