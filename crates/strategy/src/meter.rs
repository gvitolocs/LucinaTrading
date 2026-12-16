//! The Lucina meter: one gauge per market, and every reason behind it.
//!
//! The owner asked for a professional reading from strong sell to strong buy, with the
//! signals behind it visible. This module produces exactly that and nothing else: it
//! informs, it never orders. Three components make the reading, blended by fixed weights
//! that a [`MeterConfig`] may change:
//!
//! * the **technical rating**, 0.4 — the score TradingView documents in its Technical
//!   Ratings article (support article 43000614331): every indicator votes −1, 0 or +1, the
//!   average of a group's votes is that group's rating, and the summary is the average of
//!   the two groups, moving averages and oscillators;
//! * the **strategy consensus**, 0.4 — the current stance of each selected rule in
//!   [`crate::registry`], each weighted by how much edge its own backtest on this symbol
//!   showed (see [`crate::backtest::edge`]): a rule whose numbers look real carries the
//!   gauge, one with no evidence barely speaks;
//! * the **regime**, 0.2 — whether the market is in a trend worth following at all, read
//!   off the close against its 200-bar average and the Average Directional Index.
//!
//! An indicator that has not seen enough bars to mean anything is *withheld*: it reports
//! `None`, is left out of its group's average, and lowers the reading's confidence instead
//! of quietly adding a neutral vote. Nothing here reads beyond the bar being measured —
//! each function takes the bar index and slices the history to `..=index` before computing
//! anything, so the future is not merely unused, it is unreachable.

use chrono::{DateTime, Utc};
use lucina_trading_core::Bar;
use serde::Serialize;

use crate::backtest::edge::Verdict;
use crate::indicators::{
    adx, awesome_oscillator, bull_bear_power, cci, closes, ema, falls, hma, ichimoku_default, macd,
    momentum, rises, rsi, sma, stochastic, stochastic_rsi, ultimate_oscillator, vwma, williams_r,
    ADX_PERIOD, AO_FAST, AO_SLOW, BBP_PERIOD, CCI_PERIOD, HMA_PERIOD, ICHIMOKU_BASE,
    ICHIMOKU_CONVERSION, ICHIMOKU_DISPLACEMENT, ICHIMOKU_SPAN_B, MACD_FAST, MACD_SIGNAL, MACD_SLOW,
    MA_WINDOWS, MOMENTUM_PERIOD, RSI_PERIOD, STOCH_D, STOCH_LENGTH, STOCH_RSI_D, STOCH_RSI_K,
    STOCH_RSI_LENGTH, STOCH_RSI_RSI_PERIOD, STOCH_SMOOTH, UO_LONG, UO_MID, UO_SHORT, VWMA_PERIOD,
    WILLIAMS_PERIOD,
};
use crate::registry::{self, Signal, Strategy};

/// How much of the gauge the technical rating decides.
pub const WEIGHT_TECHNICAL: f64 = 0.4;
/// How much of the gauge the selected rules decide.
pub const WEIGHT_CONSENSUS: f64 = 0.4;
/// How much of the gauge the trend regime decides.
pub const WEIGHT_REGIME: f64 = 0.2;
/// A rule whose backtest showed real edge carries a full vote in the consensus.
pub const EDGE_LOOKS_REAL: f64 = 1.0;
/// A promising but unproven rule is half heard.
pub const EDGE_PROMISING: f64 = 0.5;
/// A rule with nothing to show for itself is barely allowed to speak.
pub const EDGE_NO_EVIDENCE: f64 = 0.1;
/// The trend the regime question is asked against.
pub const REGIME_TREND_WINDOW: usize = 200;
/// The average TradingView's stochastic-RSI downtrend test uses.
pub const STOCH_RSI_TREND_WINDOW: usize = 50;
/// What a consensus backtest charges a venue for one side of a trade, in basis points.
///
/// A rule judged at zero cost is judged in a market that does not exist: a European crypto
/// listing pays a mid-single-digit-tenths-of-a-percent taker fee to the venue, then the
/// spread, then the FX conversion the quote currency demands. Twenty-five is the ordinary
/// retail side of that, and it is the number that decides whether a rule is worth trading —
/// an edge that survives only when the ticket is free was never an edge.
pub const DEFAULT_FEE_BPS: f64 = 25.0;
/// What a consensus backtest assumes the market moves against one order, in basis points.
///
/// Five is a thin margin: it prices the fill a market order on a liquid daily bar typically
/// gets, not the one a size that moves the book gets.
pub const DEFAULT_SLIPPAGE_BPS: f64 = 5.0;

/// The sentence every reading carries. It is not a preamble to be skimmed: the meter is a
/// statistical transform of past prices and nothing more.
pub const DISCLAIMER: &str =
    "A statistical reading of past prices, not advice. It cannot see news, fees or what happens next.";

/// One indicator's answer: the reading it voted from, the vote and why.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Vote {
    /// Which indicator spoke, e.g. `rsi(14)` or a strategy id.
    pub indicator: String,
    /// The reading it based the vote on, `None` when it could not answer.
    pub value: Option<f64>,
    /// −1, 0 or +1.
    pub vote: f64,
    pub reason: String,
}

impl Vote {
    fn cast(
        indicator: impl Into<String>,
        value: Option<f64>,
        vote: f64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            indicator: indicator.into(),
            value,
            vote,
            reason: reason.into(),
        }
    }

    /// The honest answer of an indicator that has not seen enough bars: no number, no
    /// vote, and a confidence penalty rather than a silent zero.
    fn withheld(indicator: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::cast(indicator, None, 0.0, reason)
    }

    /// Whether this vote was cast from a real reading.
    pub fn answered(&self) -> bool {
        self.value.is_some()
    }
}

/// A named average inside a component, so TradingView's group split stays visible.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Group {
    pub name: String,
    pub score: f64,
}

/// One of the three things the meter asks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MeterComponent {
    pub name: &'static str,
    /// The component's own −1..=1 reading, before weighting.
    pub score: f64,
    /// What the blend multiplies it by.
    pub weight: f64,
    /// Sub-averages this score was built from, when there were more than one.
    pub groups: Vec<Group>,
    /// Every indicator or rule that spoke, with what it saw.
    pub votes: Vec<Vote>,
}

impl MeterComponent {
    /// The votes that took a side, in the order they were asked.
    pub fn reasons(&self, limit: usize) -> Vec<&Vote> {
        self.votes
            .iter()
            .filter(|vote| vote.answered() && vote.vote != 0.0)
            .take(limit)
            .collect()
    }
}

/// Where the gauge points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    StrongBuy,
    Buy,
    Neutral,
    Sell,
    StrongSell,
}

impl Label {
    /// The published bands: strictly beyond ±0.5 is strong, ±0.1 is the neutral edge.
    pub fn of(score: f64) -> Self {
        if score > 0.5 {
            Label::StrongBuy
        } else if score > 0.1 {
            Label::Buy
        } else if score >= -0.1 {
            Label::Neutral
        } else if score >= -0.5 {
            Label::Sell
        } else {
            Label::StrongSell
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Label::StrongBuy => "strong buy",
            Label::Buy => "buy",
            Label::Neutral => "neutral",
            Label::Sell => "sell",
            Label::StrongSell => "strong sell",
        }
    }
}

impl std::fmt::Display for Label {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What the meter asks for, and how loudly each answer counts.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MeterConfig {
    pub technical: f64,
    pub consensus: f64,
    pub regime: f64,
    /// Venue fee the consensus backtests charge, in basis points. [`Self::default`] starts at
    /// [`DEFAULT_FEE_BPS`]; a caller who wants a frictionless market has to say so.
    pub fee_bps: f64,
    /// Slippage the consensus backtests charge, in basis points.
    pub slippage_bps: f64,
}

impl Default for MeterConfig {
    fn default() -> Self {
        Self {
            technical: WEIGHT_TECHNICAL,
            consensus: WEIGHT_CONSENSUS,
            regime: WEIGHT_REGIME,
            fee_bps: DEFAULT_FEE_BPS,
            slippage_bps: DEFAULT_SLIPPAGE_BPS,
        }
    }
}

/// The average of the votes that were cast. An indicator that could not answer is left out
/// of the mean rather than counted as agreement.
fn mean_of(votes: &[Vote]) -> f64 {
    let cast: Vec<f64> = votes
        .iter()
        .filter(|vote| vote.answered())
        .map(|vote| vote.vote)
        .collect();
    if cast.is_empty() {
        return 0.0;
    }
    cast.iter().sum::<f64>() / cast.len() as f64
}

/// The technical rating, in TradingView's own construction.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TechnicalRating {
    /// The average of the two group ratings.
    pub score: f64,
    /// The moving-average group: the six SMA and six EMA windows, Ichimoku, VWMA, Hull MA.
    pub moving_averages: f64,
    /// The oscillator group: the eleven strength and momentum measures.
    pub oscillators: f64,
    /// Every vote, moving averages first, then oscillators.
    pub votes: Vec<Vote>,
}

/// Whether two readings of one price scale differ by more than the noise of the arithmetic
/// that produced them. An exponential average of a flat series ends up around 1e-16 above
/// itself, and a vote on that hair of rounding would move the group by 0.07 over nothing,
/// while printing "ema(30) of 100.00 is above the close of 100.00" as the reason.
fn apart(one: f64, other: f64, scale: f64) -> bool {
    (one - other).abs() > scale.abs() * 1e-12
}

/// Where the close stands against one average: above it is a vote for the market.
fn average_vote(name: String, series: &[Option<f64>], index: usize, close: f64) -> Vote {
    match series.get(index).copied().flatten() {
        None => Vote::withheld(name, "not enough bars yet"),
        Some(average) if !apart(average, close, close) => Vote::cast(
            name.clone(),
            Some(average),
            0.0,
            format!("{name} of {average:.2} is the close: no lead either way"),
        ),
        Some(average) if average < close => Vote::cast(
            name.clone(),
            Some(average),
            1.0,
            format!("{name} of {average:.2} is below the close of {close:.2}"),
        ),
        Some(average) => Vote::cast(
            name.clone(),
            Some(average),
            -1.0,
            format!("{name} of {average:.2} is above the close of {close:.2}"),
        ),
    }
}

/// TradingView's Ichimoku vote, which is a statement about four lines at once.
fn ichimoku_vote(bars: &[Bar], index: usize, close: f64) -> Vote {
    let name = format!(
        "ichimoku({ICHIMOKU_CONVERSION},{ICHIMOKU_BASE},{ICHIMOKU_SPAN_B},{ICHIMOKU_DISPLACEMENT})"
    );
    let cloud = ichimoku_default(bars);
    let (conversion, base, span_a, span_b) = match (
        cloud.conversion[index],
        cloud.base[index],
        cloud.span_a[index],
        cloud.span_b[index],
    ) {
        (Some(conversion), Some(base), Some(span_a), Some(span_b)) => {
            (conversion, base, span_a, span_b)
        }
        _ => {
            return Vote::withheld(
                name,
                "the cloud needs 52 bars, then its 26-bar displacement",
            )
        }
    };
    let bull = base < close && conversion > base && span_a > span_b && close > span_a;
    let bear = base > close && conversion < base && span_a < span_b && close < span_a;
    if bull {
        Vote::cast(
            name,
            Some(base),
            1.0,
            format!("price {close:.2} is above the cloud, and the cloud is bullish"),
        )
    } else if bear {
        Vote::cast(
            name,
            Some(base),
            -1.0,
            format!("price {close:.2} is below the cloud, and the cloud is bearish"),
        )
    } else {
        Vote::cast(
            name,
            Some(base),
            0.0,
            format!(
                "the cloud is mixed: conversion {conversion:.2}, base {base:.2}, spans {span_a:.2}/{span_b:.2}"
            ),
        )
    }
}

/// A single-series oscillator vote, given the reading and how it moved.
fn line_vote(
    name: String,
    series: &[Option<f64>],
    index: usize,
    warm_up: &str,
    judge: impl Fn(f64, bool, bool) -> (f64, String),
) -> Vote {
    match series.get(index).copied().flatten() {
        None => Vote::withheld(name, warm_up),
        Some(value) => {
            let (vote, reason) = judge(value, rises(series, index), falls(series, index));
            Vote::cast(name, Some(value), vote, reason)
        }
    }
}

/// The technical rating of bar `index`, from bars `..=index` only.
pub fn technical(bars: &[Bar], index: usize) -> TechnicalRating {
    let empty = || TechnicalRating {
        score: 0.0,
        moving_averages: 0.0,
        oscillators: 0.0,
        votes: Vec::new(),
    };
    let Some(close) = bars.get(index).map(|bar| bar.close) else {
        return empty();
    };
    // The slice is the look-ahead guard: nothing computed below can see a later bar.
    let history = &bars[..=index];
    let prices = closes(history);

    let mut averages = Vec::new();
    for window in MA_WINDOWS {
        averages.push(average_vote(
            format!("sma({window})"),
            &sma(&prices, window),
            index,
            close,
        ));
    }
    for window in MA_WINDOWS {
        averages.push(average_vote(
            format!("ema({window})"),
            &ema(&prices, window),
            index,
            close,
        ));
    }
    averages.push(ichimoku_vote(history, index, close));
    averages.push(average_vote(
        format!("vwma({VWMA_PERIOD})"),
        &vwma(history, VWMA_PERIOD),
        index,
        close,
    ));
    averages.push(average_vote(
        format!("hma({HMA_PERIOD})"),
        &hma(&prices, HMA_PERIOD),
        index,
        close,
    ));
    let oscillators = oscillator_votes(history, index, close);
    let moving_averages = mean_of(&averages);
    let oscillator_score = mean_of(&oscillators);
    let mut votes = averages;
    votes.extend(oscillators);
    TechnicalRating {
        score: (moving_averages + oscillator_score) / 2.0,
        moving_averages,
        oscillators: oscillator_score,
        votes,
    }
}

/// The eleven oscillators, each with TradingView's thresholds.
fn oscillator_votes(bars: &[Bar], index: usize, close: f64) -> Vec<Vote> {
    let history = &bars[..=index];
    let prices = closes(history);
    let mut votes = Vec::new();

    let name = format!("rsi({RSI_PERIOD})");
    let rsi_line = rsi(&prices, RSI_PERIOD);
    votes.push(line_vote(
        name.clone(),
        &rsi_line,
        index,
        "the first changes are not averaged yet",
        |value, up, down| {
            if value < 30.0 && up {
                (
                    1.0,
                    format!("{name} at {value:.1} is oversold and turning up"),
                )
            } else if value > 70.0 && down {
                (
                    -1.0,
                    format!("{name} at {value:.1} is overbought and turning down"),
                )
            } else {
                (
                    0.0,
                    format!("{name} at {value:.1} is inside its neutral band"),
                )
            }
        },
    ));

    let name = format!("stoch({STOCH_LENGTH},{STOCH_SMOOTH},{STOCH_D})");
    let stoch = stochastic(history, STOCH_LENGTH, STOCH_SMOOTH, STOCH_D);
    match (stoch.k[index], stoch.d[index]) {
        (Some(k), Some(d)) if k < 20.0 && k > d => votes.push(Vote::cast(
            name.clone(),
            Some(k),
            1.0,
            format!("{name} %K {k:.1} is oversold and crossing above %D {d:.1}"),
        )),
        (Some(k), Some(d)) if k > 80.0 && k < d => votes.push(Vote::cast(
            name.clone(),
            Some(k),
            -1.0,
            format!("{name} %K {k:.1} is overbought and falling through %D {d:.1}"),
        )),
        (Some(k), Some(d)) => votes.push(Vote::cast(
            name.clone(),
            Some(k),
            0.0,
            format!("{name} %K {k:.1} against %D {d:.1}: no signal"),
        )),
        _ => votes.push(Vote::withheld(
            name,
            "the range and both smoothings need 18 bars",
        )),
    }

    let name = format!("cci({CCI_PERIOD})");
    let cci_line = cci(history, CCI_PERIOD);
    votes.push(line_vote(
        name.clone(),
        &cci_line,
        index,
        "the typical-price window is not full",
        |value, up, down| {
            if value < -100.0 && up {
                (
                    1.0,
                    format!("{name} at {value:.1} is stretched down and recovering"),
                )
            } else if value > 100.0 && down {
                (
                    -1.0,
                    format!("{name} at {value:.1} is stretched up and easing"),
                )
            } else {
                (0.0, format!("{name} at {value:.1} is inside the ±100 band"))
            }
        },
    ));

    let name = format!("adx({ADX_PERIOD})");
    let movement = adx(history, ADX_PERIOD);
    match (
        movement.adx[index],
        movement.plus_di[index],
        movement.minus_di[index],
    ) {
        (Some(average), Some(plus), Some(minus))
            if average > 20.0 && plus > minus && rises(&movement.adx, index) =>
        {
            votes.push(Vote::cast(
                name.clone(),
                Some(average),
                1.0,
                format!("{name} at {average:.1} is strengthening with +DI {plus:.1} over -DI {minus:.1}"),
            ));
        }
        (Some(average), Some(plus), Some(minus))
            if average > 20.0 && plus < minus && rises(&movement.adx, index) =>
        {
            votes.push(Vote::cast(
                name.clone(),
                Some(average),
                -1.0,
                format!("{name} at {average:.1} is strengthening with -DI {minus:.1} over +DI {plus:.1}"),
            ));
        }
        (Some(average), Some(_), Some(_)) => votes.push(Vote::cast(
            name.clone(),
            Some(average),
            0.0,
            format!("{name} at {average:.1} is not a strengthening trend"),
        )),
        _ => votes.push(Vote::withheld(
            name,
            "directional movement needs two lengths of bars",
        )),
    }

    let name = format!("ao({AO_FAST},{AO_SLOW})");
    let awesome = awesome_oscillator(history, AO_FAST, AO_SLOW);
    votes.push(line_vote(
        name.clone(),
        &awesome,
        index,
        "the slow average is not full",
        |value, up, down| {
            if value > 0.0 && up {
                (1.0, format!("{name} at {value:.2} is positive and rising"))
            } else if value < 0.0 && down {
                (
                    -1.0,
                    format!("{name} at {value:.2} is negative and falling"),
                )
            } else {
                (
                    0.0,
                    format!("{name} at {value:.2} is not accelerating either way"),
                )
            }
        },
    ));

    let name = format!("momentum({MOMENTUM_PERIOD})");
    let swing = momentum(&prices, MOMENTUM_PERIOD);
    votes.push(line_vote(
        name.clone(),
        &swing,
        index,
        "the lookback is not full",
        |value, up, down| {
            if up {
                (
                    1.0,
                    format!("{name} at {value:.2} improved on the bar before"),
                )
            } else if down {
                (
                    -1.0,
                    format!("{name} at {value:.2} deteriorated on the bar before"),
                )
            } else {
                (0.0, format!("{name} at {value:.2} is unchanged"))
            }
        },
    ));

    let name = format!("macd({MACD_FAST},{MACD_SLOW},{MACD_SIGNAL})");
    let pair = macd(&prices, MACD_FAST, MACD_SLOW, MACD_SIGNAL);
    match (pair.line[index], pair.signal[index]) {
        (Some(line), Some(signal)) => {
            let vote = if !apart(line, signal, close) {
                0.0
            } else if line > signal {
                1.0
            } else {
                -1.0
            };
            votes.push(Vote::cast(
                name.clone(),
                Some(line),
                vote,
                format!("{name} line {line:.3} against signal {signal:.3}"),
            ));
        }
        _ => votes.push(Vote::withheld(name, "the signal needs nine line values")),
    }

    let name =
        format!("stochrsi({STOCH_RSI_RSI_PERIOD},{STOCH_RSI_LENGTH},{STOCH_RSI_K},{STOCH_RSI_D})");
    let stoch_rsi = stochastic_rsi(
        &prices,
        STOCH_RSI_RSI_PERIOD,
        STOCH_RSI_LENGTH,
        STOCH_RSI_K,
        STOCH_RSI_D,
    );
    let trend = sma(&prices, STOCH_RSI_TREND_WINDOW);
    match (stoch_rsi.k[index], stoch_rsi.d[index], trend[index]) {
        (Some(k), Some(d), Some(trend)) if k < 20.0 && k > d && close < trend => votes.push(Vote::cast(
            name.clone(),
            Some(k),
            1.0,
            format!("{name} %K {k:.1} is oversold and crossing %D {d:.1} in a downtrend (close below {trend:.2})"),
        )),
        (Some(k), Some(d), Some(trend)) if k > 80.0 && k < d && close > trend => votes.push(Vote::cast(
            name.clone(),
            Some(k),
            -1.0,
            format!("{name} %K {k:.1} is overbought and falling through %D {d:.1} in an uptrend (close above {trend:.2})"),
        )),
        (Some(k), Some(d), Some(trend)) => votes.push(Vote::cast(
            name.clone(),
            Some(k),
            0.0,
            format!("{name} %K {k:.1} against %D {d:.1}, close {close:.2} versus average {trend:.2}"),
        )),
        _ => votes.push(Vote::withheld(
            name,
            "RSI, its own stochastic and the 50-bar average are not all ready",
        )),
    }

    let name = format!("williamsR({WILLIAMS_PERIOD})");
    let williams = williams_r(history, WILLIAMS_PERIOD);
    votes.push(line_vote(
        name.clone(),
        &williams,
        index,
        "the range is not full",
        |value, up, down| {
            if value < -80.0 && up {
                (
                    1.0,
                    format!("{name} at {value:.1} is at the bottom of its range and lifting"),
                )
            } else if value > -20.0 && down {
                (
                    -1.0,
                    format!("{name} at {value:.1} is at the top of its range and easing"),
                )
            } else {
                (
                    0.0,
                    format!("{name} at {value:.1} is in the middle of its range"),
                )
            }
        },
    ));

    let name = format!("bullBear({BBP_PERIOD})");
    let power = bull_bear_power(history, BBP_PERIOD);
    let average = ema(&prices, BBP_PERIOD);
    match (power.bull[index], power.bear[index], average[index]) {
        (Some(bull), Some(bear), Some(average)) => {
            let up = close > average && bear < 0.0 && rises(&power.bear, index);
            let down = close < average && bull > 0.0 && falls(&power.bull, index);
            let vote = if up {
                1.0
            } else if down {
                -1.0
            } else {
                0.0
            };
            votes.push(Vote::cast(
                name.clone(),
                Some(bear),
                vote,
                format!(
                    "{name} bear {bear:.2}, bull {bull:.2}, against an average of {average:.2}"
                ),
            ));
        }
        _ => votes.push(Vote::withheld(
            name,
            "the average of the extremes needs 13 bars",
        )),
    }

    let name = format!("uo({UO_SHORT},{UO_MID},{UO_LONG})");
    let ultimate = ultimate_oscillator(history, UO_SHORT, UO_MID, UO_LONG);
    votes.push(line_vote(
        name.clone(),
        &ultimate,
        index,
        "the longest window is not full",
        |value, _up, _down| {
            if value > 70.0 {
                (-1.0, format!("{name} at {value:.1} is overbought"))
            } else if value < 30.0 {
                (1.0, format!("{name} at {value:.1} is oversold"))
            } else {
                (0.0, format!("{name} at {value:.1} is inside 30 to 70"))
            }
        },
    ));

    votes
}

/// How loudly a rule may speak in the consensus, from its own edge verdict.
pub fn edge_weight(verdict: Option<Verdict>) -> f64 {
    match verdict {
        Some(Verdict::LooksReal) => EDGE_LOOKS_REAL,
        Some(Verdict::Promising) => EDGE_PROMISING,
        _ => EDGE_NO_EVIDENCE,
    }
}

/// The consensus of the selected rules, each weighted by the edge its backtest showed on
/// these very bars.
///
/// A rule speaks only when it has something behind the claim: either its backtest could be
/// judged on this symbol, or it is asking to be in. A stance of `Hold` from a rule that was
/// never tested is not an opinion about the market, and a rule too short in history to have
/// traded is not refusing one — both are left out of the mean, which drops the reading's
/// confidence instead of dressing ignorance up as a vote.
pub fn consensus(
    bars: &[Bar],
    strategies: &[&dyn Strategy],
    config: &MeterConfig,
) -> MeterComponent {
    let costs = registry::RuleCosts {
        fee_bps: config.fee_bps,
        slippage_bps: config.slippage_bps,
    };
    let mut votes = Vec::new();
    let mut weighted = 0.0f64;
    let mut weight_total = 0.0f64;
    for strategy in strategies {
        let stance = strategy.signal(bars);
        let outcome = registry::backtest(*strategy, bars, 1.0, &costs);
        let answered = stance == Signal::Enter || outcome.edge.is_some();
        let weight = edge_weight(outcome.edge.as_ref().map(|edge| edge.verdict));
        if answered {
            weighted += stance.vote() * weight;
            weight_total += weight;
        }
        let reason = match outcome.edge.as_ref() {
            Some(edge) => format!(
                "{} says {stance}; the check calls it {}, so the vote counts {weight:.1}: {:.1}% return over {} trades, Sharpe {:.2}",
                strategy.name(),
                edge.verdict.as_str(),
                outcome.total_return * 100.0,
                outcome.trades,
                edge.sharpe,
            ),
            None => format!(
                "{} says {stance}; its backtest cannot be judged: {}",
                strategy.name(),
                outcome
                    .edge_unavailable
                    .as_deref()
                    .unwrap_or("no reason given"),
            ),
        };
        votes.push(Vote::cast(
            strategy.id(),
            answered.then_some(stance.vote()),
            stance.vote(),
            reason,
        ));
    }
    MeterComponent {
        name: "strategy consensus",
        score: if weight_total > 0.0 {
            weighted / weight_total
        } else {
            0.0
        },
        weight: config.consensus,
        groups: Vec::new(),
        votes,
    }
}

/// Whether the market is in a trend worth following at all.
pub fn regime(bars: &[Bar], index: usize, config: &MeterConfig) -> MeterComponent {
    let history = bars.get(..=index).unwrap_or(bars);
    let prices = closes(history);
    let trend = sma(&prices, REGIME_TREND_WINDOW);
    let movement = adx(history, ADX_PERIOD);
    let name = format!("adx({ADX_PERIOD})");
    let close = history.last().map(|bar| bar.close);
    let (score, votes) = match (
        close,
        trend.get(index).copied().flatten(),
        movement.adx.get(index).copied().flatten(),
    ) {
        (Some(close), Some(trend), Some(average)) if average > 20.0 && close > trend => (
            1.0,
            trend_votes(close, trend, average, &name, 1.0, "a rising trend"),
        ),
        (Some(close), Some(trend), Some(average)) if average > 20.0 && close < trend => (
            -1.0,
            trend_votes(close, trend, average, &name, -1.0, "a falling trend"),
        ),
        (Some(close), Some(trend), Some(average)) => (
            0.0,
            trend_votes(close, trend, average, &name, 0.0, "no trend to follow"),
        ),
        _ => (
            0.0,
            vec![
                Vote::withheld(
                    format!("sma({REGIME_TREND_WINDOW})"),
                    format!("{REGIME_TREND_WINDOW} bars of history are not there"),
                ),
                Vote::withheld(name, "directional movement needs two lengths of bars"),
            ],
        ),
    };
    MeterComponent {
        name: "regime",
        score,
        weight: config.regime,
        groups: Vec::new(),
        votes,
    }
}

/// The regime's two lines of evidence, stated as votes.
fn trend_votes(
    close: f64,
    trend: f64,
    average: f64,
    adx_name: &str,
    vote: f64,
    verdict: &str,
) -> Vec<Vote> {
    let side = if vote > 0.0 {
        "above"
    } else if vote < 0.0 {
        "below"
    } else {
        "against"
    };
    vec![
        Vote::cast(
            format!("sma({REGIME_TREND_WINDOW})"),
            Some(trend),
            if close > trend {
                1.0
            } else if close < trend {
                -1.0
            } else {
                0.0
            },
            format!("the close of {close:.2} is {side} the {REGIME_TREND_WINDOW}-bar average of {trend:.2}"),
        ),
        Vote::cast(
            adx_name.to_owned(),
            Some(average),
            vote,
            format!("ADX at {average:.1} says this is {verdict}"),
        ),
    ]
}

/// The meter's verdict.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MeterReading {
    pub symbol: String,
    /// The bar the reading was taken at.
    pub at: Option<DateTime<Utc>>,
    /// The blended −1..=1 gauge value.
    pub score: f64,
    pub label: Label,
    /// How much of the evidence the meter wanted actually reported a number, 0..=1.
    pub confidence: f64,
    pub components: Vec<MeterComponent>,
    pub disclaimer: &'static str,
}

impl MeterReading {
    /// A component by name, for the report that prints them in order.
    pub fn component(&self, name: &str) -> Option<&MeterComponent> {
        self.components.iter().find(|part| part.name == name)
    }
}

/// The gauge: the weighted blend, its parts and the reasons for each.
///
/// A component that could not answer votes neutral, which is the only honest default, and
/// the confidence figure says how much of the gauge was actually informed. The weights are
/// normalised, so a configuration that silences a component re-scales the rest rather than
/// shrinking the scale.
pub fn read(
    symbol: &str,
    bars: &[Bar],
    strategies: &[&dyn Strategy],
    config: &MeterConfig,
) -> MeterReading {
    let index = bars.len().saturating_sub(1);
    let rating = technical(bars, index);
    let technical_component = MeterComponent {
        name: "technical rating",
        score: rating.score,
        weight: config.technical,
        groups: vec![
            Group {
                name: "moving averages".to_owned(),
                score: rating.moving_averages,
            },
            Group {
                name: "oscillators".to_owned(),
                score: rating.oscillators,
            },
        ],
        votes: rating.votes,
    };
    let components = vec![
        technical_component,
        consensus(bars, strategies, config),
        regime(bars, index, config),
    ];
    let weight_total: f64 = components.iter().map(|part| part.weight).sum();
    if weight_total <= 0.0 {
        return MeterReading {
            symbol: symbol.to_owned(),
            at: bars.get(index).map(|bar| bar.timestamp),
            score: 0.0,
            label: Label::Neutral,
            confidence: 0.0,
            components,
            disclaimer: DISCLAIMER,
        };
    }
    let score = components
        .iter()
        .map(|part| part.score * part.weight)
        .sum::<f64>()
        / weight_total;
    let confidence = components
        .iter()
        .map(|part| {
            let answered = part.votes.iter().filter(|vote| vote.answered()).count();
            let share = if part.votes.is_empty() {
                0.0
            } else {
                answered as f64 / part.votes.len() as f64
            };
            share * part.weight
        })
        .sum::<f64>()
        / weight_total;
    MeterReading {
        symbol: symbol.to_owned(),
        at: bars.get(index).map(|bar| bar.timestamp),
        score,
        label: Label::of(score),
        confidence: confidence.clamp(0.0, 1.0),
        components,
        disclaimer: DISCLAIMER,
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

    /// A market that never moves.
    fn flat(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| bar(index, 100.0, 100.0, 100.0, 100.0, 10.0))
            .collect()
    }

    /// A market that climbs one unit a bar, with no bar range at all.
    fn ramp(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let price = index as f64 + 1.0;
                bar(index, price, price, price, price, 10.0)
            })
            .collect()
    }

    /// The mirror of `ramp`.
    fn decline(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let price = count as f64 - index as f64;
                bar(index, price, price, price, price, 10.0)
            })
            .collect()
    }

    /// A trend with real bars around it: higher highs *and* higher lows, so directional
    /// movement has something to measure, which a barless ramp does not.
    fn climbing(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let mid = 100.0 + 0.6 * index as f64;
                let close = if index % 2 == 0 { mid + 0.8 } else { mid - 0.8 };
                bar(index, mid, mid + 1.0, mid - 1.0, close, 10.0)
            })
            .collect()
    }

    /// `climbing` going the other way.
    fn falling(count: usize) -> Vec<Bar> {
        (0..count)
            .map(|index| {
                let mid = 300.0 - 0.6 * index as f64;
                let close = if index % 2 == 0 { mid - 0.8 } else { mid + 0.8 };
                bar(index, mid, mid + 1.0, mid - 1.0, close, 10.0)
            })
            .collect()
    }

    fn assert_close(actual: f64, expected: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= EPS,
            "{what}: expected {expected}, found {actual}"
        );
    }

    fn vote<'a>(rating: &'a TechnicalRating, name: &str) -> &'a Vote {
        rating
            .votes
            .iter()
            .find(|vote| vote.indicator == name)
            .unwrap_or_else(|| panic!("no {name} vote among the technical readings"))
    }

    /// Which indicators took a side, for the messages that need to say so.
    fn side_taken(rating: &TechnicalRating) -> Vec<(&str, f64)> {
        rating
            .votes
            .iter()
            .filter(|vote| vote.vote != 0.0)
            .map(|vote| (vote.indicator.as_str(), vote.vote))
            .collect()
    }

    /// The fifteen moving-average votes plus the eleven oscillators.
    const AVERAGES: usize = MA_WINDOWS.len() * 2 + 3;

    // -- the label bands -------------------------------------------------------

    #[test]
    fn the_label_bands_are_the_published_ones() {
        assert_eq!(Label::of(0.51), Label::StrongBuy);
        assert_eq!(Label::of(0.5), Label::Buy);
        assert_eq!(Label::of(0.11), Label::Buy);
        assert_eq!(Label::of(0.1), Label::Neutral);
        assert_eq!(Label::of(0.0), Label::Neutral);
        assert_eq!(Label::of(-0.1), Label::Neutral);
        assert_eq!(Label::of(-0.11), Label::Sell);
        assert_eq!(Label::of(-0.5), Label::Sell);
        assert_eq!(Label::of(-0.51), Label::StrongSell);
        assert_eq!(Label::StrongBuy.to_string(), "strong buy");
        assert_eq!(Label::Sell.to_string(), "sell");
        assert_eq!(Label::Neutral.to_string(), "neutral");
    }

    // -- the technical rating --------------------------------------------------

    #[test]
    fn the_rating_asks_the_published_indicators_in_the_published_order() {
        let rating = technical(&climbing(300), 299);
        assert_eq!(rating.votes.len(), AVERAGES + 11);
        let names: Vec<&str> = rating.votes.iter().map(|v| v.indicator.as_str()).collect();
        let expected = [
            "sma(10)",
            "sma(20)",
            "sma(30)",
            "sma(50)",
            "sma(100)",
            "sma(200)",
            "ema(10)",
            "ema(200)",
            "ichimoku(9,26,52,26)",
            "vwma(20)",
            "hma(9)",
            "rsi(14)",
            "stoch(14,3,3)",
            "cci(20)",
            "adx(14)",
            "ao(5,34)",
            "momentum(10)",
            "macd(12,26,9)",
            "stochrsi(14,14,3,3)",
            "williamsR(14)",
            "bullBear(13)",
            "uo(7,14,28)",
        ];
        for name in expected {
            assert!(names.contains(&name), "missing {name}");
        }
        assert_eq!(&names[..2], &["sma(10)", "sma(20)"][..]);
    }

    #[test]
    fn a_market_that_never_moves_has_no_opinion_to_offer() {
        let rating = technical(&flat(240), 239);
        assert_eq!(rating.votes.len(), AVERAGES + 11);
        assert!(
            rating.votes.iter().all(Vote::answered),
            "240 flat bars answer every indicator"
        );
        let moved: Vec<(&str, Option<f64>, f64)> = rating
            .votes
            .iter()
            .filter(|v| v.vote != 0.0)
            .map(|v| (v.indicator.as_str(), v.value, v.vote))
            .collect();
        assert!(
            moved.is_empty(),
            "a flat market should not move a single vote, but these did: {moved:?}"
        );
        assert_eq!(rating.moving_averages, 0.0);
        assert_eq!(rating.oscillators, 0.0);
        assert_eq!(rating.score, 0.0);
    }

    #[test]
    fn a_straight_climb_puts_the_averages_behind_the_price() {
        let bars = ramp(300);
        let rating = technical(&bars, 299);
        let close = bars[299].close;
        assert_eq!(close, 300.0);
        assert_close(vote(&rating, "sma(200)").value.unwrap(), 200.5, "sma(200)");
        assert_eq!(vote(&rating, "sma(200)").vote, 1.0);
        assert_eq!(vote(&rating, "ema(10)").vote, 1.0);
        assert_eq!(vote(&rating, "ichimoku(9,26,52,26)").vote, 1.0);
        assert_eq!(vote(&rating, "vwma(20)").vote, 1.0);
        assert!(vote(&rating, "hma(9)").answered());
        // Hull's construction lands exactly on the close of a straight climb, so that one
        // vote is a tie; a hair of float noise could tip it either way. The group is
        // therefore bounded rather than pinned.
        assert!(
            rating.moving_averages >= 13.0 / 15.0 - EPS,
            "averages on a climb: {}",
            rating.moving_averages
        );
        assert!(rating.moving_averages <= 1.0 + EPS);
        assert_eq!(
            rating.votes[..AVERAGES]
                .iter()
                .filter(|v| v.vote > 0.0)
                .count(),
            14,
            "twelve averages, the cloud and the volume average all trail the price"
        );
    }

    #[test]
    fn a_constant_velocity_is_not_an_acceleration() {
        // On a perfectly straight climb the rate of change never changes, so momentum and
        // the Awesome Oscillator are flat lines: TradingView's "and rising" test reads zero
        // votes here. A market only gets those votes by speeding up.
        let rating = technical(&ramp(300), 299);
        assert_eq!(vote(&rating, "momentum(10)").vote, 0.0);
        assert_eq!(vote(&rating, "ao(5,34)").vote, 0.0);
        // The climb has no bar range, but its gaps do count as directional movement, so
        // ADX reads full strength and sits flat: the "and rising" test is what denies the
        // vote here, and a zero is an answer rather than a missing one.
        let movement = vote(&rating, "adx(14)");
        assert!(movement.answered());
        assert!(
            movement.value.unwrap_or(0.0) > 20.0,
            "adx: {:?}",
            movement.value
        );
        assert_eq!(movement.vote, 0.0);
        assert!(vote(&rating, "macd(12,26,9)").answered());
        assert!(
            rating.oscillators.abs() < 0.1,
            "a steady climb should not excite the oscillators: {}",
            rating.oscillators
        );
    }

    #[test]
    fn a_market_that_accelerates_earns_the_momentum_votes() {
        // Steps of 1, 2, 3 ... units a bar: the price does not just rise, it rises faster,
        // which is what momentum, the Awesome Oscillator and the MACD line are listening for.
        let bars: Vec<Bar> = (0..300)
            .map(|index| {
                let price = index as f64 * (index as f64 + 1.0) / 2.0;
                bar(index, price, price, price, price, 10.0)
            })
            .collect();
        let rating = technical(&bars, 299);
        assert_eq!(vote(&rating, "momentum(10)").vote, 1.0);
        assert_eq!(vote(&rating, "ao(5,34)").vote, 1.0);
        assert_eq!(vote(&rating, "macd(12,26,9)").vote, 1.0);
        assert!(
            rating.oscillators > 0.15,
            "oscillators: {}, voting were {:?}",
            rating.oscillators,
            side_taken(&rating)
        );
    }

    #[test]
    fn a_straight_decline_is_the_mirror_of_a_climb() {
        let bars = decline(300);
        let rating = technical(&bars, 299);
        assert_close(vote(&rating, "sma(200)").value.unwrap(), 100.5, "sma(200)");
        assert_eq!(vote(&rating, "sma(10)").vote, -1.0);
        assert_eq!(vote(&rating, "ema(200)").vote, -1.0);
        assert_eq!(vote(&rating, "ichimoku(9,26,52,26)").vote, -1.0);
        assert_eq!(vote(&rating, "vwma(20)").vote, -1.0);
        assert!(
            rating.moving_averages <= -(13.0 / 15.0) + EPS,
            "averages on a decline: {}",
            rating.moving_averages
        );
        assert!(
            rating.votes[..AVERAGES]
                .iter()
                .filter(|v| v.vote < 0.0)
                .count()
                >= 14,
            "the averages should all sit above a falling price"
        );
    }

    #[test]
    fn a_market_that_sinks_faster_turns_the_oscillators_down() {
        let bars: Vec<Bar> = (0..300)
            .map(|index| {
                let price = 45_000.0 - index as f64 * (index as f64 + 1.0) / 2.0;
                bar(index, price, price, price, price, 10.0)
            })
            .collect();
        let rating = technical(&bars, 299);
        assert_eq!(vote(&rating, "momentum(10)").vote, -1.0);
        assert_eq!(vote(&rating, "ao(5,34)").vote, -1.0);
        assert_eq!(vote(&rating, "macd(12,26,9)").vote, -1.0);
        assert!(
            rating.oscillators < -0.15,
            "oscillators: {}, voting were {:?}",
            rating.oscillators,
            side_taken(&rating)
        );
    }

    #[test]
    fn each_group_is_the_mean_of_the_votes_that_answered() {
        for bars in [climbing(300), ramp(300), flat(240), falling(300)] {
            let rating = technical(&bars, bars.len() - 1);
            let (averages, oscillators) = rating.votes.split_at(AVERAGES);
            assert_close(
                rating.moving_averages,
                mean_of(averages),
                "moving-average group",
            );
            assert_close(rating.oscillators, mean_of(oscillators), "oscillator group");
            assert_close(
                rating.score,
                (rating.moving_averages + rating.oscillators) / 2.0,
                "technical summary",
            );
        }
    }

    #[test]
    fn an_indicator_that_cannot_answer_is_left_out_of_its_group() {
        let rating = technical(&ramp(12), 11);
        let withheld = rating.votes.iter().filter(|v| !v.answered()).count();
        assert!(
            withheld >= 11,
            "twelve bars cannot fill a 200-window average: {withheld} withheld"
        );
        assert!(rating.votes.iter().any(Vote::answered));
        // The mean divides by what answered, so a withheld indicator cannot dilute the rest.
        let (averages, _) = rating.votes.split_at(AVERAGES);
        assert_close(
            rating.moving_averages,
            mean_of(averages),
            "mean over answered votes",
        );
        assert!(
            rating.moving_averages > 0.5,
            "early climb: {}",
            rating.moving_averages
        );
        assert_eq!(mean_of(&[]), 0.0);
    }

    #[test]
    fn a_short_history_reports_nothing_rather_than_guessing() {
        let rating = technical(&flat(3), 2);
        assert_eq!(rating.votes.len(), AVERAGES + 11);
        assert!(
            rating.votes.iter().all(|v| !v.answered()),
            "three bars answer no indicator here"
        );
        assert_eq!(rating.score, 0.0);
        assert_eq!(technical(&flat(0), 0).votes.len(), 0);
        assert_eq!(technical(&flat(10), 40).votes.len(), 0);
    }

    #[test]
    fn no_vote_is_asked_to_read_a_bar_that_has_not_happened() {
        let bars = climbing(300);
        let config = MeterConfig::default();
        for index in [199usize, 240, 298] {
            assert_eq!(
                technical(&bars[..=index], index),
                technical(&bars, index),
                "technical rating at bar {index}"
            );
            assert_eq!(
                regime(&bars[..=index], index, &config),
                regime(&bars, index, &config),
                "regime at bar {index}"
            );
        }
    }

    // -- the regime question ---------------------------------------------------

    #[test]
    fn the_regime_follows_a_trend_it_can_actually_see() {
        let config = MeterConfig::default();
        let up = regime(&climbing(300), 299, &config);
        assert_eq!(up.name, "regime");
        assert_eq!(up.score, 1.0);
        assert_eq!(up.votes.len(), 2);
        assert!(up.votes.iter().all(Vote::answered));
        assert!(up.votes.iter().all(|v| v.vote == 1.0));
        assert!(
            up.votes[0].reason.contains("above"),
            "{}",
            up.votes[0].reason
        );
        assert!(
            up.votes[1].reason.contains("rising trend"),
            "{}",
            up.votes[1].reason
        );

        let down = regime(&falling(300), 299, &config);
        assert_eq!(down.score, -1.0);
        assert!(
            down.votes[0].reason.contains("below"),
            "{}",
            down.votes[0].reason
        );

        // A market with a trend filter but no trend strength is neutral, not brave.
        let still = regime(&flat(240), 239, &config);
        assert_eq!(still.score, 0.0);
        assert!(still.votes.iter().all(Vote::answered));
        assert!(still.votes.iter().all(|v| v.vote == 0.0));
        assert_eq!(still.reasons(4).len(), 0);
    }

    #[test]
    fn a_regime_with_two_hundred_bars_missing_admits_it() {
        let regime = regime(&climbing(30), 29, &MeterConfig::default());
        assert_eq!(regime.score, 0.0);
        assert_eq!(regime.votes.len(), 2);
        assert!(
            regime.votes.iter().all(|v| !v.answered()),
            "a 30-bar history cannot answer the regime question"
        );
    }

    // -- the consensus ---------------------------------------------------------

    #[test]
    fn the_edge_verdict_sets_how_loud_a_rule_is() {
        assert_eq!(edge_weight(Some(Verdict::LooksReal)), EDGE_LOOKS_REAL);
        assert_eq!(edge_weight(Some(Verdict::Promising)), EDGE_PROMISING);
        assert_eq!(edge_weight(Some(Verdict::NoEvidence)), EDGE_NO_EVIDENCE);
        assert_eq!(edge_weight(None), EDGE_NO_EVIDENCE);
    }

    #[test]
    fn an_untested_rule_is_not_allowed_to_shout() {
        let library = registry::Registry::builtin();
        let component = consensus(&flat(240), &library.strategies(), &MeterConfig::default());
        assert_eq!(component.name, "strategy consensus");
        assert_eq!(component.votes.len(), library.len());
        assert!(
            component.votes.iter().all(|v| !v.answered()),
            "a market that never moved tests no rule, so none should speak"
        );
        assert_eq!(component.score, 0.0);
        assert_eq!(component.reasons(3).len(), 0);
    }

    #[test]
    fn the_consensus_names_every_rule_it_asked() {
        let library = registry::Registry::builtin();
        let bars = climbing(300);
        let config = MeterConfig {
            fee_bps: 10.0,
            slippage_bps: 5.0,
            ..Default::default()
        };
        let component = consensus(&bars, &library.strategies(), &config);
        assert_eq!(component.weight, config.consensus);
        assert_eq!(component.votes.len(), library.len());
        for (strategy, vote) in library.strategies().iter().zip(component.votes.iter()) {
            assert_eq!(vote.indicator, strategy.id());
            assert!(
                vote.reason.contains(strategy.name()),
                "reason should say who spoke: {}",
                vote.reason
            );
            assert!(vote.reason.contains("says"), "{}", vote.reason);
            assert!(vote.vote.abs() <= 1.0);
        }
        assert!(component.score.abs() <= 1.0 + EPS);
        assert_eq!(component, consensus(&bars, &library.strategies(), &config));
        let empty = consensus(&bars, &[], &MeterConfig::default());
        assert_eq!(empty.score, 0.0);
        assert!(empty.votes.is_empty());
    }

    #[test]
    fn friction_is_charged_at_the_default_rather_than_assumed_away() {
        let config = MeterConfig::default();
        assert_eq!(config.fee_bps, DEFAULT_FEE_BPS);
        assert_eq!(config.slippage_bps, DEFAULT_SLIPPAGE_BPS);
        assert!(
            DEFAULT_FEE_BPS > 0.0 && DEFAULT_SLIPPAGE_BPS > 0.0,
            "a default that charges nothing would be the old behaviour under a new name"
        );
        // Zero stays available: a caller who wants a frictionless market has to ask for it.
        let free = MeterConfig {
            fee_bps: 0.0,
            slippage_bps: 0.0,
            ..Default::default()
        };
        assert_eq!(free.fee_bps, 0.0);
        assert_eq!(free.slippage_bps, 0.0);

        // The charge has to reach the backtest, not sit beside it as a caption. The same rules
        // over the same bars may not read identically at 25 bps a side and at none.
        let library = registry::Registry::builtin();
        let bars = climbing(300);
        let priced = consensus(&bars, &library.strategies(), &config);
        let unpriced = consensus(&bars, &library.strategies(), &free);
        assert_eq!(priced.votes.len(), unpriced.votes.len());
        let differs = priced
            .votes
            .iter()
            .zip(unpriced.votes.iter())
            .any(|(one, other)| one.reason != other.reason || one.vote != other.vote);
        assert!(
            differs,
            "the returns the consensus quotes must move with the costs it was given"
        );
    }

    // -- the blend -------------------------------------------------------------

    #[test]
    fn the_gauge_is_the_weighted_blend_of_its_three_parts() {
        let library = registry::Registry::builtin();
        let bars = climbing(300);
        let reading = read(
            "LUCINA",
            &bars,
            &library.strategies(),
            &MeterConfig::default(),
        );
        let names: Vec<&str> = reading.components.iter().map(|part| part.name).collect();
        assert_eq!(
            names,
            vec!["technical rating", "strategy consensus", "regime"]
        );
        let weight_total: f64 = reading.components.iter().map(|part| part.weight).sum();
        let expected = reading
            .components
            .iter()
            .map(|part| part.score * part.weight)
            .sum::<f64>()
            / weight_total;
        assert_close(reading.score, expected, "blend");
        assert_eq!(reading.label, Label::of(reading.score));
        assert!(
            reading.confidence > 0.5 && reading.confidence <= 1.0,
            "300 bars of trend is mostly evidence: {}",
            reading.confidence
        );
        assert!(
            reading.components[0].groups.len() == 2,
            "the technical component keeps TradingView's group split visible"
        );
        assert_eq!(reading.components[0].groups[0].name, "moving averages");
        // A trended market should not read bearish, and should not shout either.
        assert!(reading.score > 0.1, "reading: {}", reading.score);
        assert_eq!(reading.label, Label::Buy);
    }

    #[test]
    fn silencing_a_component_re_scales_the_rest() {
        let library = registry::Registry::builtin();
        let bars = climbing(300);
        let technical_only = MeterConfig {
            technical: 1.0,
            consensus: 0.0,
            regime: 0.0,
            ..Default::default()
        };
        let reading = read("LUCINA", &bars, &library.strategies(), &technical_only);
        assert_close(
            reading.score,
            technical(&bars, 299).score,
            "pure technical gauge",
        );

        let even = MeterConfig {
            technical: 1.0,
            consensus: 1.0,
            regime: 1.0,
            ..Default::default()
        };
        let reading = read("LUCINA", &bars, &library.strategies(), &even);
        let mean = reading.components.iter().map(|p| p.score).sum::<f64>() / 3.0;
        assert_close(reading.score, mean, "equal weights");
    }

    #[test]
    fn a_meter_without_weights_reads_neutral_instead_of_dividing_by_zero() {
        let library = registry::Registry::builtin();
        let mute = MeterConfig {
            technical: 0.0,
            consensus: 0.0,
            regime: 0.0,
            ..Default::default()
        };
        let reading = read("LUCINA", &climbing(300), &library.strategies(), &mute);
        assert_eq!(reading.score, 0.0);
        assert_eq!(reading.label, Label::Neutral);
        assert_eq!(reading.confidence, 0.0);
        assert_eq!(reading.components.len(), 3);
    }

    #[test]
    fn two_bars_of_history_produce_an_empty_gauge_not_a_fiction() {
        let library = registry::Registry::builtin();
        let reading = read(
            "LUCINA",
            &ramp(2),
            &library.strategies(),
            &MeterConfig::default(),
        );
        assert_eq!(reading.score, 0.0);
        assert_eq!(reading.label, Label::Neutral);
        assert_eq!(
            reading.confidence, 0.0,
            "nothing could be measured, so nothing should be believed"
        );
    }

    #[test]
    fn a_steady_climb_reads_as_a_buy() {
        let library = registry::Registry::builtin();
        let reading = read(
            "LUCINA",
            &ramp(300),
            &library.strategies(),
            &MeterConfig::default(),
        );
        assert!(
            reading.score > 0.1,
            "a three-hundred-bar climb is not a neutral market: {}",
            reading.score
        );
        assert!(matches!(reading.label, Label::Buy | Label::StrongBuy));
        // With no rules selected the gauge rests on the technical reading and the regime
        // alone, and a climb whose gaps stretch the range is a trend the regime can see.
        let bars = ramp(300);
        let config = MeterConfig::default();
        assert_eq!(regime(&bars, 299, &config).score, 1.0);
        let bare = read("LUCINA", &bars, &[], &config);
        assert_close(
            bare.score,
            technical(&bars, 299).score * WEIGHT_TECHNICAL + WEIGHT_REGIME,
            "no consensus speaks",
        );
        assert_eq!(bare.label, Label::Buy);
    }

    #[test]
    fn the_reasons_printed_are_the_votes_that_took_a_side() {
        let reading = read("LUCINA", &climbing(300), &[], &MeterConfig::default());
        let rating = reading.component("technical rating").expect("technical");
        let reasons = rating.reasons(3);
        assert_eq!(reasons.len(), 3);
        assert!(reasons.iter().all(|v| v.answered() && v.vote != 0.0));
        assert!(
            reasons.iter().all(|v| !v.reason.is_empty()),
            "every reason is a sentence"
        );
        assert!(rating.reasons(1000).len() <= rating.votes.len());
        assert!(reading.component("no such thing").is_none());
    }

    #[test]
    fn every_reading_carries_the_same_sentence() {
        assert_eq!(
            DISCLAIMER,
            "A statistical reading of past prices, not advice. It cannot see news, fees or what happens next."
        );
        let reading = read("LUCINA", &climbing(300), &[], &MeterConfig::default());
        assert_eq!(reading.disclaimer, DISCLAIMER);
    }

    #[test]
    fn the_reading_is_stamped_with_the_bar_it_measured() {
        let bars = climbing(120);
        let reading = read("LUCINA", &bars, &[], &MeterConfig::default());
        assert_eq!(reading.symbol, "LUCINA");
        assert_eq!(reading.at, Some(bars[119].timestamp));
        let nothing = read("LUCINA", &[], &[], &MeterConfig::default());
        assert_eq!(nothing.at, None);
        assert_eq!(nothing.score, 0.0);
        assert_eq!(nothing.label, Label::Neutral);
        assert_eq!(nothing.confidence, 0.0);
    }

    #[test]
    fn a_reading_serialises_for_the_cli() {
        let library = registry::Registry::builtin();
        let reading = read(
            "LUCINA",
            &climbing(300),
            &library.strategies(),
            &MeterConfig::default(),
        );
        let json = serde_json::to_value(&reading).expect("a reading is data");
        assert_eq!(json["symbol"], "LUCINA");
        assert_eq!(json["disclaimer"], DISCLAIMER);
        assert_eq!(json["label"], reading.label.as_str());
        assert_eq!(json["components"].as_array().map(Vec::len), Some(3));
        assert_eq!(
            json["components"][0]["votes"].as_array().map(Vec::len),
            Some(AVERAGES + 11)
        );
        assert_eq!(json["components"][0]["weight"], WEIGHT_TECHNICAL);
        assert_eq!(json["components"][2]["votes"][0]["vote"], 1.0);
    }

    #[test]
    fn the_meter_is_a_function_of_its_bars_and_nothing_else() {
        let library = registry::Registry::builtin();
        let config = MeterConfig::default();
        let again = read("LUCINA", &climbing(300), &library.strategies(), &config);
        let once = read("LUCINA", &climbing(300), &library.strategies(), &config);
        assert_eq!(once.score, again.score);
        assert_eq!(once.label, again.label);
        assert_eq!(once.components, again.components);
        // A mirrored market mirrors the gauge: same construction, opposite direction.
        let down = read("LUCINA", &falling(300), &[], &config);
        assert!(down.score < 0.0, "a falling market: {}", down.score);
    }
}
