//! Short-term and intraday trading strategies grounded directly in the Quant Literature
//! dossiers (`Q05`, `Q14`, `Q18`, `Q20`, `Q22`, `Q24`, `Q28`, `Q29`, `Q38`, `Q56`, `Q57`).
//!
//! Every rule here is built for short horizons (15m, 1h, 4h, and fast daily swings) on a
//! long-only spot venue such as Bitvavo where retail round-trip friction is material
//! (~34 bps Maker, ~60 bps Taker). Rather than trading noise, each rule embeds the exact
//! literature break-even or no-trade-band hurdle from its source dossier, uses strictly
//! causal prefix arithmetic, and sizes exposure via [`Strategy::target_fractions`].

use std::collections::VecDeque;

use crate::backtest::{periods_per_year_of, CALENDAR_DAYS_PER_YEAR};
use lucina_trading_core::Bar;

use crate::indicators::{atr, closes, ema, highs, lows, typical_prices, volumes, ATR_PERIOD};
use crate::quant::helpers::{
    log_returns, mean, rolling_mean, rolling_ols_slopes, rolling_std, rolling_sum, variance,
    Intent, Position,
};
use crate::registry::{Signal, Strategy};

/// Reference Bitvavo retail taker round-trip cost (25 bps fee + 5 bps slippage per side).
const BITVAVO_TAKER_RT_COST: f64 = 0.0060;
/// Minimum volatility floor used to avoid dividing by zero in vol-targeted sizing.
const VOL_RATIO_FLOOR: f64 = 1e-4;
/// The finest cadence a cadence-scaled rule will assume: five-minute bars.
const MAX_BARS_PER_DAY: f64 = 288.0;

/// Strictly causal rolling VWAP over `window` bars. Falls back to the simple average of
/// typical price when the window has zero volume so degenerate series stay finite.
fn rolling_vwap(bars: &[Bar], window: usize) -> Vec<Option<f64>> {
    let tp = typical_prices(bars);
    let vols = volumes(bars);
    let pv: Vec<f64> = tp.iter().zip(vols.iter()).map(|(p, v)| p * v).collect();
    let sum_pv = rolling_sum(&pv, window);
    let sum_v = rolling_sum(&vols, window);
    let fallback = rolling_mean(&tp, window);
    (0..bars.len())
        .map(|i| match (sum_pv[i], sum_v[i], fallback[i]) {
            (Some(num), Some(den), _) if den > 0.0 && num.is_finite() && den.is_finite() => {
                Some(num / den)
            }
            (_, _, fb) => fb.filter(|v| v.is_finite()),
        })
        .collect()
}

/// Strictly causal previous-`window` highest high (strictly before bar `i`: `i-window..i`).
fn prev_high(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|i| {
            if window == 0 || i < window {
                None
            } else {
                values[i - window..i]
                    .iter()
                    .copied()
                    .reduce(f64::max)
                    .filter(|v| v.is_finite())
            }
        })
        .collect()
}

/// Strictly causal previous-`window` lowest low (strictly before bar `i`: `i-window..i`).
fn prev_low(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|i| {
            if window == 0 || i < window {
                None
            } else {
                values[i - window..i]
                    .iter()
                    .copied()
                    .reduce(f64::min)
                    .filter(|v| v.is_finite())
            }
        })
        .collect()
}

/// How many bars this feed prints in one day, read back off the bar timestamps.
///
/// [`periods_per_year_of`] only ever consults timestamps, never a price or a volume, so
/// rewriting the later bars of a series cannot move the answer for the earlier ones. That is
/// what makes a cadence-scaled window causal: the day-length the rule converts to bars is a
/// property of the clock, not of the market. Clamped into `[1, 288]` so a corrupt feed
/// (one-second bars, repeated stamps, a two-bar history) cannot inflate a window past the
/// series that has to hold it.
/// Initial prefix sampled to measure feed cadence. Strictly bounded by the smallest
/// macro warm-up floor (`20`), so no bar past this prefix can ever alter `bars_per_day`
/// or any earlier signal — even if later bars contain timestamp gaps or are truncated.
const CADENCE_PREFIX_BARS: usize = 20;

fn bars_per_day(bars: &[Bar]) -> f64 {
    let prefix = &bars[..bars.len().min(CADENCE_PREFIX_BARS)];
    let ppy = periods_per_year_of(prefix);
    if !ppy.is_finite() || ppy <= 0.0 {
        return 1.0;
    }
    (ppy / CALENDAR_DAYS_PER_YEAR).clamp(1.0, MAX_BARS_PER_DAY)
}

/// A rule's day-length window expressed in bars at the feed's own cadence, never below
/// `floor` bars and never below one.
fn scaled_window(days: f64, bpd: f64, floor: usize) -> usize {
    (days * bpd).round().max(floor as f64).max(1.0) as usize
}

/// Which end of the rolling window [`prev_extreme_fast`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Extreme {
    Max,
    Min,
}

/// The window extreme of the `window` bars strictly before bar `i` (`i - window .. i`), in a
/// single pass with a monotonic deque instead of the `O(n * window)` rescan.
///
/// Withholds its answer until the window is filled, exactly like [`prev_high`] and
/// [`prev_low`]. A non-finite bar anywhere in the window also withholds it: the naive fold
/// lets a NaN drop out of `f64::max` and lets an infinity win it, and neither is a reading
/// anyone should trade on. Such a bar is therefore kept in the deque until it ages out, so
/// the count of poisoned bars stays exact without a second pass.
fn prev_extreme_fast(values: &[f64], window: usize, kind: Extreme) -> Vec<Option<f64>> {
    let n = values.len();
    let mut out = vec![None; n];
    if window == 0 || n <= window {
        return out;
    }
    let dominates = |fresh: f64, held: f64| match kind {
        Extreme::Max => fresh >= held,
        Extreme::Min => fresh <= held,
    };
    // The indices still worth remembering, oldest first, their values monotone toward the
    // back: a bar is dropped only once a newer one has already beaten it.
    let mut keep: VecDeque<usize> = VecDeque::with_capacity(window + 1);
    let mut poisoned = 0usize;
    for i in 0..n {
        let floor = i.saturating_sub(window);
        while keep.front().is_some_and(|&oldest| oldest < floor) {
            let index = keep.pop_front().expect("the front was just checked");
            if !values[index].is_finite() {
                poisoned -= 1;
            }
        }
        if i >= window && poisoned == 0 {
            out[i] = keep.front().copied().map(|index| values[index]);
        }
        while let Some(&newest) = keep.back() {
            if !values[newest].is_finite() || !dominates(values[i], values[newest]) {
                break;
            }
            keep.pop_back();
        }
        if !values[i].is_finite() {
            poisoned += 1;
        }
        keep.push_back(i);
    }
    out
}

/// [`prev_high`] in one pass: the highest of the `window` bars strictly before bar `i`.
fn prev_high_fast(values: &[f64], window: usize) -> Vec<Option<f64>> {
    prev_extreme_fast(values, window, Extreme::Max)
}

/// [`prev_low`] in one pass: the lowest of the `window` bars strictly before bar `i`.
fn prev_low_fast(values: &[f64], window: usize) -> Vec<Option<f64>> {
    prev_extreme_fast(values, window, Extreme::Min)
}

/// Causal inverse-volatility position size in `[min_frac, max_frac]`.
fn vol_fraction(atr_val: f64, close: f64, target_vol: f64, min_frac: f64, max_frac: f64) -> f64 {
    if !atr_val.is_finite() || !close.is_finite() || close <= 0.0 || atr_val <= 0.0 {
        return 0.0;
    }
    let ratio = (atr_val / close).max(VOL_RATIO_FLOOR);
    let raw = target_vol / ratio;
    if raw.is_finite() {
        raw.clamp(min_frac, max_frac)
    } else {
        0.0
    }
}

/// Causal lag-1 autocorrelation and Lo-MacKinlay / Hasbrouck variance ratio
/// `VR(n) = Var(n-bar log return) / (n * Var(1-bar log return))` over a trailing window.
/// Grounded in Q28 (Hasbrouck, Empirical Market Microstructure, §06).
fn hasbrouck_vr_and_rho1(
    rets: &[f64],
    end: usize,
    window: usize,
    horizon: usize,
) -> Option<(f64, f64)> {
    // Index 0 has no predecessor return (log_returns[0] == 0.0), so require end >= window.
    if horizon < 2 || window <= horizon || end < window || end >= rets.len() {
        return None;
    }
    let r = &rets[end + 1 - window..=end];
    if !r.iter().all(|v| v.is_finite()) {
        return None;
    }
    let var1 = variance(r);
    if !var1.is_finite() || var1 <= 1e-12 {
        return None;
    }
    let mu = mean(r);
    let mut cov = 0.0f64;
    for pair in r.windows(2) {
        cov += (pair[1] - mu) * (pair[0] - mu);
    }
    let rho1 = (cov / (r.len() - 1) as f64) / var1;

    // Overlapping horizon-bar returns inside the trailing window.
    let mut agg = Vec::with_capacity(r.len() - horizon + 1);
    for w in r.windows(horizon) {
        agg.push(w.iter().copied().sum::<f64>());
    }
    let var_n = variance(&agg);
    let vr = var_n / (horizon as f64 * var1);
    if vr.is_finite() && rho1.is_finite() {
        Some((vr, rho1))
    } else {
        None
    }
}

/// Log closes with non-positive entries mapped safely to zero.
fn log_closes(prices: &[f64]) -> Vec<f64> {
    prices
        .iter()
        .map(|&p| {
            if p > 0.0 && p.is_finite() {
                p.ln()
            } else {
                0.0
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Hasbrouck Variance-Ratio Regime Switch (Q28 §06 + Q05 §02-03)
// ---------------------------------------------------------------------------

const VR_WINDOW: usize = 24;
const VR_HORIZON: usize = 4;
const VR_MOMENTUM_MIN: f64 = 1.15;
const VR_REVERSION_MAX: f64 = 0.85;
const VR_RHO_THRESHOLD: f64 = 0.05;
const VR_Z_WINDOW: usize = 20;
const VR_Z_ENTRY: f64 = -1.85;
const VR_Z_EXIT: f64 = -0.15;
const VR_TREND_WINDOW: usize = 48;
const VR_MIN_GROSS_EDGE: f64 = 2.5 * BITVAVO_TAKER_RT_COST; // 1.50%
const VR_MAX_HOLD_MOM: usize = 16;
const VR_MAX_HOLD_REV: usize = 8;

/// Hasbrouck variance-ratio short-term regime switcher (`Q28` §06, `Q05` §02–03):
/// measures trailing `VR(4)` and lag-1 autocorrelation `rho_1` to separate continuation
/// (`VR > 1.15`) from microstructure reversal (`VR < 0.85`), trading only when expected
/// gross convergence clears Bitvavo's round-trip break-even hurdle.
#[derive(Debug, Clone, Copy, Default)]
pub struct HasbrouckVrRegime;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VrMode {
    Momentum,
    Reversion,
}

impl HasbrouckVrRegime {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let prices = closes(bars);
        let logs = log_closes(&prices);
        let rets = log_returns(&prices);
        let ema24 = ema(&prices, VR_WINDOW);
        let ema48 = ema(&prices, VR_TREND_WINDOW);
        let mu20 = rolling_mean(&logs, VR_Z_WINDOW);
        let sd20 = rolling_std(&logs, VR_Z_WINDOW);
        let atr14 = atr(bars, ATR_PERIOD);

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut pos: Option<(Position, VrMode)> = None;
        let mut pending: Option<(Intent, Option<VrMode>)> = None;

        for (i, bar) in bars.iter().enumerate() {
            match pending.take() {
                Some((Intent::Enter, Some(mode))) if pos.is_none() => {
                    pos = Some((Position::new(bar.open, i, bar.close, bar.high), mode));
                }
                Some((Intent::Exit, _)) => {
                    pos = None;
                }
                _ => {}
            }
            if let Some((ref mut p, _)) = pos {
                p.mark(bar.close, bar.high);
            }

            let Some((vr, rho1)) = hasbrouck_vr_and_rho1(&rets, i, VR_WINDOW, VR_HORIZON) else {
                out[i] = Signal::Hold;
                continue;
            };
            let (Some(e24), Some(e48), Some(m20), Some(s20), Some(a14)) =
                (ema24[i], ema48[i], mu20[i], sd20[i], atr14[i])
            else {
                out[i] = Signal::Hold;
                continue;
            };

            let close = bar.close;
            let z = if s20 > 1e-12 {
                (logs[i] - m20) / s20
            } else {
                0.0
            };
            let r4 = if i >= VR_HORIZON
                && close > 0.0
                && close.is_finite()
                && prices[i - VR_HORIZON] > 0.0
            {
                (close / prices[i - VR_HORIZON]).ln()
            } else {
                0.0
            };
            let sigma1 = s20;
            let atr_ratio = if close > 0.0 { a14 / close } else { 0.0 };
            let size = vol_fraction(a14, close, 0.015, 0.15, 1.0);

            if let Some((p, mode)) = pos {
                let held = p.held(i);
                let stop_hit = close < p.peak_high - 1.8 * a14;
                let exit = match mode {
                    VrMode::Momentum => {
                        stop_hit || r4 < 0.0 || close < e24 || held >= VR_MAX_HOLD_MOM
                    }
                    VrMode::Reversion => {
                        z >= VR_Z_EXIT || close < p.price - 1.8 * a14 || held >= VR_MAX_HOLD_REV
                    }
                };
                if exit {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    pending = Some((Intent::Exit, None));
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = size;
                }
            } else {
                // Q28 §06 continuation regime: VR(4) > 1.15 and rho_1 > 0.05
                let mom_enter = vr > VR_MOMENTUM_MIN
                    && rho1 > VR_RHO_THRESHOLD
                    && r4 > 1.0 * (a14 / close.max(1e-12))
                    && close > e24
                    && close > e48
                    && atr_ratio >= 0.006;

                // Q28 §06 + Q05 §03 reversion regime: VR(4) < 0.85, rho_1 < -0.05,
                // and expected gross convergence |z| * sigma clears Bitvavo RT cost.
                let rev_enter = vr < VR_REVERSION_MAX
                    && rho1 < -VR_RHO_THRESHOLD
                    && z <= VR_Z_ENTRY
                    && z.abs() * sigma1 >= VR_MIN_GROSS_EDGE
                    && close > 0.94 * e48
                    && atr_ratio >= 0.006;

                if mom_enter {
                    out[i] = Signal::Enter;
                    fracs[i] = size;
                    pending = Some((Intent::Enter, Some(VrMode::Momentum)));
                } else if rev_enter {
                    out[i] = Signal::Enter;
                    fracs[i] = size.min(0.60);
                    pending = Some((Intent::Enter, Some(VrMode::Reversion)));
                } else {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                }
            }
        }
        (out, fracs)
    }
}

impl Strategy for HasbrouckVrRegime {
    fn id(&self) -> &'static str {
        "hasbrouck-vr-regime"
    }

    fn name(&self) -> &'static str {
        "Hasbrouck VR(4) short-term regime"
    }

    fn description(&self) -> &'static str {
        "switch between short-horizon continuation and fee-gated reversion using Hasbrouck variance ratio VR(4) and lag-1 autocorrelation"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "Q28 §06 + Q05 §02-03",
            "vr_window": VR_WINDOW,
            "vr_horizon": VR_HORIZON,
            "vr_momentum_min": VR_MOMENTUM_MIN,
            "vr_reversion_max": VR_REVERSION_MAX,
            "z_entry": VR_Z_ENTRY,
            "min_gross_edge": VR_MIN_GROSS_EDGE,
            "max_hold_mom": VR_MAX_HOLD_MOM,
            "max_hold_rev": VR_MAX_HOLD_REV,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 2. Cartea-Bouchaud Order-Flow Impulse with Inventory Stop (Q14 §03-04 + Q22 §03-04)
// ---------------------------------------------------------------------------

const CARTEA_VWAP_WINDOW: usize = 24;
const CARTEA_VOL_WINDOW: usize = 20;
const CARTEA_OFI_WINDOW: usize = 3;
const CARTEA_OFI_ENTRY: f64 = 0.35;
const CARTEA_ATR_HURDLE: f64 = 0.007;
const CARTEA_MAX_HOLD: usize = 16;

/// Signed bar order-flow proxy: close-location value in `[-1, 1]` weighted by bar volume.
fn signed_flow_series(bars: &[Bar]) -> Vec<f64> {
    bars.iter()
        .map(|b| {
            let range = b.high - b.low;
            let clv = if range > 1e-12 && range.is_finite() {
                ((2.0 * b.close - b.high - b.low) / range).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let v = if b.volume.is_finite() && b.volume > 0.0 {
                b.volume
            } else {
                0.0
            };
            clv * v
        })
        .collect()
}

/// Cartea-Jaimungal-Penalva & Bouchaud short-term order-flow impulse (`Q14` §03–04,
/// `Q22` §03–04): enters on sustained positive 3-bar signed flow above rolling 24-bar VWAP
/// when short-term volatility clears Bitvavo fees, and tightens its reservation stop as
/// holding duration increases (inventory variance penalty `v(dt) = sigma^2 * dt`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CarteaOfiImpulse;

impl CarteaOfiImpulse {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let prices = closes(bars);
        let vols = volumes(bars);
        let vwap24 = rolling_vwap(bars, CARTEA_VWAP_WINDOW);
        let adv20 = rolling_mean(&vols, CARTEA_VOL_WINDOW);
        let flow = signed_flow_series(bars);
        let ofi3 = rolling_sum(&flow, CARTEA_OFI_WINDOW);
        let ema12 = ema(&prices, 12);
        let atr14 = atr(bars, ATR_PERIOD);

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut pos: Option<Position> = None;
        let mut pending: Option<Intent> = None;

        for (i, bar) in bars.iter().enumerate() {
            match pending.take() {
                Some(Intent::Enter) if pos.is_none() => {
                    pos = Some(Position::new(bar.open, i, bar.close, bar.high));
                }
                Some(Intent::Exit) => pos = None,
                _ => {}
            }
            if let Some(ref mut p) = pos {
                p.mark(bar.close, bar.high);
            }

            let (Some(vw), Some(adv), Some(o3), Some(e12), Some(a14)) =
                (vwap24[i], adv20[i], ofi3[i], ema12[i], atr14[i])
            else {
                out[i] = Signal::Hold;
                continue;
            };

            let close = bar.close;
            let norm_ofi = if adv > 1e-12 {
                o3 / (adv * CARTEA_OFI_WINDOW as f64)
            } else {
                0.0
            };
            let atr_ratio = if close > 0.0 { a14 / close } else { 0.0 };
            let conviction = norm_ofi.clamp(0.0, 1.0);
            let base_size = vol_fraction(a14, close, 0.016, 0.15, 1.0);
            let size = (base_size * (0.5 + 0.5 * conviction)).clamp(0.15, 1.0);

            if let Some(p) = pos {
                let held = p.held(i);
                // Q14/Q29 inventory penalty: tighten trailing stop as holding duration rises.
                let stop_mult = (2.0 - 0.05 * held as f64).max(1.1);
                let stop_hit = close < p.peak_high - stop_mult * a14;
                let flow_reversed = norm_ofi < -0.10;
                let vwap_lost = close < vw - 0.5 * a14;
                if stop_hit || flow_reversed || vwap_lost || held >= CARTEA_MAX_HOLD {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    pending = Some(Intent::Exit);
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = base_size;
                }
            } else {
                let enter = norm_ofi >= CARTEA_OFI_ENTRY
                    && close > vw
                    && close > e12
                    && close > bar.open
                    && atr_ratio >= CARTEA_ATR_HURDLE;
                if enter {
                    out[i] = Signal::Enter;
                    fracs[i] = size;
                    pending = Some(Intent::Enter);
                } else {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                }
            }
        }
        (out, fracs)
    }
}

impl Strategy for CarteaOfiImpulse {
    fn id(&self) -> &'static str {
        "cartea-ofi-impulse"
    }

    fn name(&self) -> &'static str {
        "Cartea-Bouchaud short-term OFI impulse"
    }

    fn description(&self) -> &'static str {
        "ride sustained 3-bar signed order-flow imbalance above rolling VWAP with a duration-tightening inventory stop"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "Q14 §03-04 + Q22 §03-04",
            "vwap_window": CARTEA_VWAP_WINDOW,
            "vol_window": CARTEA_VOL_WINDOW,
            "ofi_window": CARTEA_OFI_WINDOW,
            "ofi_entry": CARTEA_OFI_ENTRY,
            "atr_hurdle": CARTEA_ATR_HURDLE,
            "max_hold": CARTEA_MAX_HOLD,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 3. Chan Short-Horizon Half-Life Mean Reversion with Break-Even Gate (Q05 §02-03)
// ---------------------------------------------------------------------------

const CHAN_ST_REG_WINDOW: usize = 30;
const CHAN_ST_Z_WINDOW: usize = 20;
const CHAN_ST_HL_MIN: f64 = 2.0;
const CHAN_ST_HL_MAX: f64 = 12.0;
const CHAN_ST_Z_ENTRY: f64 = -1.80;
const CHAN_ST_Z_EXIT: f64 = 0.0;
const CHAN_ST_MIN_GROSS_EDGE: f64 = 2.5 * BITVAVO_TAKER_RT_COST; // 1.50%
const CHAN_ST_MAX_HOLD: usize = 16;

/// Fast short-term Chan Ornstein-Uhlenbeck half-life reversion (`Q05` §02–03):
/// fits `d(ln P_t) = alpha + lambda * ln P_{t-1}` on a 30-bar trailing window and trades
/// only when half-life `ln(2)/|lambda|` is fast (`2..=12` bars) AND expected convergence
/// `|z_t| * sigma_20` clears 2.5x Bitvavo's round-trip cost.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChanShortHalflife;

impl ChanShortHalflife {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let prices = closes(bars);
        let logs = log_closes(&prices);
        let mut changes = Vec::with_capacity(n.saturating_sub(1));
        let mut levels = Vec::with_capacity(n.saturating_sub(1));
        for pair in logs.windows(2) {
            changes.push(pair[1] - pair[0]);
            levels.push(pair[0]);
        }
        let slopes = rolling_ols_slopes(&changes, &levels, CHAN_ST_REG_WINDOW);
        let mu_log = rolling_mean(&logs, CHAN_ST_Z_WINDOW);
        let sd_log = rolling_std(&logs, CHAN_ST_Z_WINDOW);
        let atr14 = atr(bars, ATR_PERIOD);

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut pos: Option<(Position, usize)> = None;
        let mut pending: Option<(Intent, usize)> = None;

        for (i, bar) in bars.iter().enumerate() {
            match pending.take() {
                Some((Intent::Enter, horizon)) if pos.is_none() => {
                    pos = Some((Position::new(bar.open, i, bar.close, bar.high), horizon));
                }
                Some((Intent::Exit, _)) => pos = None,
                _ => {}
            }
            if let Some((ref mut p, _)) = pos {
                p.mark(bar.close, bar.high);
            }

            if i == 0 {
                out[i] = Signal::Hold;
                continue;
            }
            let (Some(slope), Some(mu), Some(sd), Some(a14)) =
                (slopes[i - 1], mu_log[i], sd_log[i], atr14[i])
            else {
                out[i] = Signal::Hold;
                continue;
            };

            let half_life = if slope < -1e-4 {
                let hl = -std::f64::consts::LN_2 / slope;
                if hl.is_finite() {
                    Some(hl)
                } else {
                    None
                }
            } else {
                None
            };
            let z = if sd > 1e-12 { (logs[i] - mu) / sd } else { 0.0 };
            let ret1 = logs[i] - logs[i - 1];
            let size = vol_fraction(a14, bar.close, 0.012, 0.15, 0.70);

            if let Some((p, max_bars)) = pos {
                let held = p.held(i);
                let regime_broken = half_life.is_none_or(|hl| hl > 24.0);
                let stop_hit = bar.close < p.price - 2.0 * a14;
                if z >= CHAN_ST_Z_EXIT || regime_broken || stop_hit || held >= max_bars {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    pending = Some((Intent::Exit, 0));
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = size;
                }
            } else {
                let fast_hl =
                    half_life.filter(|&hl| (CHAN_ST_HL_MIN..=CHAN_ST_HL_MAX).contains(&hl));
                let range = bar.high - bar.low;
                let has_absorption = range > 1e-12 && (bar.close - bar.low) / range >= 0.40;
                let not_freefall = ret1 > -3.5 * sd || has_absorption;
                let clears_cost = z.abs() * sd >= CHAN_ST_MIN_GROSS_EDGE;

                if let Some(hl) = fast_hl {
                    if z <= CHAN_ST_Z_ENTRY && clears_cost && not_freefall {
                        let hold_cap = ((2.0 * hl).ceil() as usize).clamp(4, CHAN_ST_MAX_HOLD);
                        out[i] = Signal::Enter;
                        fracs[i] = size;
                        pending = Some((Intent::Enter, hold_cap));
                        continue;
                    }
                }
                out[i] = Signal::Exit;
                fracs[i] = 0.0;
            }
        }
        (out, fracs)
    }
}

impl Strategy for ChanShortHalflife {
    fn id(&self) -> &'static str {
        "chan-short-halflife"
    }

    fn name(&self) -> &'static str {
        "Chan short-term half-life MR"
    }

    fn description(&self) -> &'static str {
        "trade fast 2-to-12 bar OU mean reversion only when gross convergence clears 2.5x Bitvavo round-trip cost"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "Q05 §02-03",
            "regression_window": CHAN_ST_REG_WINDOW,
            "z_window": CHAN_ST_Z_WINDOW,
            "half_life_min": CHAN_ST_HL_MIN,
            "half_life_max": CHAN_ST_HL_MAX,
            "z_entry": CHAN_ST_Z_ENTRY,
            "min_gross_edge": CHAN_ST_MIN_GROSS_EDGE,
            "max_hold": CHAN_ST_MAX_HOLD,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 4. Carver Short-Term No-Trade Band Momentum (Q18 §03-04 + Q38 §04)
// ---------------------------------------------------------------------------

const CARVER_ST_HORIZON: f64 = 8.0;
const CARVER_ST_RISK_AVERSION: f64 = 2.0;
const CARVER_ST_FORECAST_ENTRY: f64 = 6.0;
const CARVER_ST_FORECAST_EXIT: f64 = -2.0;
const CARVER_ST_VOL_WINDOW: usize = 20;

/// Carver short-term forecast with exact cost-derived no-trade band (`Q18` §03–04,
/// `Q38` §04): combines fast 4/16 and 8/32 vol-standardized EWMA crossovers and suppresses
/// fee-burning churn unless weight change exceeds `2 * c / (A * sigma_H^2)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CarverNoTradeBand;

impl CarverNoTradeBand {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let prices = closes(bars);
        let rets = log_returns(&prices);
        let ema4 = ema(&prices, 4);
        let ema8 = ema(&prices, 8);
        let ema16 = ema(&prices, 16);
        let ema32 = ema(&prices, 32);
        let atr14 = atr(bars, ATR_PERIOD);

        let ret_sd = rolling_std(&rets, CARVER_ST_VOL_WINDOW);

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut pos: Option<Position> = None;
        let mut pending: Option<Intent> = None;

        for (i, bar) in bars.iter().enumerate() {
            match pending.take() {
                Some(Intent::Enter) if pos.is_none() => {
                    pos = Some(Position::new(bar.open, i, bar.close, bar.high));
                }
                Some(Intent::Exit) => pos = None,
                _ => {}
            }
            if let Some(ref mut p) = pos {
                p.mark(bar.close, bar.high);
            }

            if i < 32 {
                out[i] = Signal::Hold;
                continue;
            }
            let (Some(e4), Some(e8), Some(e16), Some(e32), Some(sd1), Some(a14)) =
                (ema4[i], ema8[i], ema16[i], ema32[i], ret_sd[i], atr14[i])
            else {
                out[i] = Signal::Hold;
                continue;
            };

            let close = bar.close;
            let price_vol = (sd1 * close).max(close * VOL_RATIO_FLOOR);
            let f_fast = ((e4 - e16) / price_vol * 4.5).clamp(-20.0, 20.0);
            let f_med = ((e8 - e32) / price_vol * 3.5).clamp(-20.0, 20.0);
            let forecast = (0.5 * f_fast + 0.5 * f_med).clamp(-20.0, 20.0);

            // Q18 §04 exact no-trade band: |dw| > 2*c / (A * sigma_H^2), sigma_H^2 = H * sd1^2.
            let sigma_h_sq = CARVER_ST_HORIZON * sd1 * sd1;
            let sigma_h = sigma_h_sq.sqrt();
            let band = if sigma_h_sq > 1e-10 {
                (2.0 * BITVAVO_TAKER_RT_COST / (CARVER_ST_RISK_AVERSION * sigma_h_sq)).min(1.5)
            } else {
                1.5
            };

            let raw_w = if forecast > 0.0 {
                (forecast / 10.0) * vol_fraction(a14, close, 0.015, 0.15, 1.0)
            } else {
                0.0
            }
            .clamp(0.0, 1.0);

            if let Some(p) = pos {
                let stop_hit = close < p.peak_high - 2.0 * a14;
                if forecast <= CARVER_ST_FORECAST_EXIT || stop_hit {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    pending = Some(Intent::Exit);
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = raw_w.clamp(0.15, 1.0);
                }
            } else {
                let enter = forecast >= CARVER_ST_FORECAST_ENTRY
                    && raw_w > band.min(0.85)
                    && sigma_h >= 2.5 * BITVAVO_TAKER_RT_COST
                    && close > e32;
                if enter {
                    out[i] = Signal::Enter;
                    fracs[i] = raw_w.clamp(0.15, 1.0);
                    pending = Some(Intent::Enter);
                } else {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                }
            }
        }
        (out, fracs)
    }
}

impl Strategy for CarverNoTradeBand {
    fn id(&self) -> &'static str {
        "carver-notrade-band"
    }

    fn name(&self) -> &'static str {
        "Carver short-term no-trade band"
    }

    fn description(&self) -> &'static str {
        "fast 4/16 + 8/32 EWMA momentum gated by Carver's exact cost-vs-noise no-trade band 2c/(A*sigma_H^2)"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "Q18 §03-04 + Q38 §04",
            "fast_pair": [4, 16],
            "med_pair": [8, 32],
            "horizon_bars": CARVER_ST_HORIZON,
            "risk_aversion": CARVER_ST_RISK_AVERSION,
            "rt_cost": BITVAVO_TAKER_RT_COST,
            "forecast_entry": CARVER_ST_FORECAST_ENTRY,
            "forecast_exit": CARVER_ST_FORECAST_EXIT,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 5. O'Hara / Harris Dealer-Inventory Sweep Reversal (Q29 §03-04 + Q20 §04)
// ---------------------------------------------------------------------------

const OHARA_SWEEP_LOOKBACK: usize = 16;
const OHARA_STRETCH_ATR: f64 = 2.0;
const OHARA_WICK_MIN: f64 = 0.55;
const OHARA_VOL_MULT: f64 = 1.60;
const OHARA_ATR_HURDLE: f64 = 0.008;
const OHARA_MAX_HOLD: usize = 10;

/// O'Hara / Ho-Stoll dealer-inventory sweep reversal (`Q29` §03–04, `Q20` §04):
/// buys temporary inventory-skew discounts (`r(q) = m - a*v*q`) after a climax volume
/// flush sweeps below the 16-bar low and closes with strong rejection absorption, capping
/// counter-trend exposure at 50% and exiting fast at `EMA(15)` or 10 bars.
#[derive(Debug, Clone, Copy, Default)]
pub struct OharaInventorySweep;

impl OharaInventorySweep {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let prices = closes(bars);
        let lo = lows(bars);
        let vols = volumes(bars);
        let pl16 = prev_low(&lo, OHARA_SWEEP_LOOKBACK);
        let ema15 = ema(&prices, 15);
        let ema20 = ema(&prices, 20);
        let adv20 = rolling_mean(&vols, 20);
        let atr14 = atr(bars, ATR_PERIOD);

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut pos: Option<(Position, f64, f64)> = None;
        let mut pending: Option<(Intent, f64, f64)> = None;

        for (i, bar) in bars.iter().enumerate() {
            match pending.take() {
                Some((Intent::Enter, sweep_lo, entry_a)) if pos.is_none() => {
                    pos = Some((
                        Position::new(bar.open, i, bar.close, bar.high),
                        sweep_lo,
                        entry_a,
                    ));
                }
                Some((Intent::Exit, _, _)) => pos = None,
                _ => {}
            }
            if let Some((ref mut p, _, _)) = pos {
                p.mark(bar.close, bar.high);
            }

            let (Some(low16), Some(e15), Some(e20), Some(adv), Some(a14)) =
                (pl16[i], ema15[i], ema20[i], adv20[i], atr14[i])
            else {
                out[i] = Signal::Hold;
                continue;
            };

            let close = bar.close;
            let atr_ratio = if close > 0.0 { a14 / close } else { 0.0 };
            let size = vol_fraction(a14, close, 0.010, 0.10, 0.50);

            if let Some((p, sweep_lo, entry_a)) = pos {
                let held = p.held(i);
                let hard_stop = close < sweep_lo - 0.5 * entry_a;
                let target_hit = close >= e15 || close >= p.price + 2.0 * entry_a;
                if hard_stop || target_hit || held >= OHARA_MAX_HOLD {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    pending = Some((Intent::Exit, 0.0, 0.0));
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = size;
                }
            } else {
                let range = bar.high - bar.low;
                let wick_ratio = if range > 1e-12 {
                    (close - bar.low) / range
                } else {
                    0.0
                };
                let stretch = if a14 > 1e-12 {
                    (e20 - bar.low) / a14
                } else {
                    0.0
                };
                let vol_climax = adv <= 1e-12 || bar.volume >= OHARA_VOL_MULT * adv;
                let enter = bar.low < low16
                    && stretch >= OHARA_STRETCH_ATR
                    && wick_ratio >= OHARA_WICK_MIN
                    && close > bar.open
                    && vol_climax
                    && atr_ratio >= OHARA_ATR_HURDLE;

                if enter {
                    out[i] = Signal::Enter;
                    fracs[i] = size;
                    pending = Some((Intent::Enter, bar.low, a14));
                } else {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                }
            }
        }
        (out, fracs)
    }
}

impl Strategy for OharaInventorySweep {
    fn id(&self) -> &'static str {
        "ohara-inventory-sweep"
    }

    fn name(&self) -> &'static str {
        "O'Hara dealer-inventory sweep"
    }

    fn description(&self) -> &'static str {
        "fade climax liquidity sweeps below the 16-bar low once rejection absorption confirms dealer inventory skew"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "Q29 §03-04 + Q20 §04",
            "sweep_lookback": OHARA_SWEEP_LOOKBACK,
            "stretch_atr": OHARA_STRETCH_ATR,
            "wick_min": OHARA_WICK_MIN,
            "vol_mult": OHARA_VOL_MULT,
            "atr_hurdle": OHARA_ATR_HURDLE,
            "max_hold": OHARA_MAX_HOLD,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 6. Aziz-Kissell VWAP Breakout with 2R Break-Even Gate (Q57 §04-07 + Q24 §05 + Q56 §04)
// ---------------------------------------------------------------------------

const AZIZ_VWAP_WINDOW: usize = 24;
const AZIZ_BREAKOUT_WINDOW: usize = 12;
const AZIZ_VOL_MULT: f64 = 1.25;
const AZIZ_MIN_REWARD_PCT: f64 = 3.0 * BITVAVO_TAKER_RT_COST; // 1.80% = 3x Bitvavo RT cost
const AZIZ_REWARD_R: f64 = 2.5;
const AZIZ_MAX_HOLD: usize = 20;

/// Aziz-Kissell short-term VWAP range breakout (`Q57` §04–07, `Q24` §05, `Q56` §04):
/// buys 12-bar breakouts above rolling 24-bar institutional VWAP with 8/21 EMA alignment
/// and volume confirmation, only when the planned `2R` reward clears 3x Bitvavo round-trip
/// cost, managed by a fixed `1R` stop, `2.5R` profit target, and ATR trail.
#[derive(Debug, Clone, Copy, Default)]
pub struct AzizVwapBreakout;

impl AzizVwapBreakout {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let prices = closes(bars);
        let hi = highs(bars);
        let vols = volumes(bars);
        let vwap24 = rolling_vwap(bars, AZIZ_VWAP_WINDOW);
        let ph12 = prev_high(&hi, AZIZ_BREAKOUT_WINDOW);
        let ema8 = ema(&prices, 8);
        let ema21 = ema(&prices, 21);
        let adv20 = rolling_mean(&vols, 20);
        let atr14 = atr(bars, ATR_PERIOD);

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut pos: Option<(Position, f64)> = None;
        let mut pending: Option<(Intent, f64)> = None;

        for (i, bar) in bars.iter().enumerate() {
            match pending.take() {
                Some((Intent::Enter, r_unit)) if pos.is_none() => {
                    pos = Some((Position::new(bar.open, i, bar.close, bar.high), r_unit));
                }
                Some((Intent::Exit, _)) => pos = None,
                _ => {}
            }
            if let Some((ref mut p, _)) = pos {
                p.mark(bar.close, bar.high);
            }

            let (Some(vw), Some(high12), Some(e8), Some(e21), Some(adv), Some(a14)) =
                (vwap24[i], ph12[i], ema8[i], ema21[i], adv20[i], atr14[i])
            else {
                out[i] = Signal::Hold;
                continue;
            };

            let close = bar.close;
            let risk_unit = (1.5 * a14).max((close - vw).max(0.0));
            let risk_frac = if close > 0.0 {
                (risk_unit / close).max(VOL_RATIO_FLOOR)
            } else {
                1.0
            };
            let size = (0.015 / risk_frac).clamp(0.15, 1.0);

            if let Some((p, r_unit)) = pos {
                let held = p.held(i);
                let stop_price = if p.peak_high >= p.price + r_unit {
                    p.price.max(p.peak_high - 1.6 * a14)
                } else {
                    p.price - r_unit
                };
                let target_hit = close >= p.price + AZIZ_REWARD_R * r_unit;
                let stop_hit = close <= stop_price;
                let vwap_lost = close < vw - 0.5 * a14;
                if target_hit || stop_hit || vwap_lost || held >= AZIZ_MAX_HOLD {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    pending = Some((Intent::Exit, 0.0));
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = size;
                }
            } else {
                let vol_ok = adv <= 1e-12 || bar.volume >= AZIZ_VOL_MULT * adv;
                let clears_cost = close > 0.0 && (2.0 * risk_unit / close) >= AZIZ_MIN_REWARD_PCT;
                let enter = close > vw
                    && close > high12
                    && e8 > e21
                    && close > bar.open
                    && vol_ok
                    && clears_cost;
                if enter {
                    out[i] = Signal::Enter;
                    fracs[i] = size;
                    pending = Some((Intent::Enter, risk_unit));
                } else {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                }
            }
        }
        (out, fracs)
    }
}

impl Strategy for AzizVwapBreakout {
    fn id(&self) -> &'static str {
        "aziz-vwap-breakout"
    }

    fn name(&self) -> &'static str {
        "Aziz-Kissell VWAP breakout"
    }

    fn description(&self) -> &'static str {
        "buy 12-bar breakouts above rolling 24-bar VWAP only when the 2R reward clears 3x Bitvavo round-trip cost"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "Q57 §04-07 + Q24 §05 + Q56 §04",
            "vwap_window": AZIZ_VWAP_WINDOW,
            "breakout_window": AZIZ_BREAKOUT_WINDOW,
            "vol_mult": AZIZ_VOL_MULT,
            "min_reward_pct": AZIZ_MIN_REWARD_PCT,
            "reward_r": AZIZ_REWARD_R,
            "max_hold": AZIZ_MAX_HOLD,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 7. Cadence-Adaptive Multi-Day Convex Breakout
// ---------------------------------------------------------------------------

/// Days of range the close must clear to count as a breakout.
const CONVEX_BREAK_DAYS: f64 = 5.0;
/// Days of low that confirms a trend failure alongside the macro average (0.7 x 5 days).
const CONVEX_EXIT_LOW_DAYS: f64 = 3.5;
/// Days the regime average is taken over: the line the whole rule trades on one side of.
const CONVEX_MACRO_DAYS: f64 = 30.0;
/// Days the fast average is taken over (0.35 x 30 days): its lead over the macro line is the
/// confirmation that the move has just started rather than already finished.
const CONVEX_FAST_DAYS: f64 = 10.5;
/// Days of range the stop and the size are measured in.
const CONVEX_ATR_DAYS: f64 = 7.0;
/// Chandelier multiple: how far below the best close since the entry the trail sits.
const CONVEX_TRAIL_MULT: f64 = 3.0;
/// Days of forced standing-aside after a stop, so one chop cannot be paid for twice.
const CONVEX_COOLDOWN_DAYS: f64 = 1.0;
/// A day must at least this volatile, or the breakout cannot pay the round trip.
const CONVEX_MIN_DAILY_ATR_PCT: f64 = 2.5 * BITVAVO_TAKER_RT_COST; // 1.50%
/// The daily volatility the position is sized to carry.
const CONVEX_TARGET_DAILY_VOL: f64 = 0.035;
/// Never deploy less than this share of the capital once the rule is in.
const CONVEX_MIN_FRAC: f64 = 0.20;
/// Never deploy more than the whole book.
const CONVEX_MAX_FRAC: f64 = 1.0;

/// The convex breakout, scaled to whatever bar size the feed actually prints (`Q57` §04–07,
/// `Q18` §03, `Q24` §05): buys a close through the five-day high only while both averages
/// point up and the day is wide enough that the move can pay Bitvavo's round trip, then rides
/// it on a three-ATR Chandelier trail with no time limit and no profit cap — the payoff of a
/// convex position is the tail, and capping it is what makes the rest of the ticket lose.
///
/// Every window is a day length converted to bars by [`bars_per_day`], so the identical rule
/// trades a daily archive and a 15-minute one the same way. The two channel extremes run
/// through the deque rather than rescanning, which is what keeps a 250k-bar feed milliseconds
/// rather than minutes.
#[derive(Debug, Clone, Copy, Default)]
pub struct IntradayConvexBreakout;

impl IntradayConvexBreakout {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let bpd = bars_per_day(bars);
        let w_break = scaled_window(CONVEX_BREAK_DAYS, bpd, 4);
        let w_exit_low = scaled_window(CONVEX_EXIT_LOW_DAYS, bpd, 4);
        let w_macro = scaled_window(CONVEX_MACRO_DAYS, bpd, 20);
        let w_fast = scaled_window(CONVEX_FAST_DAYS, bpd, 6);
        let w_atr = scaled_window(CONVEX_ATR_DAYS, bpd, 14);
        let w_cool = scaled_window(CONVEX_COOLDOWN_DAYS, bpd, 1);

        let prices = closes(bars);
        let e_macro = ema(&prices, w_macro);
        let e_fast = ema(&prices, w_fast);
        let a_bar = atr(bars, w_atr);
        let hi_prev = prev_high_fast(&highs(bars), w_break);
        let lo_prev = prev_low_fast(&lows(bars), w_exit_low);
        let sqrt_bpd = bpd.sqrt();

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut in_pos = false;
        let mut peak_close = 0.0f64;
        let mut last_exit: Option<usize> = None;
        let mut last_frac = 0.0f64;

        for (i, bar) in bars.iter().enumerate() {
            let (Some(macro_line), Some(fast_line), Some(range), Some(top), Some(bottom)) =
                (e_macro[i], e_fast[i], a_bar[i], hi_prev[i], lo_prev[i])
            else {
                if in_pos {
                    out[i] = Signal::Hold;
                    fracs[i] = last_frac;
                } else {
                    out[i] = Signal::Exit;
                }
                continue;
            };
            let close = bar.close;
            let usable = close.is_finite()
                && close > 0.0
                && macro_line.is_finite()
                && fast_line.is_finite()
                && range.is_finite()
                && top.is_finite()
                && bottom.is_finite();
            let daily_atr = range * sqrt_bpd;
            if !usable || !daily_atr.is_finite() {
                if in_pos {
                    out[i] = Signal::Hold;
                    fracs[i] = last_frac;
                } else {
                    out[i] = Signal::Exit;
                }
                continue;
            }
            let size = vol_fraction(
                daily_atr,
                close,
                CONVEX_TARGET_DAILY_VOL,
                CONVEX_MIN_FRAC,
                CONVEX_MAX_FRAC,
            );

            if in_pos {
                peak_close = peak_close.max(close);
                let trail = peak_close - CONVEX_TRAIL_MULT * daily_atr;
                if close < trail || (close < macro_line && close < bottom) {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    last_frac = 0.0;
                    in_pos = false;
                    last_exit = Some(i);
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = size;
                    last_frac = size;
                }
                continue;
            }

            let warmed = i >= w_macro.max(w_break);
            let cooled = last_exit.is_none_or(|at| i - at >= w_cool);
            let clears_cost = daily_atr / close >= CONVEX_MIN_DAILY_ATR_PCT;
            let breaks_out = close > top
                && close > macro_line
                && fast_line > macro_line
                && close > bar.open;
            if warmed && cooled && clears_cost && breaks_out {
                out[i] = Signal::Enter;
                fracs[i] = size;
                last_frac = size;
                in_pos = true;
                peak_close = close;
            } else {
                out[i] = Signal::Exit;
            }
        }
        (out, fracs)
    }
}

impl Strategy for IntradayConvexBreakout {
    fn id(&self) -> &'static str {
        "intraday-convex-breakout"
    }

    fn name(&self) -> &'static str {
        "Intraday convex breakout"
    }

    fn description(&self) -> &'static str {
        "cadence-scaled multi-day breakout with macro EMA filter, Bitvavo cost hurdle, cooldown and asymmetric Chandelier trailing stop"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "cadence": "bars per day read from the bar timestamps, clamped to 1..=288",
            "break_days": CONVEX_BREAK_DAYS,
            "exit_low_days": CONVEX_EXIT_LOW_DAYS,
            "macro_days": CONVEX_MACRO_DAYS,
            "fast_days": CONVEX_FAST_DAYS,
            "atr_days": CONVEX_ATR_DAYS,
            "cooldown_days": CONVEX_COOLDOWN_DAYS,
            "trail_atr_multiple": CONVEX_TRAIL_MULT,
            "rt_cost": BITVAVO_TAKER_RT_COST,
            "min_daily_atr_pct": CONVEX_MIN_DAILY_ATR_PCT,
            "target_daily_vol": CONVEX_TARGET_DAILY_VOL,
            "min_fraction": CONVEX_MIN_FRAC,
            "max_fraction": CONVEX_MAX_FRAC,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

// ---------------------------------------------------------------------------
// 8. Cadence-Adaptive Volatility Expansion Breakout
// ---------------------------------------------------------------------------

/// Days the fast average is taken over: the line that has to lead for a leg to be a leg.
const VOLEXP_FAST_DAYS: f64 = 6.0;
/// Days the slow average is taken over, whose own slope is the second confirmation.
const VOLEXP_SLOW_DAYS: f64 = 30.0;
/// Days the regime average is taken over: the line a breakout is bought above.
const VOLEXP_MACRO_DAYS: f64 = 45.0;
/// Days of the short range measure: what the market is trading right now.
const VOLEXP_ATR_SHORT_DAYS: f64 = 2.0;
/// Days of the long range measure: what the market has been settling at.
const VOLEXP_ATR_LONG_DAYS: f64 = 7.0;
/// How much louder the short range must be than the long one to call it an expansion.
const VOLEXP_EXPANSION_RATIO: f64 = 1.05;
/// Trailing ATR multiple, wider than the breakout rule's because expansion legs run longer.
const VOLEXP_TRAIL_MULT: f64 = 3.2;
/// Days of forced standing-aside after a stop.
const VOLEXP_COOLDOWN_DAYS: f64 = 1.5;
/// A day must at least this volatile, or the expansion cannot pay the round trip.
const VOLEXP_MIN_DAILY_ATR_PCT: f64 = 2.5 * BITVAVO_TAKER_RT_COST; // 1.50%
/// The daily volatility the position is sized to carry.
const VOLEXP_TARGET_DAILY_VOL: f64 = 0.035;
/// Never deploy less than this share of the capital once the rule is in.
const VOLEXP_MIN_FRAC: f64 = 0.20;
/// Never deploy more than the whole book.
const VOLEXP_MAX_FRAC: f64 = 1.0;

/// Compression into expansion (`Q28` §06, `Q18` §03, `Q24` §05): volatility that has been
/// quiet and suddenly is not is the cheapest trend signal there is, because a range that
/// widens while price breaks out is new information rather than a restatement of the last
/// one. Buys only while the fast average leads the slow one, the slow one is still rising,
/// the close is above both the fast average and the macro line, and the short range has grown
/// past the long one — and stands aside entirely while the day is too narrow to clear
/// Bitvavo's round trip.
///
/// Windows are day lengths converted by [`bars_per_day`], and the slope filter lags the slow
/// average by exactly one bar's worth of days, so the same rule reads a daily archive and a
/// fifteen-minute one as the same market.
#[derive(Debug, Clone, Copy, Default)]
pub struct IntradayVolExpansion;

impl IntradayVolExpansion {
    fn replay(&self, bars: &[Bar]) -> (Vec<Signal>, Vec<f64>) {
        let n = bars.len();
        let bpd = bars_per_day(bars);
        let w_fast = scaled_window(VOLEXP_FAST_DAYS, bpd, 4);
        let w_slow = scaled_window(VOLEXP_SLOW_DAYS, bpd, 20);
        let w_macro = scaled_window(VOLEXP_MACRO_DAYS, bpd, 40);
        let w_atr_short = scaled_window(VOLEXP_ATR_SHORT_DAYS, bpd, 6);
        let w_atr_long = scaled_window(VOLEXP_ATR_LONG_DAYS, bpd, 14);
        let w_cool = scaled_window(VOLEXP_COOLDOWN_DAYS, bpd, 2);
        let slope_lag = bpd.round().max(1.0) as usize;

        let prices = closes(bars);
        let e_fast = ema(&prices, w_fast);
        let e_slow = ema(&prices, w_slow);
        let e_macro = ema(&prices, w_macro);
        let a_short = atr(bars, w_atr_short);
        let a_long = atr(bars, w_atr_long);
        let sqrt_bpd = bpd.sqrt();

        let mut out = vec![Signal::Hold; n];
        let mut fracs = vec![0.0f64; n];
        let mut in_pos = false;
        let mut peak_close = 0.0f64;
        let mut last_exit: Option<usize> = None;
        let mut last_frac = 0.0f64;

        for (i, bar) in bars.iter().enumerate() {
            let prior_slow = i
                .checked_sub(slope_lag)
                .and_then(|then| e_slow[then].filter(|value| value.is_finite()));
            let (Some(fast_line), Some(slow_line), Some(macro_line), Some(sharp), Some(settled)) =
                (e_fast[i], e_slow[i], e_macro[i], a_short[i], a_long[i])
            else {
                if in_pos {
                    out[i] = Signal::Hold;
                    fracs[i] = last_frac;
                } else {
                    out[i] = Signal::Exit;
                }
                continue;
            };
            let close = bar.close;
            let usable = close.is_finite()
                && close > 0.0
                && fast_line.is_finite()
                && slow_line.is_finite()
                && macro_line.is_finite()
                && sharp.is_finite()
                && settled.is_finite();
            let daily_atr = settled * sqrt_bpd;
            let Some(slow_before) = prior_slow.filter(|_| usable && daily_atr.is_finite()) else {
                if in_pos {
                    out[i] = Signal::Hold;
                    fracs[i] = last_frac;
                } else {
                    out[i] = Signal::Exit;
                }
                continue;
            };
            let size = vol_fraction(
                daily_atr,
                close,
                VOLEXP_TARGET_DAILY_VOL,
                VOLEXP_MIN_FRAC,
                VOLEXP_MAX_FRAC,
            );

            if in_pos {
                peak_close = peak_close.max(close);
                let trail = peak_close - VOLEXP_TRAIL_MULT * daily_atr;
                if close < trail || (fast_line < slow_line && close < macro_line) {
                    out[i] = Signal::Exit;
                    fracs[i] = 0.0;
                    last_frac = 0.0;
                    in_pos = false;
                    last_exit = Some(i);
                } else {
                    out[i] = Signal::Hold;
                    fracs[i] = size;
                    last_frac = size;
                }
                continue;
            }

            let warmed = i >= w_macro.max(slope_lag);
            let cooled = last_exit.is_none_or(|at| i - at >= w_cool);
            let clears_cost = daily_atr / close >= VOLEXP_MIN_DAILY_ATR_PCT;
            let expands = sharp > VOLEXP_EXPANSION_RATIO * settled;
            let trending = fast_line > slow_line
                && slow_line > slow_before
                && close > macro_line
                && close > fast_line
                && close > bar.open;
            if warmed && cooled && clears_cost && expands && trending {
                out[i] = Signal::Enter;
                fracs[i] = size;
                last_frac = size;
                in_pos = true;
                peak_close = close;
            } else {
                out[i] = Signal::Exit;
            }
        }
        (out, fracs)
    }
}

impl Strategy for IntradayVolExpansion {
    fn id(&self) -> &'static str {
        "intraday-vol-expansion"
    }

    fn name(&self) -> &'static str {
        "Intraday volatility expansion"
    }

    fn description(&self) -> &'static str {
        "cadence-scaled volatility compression-to-expansion trend breakout with dual EMA slope filter, Bitvavo cost hurdle, cooldown and trailing ATR stop"
    }

    fn params(&self) -> serde_json::Value {
        serde_json::json!({
            "cadence": "bars per day read from the bar timestamps, clamped to 1..=288",
            "fast_days": VOLEXP_FAST_DAYS,
            "slow_days": VOLEXP_SLOW_DAYS,
            "macro_days": VOLEXP_MACRO_DAYS,
            "atr_short_days": VOLEXP_ATR_SHORT_DAYS,
            "atr_long_days": VOLEXP_ATR_LONG_DAYS,
            "expansion_ratio": VOLEXP_EXPANSION_RATIO,
            "cooldown_days": VOLEXP_COOLDOWN_DAYS,
            "trail_atr_multiple": VOLEXP_TRAIL_MULT,
            "rt_cost": BITVAVO_TAKER_RT_COST,
            "min_daily_atr_pct": VOLEXP_MIN_DAILY_ATR_PCT,
            "target_daily_vol": VOLEXP_TARGET_DAILY_VOL,
            "min_fraction": VOLEXP_MIN_FRAC,
            "max_fraction": VOLEXP_MAX_FRAC,
        })
    }

    fn signals(&self, bars: &[Bar]) -> Vec<Signal> {
        self.replay(bars).0
    }

    fn target_fractions(&self, bars: &[Bar]) -> Option<Vec<f64>> {
        Some(self.replay(bars).1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Duration, TimeZone, Utc};

    fn mk_bar(hour: i64, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Bar {
        Bar {
            symbol: "BTCEUR_1H".to_string(),
            timestamp: Utc.with_ymd_and_hms(2026, 11, 1, 0, 0, 0).unwrap() + Duration::hours(hour),
            open,
            high,
            low,
            close,
            volume,
            currency: Some("EUR".to_string()),
        }
    }

    fn mixed_intraday_series() -> Vec<Bar> {
        let mut bars = Vec::with_capacity(220);
        let mut p = 50_000.0f64;
        for i in 0..220i64 {
            let (open, high, low, close, vol) = match i {
                0..=54 => {
                    let delta = ((i as f64) * 0.45).sin() * 450.0;
                    let o = p;
                    let c = (o + delta).max(40_000.0);
                    let h = o.max(c) + 320.0;
                    let l = o.min(c) - 320.0;
                    (o, h, l, c, 100.0 + (i % 7) as f64 * 12.0)
                }
                55..=94 => {
                    let o = p;
                    let c = o * 1.011;
                    let h = c * 1.003;
                    let l = o * 0.996;
                    (o, h, l, c, 240.0 + (i % 5) as f64 * 35.0)
                }
                95..=139 => {
                    let swing = if i % 4 < 2 { -0.022 } else { 0.020 };
                    let o = p;
                    let c = o * (1.0 + swing);
                    let h = o.max(c) * 1.006;
                    let l = o.min(c) * 0.994;
                    (o, h, l, c, 150.0)
                }
                140..=144 => {
                    let o = p;
                    let c = o * 0.988;
                    (o, o * 1.003, c * 0.994, c, 140.0)
                }
                145 => {
                    let o = p;
                    let l = o * 0.920;
                    let c = o * 1.006;
                    let h = c * 1.004;
                    (o, h, l, c, 450.0)
                }
                _ => {
                    let step = if i < 180 { 1.009 } else { 0.996 };
                    let o = p;
                    let c = o * step;
                    (o, o.max(c) * 1.004, o.min(c) * 0.995, c, 190.0)
                }
            };
            bars.push(mk_bar(i, open, high, low, close, vol));
            p = close;
        }
        bars
    }

    fn all_short_term() -> Vec<Box<dyn Strategy>> {
        vec![
            Box::new(HasbrouckVrRegime),
            Box::new(CarteaOfiImpulse),
            Box::new(ChanShortHalflife),
            Box::new(CarverNoTradeBand),
            Box::new(OharaInventorySweep),
            Box::new(AzizVwapBreakout),
        ]
    }

    #[test]
    fn all_six_short_term_strategies_are_strictly_causal() {
        let bars = mixed_intraday_series();
        for strategy in all_short_term() {
            let full_sig = strategy.signals(&bars);
            let full_frac = strategy
                .target_fractions(&bars)
                .expect("short-term rule provides causal fractions");
            assert_eq!(full_sig.len(), bars.len(), "{}", strategy.id());
            assert_eq!(full_frac.len(), bars.len(), "{}", strategy.id());

            for end in [1, 15, 35, 65, 110, 146, 180, bars.len()] {
                let prefix = &bars[..end];
                let pre_sig = strategy.signals(prefix);
                let pre_frac = strategy.target_fractions(prefix).unwrap();
                assert_eq!(
                    pre_sig,
                    &full_sig[..end],
                    "{} leaked future data into signals at prefix {end}",
                    strategy.id()
                );
                for (j, (&a, &b)) in pre_frac.iter().zip(full_frac[..end].iter()).enumerate() {
                    assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                    assert!(
                        (a - b).abs() < 1e-12,
                        "{} leaked future data into fraction at bar {j} (prefix {end}): {a} vs {b}",
                        strategy.id()
                    );
                }
            }
        }
    }

    #[test]
    fn all_six_short_term_strategies_fire_entries_on_appropriate_regimes() {
        let bars = mixed_intraday_series();
        for strategy in all_short_term() {
            let sigs = strategy.signals(&bars);
            assert!(
                sigs.contains(&Signal::Enter),
                "{} never fired Signal::Enter on the mixed intraday fixture",
                strategy.id()
            );
            assert!(
                sigs.contains(&Signal::Exit),
                "{} never fired Signal::Exit on the mixed intraday fixture",
                strategy.id()
            );
        }
    }

    #[test]
    fn all_six_short_term_strategies_handle_degenerate_inputs() {
        let empty: Vec<Bar> = vec![];
        let flat: Vec<Bar> = (0..80)
            .map(|i| mk_bar(i, 100.0, 100.0, 100.0, 100.0, 0.0))
            .collect();
        for strategy in all_short_term() {
            assert!(strategy.signals(&empty).is_empty());
            assert!(strategy.target_fractions(&empty).unwrap().is_empty());

            let flat_sigs = strategy.signals(&flat);
            let flat_fracs = strategy.target_fractions(&flat).unwrap();
            assert_eq!(flat_sigs.len(), flat.len());
            assert!(
                !flat_sigs.contains(&Signal::Enter),
                "{} entered on a completely flat zero-vol series",
                strategy.id()
            );
            assert!(flat_fracs.iter().all(|f| f.is_finite() && *f == 0.0));
        }
    }

    // -- the cadence-scaled rules -------------------------------------------

    /// Bars exactly `step_secs` apart from 2025-01-01, prices flat: only their clock matters.
    fn spaced(step_secs: i64, count: usize) -> Vec<Bar> {
        let start = Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap();
        (0..count)
            .map(|i| Bar {
                symbol: "BTCEUR".to_string(),
                timestamp: start + Duration::seconds(i as i64 * step_secs),
                open: 100.0,
                high: 100.0,
                low: 100.0,
                close: 100.0,
                volume: 10.0,
                currency: Some("EUR".to_string()),
            })
            .collect()
    }

    /// A market printed at `step_secs` per bar that surges on a three-bar cycle and then
    /// collapses on a two-bar one. The cycle is three bars long because the day-scaled
    /// warm-ups of both rules land on multiples of three, and every leg is wide enough that
    /// Bitvavo's hurdle is cleared at any cadence the probe can report.
    fn surge_then_crash(step_secs: i64, surge: usize, crash: usize) -> Vec<Bar> {
        const UP: [f64; 3] = [0.020, 0.015, -0.010];
        const DOWN: [f64; 2] = [-0.200, 0.050];
        let start = Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap();
        let mut bars = Vec::with_capacity(surge + crash);
        let mut price = 100.0f64;
        for i in 0..surge + crash {
            let drift = if i < surge {
                UP[i % 3]
            } else {
                DOWN[(i - surge) % 2]
            };
            let open = price;
            let close = open * (1.0 + drift);
            bars.push(Bar {
                symbol: "BTCEUR".to_string(),
                timestamp: start + Duration::seconds(i as i64 * step_secs),
                open,
                high: open.max(close) * 1.004,
                low: open.min(close) * 0.996,
                close,
                volume: 500.0,
                currency: Some("EUR".to_string()),
            });
            price = close;
        }
        bars
    }

    /// A market that only ever falls, printed at `step_secs` per bar.
    fn bear_market(step_secs: i64, count: usize) -> Vec<Bar> {
        let start = Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap();
        let mut bars = Vec::with_capacity(count);
        let mut price = 100.0f64;
        for i in 0..count {
            let open = price;
            let close = open * 0.988;
            bars.push(Bar {
                symbol: "BTCEUR".to_string(),
                timestamp: start + Duration::seconds(i as i64 * step_secs),
                open,
                high: open * 1.004,
                low: close * 0.996,
                close,
                volume: 400.0,
                currency: Some("EUR".to_string()),
            });
            price = close;
        }
        bars
    }

    #[test]
    fn the_cadence_probe_reads_the_clock_and_clamps_a_broken_one() {
        assert_eq!(bars_per_day(&spaced(86_400, 40)), 1.0);
        assert_eq!(bars_per_day(&spaced(14_400, 40)), 6.0);
        assert_eq!(bars_per_day(&spaced(3_600, 40)), 24.0);
        assert_eq!(bars_per_day(&spaced(900, 40)), 96.0);
        assert_eq!(bars_per_day(&spaced(300, 40)), MAX_BARS_PER_DAY);
        assert_eq!(bars_per_day(&spaced(1, 40)), MAX_BARS_PER_DAY);
        // Repeated stamps leave no positive spacing to take a median of, and a feed with
        // fewer than two bars has none at all: both fall back to one bar per day.
        assert_eq!(bars_per_day(&spaced(0, 40)), 1.0);
        assert_eq!(bars_per_day(&spaced(3_600, 1)), 1.0);
        assert_eq!(bars_per_day(&[]), 1.0);
    }

    #[test]
    fn the_scaled_window_converts_days_without_losing_the_floor() {
        assert_eq!(scaled_window(5.0, 1.0, 4), 5);
        assert_eq!(scaled_window(5.0, 6.0, 4), 30);
        assert_eq!(scaled_window(0.5, 1.0, 4), 4);
        assert_eq!(scaled_window(1.0, 96.0, 4), 96);
        assert_eq!(scaled_window(0.0, 0.0, 0), 1);
    }

    #[test]
    fn the_monotonic_deque_reproduces_the_naive_scan() {
        // A deterministic pseudo-random walk: extremes move around and never sit level, so the
        // deque is tested against the scan it has to reproduce exactly.
        let mut raw = 0x5eed_1234_5678_usize;
        let values: Vec<f64> = (0..240)
            .map(|_| {
                raw = raw
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (raw >> 40) as f64 / (1u64 << 24) as f64 * 200.0 - 100.0
            })
            .collect();
        assert!(values.iter().all(|value| value.is_finite()));
        for window in 1..=9 {
            assert_eq!(
                prev_high_fast(&values, window),
                prev_high(&values, window),
                "the deque disagreed with the naive scan on highs at window {window}"
            );
            assert_eq!(
                prev_low_fast(&values, window),
                prev_low(&values, window),
                "the deque disagreed with the naive scan on lows at window {window}"
            );
        }
        // A level bar that only ties the extreme it holds may still evict it: the window's
        // answer is the same number either way, and the older copy is the one that ages out.
        let tied = [3.0, 1.0, 3.0, 2.0, 3.0, 0.0, 3.0];
        assert_eq!(prev_high_fast(&tied, 3), prev_high(&tied, 3));
        assert_eq!(prev_high_fast(&tied, 2), prev_high(&tied, 2));
        assert_eq!(prev_low_fast(&tied, 3), prev_low(&tied, 3));
        // A window that cannot fill is withheld, exactly as the naive scan withholds it.
        let short = [1.0, 2.0, 3.0];
        assert_eq!(prev_high_fast(&short, 3), prev_high(&short, 3));
        assert!(prev_high_fast(&short, 3).iter().all(Option::is_none));
        assert!(prev_high_fast(&short, 0).iter().all(Option::is_none));
        assert!(prev_low_fast(&short, 0).iter().all(Option::is_none));
        assert!(prev_high_fast(&[], 4).is_empty());
    }

    #[test]
    fn a_poisoned_window_is_withheld_rather_than_traded_on() {
        // The channel is strictly backlooking, so bar 2 reads bars 0 and 1 and sees the clean
        // high; from bar 3 on the NaN sits inside the window and the answer is withheld until
        // the series ends.
        let values = [1.0, 2.0, f64::NAN, 4.0, 5.0];
        assert_eq!(prev_high_fast(&values, 2), vec![None, None, Some(2.0), None, None]);
        assert_eq!(prev_low_fast(&values, 2), vec![None, None, Some(1.0), None, None]);
        // The naive fold drops the NaN and reports the neighbour that survived it, and would
        // hand an infinity straight to the entry test.
        assert_eq!(prev_high(&values, 2)[3], Some(2.0));
        let spiked = [1.0, f64::INFINITY, 3.0, 4.0];
        assert!(prev_high_fast(&spiked, 2).iter().all(Option::is_none));
        assert!(prev_low_fast(&spiked, 2).iter().all(Option::is_none));
    }

    #[test]
    fn the_convex_breakout_warms_up_in_days_not_bars() {
        for (step_secs, bpd) in [(86_400_i64, 1.0f64), (14_400, 6.0), (3_600, 24.0)] {
            let warm = scaled_window(CONVEX_MACRO_DAYS, bpd, 20);
            let bars = surge_then_crash(step_secs, warm + 40 * bpd as usize, 6 * bpd as usize);
            assert_eq!(bars_per_day(&bars), bpd);
            let signals = IntradayConvexBreakout.signals(&bars);
            assert_eq!(
                signals.iter().position(|signal| *signal == Signal::Enter),
                Some(warm),
                "{bpd} bars per day: the breakout waited for {warm} bars, not {warm} days"
            );
        }
    }

    #[test]
    fn the_vol_expansion_breakout_warms_up_in_days_not_bars() {
        for (step_secs, bpd) in [(86_400_i64, 1.0f64), (14_400, 6.0), (3_600, 24.0)] {
            let warm = scaled_window(VOLEXP_MACRO_DAYS, bpd, 40);
            let bars = surge_then_crash(step_secs, warm + 40 * bpd as usize, 6 * bpd as usize);
            assert_eq!(bars_per_day(&bars), bpd);
            let signals = IntradayVolExpansion.signals(&bars);
            let fired = signals
                .iter()
                .position(|signal| *signal == Signal::Enter)
                .unwrap_or_else(|| panic!("{bpd} bars per day never saw an expansion"));
            assert!(
                fired >= warm,
                "{bpd} bars per day: the expansion entered at bar {fired}, before its {warm}-bar \
                 regime average had formed"
            );
            let days_into_the_feed = fired as f64 / bpd;
            assert!(
                days_into_the_feed <= VOLEXP_MACRO_DAYS + 3.0,
                "{bpd} bars per day: the expansion took {days_into_the_feed} days to wake up"
            );
        }
    }

    #[test]
    fn the_convex_breakout_rides_the_surge_and_exits_only_on_the_reversal() {
        let surge = 90;
        let bars = surge_then_crash(86_400, surge, 12);
        let signals = IntradayConvexBreakout.signals(&bars);
        let entered = signals
            .iter()
            .position(|signal| *signal == Signal::Enter)
            .expect("a five-day high in an uptrend is a breakout");
        let after = &signals[entered + 1..];
        let offset = after
            .iter()
            .position(|signal| *signal == Signal::Exit)
            .expect("the reversal has to close the position");
        let exit = entered + 1 + offset;

        assert_eq!(exit, surge, "the position was flattened too early");
        assert!(
            signals[entered + 1..exit].iter().all(|signal| *signal == Signal::Hold),
            "the ride was interrupted: {signals:?}"
        );

        let fractions = IntradayConvexBreakout
            .target_fractions(&bars)
            .expect("the rule sizes its own entries");
        assert!(fractions[entered] >= CONVEX_MIN_FRAC && fractions[entered] <= CONVEX_MAX_FRAC);
        assert!(fractions[entered + 1] >= CONVEX_MIN_FRAC);
        assert_eq!(fractions[exit], 0.0);
        assert_eq!(fractions[exit + 1], 0.0);
    }

    #[test]
    fn the_vol_expansion_breakout_rides_the_surge_and_exits_only_on_the_reversal() {
        let surge = 90;
        let bars = surge_then_crash(86_400, surge, 12);
        let signals = IntradayVolExpansion.signals(&bars);
        let entered = signals
            .iter()
            .position(|signal| *signal == Signal::Enter)
            .expect("an expanding range in an uptrend is a signal");
        let after = &signals[entered + 1..];
        let offset = after
            .iter()
            .position(|signal| *signal == Signal::Exit)
            .expect("the reversal has to close the position");
        let exit = entered + 1 + offset;

        assert_eq!(exit, surge, "the position was flattened before the collapse");
        assert!(
            signals[entered + 1..exit].iter().all(|signal| *signal == Signal::Hold),
            "the ride was interrupted: {signals:?}"
        );
        let fractions = IntradayVolExpansion
            .target_fractions(&bars)
            .expect("the rule sizes its own entries");
        assert!(
            fractions[entered] >= VOLEXP_MIN_FRAC && fractions[entered] <= VOLEXP_MAX_FRAC,
            "{}",
            fractions[entered]
        );
        assert_eq!(fractions[exit], 0.0);
    }

    #[test]
    fn the_cadence_rules_never_reach_past_the_last_bar_they_were_given() {
        let strategies = vec![
            Box::new(IntradayConvexBreakout) as Box<dyn Strategy>,
            Box::new(IntradayVolExpansion),
        ];
        for strategy in &strategies {
            let bars = surge_then_crash(86_400, 120, 12);
            let whole_signals = strategy.signals(&bars);
            let whole_fractions = strategy
                .target_fractions(&bars)
                .expect("a cadence rule sizes its own entries");
            assert_eq!(whole_signals.len(), bars.len());
            assert_eq!(whole_fractions.len(), bars.len());

            for end in 1..bars.len() {
                let prefix_signals = strategy.signals(&bars[..end]);
                let prefix_fractions = strategy.target_fractions(&bars[..end]).unwrap();
                assert_eq!(
                    prefix_signals,
                    whole_signals[..end],
                    "{} leaked the future into its stance at prefix {end}",
                    strategy.id()
                );
                for (index, (held, full)) in prefix_fractions
                    .iter()
                    .zip(whole_fractions[..end].iter())
                    .enumerate()
                {
                    assert!(
                        (held - full).abs() < 1e-12,
                        "{} leaked the future into its size at bar {index} (prefix {end})",
                        strategy.id()
                    );
                }
            }
        }
    }

    #[test]
    fn rewriting_a_later_leg_changes_neither_stance_nor_size_earlier() {
        let strategies = vec![
            Box::new(IntradayConvexBreakout) as Box<dyn Strategy>,
            Box::new(IntradayVolExpansion),
        ];
        for (step_secs, bpd) in [(86_400_i64, 1.0f64), (14_400, 6.0), (3_600, 24.0)] {
            // A feed whose legs straddle every threshold: both warm-ups, the entry, the hold
            // and the collapse. Mutating the tail must leave all of it exactly as it was.
            let convex_warm = scaled_window(CONVEX_MACRO_DAYS, bpd, 20);
            let surge = scaled_window(VOLEXP_MACRO_DAYS, bpd, 40) + 40 * bpd as usize;
            let bars = surge_then_crash(step_secs, surge, 12 * bpd as usize);
            let cutoffs = [
                0,
                1,
                convex_warm,
                convex_warm + 1,
                surge / 2,
                surge - 1,
                surge,
                surge + 1,
                bars.len() - 2,
            ];
            for strategy in &strategies {
                let honest_signals = strategy.signals(&bars);
                let honest_fractions = strategy
                    .target_fractions(&bars)
                    .expect("a cadence rule sizes its own entries");
                assert!(
                    honest_signals[convex_warm..]
                        .iter()
                        .any(|signal| *signal == Signal::Enter),
                    "{} never traded a feed that was made for it",
                    strategy.id()
                );

                for cutoff in cutoffs.iter().copied().filter(|end| *end < bars.len()) {
                    let mut tampered = bars.clone();
                    for bar in tampered.iter_mut().skip(cutoff + 1) {
                        bar.open *= 0.5;
                        bar.high *= 4.0;
                        bar.low *= 0.25;
                        bar.close *= 3.0;
                        bar.volume *= 100.0;
                    }
                    let after = strategy.signals(&tampered);
                    let after_fractions = strategy.target_fractions(&tampered).unwrap();
                    assert_eq!(
                        after[..=cutoff],
                        honest_signals[..=cutoff],
                        "{} read a later bar from a feed spaced {step_secs}s (cutoff {cutoff})",
                        strategy.id()
                    );
                    for index in 0..=cutoff {
                        assert!(
                            (after_fractions[index] - honest_fractions[index]).abs() < 1e-12,
                            "{} read a later bar's price or size at bar {index} (cutoff \
                             {cutoff}, {step_secs}s)",
                            strategy.id()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_cadence_rules_stay_flat_while_the_market_only_falls() {
        for strategy in [
            Box::new(IntradayConvexBreakout) as Box<dyn Strategy>,
            Box::new(IntradayVolExpansion),
        ] {
            // Long enough that both rules are past their day-scaled warm-up at either cadence,
            // so staying flat is a decision rather than an unfinished average.
            for (step_secs, count) in [(86_400_i64, 260usize), (3_600, 1_300)] {
                let bars = bear_market(step_secs, count);
                let signals = strategy.signals(&bars);
                let fractions = strategy.target_fractions(&bars).unwrap();
                assert!(
                    !signals.contains(&Signal::Enter),
                    "{} bought a market that never once made a higher high",
                    strategy.id()
                );
                assert!(
                    fractions.iter().all(|fraction| *fraction == 0.0),
                    "{} deployed capital into a straight decline",
                    strategy.id()
                );
            }
        }
    }

    #[test]
    fn the_cadence_rules_survive_a_feed_that_makes_no_sense() {
        let empty: Vec<Bar> = vec![];
        let single = surge_then_crash(3_600, 1, 0);
        let flat: Vec<Bar> = (0..140)
            .map(|i| mk_bar(i, 100.0, 100.0, 100.0, 100.0, 0.0))
            .collect();
        let zero_volume: Vec<Bar> = (0..140)
            .map(|i| mk_bar(i, 100.0, 101.0, 99.0, 100.5, 0.0))
            .collect();
        // One-second bars: the probe clamps them to five-minute cadence, so every window is
        // longer than the series and the rules must simply stand aside.
        let stampede = surge_then_crash(1, 200, 0);
        let mut broken = surge_then_crash(86_400, 140, 12);
        for index in [0, 37, 61, 139] {
            broken[index].close = f64::NAN;
        }
        for index in [12, 61, 62] {
            broken[index].high = f64::INFINITY;
            broken[index].low = f64::NEG_INFINITY;
        }
        broken[80].open = 0.0;
        broken[81].close = -1.0;
        let mut frozen = surge_then_crash(3_600, 140, 12);
        let stamp = frozen[0].timestamp;
        for bar in frozen.iter_mut().skip(30) {
            bar.timestamp = stamp;
        }

        let feeds: Vec<&[Bar]> = vec![
            &empty,
            &single,
            &flat,
            &zero_volume,
            &stampede,
            &broken,
            &frozen,
        ];
        let strategies = vec![
            Box::new(IntradayConvexBreakout) as Box<dyn Strategy>,
            Box::new(IntradayVolExpansion),
        ];
        for strategy in &strategies {
            for feed in &feeds {
                let signals = strategy.signals(feed);
                let fractions = strategy.target_fractions(feed).unwrap();
                assert_eq!(signals.len(), feed.len(), "{}", strategy.id());
                assert_eq!(fractions.len(), feed.len(), "{}", strategy.id());
                for (index, fraction) in fractions.iter().enumerate() {
                    assert!(
                        fraction.is_finite() && (0.0..=1.0).contains(fraction),
                        "{} produced size {fraction} at bar {index} of a broken feed",
                        strategy.id()
                    );
                }
            }
            assert!(
                !strategy.signals(&flat).contains(&Signal::Enter),
                "{} entered a series that never moved",
                strategy.id()
            );
            let flat_fractions = strategy.target_fractions(&flat).unwrap();
            assert!(flat_fractions.iter().all(|fraction| *fraction == 0.0));
        }
    }

    #[test]
    fn future_timestamp_gaps_never_alter_bars_per_day_or_earlier_signals() {
        // 80 daily bars; appending 200 hourly bars at the tail must not shift cadence or
        // any signal/fraction over the first 80 bars.
        let mut base = Vec::with_capacity(80);
        let start = chrono::DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        for i in 0..80 {
            let price = 100.0 + (i as f64) * 1.2 + ((i % 3) as f64 - 1.0) * 2.5;
            base.push(Bar::new(
                "TEST",
                start + chrono::Duration::days(i as i64),
                price - 1.0,
                price + 3.0,
                price - 3.0,
                price,
                1000.0,
                None::<String>,
            ));
        }
        let mut extended = base.clone();
        let tail_start = base.last().unwrap().timestamp;
        for j in 1..=200 {
            extended.push(Bar::new(
                "TEST",
                tail_start + chrono::Duration::hours(j),
                200.0,
                204.0,
                196.0,
                201.0,
                1000.0,
                None::<String>,
            ));
        }
        assert!((bars_per_day(&base) - bars_per_day(&extended)).abs() < 1e-12);
        for strat in [
            &IntradayConvexBreakout as &dyn Strategy,
            &IntradayVolExpansion as &dyn Strategy,
        ] {
            let s_base = strat.signals(&base);
            let s_ext = strat.signals(&extended);
            assert_eq!(s_base, s_ext[..base.len()], "{} signals shifted", strat.id());
            let f_base = strat.target_fractions(&base).unwrap();
            let f_ext = strat.target_fractions(&extended).unwrap();
            assert_eq!(f_base, f_ext[..base.len()], "{} fractions shifted", strat.id());
        }
    }

    #[test]
    fn unusable_bar_while_in_position_preserves_nonzero_hold_fraction() {
        let start = chrono::DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let mut bars = Vec::with_capacity(90);
        for i in 0..90 {
            let (price, spread) = if i < 55 {
                (100.0 + (i as f64) * 0.4 + if i % 2 == 0 { 1.5 } else { -1.5 }, 2.0)
            } else {
                (125.0 + ((i - 55) as f64) * 5.0, 4.0)
            };
            bars.push(Bar::new(
                "TEST",
                start + chrono::Duration::days(i as i64),
                price - 2.0,
                price + spread,
                price - spread,
                price,
                1000.0,
                None::<String>,
            ));
        }
        // Find an Enter bar for IntradayConvexBreakout, then poison the following bar with NaN close.
        let clean_sigs = IntradayConvexBreakout.signals(&bars);
        let enter_idx = clean_sigs
            .iter()
            .position(|&sig| sig == Signal::Enter)
            .expect("convex enters on uptrend breakout");
        let poison_idx = enter_idx + 1;
        bars[poison_idx].close = f64::NAN;
        let sigs = IntradayConvexBreakout.signals(&bars);
        let fracs = IntradayConvexBreakout.target_fractions(&bars).unwrap();
        assert_eq!(sigs[poison_idx], Signal::Hold);
        assert!(
            fracs[poison_idx] > 0.0 && (fracs[poison_idx] - fracs[enter_idx]).abs() < 1e-12,
            "expected preserved hold fraction {}, got {}",
            fracs[enter_idx],
            fracs[poison_idx]
        );
    }
}
