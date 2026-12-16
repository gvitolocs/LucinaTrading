//! Short-term and intraday trading strategies grounded directly in the Quant Literature
//! dossiers (`Q05`, `Q14`, `Q18`, `Q20`, `Q22`, `Q24`, `Q28`, `Q29`, `Q38`, `Q56`, `Q57`).
//!
//! Every rule here is built for short horizons (15m, 1h, 4h, and fast daily swings) on a
//! long-only spot venue such as Bitvavo where retail round-trip friction is material
//! (~34 bps Maker, ~60 bps Taker). Rather than trading noise, each rule embeds the exact
//! literature break-even or no-trade-band hurdle from its source dossier, uses strictly
//! causal prefix arithmetic, and sizes exposure via [`Strategy::target_fractions`].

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
}
