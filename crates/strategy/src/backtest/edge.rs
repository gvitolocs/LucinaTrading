//! Does this edge look real, or does it look like luck?
//!
//! Rust port of the `check_strategy` statistics from the MIT-licensed project
//! <https://github.com/51bodila/quant-trading-math> (`qtmath/check.py`,
//! level02 / level08 / level10), implementing
//!
//! * Bailey & Lopez de Prado (2012), *The Sharpe Ratio Effective Frontier* and
//!   the Probabilistic Sharpe Ratio, and
//! * Bailey & Lopez de Prado (2014), *The Deflated Sharpe Ratio: Correcting for
//!   Selection Bias, Backtest Overfitting and Non-Normality*.
//!
//! The output is a statistical check, not proof: it cannot see look-ahead bias,
//! costs or regime change. A high PSR only says the sample mean is unlikely to be
//! a fluke, which is a much weaker claim than "this strategy makes money".

use serde::{Deserialize, Serialize};

use super::ANNUAL_TRADING_DAYS;

/// Probability of a true positive Sharpe required for `Verdict::LooksReal`.
pub const REAL_PROB: f64 = 0.975;
/// Probability of a true positive Sharpe required for `Verdict::Promising`.
pub const PROMISING_PROB: f64 = 0.80;
/// Below this many observations an edge can never be declared real.
pub const MIN_OBS: usize = 60;
/// Two-sided significance level the t-statistic is read against.
pub const SIGNIFICANCE: f64 = 0.05;
/// Euler-Mascheroni constant, used by the expected maximum of `n` draws.
pub const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

const SQRT_2: f64 = std::f64::consts::SQRT_2;
const SQRT_2PI: f64 = 2.506_628_274_631_000_2;
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
/// Above this argument `erfc` switches from the `erf` power series to Laplace's
/// continued fraction (2.5 standard deviations). Both branches agree there to
/// better than 1e-13 relative, so no step reaches the reported numbers.
const ERFC_FRACTION_FROM: f64 = 1.767_766_952_966_368_9;
/// Below this probability (and symmetrically above 1 minus it) the quantile
/// function leaves Acklam's central rational approximation for the tail seed.
const PPF_TAIL: f64 = 0.024_25;

/// Standard normal density.
fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// `erf` on `0 <= x <= 1.8` from its Maclaurin series.
///
/// Alternating and rapidly convergent here: the largest term stays near 13, so the
/// cancellation costs a few ulps and nothing more.
fn erf_series(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for k in 1..200usize {
        term *= -x * x / k as f64;
        let next = term / (2.0 * k as f64 + 1.0);
        sum += next;
        if next.abs() <= 1e-17 * sum.abs() {
            break;
        }
    }
    TWO_OVER_SQRT_PI * sum
}

/// Laplace's continued fraction for the Mills ratio `R(x) = P(Z>x)/phi(x)`,
///
/// ```text
///         1
///   -------------
///   x +   1
///       -----
///       x + 2
///         ----
///         x + ...
/// ```
///
/// evaluated with the modified Lentz algorithm. The asymptotic expansion of this
/// fraction is `1/x - 1/x^3 + 3/x^5 - 15/x^7 + ...`, exactly the Mills ratio's, and
/// because every partial numerator is positive it holds full relative accuracy
/// arbitrarily deep into the tail, where subtracting from one leaves nothing.
fn mills_ratio(x: f64) -> f64 {
    let tiny = f64::MIN_POSITIVE;
    let mut f = tiny;
    let mut c = tiny;
    let mut d = 0.0;
    for step in 0..500u32 {
        let a = if step == 0 { 1.0 } else { step as f64 };
        d = x + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        d = 1.0 / d;
        c = x + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-17 {
            break;
        }
    }
    f
}

/// `erfc` on `x >= 0`, the only place the two branches are chosen.
fn erfc_upper(x: f64) -> f64 {
    if x <= ERFC_FRACTION_FROM {
        (1.0 - erf_series(x)).max(0.0)
    } else {
        // erfc(x) = 2 * P(Z > x*sqrt(2)) with the tail read off Mills' fraction.
        let z = x * SQRT_2;
        2.0 * norm_pdf(z) * mills_ratio(z)
    }
}

/// Complementary error function on the whole real line.
fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        2.0 - erfc_upper(-x)
    } else {
        erfc_upper(x)
    }
}

/// Standard normal cumulative distribution, `P(Z <= x)`.
fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / SQRT_2)
}

/// Standard normal survival function, `P(Z > x)`.
///
/// Written as the far half of `erfc` rather than `1 - norm_cdf(x)`, so a
/// six-sigma result keeps every significant digit instead of cancelling away.
fn norm_sf(x: f64) -> f64 {
    0.5 * erfc(x / SQRT_2)
}

/// Inverse standard normal CDF: Acklam's rational approximation refined by
/// Halley's method, which lifts it from 1e-9 to full double precision.
///
/// Returns NaN outside the open interval `(0, 1)`.
fn norm_ppf(p: f64) -> f64 {
    if !(0.0 < p && p < 1.0) {
        return f64::NAN;
    }
    if (PPF_TAIL..=1.0 - PPF_TAIL).contains(&p) {
        let mut x = acklam_central(p);
        for _ in 0..4 {
            let step = halley_step(x, p);
            if !step.is_finite() {
                break;
            }
            x -= step;
            if step.abs() <= 1e-17 * x.abs().max(1.0) {
                break;
            }
        }
        x
    } else {
        // Reflect into the right tail: `1 - p` is exact there, so the target
        // probability keeps every bit it has.
        let upper = p > 0.5;
        let q = if upper { 1.0 - p } else { p };
        let mut x = tail_seed(q);
        for _ in 0..4 {
            let delta = (norm_sf(x) - q) / norm_pdf(x);
            let step = delta / (1.0 - 0.5 * x * delta);
            if !step.is_finite() {
                break;
            }
            x += step;
            if step.abs() <= 1e-17 * x.abs().max(1.0) {
                break;
            }
        }
        if upper {
            x
        } else {
            -x
        }
    }
}

/// Acklam's central rational approximation, good to about 1e-9 on its own.
fn acklam_central(p: f64) -> f64 {
    const A: [f64; 6] = [
        -39.696_830_286_653_76,
        220.946_098_424_520_5,
        -275.928_510_446_968_7,
        138.357_751_867_269,
        -30.664_798_066_147_16,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -54.476_098_798_224_06,
        161.585_836_858_040_9,
        -155.698_979_859_886_6,
        66.801_311_887_719_72,
        -13.280_681_552_885_72,
    ];
    let q = p - 0.5;
    let r = q * q;
    let numerator = ((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5];
    let denominator = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
    numerator * q / denominator
}

/// One Halley correction solving `norm_cdf(x) = p`.
fn halley_step(x: f64, p: f64) -> f64 {
    let t = (norm_cdf(x) - p) / norm_pdf(x);
    if !t.is_finite() {
        return 0.0;
    }
    let denom = 1.0 + 0.5 * x * t;
    if denom.abs() < f64::EPSILON {
        return t;
    }
    t / denom
}

/// Starting value for the far tail, from the fixed point of `q = phi(x) / x`.
fn tail_seed(q: f64) -> f64 {
    let u = -2.0 * (q * SQRT_2PI).ln();
    let mut x = u.sqrt();
    for _ in 0..4 {
        if x <= 0.0 {
            break;
        }
        let next = (u - 2.0 * x.ln()).sqrt();
        if !next.is_finite() {
            break;
        }
        x = next;
    }
    x.max(1e-6)
}

/// What the check assumes about the series it is handed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EdgeConfig {
    /// Periods per year, used to annualise: 252 for a daily series.
    pub periods_per_year: f64,
    /// How many variants were tried before this one was kept.
    pub n_trials: u32,
    /// Spread of the trials' Sharpes. Estimated from the sample when absent.
    pub trials_sharpe_std: Option<f64>,
    /// Annual risk-free rate the mean return is discounted by.
    pub risk_free: f64,
    /// Confidence level behind VaR, expected shortfall and the minimum track
    /// record.
    pub confidence: f64,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        Self {
            periods_per_year: ANNUAL_TRADING_DAYS,
            n_trials: 1,
            trials_sharpe_std: None,
            risk_free: 0.0,
            confidence: 0.95,
        }
    }
}

/// What the numbers add up to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    NoEvidence,
    Promising,
    LooksReal,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::NoEvidence => "no evidence of edge",
            Verdict::Promising => "promising but unproven",
            Verdict::LooksReal => "edge looks real",
        }
    }
}

/// Why a series could not be judged at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EdgeError {
    #[error("too few observations to judge an edge (at least 10 are needed)")]
    TooShort,
    #[error("the return series contains a NaN or an infinite value")]
    NonFinite,
    #[error("a return of -100% or worse ends the compounding, so no statistic holds")]
    Ruin,
    #[error("the series never moves, so no Sharpe can be measured")]
    ZeroVolatility,
    #[error("invalid edge configuration: {0}")]
    BadConfig(&'static str),
}

/// Sharpe the luckiest of `n_trials` genuinely worthless strategies is expected
/// to show by luck alone, from the Gumbel limit of `n` normal maxima.
pub fn expected_max_sharpe(n_trials: u32, sr_std: f64) -> Result<f64, EdgeError> {
    if n_trials == 0 {
        return Err(EdgeError::BadConfig("n_trials must be at least 1"));
    }
    if !sr_std.is_finite() {
        return Err(EdgeError::BadConfig("trials_sharpe_std must be finite"));
    }
    if sr_std < 0.0 {
        return Err(EdgeError::BadConfig(
            "trials_sharpe_std must not be negative",
        ));
    }
    if n_trials == 1 {
        return Ok(0.0);
    }
    let n = f64::from(n_trials);
    let expected_max = (1.0 - EULER_GAMMA) * norm_ppf(1.0 - 1.0 / n)
        + EULER_GAMMA * norm_ppf(1.0 - 1.0 / (n * std::f64::consts::E));
    Ok(sr_std * expected_max)
}

/// Probability that the true Sharpe exceeds `sr_benchmark`, corrected for the
/// skew and fat tails of the observed returns.
///
/// `kurtosis` is raw (3 for a normal distribution), not excess.
pub fn probabilistic_sharpe_ratio(
    sr: f64,
    sr_benchmark: f64,
    n_obs: usize,
    skew: f64,
    kurtosis: f64,
) -> Result<f64, EdgeError> {
    if n_obs < 2 {
        return Err(EdgeError::TooShort);
    }
    if !(sr.is_finite() && sr_benchmark.is_finite() && skew.is_finite() && kurtosis.is_finite()) {
        return Err(EdgeError::NonFinite);
    }
    let variance = variance_of_sr(sr, skew, kurtosis);
    if variance <= 0.0 {
        return Err(EdgeError::BadConfig(
            "skew and kurtosis cannot support a Sharpe of this size",
        ));
    }
    let z = (sr - sr_benchmark) * ((n_obs - 1) as f64).sqrt() / variance.sqrt();
    Ok(norm_cdf(z))
}

/// `PSR` against the best of `n_trials` draws instead of against zero.
pub fn deflated_sharpe_ratio(
    sr: f64,
    n_trials: u32,
    sr_std: f64,
    n_obs: usize,
    skew: f64,
    kurtosis: f64,
) -> Result<f64, EdgeError> {
    let benchmark = expected_max_sharpe(n_trials, sr_std)?;
    probabilistic_sharpe_ratio(sr, benchmark, n_obs, skew, kurtosis)
}

/// How many periods this Sharpe would need before it clears `confidence`.
///
/// `None` when the Sharpe does not beat the benchmark, since then no amount of
/// history would be enough.
pub fn min_track_record_length(
    sr: f64,
    sr_benchmark: f64,
    skew: f64,
    kurtosis: f64,
    confidence: f64,
) -> Option<f64> {
    if !(sr.is_finite()
        && sr_benchmark.is_finite()
        && skew.is_finite()
        && kurtosis.is_finite()
        && (0.0..1.0).contains(&confidence))
    {
        return None;
    }
    if sr <= sr_benchmark {
        return None;
    }
    let variance = variance_of_sr(sr, skew, kurtosis);
    if variance <= 0.0 {
        return None;
    }
    let z = norm_ppf(confidence);
    let length = 1.0 + variance * (z / (sr - sr_benchmark)).powi(2);
    length.is_finite().then_some(length)
}

/// Asymptotic variance of the Sharpe ratio estimator, from the sample's own
/// skew and raw kurtosis.
fn variance_of_sr(sr: f64, skew: f64, kurtosis: f64) -> f64 {
    1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr * sr
}

/// Everything the check measured about one return series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeReport {
    pub n_obs: usize,
    pub n_trials: u32,
    pub ann_return: f64,
    pub cagr: f64,
    pub ann_vol: f64,
    /// Annualised Sharpe of the series.
    pub sharpe: f64,
    /// t-statistic of the mean, `sharpe * sqrt(n / periods_per_year)`.
    pub sharpe_t: f64,
    pub sharpe_p: f64,
    pub psr: f64,
    pub dsr: Option<f64>,
    pub min_track_record: Option<f64>,
    pub max_drawdown: f64,
    pub longest_drawdown_periods: usize,
    pub confidence: f64,
    pub var_historical: f64,
    pub es_historical: f64,
    pub var_parametric: f64,
    pub es_parametric: f64,
    pub skew: f64,
    /// Raw kurtosis, 3 for a normal distribution.
    pub kurtosis: f64,
    pub kelly_full: f64,
    pub kelly_half: f64,
    pub verdict: Verdict,
    pub reasons: Vec<String>,
}

/// Shortest series the check is willing to look at.
const SHORTEST_SERIES: usize = 10;

/// Judge a period-by-period return series: is there an edge here, or is this what
/// noise looks like?
pub fn check_returns(returns: &[f64], cfg: &EdgeConfig) -> Result<EdgeReport, EdgeError> {
    let n = returns.len();
    if n < SHORTEST_SERIES {
        return Err(EdgeError::TooShort);
    }
    if !returns.iter().all(|value| value.is_finite()) {
        return Err(EdgeError::NonFinite);
    }
    if returns.iter().any(|value| *value <= -1.0) {
        return Err(EdgeError::Ruin);
    }
    if !cfg.periods_per_year.is_finite() || cfg.periods_per_year <= 0.0 {
        return Err(EdgeError::BadConfig("periods_per_year must be positive"));
    }
    if cfg.n_trials < 1 {
        return Err(EdgeError::BadConfig("n_trials must be at least 1"));
    }
    if !(0.0 < cfg.confidence && cfg.confidence < 1.0) {
        return Err(EdgeError::BadConfig("confidence must lie inside (0, 1)"));
    }
    if !cfg.risk_free.is_finite() {
        return Err(EdgeError::BadConfig("risk_free must be finite"));
    }
    if let Some(std) = cfg.trials_sharpe_std {
        if !std.is_finite() || std < 0.0 {
            return Err(EdgeError::BadConfig(
                "trials_sharpe_std must be finite and non-negative",
            ));
        }
    }
    let low = returns
        .iter()
        .fold(f64::INFINITY, |best, value| best.min(*value));
    let high = returns
        .iter()
        .fold(f64::NEG_INFINITY, |best, value| best.max(*value));
    if high == low {
        return Err(EdgeError::ZeroVolatility);
    }

    let ppy = cfg.periods_per_year;
    let nf = n as f64;
    let mean = returns.iter().sum::<f64>() / nf;
    let mut sum_sq = 0.0;
    let mut sum_cube = 0.0;
    let mut sum_quad = 0.0;
    for value in returns {
        let deviation = value - mean;
        let square = deviation * deviation;
        sum_sq += square;
        sum_cube += square * deviation;
        sum_quad += square * square;
    }
    let sd = (sum_sq / (nf - 1.0)).sqrt();
    if sd <= 0.0 {
        return Err(EdgeError::ZeroVolatility);
    }
    let m2 = sum_sq / nf;
    let m3 = sum_cube / nf;
    let m4 = sum_quad / nf;

    let rf_period = cfg.risk_free / ppy;
    let sr_period = (mean - rf_period) / sd;
    let sharpe = sr_period * ppy.sqrt();
    let sharpe_t = sr_period * nf.sqrt();
    let sharpe_p = (2.0 * norm_sf(sharpe_t.abs())).min(1.0);

    // Adjusted Fisher-Pearson G1 and the unbiased raw kurtosis, matching
    // scipy's skew(bias=False) and kurtosis(fisher=False, bias=False).
    let skew = if n > 2 {
        (nf * (nf - 1.0)).sqrt() / (nf - 2.0) * m3 / m2.powf(1.5)
    } else {
        0.0
    };
    let kurtosis = if n > 3 {
        let excess = m4 / (m2 * m2) - 3.0;
        3.0 + ((nf + 1.0) * excess + 6.0) * (nf - 1.0) / ((nf - 2.0) * (nf - 3.0))
    } else {
        3.0
    };

    let psr = match probabilistic_sharpe_ratio(sr_period, 0.0, n, skew, kurtosis) {
        Ok(value) => value,
        // Degenerate moments: fall back to the normal-shape assumption.
        Err(EdgeError::BadConfig(_)) => probabilistic_sharpe_ratio(sr_period, 0.0, n, 0.0, 3.0)?,
        Err(error) => return Err(error),
    };

    let sd_trials = cfg
        .trials_sharpe_std
        .map_or(1.0 / (nf - 1.0).sqrt(), |value| value / ppy.sqrt());
    let (dsr, benchmark_period) = if cfg.n_trials > 1 {
        let luck = expected_max_sharpe(cfg.n_trials, sd_trials)?;
        let dsr = match deflated_sharpe_ratio(sr_period, cfg.n_trials, sd_trials, n, skew, kurtosis)
        {
            Ok(value) => value,
            Err(EdgeError::BadConfig(_)) => {
                deflated_sharpe_ratio(sr_period, cfg.n_trials, sd_trials, n, 0.0, 3.0)?
            }
            Err(error) => return Err(error),
        };
        (Some(dsr), luck)
    } else {
        (None, 0.0)
    };
    let min_track_record =
        min_track_record_length(sr_period, benchmark_period, skew, kurtosis, cfg.confidence);

    let mut equity = Vec::with_capacity(n + 1);
    let mut compound = 1.0f64;
    equity.push(compound);
    for value in returns {
        compound *= 1.0 + value;
        equity.push(compound);
    }
    let mut peak = 1.0f64;
    let mut max_drawdown = 0.0f64;
    let mut longest_drawdown_periods = 0usize;
    let mut under_water = 0usize;
    for (index, value) in equity.iter().enumerate() {
        if index > 0 {
            if value < &peak {
                under_water += 1;
                longest_drawdown_periods = longest_drawdown_periods.max(under_water);
            } else {
                under_water = 0;
            }
        }
        if value > &peak {
            peak = *value;
        }
        if peak > 0.0 {
            max_drawdown = max_drawdown.max((peak - value) / peak);
        }
    }

    let mut sorted = returns.to_vec();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    let var_historical = (0.0f64).max(-quantile_linear(&sorted, 1.0 - cfg.confidence));
    let tail: Vec<f64> = returns
        .iter()
        .filter(|value| **value <= -var_historical)
        .map(|value| -value)
        .collect();
    let es_historical = if var_historical > 0.0 && !tail.is_empty() {
        tail.iter().sum::<f64>() / tail.len() as f64
    } else {
        var_historical
    };
    let z_confidence = norm_ppf(cfg.confidence);
    let var_parametric = z_confidence * sd;
    let es_parametric = sd * norm_pdf(z_confidence) / (1.0 - cfg.confidence);

    let ann_return = mean * ppy;
    let ann_vol = sd * ppy.sqrt();
    let cagr = compound.powf(ppy / nf) - 1.0;
    let kelly_full = (ann_return - cfg.risk_free) / (ann_vol * ann_vol);
    let kelly_half = kelly_full / 2.0;

    let gate = dsr.unwrap_or(psr);
    let verdict = if sr_period > 0.0
        && psr >= REAL_PROB
        && gate >= REAL_PROB
        && n >= MIN_OBS
        && min_track_record.is_some_and(|needed| needed <= nf)
    {
        Verdict::LooksReal
    } else if sr_period > 0.0 && gate >= PROMISING_PROB {
        Verdict::Promising
    } else {
        Verdict::NoEvidence
    };

    let span = span_periods(nf, ppy);
    let mut reasons = Vec::new();
    if sr_period < 0.0 && sharpe_p < SIGNIFICANCE {
        reasons.push(format!(
            "Sharpe {sharpe:.2} over {span} is significantly NEGATIVE (t={sharpe_t:.1}, \
             p={sharpe_p:.3})."
        ));
    } else {
        let one_sided = norm_sf(sharpe_t);
        let word = if one_sided < SIGNIFICANCE {
            "is"
        } else {
            "is not"
        };
        reasons.push(format!(
            "Sharpe {sharpe:.2} over {span} {word} significant at 5% (t={sharpe_t:.1}, \
             one-sided p={one_sided:.3})."
        ));
    }
    reasons.push(format!(
        "Probabilistic Sharpe: {:.0}% chance the true Sharpe is above zero (need 97.5%).",
        psr * 100.0
    ));
    if let Some(dsr) = dsr {
        reasons.push(format!(
            "After {} trials the luckiest worthless strategy would show a Sharpe near {:.2}; \
             deflated probability is {:.0}%.",
            cfg.n_trials,
            benchmark_period * ppy.sqrt(),
            dsr * 100.0
        ));
    }
    if n < MIN_OBS {
        reasons.push(format!(
            "Only {n} observations; fewer than {} can never count as a real edge.",
            MIN_OBS
        ));
    }
    match min_track_record {
        None => reasons.push(
            "Sharpe is not above the luck benchmark, so no track record length would be enough."
                .to_string(),
        ),
        Some(needed) if needed > nf => reasons.push(format!(
            "You need about {} of data ({needed:.0} periods) at this Sharpe; you have {span}.",
            span_periods(needed, ppy)
        )),
        Some(needed) => reasons.push(format!(
            "Track record is long enough: about {needed:.0} periods needed, you have {n}."
        )),
    }
    reasons.push(format!(
        "Max drawdown {:.1}%; longest time under water {longest_drawdown_periods} periods.",
        max_drawdown * 100.0
    ));
    if kurtosis > 5.0 || skew < -1.0 {
        reasons.push(format!(
            "Fat left tail (skew {skew:.2}, kurtosis {kurtosis:.1}): normal VaR {:.1}% \
             understates the historical {:.1}%.",
            var_parametric * 100.0,
            var_historical * 100.0
        ));
    }
    if kelly_full <= 0.0 {
        reasons.push(
            "Kelly leverage is zero or negative: the sample mean does not justify any bet."
                .to_string(),
        );
    } else {
        reasons.push(format!(
            "Full Kelly is {kelly_full:.1}x, but it assumes your measured mean is exact; \
             half Kelly ({kelly_half:.1}x) is the usual ceiling."
        ));
    }

    Ok(EdgeReport {
        n_obs: n,
        n_trials: cfg.n_trials,
        ann_return,
        cagr,
        ann_vol,
        sharpe,
        sharpe_t,
        sharpe_p,
        psr,
        dsr,
        min_track_record,
        max_drawdown,
        longest_drawdown_periods,
        confidence: cfg.confidence,
        var_historical,
        es_historical,
        var_parametric,
        es_parametric,
        skew,
        kurtosis,
        kelly_full,
        kelly_half,
        verdict,
        reasons,
    })
}

/// "1.5 years" once the count reaches a year of periods, periods below that.
fn span_periods(count: f64, periods_per_year: f64) -> String {
    let years = count / periods_per_year;
    if years >= 1.0 {
        format!("{years:.1} years")
    } else {
        format!("{count:.0} periods")
    }
}

/// Quantile of an ascending series, with numpy's default linear interpolation.
fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let h = (n as f64 - 1.0) * q;
    let low = h.floor() as usize;
    let high = (low + 1).min(n - 1);
    sorted[low] + (h - low as f64) * (sorted[high] - sorted[low])
}

impl EdgeReport {
    /// One-line verdict for the backtest headline.
    pub fn summary(&self) -> String {
        let dsr = match self.dsr {
            Some(value) => format!("{:.0}%", value * 100.0),
            None => "n/a".to_string(),
        };
        let track_record = match self.min_track_record {
            Some(needed) => format!("{needed:.0} of {} periods", self.n_obs),
            None => "unreachable".to_string(),
        };
        format!(
            "edge: {} (PSR {:.0}%, DSR {dsr}, min track record {track_record}, half Kelly {:.1}x)",
            self.verdict.as_str(),
            self.psr * 100.0,
            self.kelly_half
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilistic_sharpe_matches_the_reference_values() {
        let psr = probabilistic_sharpe_ratio(0.1, 0.0, 100, 0.0, 3.0).unwrap();
        assert!((psr - 0.8395).abs() < 1e-3, "{psr}");
        let zero = probabilistic_sharpe_ratio(0.0, 0.0, 100, 0.0, 3.0).unwrap();
        assert!((zero - 0.5).abs() < 1e-12, "{zero}");
        assert_eq!(
            probabilistic_sharpe_ratio(0.1, 0.0, 1, 0.0, 3.0),
            Err(EdgeError::TooShort)
        );
        assert!(matches!(
            probabilistic_sharpe_ratio(0.0, 0.0, 100, 0.0, f64::NAN),
            Err(EdgeError::NonFinite)
        ));
        // A negative SR with enough skew can invert the estimator's variance.
        assert!(matches!(
            probabilistic_sharpe_ratio(6.0, 0.0, 100, 40.0, 3.0),
            Err(EdgeError::BadConfig(_))
        ));
        // A better benchmark is a harder test.
        assert!(probabilistic_sharpe_ratio(0.1, 0.05, 100, 0.0, 3.0).unwrap() < psr);
    }

    #[test]
    fn expected_max_sharpe_matches_the_reference_values() {
        assert!((expected_max_sharpe(50, 0.5).unwrap() - 1.14).abs() < 0.005);
        let hundred = expected_max_sharpe(100, 0.5).unwrap();
        assert!((hundred - 1.265).abs() < 0.005, "{hundred}");
        assert!(hundred > expected_max_sharpe(50, 0.5).unwrap());
        assert_eq!(expected_max_sharpe(1, 0.5).unwrap(), 0.0);
        assert_eq!(expected_max_sharpe(50, 0.0).unwrap(), 0.0);
        assert_eq!(
            expected_max_sharpe(0, 0.5),
            Err(EdgeError::BadConfig("n_trials must be at least 1"))
        );
        assert!(matches!(
            expected_max_sharpe(10, -0.1),
            Err(EdgeError::BadConfig(_))
        ));
    }

    #[test]
    fn deflated_sharpe_penalises_many_trials() {
        assert!(deflated_sharpe_ratio(0.5, 1, 0.1, 100, 0.0, 3.0).unwrap() > 0.99);
        let one_trial = deflated_sharpe_ratio(0.5, 1, 0.1, 100, 0.0, 3.0).unwrap();
        let hundred = deflated_sharpe_ratio(0.5, 100, 0.1, 100, 0.0, 3.0).unwrap();
        assert!(hundred < one_trial, "{hundred} vs {one_trial}");
        assert!(matches!(
            deflated_sharpe_ratio(0.5, 0, 0.1, 100, 0.0, 3.0),
            Err(EdgeError::BadConfig(_))
        ));
    }

    #[test]
    fn min_track_record_matches_the_reference_values() {
        let periods = min_track_record_length(0.1, 0.0, 0.0, 3.0, 0.95).unwrap();
        assert_eq!(periods.round(), 273.0, "{periods}");
        assert_eq!(min_track_record_length(0.0, 0.0, 0.0, 3.0, 0.95), None);
        assert_eq!(min_track_record_length(-0.1, 0.0, 0.0, 3.0, 0.95), None);
        // A higher bar, or a thinner sample of Sharpe, needs more history.
        assert!(min_track_record_length(0.1, 0.05, 0.0, 3.0, 0.95).unwrap() > periods);
        assert!(min_track_record_length(0.1, 0.0, 0.0, 3.0, 0.99).unwrap() > periods);
        assert_eq!(min_track_record_length(0.1, 0.0, 0.0, 3.0, 1.0), None);
    }

    #[test]
    fn the_normal_cdf_hits_the_reference_values() {
        assert_eq!(norm_cdf(0.0), 0.5);
        assert!(
            (norm_cdf(1.96) - 0.975_002_104_851_779_5).abs() < 1e-12,
            "got {}",
            norm_cdf(1.96)
        );
        for (x, want) in [
            (0.5, 0.691_462_461_274_013_1),
            (1.0, 0.841_344_746_068_543),
            (1.5, 0.933_192_798_731_141_5),
            (2.0, 0.977_249_868_051_820_8),
            (2.5, 0.993_790_334_674_224),
            (3.0, 0.998_650_101_968_369_9),
            (4.0, 0.999_968_328_758_166_9),
            (5.0, 0.999_999_713_348_428_1),
            (-1.96, 0.024_997_895_148_220_5),
            (-3.0, 0.001_349_898_031_630_1),
            (-5.0, 2.866_515_718_791_942_5e-7),
        ] {
            assert!(
                (norm_cdf(x) - want).abs() < 1e-12,
                "cdf({x}) = {:.3e}, want {:.3e}",
                norm_cdf(x),
                want
            );
        }
    }

    #[test]
    fn erfc_hits_the_reference_values() {
        for (x, want) in [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_53),
            (1.0, 0.157_299_207_050_285_13),
            (2.0, 0.004_677_734_981_047_266),
            (3.0, 2.209_049_699_858_544_5e-5),
            (4.0, 1.541_725_790_027_996_4e-8),
            (-1.0, 1.842_700_792_949_715),
        ] {
            let got = erfc(x);
            assert!(
                ((got - want) / want).abs() < 1e-11,
                "erfc({x}) = {got:e}, want {want:e}"
            );
        }
    }

    #[test]
    fn the_survival_function_is_accurate_and_positive_in_the_tail() {
        assert!((norm_sf(0.0) - 0.5).abs() < 1e-16);
        for (x, want) in [
            (1.96, 0.024_997_895_148_220_5),
            (2.5, 0.006_209_665_325_776_101),
            (3.0, 0.001_349_898_031_630_1),
            (4.0, 3.167_124_183_311_998e-5),
            (5.0, 2.866_515_718_791_942_5e-7),
            (6.0, 9.865_876_450_376_945e-10),
        ] {
            assert!(
                (norm_sf(x) - want).abs() / want < 1e-11,
                "sf({x}) = {:.6e}, want {:.6e}",
                norm_sf(x),
                want
            );
        }
        assert!(norm_sf(20.0) > 0.0, "the tail must not collapse to zero");
        assert!(norm_sf(30.0) > 0.0);
        assert!(norm_sf(-30.0) > 1.0 - 1e-15);
    }

    /// Birnbaum & Todd (1942): `phi(x)/(x + 1/x) < P(Z > x) < phi(x)/x` for every
    /// `x > 0`. A rigorous bracket, independent of both branches.
    #[test]
    fn the_tail_is_bracketed_by_the_mills_inequality() {
        let mut x = 0.25;
        while x <= 35.0 {
            let phi = norm_pdf(x);
            let sf = norm_sf(x);
            assert!(
                sf > phi / (x + 1.0 / x) && sf < phi / x,
                "mills bracket broken at {x}: sf={sf:e} phi={phi:e}"
            );
            x *= 1.2;
        }
    }

    #[test]
    fn the_two_survival_branches_meet_at_the_crossover() {
        for i in 0..41 {
            let x = 2.3 + i as f64 * 0.01;
            let series = 0.5 * (1.0 - erf_series(x / SQRT_2)).max(0.0);
            let fraction = norm_pdf(x) * mills_ratio(x);
            assert!(
                (series - fraction).abs() / fraction < 1e-11,
                "x={x}: series={series:e} fraction={fraction:e}"
            );
        }
    }

    /// Independent check: Simpson's rule on the density itself, needing nothing but
    /// `exp`. At a step of 1e-4 the quadrature error is far below the 1e-12 the
    /// assertion asks for, so this validates both branches of `norm_sf`.
    fn sf_by_quadrature(z: f64) -> f64 {
        let h = 1e-4f64;
        let steps = 80_000u32; // eight standard deviations of headroom
        let mut sum = norm_pdf(z) + norm_pdf(z + steps as f64 * h);
        let mut compensation = 0.0f64;
        for i in 1..steps {
            let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
            let term = weight * norm_pdf(z + i as f64 * h) - compensation;
            let total = sum + term;
            compensation = total - sum - term;
            sum = total;
        }
        sum * h / 3.0
    }

    #[test]
    fn the_survival_function_matches_direct_quadrature() {
        for z in [0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 5.656_854_249_492_381] {
            let got = norm_sf(z);
            let want = sf_by_quadrature(z);
            assert!(
                (got - want).abs() / want < 1e-13,
                "sf({z}): fraction={got:e} quadrature={want:e}"
            );
        }
    }

    #[test]
    fn cdf_and_sf_are_symmetric_and_monotone() {
        let mut x = -8.0;
        let mut previous = -1.0;
        while x <= 8.0 {
            let p = norm_cdf(x);
            assert!((0.0..=1.0).contains(&p), "cdf({x}) = {p}");
            assert!(p >= previous, "cdf must not decrease at {x}");
            assert!((p + norm_sf(x) - 1.0).abs() <= 2.3e-16, "at {x}");
            assert!((norm_sf(x) - norm_cdf(-x)).abs() <= 1e-30, "sf({x})");
            previous = p;
            x += 0.05;
        }
    }

    #[test]
    fn the_inverse_cdf_hits_the_reference_values() {
        assert!((norm_ppf(0.95) - 1.644_853_626_951_472_2).abs() < 1e-10);
        assert!((norm_ppf(0.975) - 1.959_963_984_540_054).abs() < 1e-10);
        assert!((norm_ppf(0.5) - 0.0).abs() < 1e-15);
        assert!((norm_ppf(0.05) + 1.644_853_626_951_472_2).abs() < 1e-10);
        assert!((norm_ppf(0.025) + 1.959_963_984_540_054).abs() < 1e-10);
        assert!((norm_ppf(0.9) - 1.281_551_565_544_600_4).abs() < 1e-10);
        assert!((norm_ppf(0.99) - 2.326_347_874_040_840_8).abs() < 1e-9);
        assert!((norm_ppf(1e-6) + 4.753_424_308_822_9).abs() < 1e-8);
        assert!((norm_ppf(1.0 - 1e-6) - 4.753_424_308_822_9).abs() < 1e-8);
        assert!(norm_ppf(0.0).is_nan());
        assert!(norm_ppf(1.0).is_nan());
        assert!(norm_ppf(-0.1).is_nan());
        assert!(norm_ppf(f64::NAN).is_nan());
    }

    #[test]
    fn ppf_inverts_cdf_across_the_range() {
        let mut x = -6.0;
        while x <= 6.0 {
            let error = (norm_ppf(norm_cdf(x)) - x).abs();
            // Beyond about 5.5 sigma the cdf itself cannot be represented better
            // than half an ulp below one, which is roughly 5e-9 of quantile.
            let tol = if x > 5.5 { 5e-8 } else { 1e-9 };
            assert!(error < tol, "ppf(cdf({x})) error {error:e}");
            let sf_error = (norm_ppf(norm_sf(-x)) - x).abs();
            assert!(sf_error < tol, "ppf(sf(-{x})) error {sf_error:e}");
            x += 0.5;
        }
    }

    #[test]
    fn the_quantile_of_a_tiny_probability_stays_finite() {
        for p in [1e-3, 1e-9, 1e-40, 1e-100, 1e-300] {
            let x = norm_ppf(p);
            assert!(x.is_finite() && x < 0.0, "ppf({p:e}) = {x}");
            assert!(
                (norm_sf(-x) - p).abs() / p < 1e-9,
                "round trip at {p:e}: {}",
                norm_sf(-x)
            );
            if p > 1e-9 {
                assert!((norm_ppf(1.0 - p) + x).abs() < 1e-6, "asymmetry at {p:e}");
            }
        }
    }

    /// The public constant must be the number the reference names, not merely
    /// a nearby one. Written as text so the literal itself cannot hide a difference.
    #[test]
    fn euler_gamma_carries_the_documented_digits() {
        assert_eq!(format!("{EULER_GAMMA}"), "0.5772156649015329");
    }

    #[test]
    fn the_verdicts_say_exactly_what_they_mean() {
        assert_eq!(Verdict::NoEvidence.as_str(), "no evidence of edge");
        assert_eq!(Verdict::Promising.as_str(), "promising but unproven");
        assert_eq!(Verdict::LooksReal.as_str(), "edge looks real");
        let json =
            serde_json::to_value([Verdict::NoEvidence, Verdict::Promising, Verdict::LooksReal])
                .unwrap();
        assert_eq!(
            json,
            serde_json::json!(["no_evidence", "promising", "looks_real"])
        );
        let back: Vec<Verdict> = serde_json::from_value(json).unwrap();
        assert_eq!(back[2], Verdict::LooksReal);
    }

    #[test]
    fn the_quantile_follows_numpys_linear_rule() {
        let series: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        assert!((quantile_linear(&series, 0.05) - 1.45).abs() < 1e-12);
        assert!((quantile_linear(&series, 0.5) - 5.5).abs() < 1e-12);
        assert!((quantile_linear(&series, 0.95) - 9.55).abs() < 1e-12);
        assert_eq!(quantile_linear(&series, 0.0), 1.0);
        assert_eq!(quantile_linear(&series, 1.0), 10.0);
    }

    /// splitmix64 feeding Box-Muller, then rescaled so the sample mean and sample
    /// standard deviation are exactly what the test asked for. The check's thresholds
    /// are all about those two numbers, so pinning them makes every expectation below
    /// a claim about the statistics rather than about the generator's luck.
    fn next_unit(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gaussian_series(n: usize, mean: f64, sd: f64, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut draws = Vec::with_capacity(n);
        while draws.len() < n {
            let u1 = next_unit(&mut state);
            let u2 = next_unit(&mut state);
            let radius = (-2.0 * (1.0 - u1).ln()).sqrt();
            draws.push(radius * (2.0 * std::f64::consts::PI * u2).cos());
        }
        let sample_mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let spread = (draws
            .iter()
            .map(|value| (value - sample_mean).powi(2))
            .sum::<f64>()
            / (draws.len() as f64 - 1.0))
            .sqrt();
        draws
            .iter()
            .map(|value| mean + (value - sample_mean) * sd / spread)
            .collect()
    }

    #[test]
    fn a_short_or_poisoned_series_is_refused() {
        let cfg = EdgeConfig::default();
        assert_eq!(check_returns(&[0.01; 5], &cfg), Err(EdgeError::TooShort));
        let mut nan = vec![0.01; 9];
        nan.push(f64::NAN);
        assert_eq!(check_returns(&nan, &cfg), Err(EdgeError::NonFinite));
        let mut ruin = vec![0.01; 9];
        ruin.push(-1.0);
        assert_eq!(check_returns(&ruin, &cfg), Err(EdgeError::Ruin));
        assert_eq!(
            check_returns(&[0.01; 20], &cfg),
            Err(EdgeError::ZeroVolatility)
        );
        // Too short is reported before the config is even looked at.
        let mut hostile = cfg;
        hostile.n_trials = 0;
        assert_eq!(
            check_returns(&[0.01; 5], &hostile),
            Err(EdgeError::TooShort)
        );
    }

    #[test]
    fn a_bad_config_is_named_rather_than_mumbled() {
        let series = gaussian_series(120, 0.001, 0.01, 3);
        for bad in [
            |cfg: &mut EdgeConfig| cfg.periods_per_year = 0.0,
            |cfg: &mut EdgeConfig| cfg.periods_per_year = -252.0,
            |cfg: &mut EdgeConfig| cfg.n_trials = 0,
            |cfg: &mut EdgeConfig| cfg.confidence = 1.0,
            |cfg: &mut EdgeConfig| cfg.confidence = 0.0,
            |cfg: &mut EdgeConfig| cfg.risk_free = f64::NAN,
            |cfg: &mut EdgeConfig| cfg.trials_sharpe_std = Some(-1.0),
        ] {
            let mut cfg = EdgeConfig::default();
            bad(&mut cfg);
            assert!(
                matches!(check_returns(&series, &cfg), Err(EdgeError::BadConfig(_))),
                "accepted a bad config: {cfg:?}"
            );
        }
    }

    #[test]
    fn drawdown_is_measured_on_the_compounded_curve() {
        let mut series = vec![0.1, -0.1, -0.05, 0.063, 0.21];
        series.extend([0.0; 6]);
        series.extend([0.01; 4]);
        let report = check_returns(&series, &EdgeConfig::default()).unwrap();
        assert!(
            (report.max_drawdown - (1.0 - 0.9405 / 1.1)).abs() < 1e-12,
            "got {}",
            report.max_drawdown
        );
        assert_eq!(report.longest_drawdown_periods, 3);

        let mut never = vec![0.1];
        never.extend([-0.01; 11]);
        let report = check_returns(&never, &EdgeConfig::default()).unwrap();
        assert_eq!(
            report.longest_drawdown_periods, 11,
            "a run that never recovers still counts"
        );
        assert!(
            (report.max_drawdown - (1.0 - 0.99f64.powi(11))).abs() < 1e-12,
            "got {}",
            report.max_drawdown
        );
    }

    #[test]
    fn a_pure_noise_series_gets_no_evidence() {
        let series = gaussian_series(500, 0.0, 0.01, 11);
        let report = check_returns(&series, &EdgeConfig::default()).unwrap();
        assert_eq!(report.verdict, Verdict::NoEvidence);
        assert!(report.sharpe.abs() < 1e-9, "{}", report.sharpe);
        assert!(
            report.reasons[0].contains("is not significant"),
            "{:?}",
            report.reasons
        );
        assert!(report.summary().starts_with("edge: no evidence of edge"));
    }

    #[test]
    fn a_steady_drift_over_a_long_series_looks_real() {
        let series = gaussian_series(1500, 0.002, 0.01, 5);
        let report = check_returns(&series, &EdgeConfig::default()).unwrap();
        assert_eq!(report.verdict, Verdict::LooksReal, "{:?}", report.reasons);
        assert!(report.sharpe_p < 0.01, "{}", report.sharpe_p);
        assert!(report.psr > 0.99, "{}", report.psr);
        assert_eq!(report.dsr, None, "a single trial needs no deflation");
        assert_eq!(report.n_trials, 1);

        assert_eq!(
            report.sharpe,
            report.sharpe_t / (report.n_obs as f64).sqrt() * ANNUAL_TRADING_DAYS.sqrt()
        );
        assert!(
            (report.sharpe - report.sharpe_t / (report.n_obs as f64 / ANNUAL_TRADING_DAYS).sqrt())
                .abs()
                < 1e-9,
            "sharpe {} vs t {}",
            report.sharpe,
            report.sharpe_t
        );
        assert!(
            (report.kelly_full - report.ann_return / report.ann_vol.powi(2)).abs() < 1e-9,
            "kelly {} ann_return {} ann_vol {}",
            report.kelly_full,
            report.ann_return,
            report.ann_vol
        );
        assert!((report.kelly_half - report.kelly_full / 2.0).abs() < 1e-12);
        assert!(report.es_historical >= report.var_historical);
        assert!(report.var_historical > 0.0);
        assert!(report.es_parametric >= report.var_parametric);
        assert!(report.var_parametric > 0.0);
        assert!(
            report.kurtosis > 2.5 && report.kurtosis < 3.5,
            "{}",
            report.kurtosis
        );
        assert!(report.summary().starts_with("edge: edge looks real"));
    }

    #[test]
    fn many_trials_turn_the_same_series_into_nothing_special() {
        let series = gaussian_series(756, 0.001, 0.01, 17);
        let plain = check_returns(&series, &EdgeConfig::default()).unwrap();
        assert_eq!(plain.verdict, Verdict::LooksReal, "{:?}", plain.reasons);
        assert_eq!(plain.dsr, None);

        let hunted = check_returns(
            &series,
            &EdgeConfig {
                n_trials: 100,
                ..EdgeConfig::default()
            },
        )
        .unwrap();
        assert_ne!(hunted.verdict, Verdict::LooksReal, "{:?}", hunted.reasons);
        let dsr = hunted.dsr.expect("100 trials must deflate");
        assert!(dsr < hunted.psr, "dsr {dsr} vs psr {}", hunted.psr);
        assert_eq!(hunted.sharpe, plain.sharpe, "the series did not change");
        assert!(
            hunted
                .reasons
                .iter()
                .any(|reason| reason.contains("100 trials")),
            "{:?}",
            hunted.reasons
        );
    }

    #[test]
    fn thirty_periods_can_never_be_enough() {
        let series = gaussian_series(30, 0.01, 0.01, 23);
        let report = check_returns(&series, &EdgeConfig::default()).unwrap();
        assert_ne!(report.verdict, Verdict::LooksReal, "{:?}", report.reasons);
        assert!(
            report.psr > 0.99,
            "the noise looks convincing: {}",
            report.psr
        );
        assert!(
            report
                .reasons
                .iter()
                .any(|reason| reason.contains("fewer than 60")),
            "{:?}",
            report.reasons
        );
    }

    #[test]
    fn a_real_but_thin_edge_is_only_promising() {
        let series = gaussian_series(200, 0.0008, 0.01, 29);
        let report = check_returns(&series, &EdgeConfig::default()).unwrap();
        assert_eq!(report.verdict, Verdict::Promising, "{:?}", report.reasons);
        assert!(
            report
                .reasons
                .iter()
                .any(|reason| reason.contains("You need about")),
            "{:?}",
            report.reasons
        );
        assert!(report.summary().contains("promising but unproven"));
    }

    #[test]
    fn the_risk_free_rate_discounts_both_ratios() {
        let series = gaussian_series(500, 0.0005, 0.01, 31);
        let free = check_returns(&series, &EdgeConfig::default()).unwrap();
        let costly = check_returns(
            &series,
            &EdgeConfig {
                risk_free: 0.20,
                ..EdgeConfig::default()
            },
        )
        .unwrap();
        assert!(free.sharpe > 0.0 && costly.sharpe < free.sharpe);
        assert!(costly.kelly_full < free.kelly_full);
        assert_eq!(costly.ann_return, free.ann_return, "costs are not a return");
    }

    #[test]
    fn a_report_survives_a_json_round_trip() {
        let series = gaussian_series(400, 0.001, 0.01, 37);
        let report = check_returns(
            &series,
            &EdgeConfig {
                n_trials: 7,
                ..EdgeConfig::default()
            },
        )
        .unwrap();
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["verdict"], "no_evidence", "{json}");
        assert_eq!(json["n_trials"], 7);
        assert_eq!(json["n_obs"], 400);
        assert_eq!(json["confidence"], 0.95);
        assert!(json.get("min_track_record").is_some(), "{json}");
        assert_eq!(
            json["reasons"].as_array().unwrap().len(),
            report.reasons.len()
        );
        let back: EdgeReport = serde_json::from_value(json).unwrap();
        assert_eq!(back.verdict, report.verdict);
        assert_eq!(back.n_obs, report.n_obs);
        assert_eq!(back.n_trials, report.n_trials);
        assert_eq!(back.confidence, report.confidence);
        assert_eq!(
            back.longest_drawdown_periods,
            report.longest_drawdown_periods
        );
        assert_eq!(back.reasons, report.reasons);
        // Seventeen significant digits do not come back bit-exact through json, so
        // the floats are compared with a tolerance far tighter than any of them means.
        for (field, got, want) in [
            ("ann_return", back.ann_return, report.ann_return),
            ("cagr", back.cagr, report.cagr),
            ("ann_vol", back.ann_vol, report.ann_vol),
            ("sharpe", back.sharpe, report.sharpe),
            ("sharpe_t", back.sharpe_t, report.sharpe_t),
            ("sharpe_p", back.sharpe_p, report.sharpe_p),
            ("psr", back.psr, report.psr),
            ("max_drawdown", back.max_drawdown, report.max_drawdown),
            ("var_historical", back.var_historical, report.var_historical),
            ("es_historical", back.es_historical, report.es_historical),
            ("var_parametric", back.var_parametric, report.var_parametric),
            ("es_parametric", back.es_parametric, report.es_parametric),
            ("skew", back.skew, report.skew),
            ("kurtosis", back.kurtosis, report.kurtosis),
            ("kelly_full", back.kelly_full, report.kelly_full),
            ("kelly_half", back.kelly_half, report.kelly_half),
        ] {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{field}: {got} vs {want}"
            );
        }
        let near = |got: Option<f64>, want: Option<f64>| match (got, want) {
            (Some(a), Some(b)) => (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            (None, None) => true,
            _ => false,
        };
        assert!(
            near(back.dsr, report.dsr),
            "{:?} vs {:?}",
            back.dsr,
            report.dsr
        );
        assert!(
            near(back.min_track_record, report.min_track_record),
            "{:?} vs {:?}",
            back.min_track_record,
            report.min_track_record
        );
    }
}
