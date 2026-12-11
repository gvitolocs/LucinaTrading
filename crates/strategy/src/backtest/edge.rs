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

/// Probability of a true positive Sharpe required for `Verdict::LooksReal`.
pub const REAL_PROB: f64 = 0.975;
/// Probability of a true positive Sharpe required for `Verdict::Promising`.
pub const PROMISING_PROB: f64 = 0.80;
/// Below this many observations an edge can never be declared real.
pub const MIN_OBS: usize = 60;
/// Two-sided significance level the t-statistic is read against.
pub const SIGNIFICANCE: f64 = 0.05;
/// Euler-Mascheroni constant, used by the expected maximum of `n` draws.
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

const SQRT_2: f64 = 1.414_213_562_373_095_1;
const SQRT_2PI: f64 = 2.506_628_274_631_000_2;
const TWO_OVER_SQRT_PI: f64 = 1.128_379_167_095_512_6;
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

#[cfg(test)]
mod tests {
    use super::*;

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
            (2.5, 0.993_790_334_674_223_9),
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
            (-1.0, 1.842_700_792_949_714_9),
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
            assert!(p >= 0.0 && p <= 1.0, "cdf({x}) = {p}");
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
}
