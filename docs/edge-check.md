# The edge check

Every backtest report carries a statistical verdict on its own equity curve, so a
good-looking Sharpe cannot be read as a good strategy without the numbers that say
otherwise. It lives in `crates/strategy/src/backtest/edge.rs` and runs inside
`backtest::run`, over the same daily returns `sharpe_ratio` measures.

## What appears in a report

`edge` holds the whole measurement; when the check refuses the series,
`edge_unavailable` holds the reason instead and `edge` is absent.

| Field | Meaning |
| --- | --- |
| `n_obs`, `n_trials` | returns judged, strategies tried before this one |
| `ann_return`, `cagr`, `ann_vol` | annualised mean, compounded growth, volatility |
| `sharpe`, `sharpe_t`, `sharpe_p` | annualised Sharpe, its t-statistic, its two-sided p |
| `psr` | probability the true Sharpe is above zero |
| `dsr` | the same, after discounting the best of `n_trials` lucky draws |
| `min_track_record` | periods this Sharpe would need to clear the confidence bar |
| `max_drawdown`, `longest_drawdown_periods` | worst peak-to-trough fall, and how long under water |
| `confidence`, `var_historical`, `es_historical` | the tail level, and the loss seen at and beyond it |
| `var_parametric`, `es_parametric` | the same two under a normal assumption |
| `skew`, `kurtosis` | shape of the return distribution, raw kurtosis (3 = normal) |
| `kelly_full`, `kelly_half` | leverage the sample justifies, and the usual half of it |
| `verdict`, `reasons` | `no_evidence` / `promising` / `looks_real`, and the sentences behind it |

`BacktestReport::headline()` keeps its original text and appends a one-line summary:
`edge: promising but unproven (PSR 84%, DSR n/a, min track record 273 of 120 periods,
half Kelly 1.4x)`.

## Tuning

`BacktestSetup::with_edge` takes an `EdgeConfig`: `periods_per_year` (252),
`n_trials` (1 — how many strategies were tried before this one was kept),
`trials_sharpe_std` (estimated from the sample unless measured), `risk_free` (0),
`confidence` (0.95). A verdict of `looks_real` requires a positive Sharpe, `psr` and
`dsr` both at least 97.5%, at least 60 observations and a track record long enough for
the observed Sharpe. Between 80% and that bar it says `promising`.

## Provenance and limits

Ported from <https://github.com/51bodila/quant-trading-math> (`qtmath/check.py`, MIT
licence) — the normal-distribution helpers, PSR and minimum track record from Bailey &
Lopez de Prado, *The Sharpe Ratio Efficiently* (2012), and the deflated Sharpe ratio
from Bailey & Lopez de Prado, *The Deflated Sharpe Ratio: Correcting for Selection Bias,
Backtest Overfitting and Skill* (2014). It is a statistical check, not proof: it cannot
see look-ahead bias in the rules, costs that were never charged, or a regime that has
since changed.
