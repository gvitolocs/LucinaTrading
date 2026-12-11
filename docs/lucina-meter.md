# The Lucina meter

One gauge per market, from strong sell to strong buy, with every signal that produced it
visible underneath. It lives in `crates/strategy/src/meter.rs` and reads archived bars only:
it informs a decision, it never places one. Nothing in it touches the broker, the network or
the journal, and each subcommand ends with that statement on its own line.

The blend happens in `meter.rs:892` (`read`). The rules it consults live in
`crates/strategy/src/registry.rs` — the trait at `registry.rs:86`, the registry at
`registry.rs:459`, the tester at `registry.rs:590`.

## The three components

`read` measures three things and combines them by fixed weights. The weights are constants
(`meter.rs:42`–`46`) that a `MeterConfig` may change:

| Component | Weight | What it asks |
| --- | --- | --- |
| technical rating | 0.40 | TradingView's Technical Ratings score, reproduced vote for vote |
| strategy consensus | 0.40 | what the selected rules would be doing right now, each as loud as its own proven edge |
| regime | 0.20 | whether there is a trend here worth following at all |

The score is the weighted mean, renormalised over the weights present:

```
score = Σ component.score × component.weight
        ÷ Σ component.weight
```

so dropping one component to zero weight rescales the rest instead of silently damping the
gauge. The label follows TradingView's published bands (`meter.rs:160`):

| Score | Label |
| --- | --- |
| above 0.5 | strong buy |
| 0.1 to 0.5 | buy |
| −0.1 to 0.1 | neutral |
| −0.5 to −0.1 | sell |
| below −0.5 | strong sell |

## The technical rating

Reproduced exactly as TradingView documents it: every indicator votes −1, 0 or +1, a group's
rating is the mean of its votes, and the summary is the mean of the two groups.

The moving-average group holds fifteen votes. Each of the six windows
(10, 20, 30, 50, 100, 200) votes +1 while it sits below the close and −1 while it sits above
it, for both SMA and EMA; then Ichimoku (9/26/52, displaced 26), VWMA 20 and Hull MA 9.
Ichimoku votes only on its four-line statement — base below the close, conversion above base,
span A above span B, close above span A is +1, mirrored is −1, mixed is 0 — and never on the
price/average comparison the others use.

The oscillator group holds eleven votes with the published thresholds:

| Indicator | +1 when | −1 when |
| --- | --- | --- |
| `rsi(14)` | under 30 and rising | over 70 and falling |
| `stoch(14,3,3)` | %K under 20 and crossing above %D | %K over 80 and falling through %D |
| `cci(20)` | under −100 and rising | over 100 and falling |
| `adx(14)` | over 20, +DI over −DI, and rising | over 20, −DI over +DI, and rising |
| `ao(5,34)` | positive and rising | negative and falling |
| `momentum(10)` | rising | falling |
| `macd(12,26,9)` | line above signal | line below signal |
| `stochrsi(14,14,3,3)` | %K under 20, above %D, close under the 50-bar average | %K over 80, under %D, close over the 50-bar average |
| `williamsR(14)` | under −80 and rising | over −20 and falling |
| `bullBear(13)` | close over the average, bear line negative and rising | close under the average, bull line positive and falling |
| `uo(7,14,28)` | under 30 | over 70 |

## The strategy consensus

Each selected rule states its stance on the last bar — `enter` (+1), `hold` (0), `stay out`
(−1) — and the weight of its voice comes from the edge check run over that rule's own
backtest on this symbol (`meter.rs:706`): a verdict of `looks_real` counts 1.0, `promising`
0.5, `no_evidence` 0.1. So a rule whose numbers are strong moves the gauge, and a rule that
has never proved anything barely speaks.

A rule is also only allowed to speak at all when it has something behind the claim
(`meter.rs:722`): either its backtest could be judged on these bars, or it is asking to be in.
A `stay out` from a rule too short in history to have traded is not an opinion about the
market — counting it would turn ignorance into a sell signal, amplified by the renormalised
mean. It is left out, and the reading's confidence falls instead.

## What the consensus is charged

Every consensus backtest pays a venue fee and slippage, because a rule judged at zero cost is
judged in a market that does not exist. The defaults are documented constants —
`DEFAULT_FEE_BPS` 25.0 and `DEFAULT_SLIPPAGE_BPS` 5.0 (`meter.rs:64`, `meter.rs:69`), per side
— carried by `MeterConfig::default()` and by both subcommands' `--fee-bps` and
`--slippage-bps`, so an ordinary call is a priced call and the report prints what it charged.

Zero is still available and still means exactly what it says, but only when it is asked for:
passing `--fee-bps 0 --slippage-bps 0` buys a frictionless backtest, and the report then says
out loud that it granted one, since a free curve flatters every rule on the page.

The charge is not decoration. On the 320-bar market below, the baseline's single trade earns
3.5% at 25+5 bps a side instead of 4.0% at 10 bps and no slippage, the MACD rule's four trades
fall from 2.2% to 0.4%, and Donchian's five from −8.0% to −10.0% — two of its ten points of
loss are friction alone. A rule whose edge lives inside that gap has no edge; it has a fee
assumption.

## The regime

Two votes, and they must agree (`meter.rs:782`): +1 when the close is above its 200-bar
average and ADX is over 20, −1 when the close is below it and ADX is over 20, 0 otherwise.
A market can be above its average and still be directionless; the meter says so rather than
calling that a buy.

## Withheld votes, and confidence

An indicator that has not seen enough bars reports no value at all: it is *withheld*, left
out of its group's mean instead of counted as neutral, and charged to the reading's
confidence — the answered share of all votes, weighted the same way as the score. An
eleven-bar history answers four of its thirty-four votes — three of the fifteen averages (the
ten-bar SMA and EMA and Hull) and one of the eleven oscillators (momentum), while the six
rules and both regime lines have nothing to say at all — and prints 6% confidence. That is the
honest reading of a gauge built on eleven closes, and the label beside it says "sell" on the
strength of those four votes, which is exactly why the number follows the gauge.

Nothing reads a bar that has not happened yet. Every function takes the bar index and slices
its history to `..=index` before computing, so the future is not merely unused but
unreachable; the tests pin it by measuring bars 199, 240 and 298 of a 300-bar climb twice —
once with the whole series and once with only the prefix — and requiring identical readings.

One subtlety is worth naming, because it was found by a test rather than by reading. An
exponential average of a flat series lands around 1e-16 above itself, and voting on that hair
of rounding moves a group by 0.07 over nothing while printing "ema(30) of 100.00 is above the
close of 100.00" as the reason. Comparisons against a price therefore ignore a tolerance of
1e-12 × price (`meter.rs:247`), which is far below any tick a market can make and far above
any float noise.

## From the command line

```
lucina-trading meter --symbol SAMPLEd_EQ --mybook <path>
```

```
SAMPLEd_EQ  neutral  [----------+*---------]  score +0.088  confidence 93%
as of          2025-11-16, close 117.0248, 320 bars read
costs          consensus backtests charged fee 25.0 bps and slippage 5.0 bps per side (--fee-bps, --slippage-bps)
technical rating  +0.388  weight 0.40  (moving averages +0.867, oscillators -0.091)
  sma(10)          +1  sma(10) of 115.01 is below the close of 117.02
  sma(20)          +1  sma(20) of 111.98 is below the close of 117.02
  sma(30)          +1  sma(30) of 110.96 is below the close of 117.02
strategy consensus -0.667  weight 0.40
  bnf-baseline     -1  BNF baseline says stay out; the check calls it promising but unproven, so the vote counts 0.5: 3.5% return over 1 trades, Sharpe 1.06
  sma-cross        -1  Moving-average cross says stay out; the check calls it no evidence of edge, so the vote counts 0.1: -7.7% return over 3 trades, Sharpe -1.67
  rsi2-reversion   -1  Two-day washout reversion says stay out; the check calls it no evidence of edge, so the vote counts 0.1: -7.6% return over 2 trades, Sharpe -1.50
regime            +1.000  weight 0.20
  sma(200)         +1  the close of 117.02 is above the 200-bar average of 108.01
  adx(14)          +1  ADX at 34.8 says this is a rising trend
disclaimer     A statistical reading of past prices, not advice. It cannot see news, fees or what happens next.
note           read-only: no order placed or prepared, no network, no journal write
```

That reading is a fair illustration of why the gauge is not the label. The price sits above
fifteen averages and in a rising trend, and the meter still says *neutral*, because the rules
that would have traded it are out of the market and one of them has a promising curve behind
it. The human report prints, per component, the first three votes that took a side — a
neutral reading is not a reason an operator needs — and states plainly when a component could
measure nothing at all. `--json` prints every vote, including the withheld ones
(`"value": null` and the reason it could not answer).

`--strategies sma-cross,macd-trend` narrows the consensus to the rules you name and refuses
an id the registry does not hold, listing the ones it does.

`lucina-trading strategies` lists the registry, and with `--symbol` plays every rule over the
archived bars:

```
SAMPLEd_EQ: 6 rules over 320 bars, fee 25.0 bps, slippage 5.0 bps
rule              return     maxDD  Sharpe  trades      now  edge
bnf-baseline        3.5%      1.8%    1.06       1 stay out  promising but unproven
bnf-crypto          0.0%      0.0%    0.00       0 stay out  the series never moves, so no Sharpe can be measured
sma-cross          -7.7%     11.9%   -1.67       3 stay out  no evidence of edge
rsi2-reversion     -7.6%     11.1%   -1.50       2 stay out  no evidence of edge
donchian          -10.0%     20.2%   -0.63       5 hold  no evidence of edge
macd-trend          0.4%      7.7%    0.09       4 enter  no evidence of edge
```

The tester is deliberately plain: long-only, all-in/all-out, one position at a time, a stance
formed at bar *t*'s close filled at bar *t + 1*'s open, so no curve contains a profit the
rule could not have had. Fee and slippage are charged on both sides of every round trip.
Annualisation comes from the cadence the bars themselves show
(`backtest::periods_per_year_of`), and the edge column is the same check `backtest` reports —
see [the edge check](edge-check.md).

## Sources and limits

The technical rating is TradingView's documented method, from their Technical Ratings support
article (43000614331), including its indicator lengths, vote thresholds and label bands. The
edge weights come from `crates/strategy/src/backtest/edge.rs`, ported from Bailey & Lopez de
Prado's PSR and deflated-Sharpe work. The indicators in `crates/strategy/src/indicators.rs`
are the standard textbook constructions: Wilder's RSI and ADX, an SMA-seeded EMA, Hull's MA,
the ultimate and awesome oscillators as their authors published them.

It is a statistical reading of past prices, which is what its own disclaimer says:

> A statistical reading of past prices, not advice. It cannot see news, fees or what happens
> next.

A high score is not a reason to buy. The gauge cannot see an announcement, a delisting, a fee
schedule or a regime that changed last week; it cannot see that a rule was fitted to the very
bars it is scored on. Read the reasons, not the label.

The disclaimer's "cannot see fees" is meant precisely. The technical rating and the regime read
closes, highs, lows and volume and nothing else, so they are blind to every cost. The consensus
does charge the costs above — but it charges an assumption, not the venue's real schedule: your
tier, your fill and your FX conversion will differ from 25 and 5 bps, and `--fee-bps` and
`--slippage-bps` exist so the reading can be made with your numbers instead of these.
