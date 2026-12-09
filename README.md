# quant_alpha_lab

**A research lab for cross-sectional equity long-short strategies, built to answer one question honestly:**

> *If a strategy says PASS, would I paper-trade it?*

It goes from raw prices to a dollar- and beta-neutral book, and judges it after costs, on 3 years the model never saw. Every way to fool signal evaluation that I know of has a guard, a test, or a printed warning.

---

## About

**Quentin Le Moal** · PhD in Mathematics (Quantitative Finance), EPFL · Seeking a **Quantitative Researcher** role in Switzerland
📧 qs.lemoal@gmail.com · 🔗 [LinkedIn](https://www.linkedin.com/in/qlemoal/)

> **How to read this repo.** This is a research project, not a product.
> Since stage 04, the code is LLM-generated; the logic and the bug detection are human ([section 12](#12-design-principles)).
> **No performance number on real data is quoted here** ([section 9](#9-status)). The numbers below come from the synthetic market, where the truth is known.

---

## 1. In 30 seconds

The whole process on one visual page: [docs/project_map.html](docs/project_map.html) (open it in a browser).

```
 prices ──> features ──> signals ──> SELECT ──> COMBINE ──> risk model ──> weights ──> BACKTEST ──> CHECKLIST
 (01-02)     (03)         (04)       (05)        (06)         (07)          (08)        (09)         (end)
                                      │           │                                      │
                          is it luck? ┘           └ one honest score        after costs, ┘
                          (bootstrap,               (purged CV,             on the holdout,
                           Romano-Wolf,              out-of-fold)           for every look
                           every trial counted)                             at the holdout
```

| | |
|---|---|
| **Universe** | US equities, daily bars. Yahoo S&P 500 by default; CRSP (with dead stocks) and vendor files supported |
| **Target** | Return over the next 20 trading days, open to open, from the day after the signal |
| **Signals** | Reversal (5 to 20 days), momentum (60 to 252 days, and 12-1), volatility, liquidity, beta. Each has a sign fixed **before** the data is seen |
| **Selection** | Daily rank IC, studentized stationary block bootstrap, Romano-Wolf step-down, Bonferroni over earlier runs |
| **Combination** | Signals averaged by family, then a non-negative Elastic Net with the one-SE rule, tuned by purged and embargoed combinatorial CV (CPCV) |
| **Risk model** | Marchenko-Pastur cleaned correlation, Ledoit-Wolf shrinkage, Louvain clusters |
| **Portfolio** | Dollar- and beta-neutral, cluster caps, 10% volatility target, gross leverage ≤ 4, partial trading toward the target |
| **Costs** | Half-spread + square-root impact + commission + borrow fee on the shorts |
| **Verdict** | A 5-line checklist. All must pass |

---

## 2. Why trust a PASS

A backtest can lie in many ways. Each line below is one of them, and what the lab does about it.

| Danger | Guard | Where |
|---|---|---|
| **Look-ahead**: a feature uses tomorrow's data | Signal at the close of t, trade at the open of t+1, label from the same open. A test cuts the prices at a date and checks that no earlier feature changes | `tests/test_features.py` |
| **Overlapping labels** make a t-stat too large | Studentized block bootstrap. On simulated noise it says "significant" 5% of the time at 5% (Newey-West: 9% to 22%) | `scripts/research/calibrate_tests.py` |
| **Many signals tested**, the best one is lucky | Romano-Wolf over the signals of the run (it uses their real correlation) | stage 05 |
| **Many runs**, you keep the one that worked | Every earlier signal is counted **from the runs folder**, not from memory | `src/evaluation/trials.py` |
| **A signal with no story** | Each family has a prior sign and a paper. A wrong sign or no prior is rejected | `src/signals/priors.py` |
| **Overfit combiner** | Purged and embargoed CPCV, out-of-fold scores, few inputs, non-negative weights, one-SE rule | stage 06 |
| **Holdout reused** until it says yes | The holdout Sharpe range is widened for **every** run that looked at it (Bonferroni) | stage 09 |
| **Sharpe interval too narrow** | Block bootstrap of the daily net returns: fat tails and autocorrelation kept | stage 09 |
| **Costs ignored** | Spread, impact, commission and borrow fee. The Sharpe at 2× costs must stay above 0 | stage 09 |
| **A lucky parameter** | Plot the IC against the window and the horizon: a plateau, not a spike. A window picked from the plot is a new trial | `scripts/research/ic_profile.py` |
| **Factor bet disguised as alpha** | Clusters and unintended styles projected out; the P&L regressed on style portfolios | stages 08, 09 |
| **One lucky test period** | Walk-forward: select and fit again every year | `walk_forward.py` |
| **Market bet disguised as alpha** | Beta-neutral book. The realised beta must be within ±0.1 | stages 08, 09 |
| **Survivorship bias** | Dead stocks supported (CRSP), point-in-time universe, delisting return booked in labels and P&L | `docs/survivorship.md` |
| **The machine itself is broken** | A synthetic market with planted effects must be found; cheating signals (known IC) must be found; placebo signals (pure noise) must be rejected | `docs/synthetic_market.md` |

**The final checklist** (end of `run_experiment.py`, synthetic market):

```
 CHECKLIST: would you paper-trade this?
 [PASS] not luck in the search period   6 signal(s) pass the 3 gates of 05
 [PASS] predicts the holdout            IC +0.071
 [PASS] skill after costs               Sharpe +3.12, range +1.5 to +4.7 (95%, widened for 3 holdout looks)
 [PASS] survives higher costs           Sharpe +2.33 if all costs were twice the assumption
 [PASS] market neutral                  beta +0.03
 [PASS] ALL CHECKS PASS: a candidate for paper trading (live prices, no money) before real money
```

---

## 3. The one rule: no look-ahead

```
 day:       t                t+1                              t+1+h
            |                 |                                 |
 data up to |  features,      | trade at this open              | label ends here
 this close |  signal, weights|                                 |
            +-----------------+---------------------------------+
                              label = log(open[t+1+h]) - log(open[t+1])
```

- A feature at date t uses data up to the **close of t**. Nothing later.
- The trade is at the **open of t+1**. The label starts at the same open. Signal, label and P&L use one clock.
- Labels of neighbour days overlap by h − 1 days. Every test accounts for it: block bootstrap in 05, purge and embargo in 06.

---

## 4. Which number can I trust?

```
 |<──────────── SEARCH (about 20 years) ────────────>|<─ GAP ─>|<──── HOLDOUT (756 dates, 3 years) ────>|
   05 selects signals                                  37 days    never used to select, tune or fit
   06 tunes the Elastic Net, scores out-of-fold        (embargo)  THE NUMBER THAT COUNTS
```

| Period | What the score is | Quote it? |
|---|---|---|
| Search | Out-of-fold. The model never trained on the row, but it trained on blocks before AND after it. Hyper-parameters were picked on these folds. | Only as a development number |
| Gap | Final model, too close to the search period (labels overlap) | No |
| **Holdout** | Final model, on dates it never saw | **Yes** |

- **Why 3 years:** the 95% range of a Sharpe ratio is about ±1.96 / √years: ±1.1 on 3 years, ±2.0 on 1 year.
- **Read the holdout once per idea.** If you change something because of it, it becomes search data. The registry counts each look and widens the range.

---

## 5. Quick start

```bash
git clone https://github.com/qlemoal/quant_alpha_lab.git
cd quant_alpha_lab
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Once per dataset
python scripts/pipeline/01_download_data.py      # Wikipedia + Yahoo (needs network)
python scripts/pipeline/02_etl_prices.py         # clean prices      -> ohlcv.parquet
python scripts/pipeline/02b_build_universe.py    # investable stocks on each date
python scripts/pipeline/03_build_features.py     # features          -> features.parquet

# Once per idea: stages 04 to 09, a new --tag each time
python scripts/pipeline/run_experiment.py --date 2026-12-02 --tag my_idea
python scripts/pipeline/run_experiment.py --date 2026-12-02 --tag my_idea --brief   # numbers and verdicts only

pytest -q                                        # about 300 tests, under a minute
```

**Test the machine before you trust it:**

```bash
python scripts/demos/run_synthetic_reference.py      # synthetic market with planted effects, 02 to 09, compared with golden numbers
python scripts/pipeline/run_experiment.py --date 2026-12-02 --tag cheat_placebo --cheat --placebo
python scripts/demos/survivorship_lab.py             # the same market with and without its dead stocks
```

| Benchmark | What is added | What must happen |
|---|---|---|
| `--placebo` | 20 signals of pure noise (true IC = 0) | 05 rejects them: about 1 in 20 passes a single test at 5% by chance, but the chance that ANY passes Romano-Wolf is below 5% |
| `--cheat` | future return + slow noise, known IC 0.01 to 0.05 | 05 finds the strong ones. Shows what Sharpe a known IC gives after costs |

What to change, where, and in what range: **[docs/user_guide.md](docs/user_guide.md)**. Why each stage exists: **[docs/methodology.md](docs/methodology.md)**.

---

## 6. Stage by stage

Each stage: what it does, **why**, and the **guard** that stops a silent error.

### 01 to 03 · Data and features

```
 Yahoo / CRSP / vendor CSV ──> 02 clean: one row per (ticker, date), open_adj = open × close / close_raw
                                   └──> 02b universe: who was investable on each date (top N by dollar volume)
                                   └──> 03 features: mom{w}, mom252_21 (12-1), vol{w}, beta{w}, log_adv{w}
```

- **Why `open_adj`:** we trade at the open, so the open must be on the same adjusted scale as the close. If not, open-to-open returns jump at each dividend.
- **Why 12-1 momentum** (`mom252_21`): the return from 12 months ago to 1 month ago. The last month is left out because short-term reversal lives there and pulls the other way (Jegadeesh-Titman 1993, Carhart 1997).
- **Guard:** each dropped row is counted by reason. The no-look-ahead test. The script stops on duplicates, bad prices, NaN or inf.

### 04 · Signals

```
 feature ──> clean (NaN, inf → null) ──> transform across the stocks of the SAME date ──> signal
             transforms: zscore_tanh, zscore_clip, rank, decile
```

- **Why cross-sectional:** the book bets on the order of stocks on one date, not on the market level.
- **Guard:** 04 never measures a return prediction. The holdout cannot influence which signals you build.

### 05 · Select: is it luck?

```
 search period only ──> daily rank IC ──> block bootstrap ──> Romano-Wolf ──> × earlier trials ──> ADMITTED if
                                          (one p per signal)  (this run)      (runs folder)         prior ✓, sign ✓, p_all < 5%

 p_all = min(1, p_RW × (K + earlier trials) / K)
```

- **Why a bootstrap:** overlapping labels and slow signals give the IC series memory. Blocks of days keep it.
- **Why Romano-Wolf:** it controls the chance of admitting ANY false signal, and uses the real correlation between signals (less conservative than Bonferroni).
- **Guard:** Newey-West, FDR q-values and the deflated Sharpe are printed as cross-checks. A big disagreement is a warning sign. See [docs/selection.md](docs/selection.md).

### 06 · Combine

```
 admitted signals ──> × prior sign ──> average inside each family ──> non-negative Elastic Net (one-SE rule)
                                       (reversal, momentum, ...)      CPCV: 10 blocks, 2 test blocks = 45 folds
                                                                      purged + embargoed
 output: out-of-fold score (search), final-model score (gap, holdout)
```

- **Why families:** signals of one family are the same bet. 2 to 5 inputs instead of 15 leave little room to overfit.
- **Why non-negative:** the sign was fixed in advance. A negative weight would be a sign learned from the data.
- **Guard:** the holdout labels can be destroyed without changing the model (test).

### 07 · Risk model

```
 252 days of returns ──> correlation ──> Marchenko-Pastur cleaning ──> Ledoit-Wolf ──> Σ = D·C·D
                                  └──> remove the market mode ──> Louvain clusters
```

- **Why:** 500 stocks over 252 days give a noisy correlation matrix. Cleaning keeps the market and sector factors and removes the noise eigenvalues.
- **Guard:** the diagonal of Σ equals the stock variances (test). Shrinkage is checked on a simulation with a known truth.

### 08 · Weights

```
 score ──> raw weights ──> cluster caps (2×) ──> dollar-neutral ──> beta-neutral ──> vol target 10% ──> gross ≤ 4
```

- **Units:** weights are fractions of capital. gross = Σ|w|.
- **Guard:** the stage stops if the book is not dollar-neutral, not beta-neutral, not finite, or above the leverage cap.

### 09 · Backtest

```
 target book ──> trade 25% of the way at the open t+1 ──> weights drift ──> pay costs ──> net returns
                 w_new = w_old + 0.25 × (target − w_old)                    spread + √impact + commission + borrow
```

- **Why partial trading:** a full weekly rebalance traded the book 73× a year and the costs took the whole edge. A target that flips back and forth mostly cancels out. Rate 0.25 = rebalance interval / horizon = 5 / 20 days, a prior, not tuned. On the synthetic holdout: turnover 73× → 14×, net Sharpe +0.4 → +3.3.
- **Dead stocks:** the day after its last row, a dead stock is marked at its last adjusted close (which holds the delisting return). Forward-filled prices are never traded.
- **Guard:** the checklist of [section 2](#2-why-you-can-trust-a-pass).

---

## 7. How the data is stored

```
data/
├── raw/{source}/equities/US/{universe}/daily/      never edited
└── clean/equities/US/{universe}/daily/
    ├── ohlcv/, universe/, features/                shared by all runs
    └── runs/{date}_{tag}/                          one folder per experiment = the trial registry
        ├── signals/        signal_eval/            04, 05
        ├── en_scores/      en_model/               06
        ├── risk_model/     weights/                07, 08
        └── backtest/                               09: metrics.json, equity_curve.png
```

- A new tag keeps the old result. A project hook refuses to overwrite the signals of an existing run.
- **Never delete a run to make a result pass:** the runs folder is the record of every trial and every holdout look.
- Each run saves its provenance: git commit, hash of the inputs, hash of the parameters.

---

## 8. Repository map

```
quant_alpha_lab/
├── config/              paths.py (all paths), constants.py (holdout, embargo), dataset_*.json
├── scripts/
│   ├── pipeline/        01 … 09, run_experiment.py        thin scripts, each with a header diagram
│   ├── demos/           synthetic reference, survivorship lab, inspect_signals
│   └── research/        test calibration, embargo estimation
├── src/
│   ├── data/            download, CRSP, vendors, ETL, synthetic market
│   ├── universe/        point-in-time universe
│   ├── features/        returns, momentum, volatility, adv, beta
│   ├── signals/         transforms, priors, cheat and placebo benchmarks
│   ├── evaluation/      IC, bootstrap, Romano-Wolf, selection, trial registry
│   ├── models/          family and Elastic Net combiners
│   ├── validation/      CPCV, walk-forward
│   ├── risk/            correlation cleaning, covariance, clustering, weights
│   └── portfolio/       backtest engine, costs
├── tests/               about 300 tests, golden synthetic reference
└── docs/                methodology, user_guide, selection, survivorship, synthetic_market, findings
```

Library code not wired into 04 to 09 (tested, kept for later): HRP, ERC, Black-Litterman, cost-aware MVO (`optimization.py`), a GBM combiner with a PBO comparison.

---

## 9. Status

- **Done:** stages 01 to 09 run end to end on the synthetic market, and pass its golden reference.
- **Not done:** a clean run on real survivorship-free data. Earlier real-data outputs came from code with the label bug (section 11) and are not valid.
- **How far to trust a PASS, and what is missing for paper trading:** [docs/trust_review.md](docs/trust_review.md).

**Known limitations** (written down on purpose):

| Limit | Effect |
|---|---|
| Yahoo data holds today's survivors only | Results biased up. Use CRSP for a real result |
| Costs are assumptions (3 bps half-spread, √-impact k = 0.5, 1 bp commission, 50 bps borrow) | The Sharpe at 2× costs is printed and must stay above 0 |
| No financing cost; one flat borrow fee | Hard-to-borrow stocks cost more |
| One holdout path of 3 years | A Sharpe is known to about ±1.1 |
| Tries made outside the runs folder are not counted | Notebooks or deleted runs escape the registry |
| Market = equal-weight mean of the stocks, not the index | Beta is measured against that proxy |
| No size, value, quality or official sectors in the data | Only the market, the clusters and price-based styles are removed or measured |

---

## 10. Testing

`pytest -q` runs about 300 tests in under a minute.

- **A regression test for every bug** of section 11.
- **Simulations with a known truth:** a planted signal the combiner must recover, a known correlation matrix shrinkage must improve, a market with a known beta, a synthetic market with planted effects (golden reference).
- **Calibration:** on pure noise, the selection test is "significant" about 5% of the time at 5%.
- **Edge cases** in `tests/conftest.py`: unsorted panels, IPOs and delistings, one ticker, all-equal values, nulls, ties.

---

## 11. Bugs found by review, and the test that guards each

| # | Where | What was wrong | Effect | Guard |
|---|---|---|---|---|
| 1 | `features/returns.py` | The label shift ran over the whole table, not per ticker | The end of each ticker held the prices of the next one, including the holdout | regression test + `check_labels` in 04 |
| 2 | `performance.py` | Sharpe of overlapping h-day returns annualised with √252 | Sharpe too large by about √h | `test_performance` |
| 3 | `performance.py` | Drawdown on a cumulated sum of overlapping returns | Drawdown wrong by a large factor | `test_performance` |
| 4 | stage 05 | Selection used all dates, holdout included | Holdout leaked into the choice of signals | search-period rule shared with 06 |
| 5 | stage 05 | Newey-West, non-overlapping t, q-value, DSR gates had unknown false-positive rates | Up to 22% false positives at a nominal 5% | `test_bootstrap.py`, `calibrate_tests.py` |
| 6 | stage 06 | One static model scored the whole history | In-sample scores looked too good | out-of-fold scores, `test_en_combiner` |
| 7 | `risk_model.py` | The shrunk correlation was returned as covariance | Volatility target wrong by a large factor | diagonal = variance test |
| 8 | `covariance.py` | Ledoit-Wolf intensity lacked the division by N | Matrix collapsed to the identity | `test_covariance` |
| 9 | `covariance.py` | Wrong OAS formula | Intensity near 0 | test against sklearn |
| 10 | `liquidity.py` | Dollar volume used the dividend-adjusted close | Old liquidity too small for dividend payers | `test_dollar_volume_uses_the_raw_close` |
| 11 | `02_etl_prices.py` | `SELECT DISTINCT` kept rows that differed in one value | Two rows for one (ticker, date) | `test_prices_etl` |
| 12 | `01_download_data.py` | Tickers with a dot not converted | BRK.B and BF.B silently missing | `test_to_yahoo_symbol` |
| 13 | stage 06 | NaN labels passed the null filter | Holdout IC was NaN | `is_not_nan` filters, test |
| 14 | `weights_backtest.py` | The last close of a dead stock (with its delisting return) was never booked | Longs in dying stocks avoided the crash | `test_weights_backtest.py` |
| 15 | stage 09 | Sharpe range: Lo's formula with the annual Sharpe in place of the daily one | Range about 2× too wide at Sharpe 3; iid only | bootstrap, `test_sharpe_se_matches_lo_on_iid_returns` |

---

## 12. Design principles

- **No look-ahead.** One clock for signal, label and P&L.
- **Decide before you look.** Prior signs, cost assumptions, holdout length and trade rate are set before any result.
- **Count everything.** Every signal tried and every holdout look, from the runs folder.
- **Few free parameters.** Rank IC over backtest Sharpe; block lengths from the data (Politis-White); Louvain needs no k; the holdout is never used to select, tune or fit.
- **Fail loudly.** A check stops the run on a broken book or label. It never saves garbage.
- **Thin scripts, tested libraries.** Every number has a unit.

> **On the use of language models.** `correlation_cleaning.py` was written by hand on purpose, to understand every decision.
> Models are used for code generation, discussion, debugging and review. Every design decision is mine.
> Every suggestion is read, questioned and checked against a second implementation or a simulation with a known truth.

---

## 13. Roadmap

- [x] Cost-aware construction: partial trading (turnover 73× → 14× a year on the synthetic holdout)
- [x] Borrow fee on the shorts
- [x] Trial registry: earlier signals and holdout looks counted from the runs folder; bootstrap Sharpe range
- [x] 12-1 momentum
- [ ] Run 01 → 09 on CRSP data and write a results section
- [x] Market, cluster and unintended-style neutrality (08), style attribution (09)
- [x] IC profile tool (window × horizon), overnight / intraday split, walk-forward (`walk_forward.py`)
- [x] ML signals in the walk-forward (OLS, Elastic Net, GBM, small neural net) and a non-linear synthetic market
- [ ] Size, value and sector factors (needs CRSP / Compustat)
- [ ] Marginal value of a new signal against the existing book
- [ ] Index as market proxy for beta

---

## 14. References

| Area | Reference |
|---|---|
| Momentum and reversal | Jegadeesh (1990) · Jegadeesh & Titman (1993) · Carhart (1997) |
| Multiple testing | Romano & Wolf (2005), *Econometrica* 73(4) · Harvey, Liu & Zhu (2016), *RFS* 29(1) · Benjamini & Hochberg (1995) |
| Bootstrap | Politis & Romano (1994) (stationary bootstrap) · Politis & White (2004) (block length) |
| Sharpe uncertainty | Lo (2002), *FAJ* 58(4) · Bailey & López de Prado (2014) (deflated Sharpe) |
| Purged CV, CPCV | López de Prado (2018), *Advances in Financial Machine Learning* |
| Random matrix theory | Marchenko & Pastur (1967) · Laloux, Cizeau, Bouchaud & Potters (1999), *PRL* 83(7) |
| Shrinkage | Ledoit & Wolf (2003, 2004) · Chen, Wiesel, Eldar & Hero (2010) (OAS) |
| Clustering | Blondel et al. (2008) (Louvain) |
| Trading costs | Almgren & Chriss (2000) · Gârleanu & Pedersen (2013), *JF* 68(6) |
| Anomalies | Ang, Hodrick, Xing & Zhang (2006) · Frazzini & Pedersen (2014) · Amihud (2002) |
