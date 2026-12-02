# quant_alpha_lab

**A research framework for cross-sectional equity long-short strategies.**
It goes from raw data to a risk-managed, dollar-neutral portfolio. It reports the result after trading costs, on dates the model never saw.

Each stage is one script. Each script reads files and writes files.
Every run has a `run_id` and can be reproduced.
The logic is in tested library modules (`src/`). The scripts only call them, in order.

> **How to read this repo.** This is a research project, not a finished product.
> LLMs are used since step 04 of the pipeline. Now code is LLM-generated, but logic and bug-detection are human-generated.
> They are listed in [section 11](#11-bugs-found-by-review-and-the-test-that-guards-each), each with the test that guards it.
> The data has known limits for now ([section 10](#10-known-limitations)). Read them before you trust a number.
> **No performance number is quoted in this README.** Run the pipeline and read the holdout block ([section 5](#5-quick-start)).

---

## About

**Quentin Le Moal** · PhD in Mathematics (Quantitative Finance), EPFL · Seeking a **Quantitative Researcher** role in Switzerland
📧 qs.lemoal@gmail.com · 🔗 [LinkedIn](https://www.linkedin.com/in/qlemoal/)

---

## 1. What this project does

| Question | Answer |
|---|---|
| Universe | S&P 500 members, daily bars, 2000 to 2026 (Yahoo Finance) |
| Prediction target | Return over the next h = 20 trading days, open to open, one day after the signal |
| Signals | Momentum, volatility, liquidity (beta available), each with a cross-sectional transform |
| Selection | Rank IC, studentized block bootstrap, Romano-Wolf family-wise error control (Newey-West, FDR, deflated Sharpe as cross-checks) |
| Combination | Elastic Net, tuned by Combinatorial Purged CV, scored out-of-fold, checked on a holdout |
| Risk model | Marchenko-Pastur cleaned correlation, Ledoit-Wolf shrinkage, Louvain clusters |
| Portfolio | Dollar-neutral, cluster caps, 10% volatility target, leverage cap |
| Backtest | Trade at the next open, weights drift, spread + square-root impact + commission |
| Headline number | Net Sharpe on the **holdout**, with its 95% interval |

---

## 2. The pipeline at a glance

Each stage, with the question it answers and the file it writes:

```mermaid
flowchart LR
    subgraph DATA["DATA"]
        direction TB
        A["01 Download<br/>Which stocks? Which prices?<br/>raw CSV"]
        B["02 ETL<br/>One clean price table?<br/>ohlcv.parquet"]
        C["03 Features<br/>What is known at each close?<br/>features.parquet"]
        A --> B --> C
    end
    subgraph RESEARCH["RESEARCH"]
        direction TB
        D["04 Signals<br/>Which candidates do we test?<br/>signals.parquet"]
        E["05 Evaluate<br/>Which carry information?<br/>selected_signals.json"]
        F["06 Combine<br/>One honest score?<br/>en_scores.parquet"]
        D --> E --> F
    end
    subgraph PORTFOLIO["PORTFOLIO"]
        direction TB
        G["07 Risk model<br/>How do stocks move together?<br/>cov, clusters"]
        H["08 Weights<br/>How much long or short?<br/>weights.parquet"]
        I["09 Backtest<br/>What after costs?<br/>metrics.json"]
        G --> H --> I
    end
    DATA --> RESEARCH --> PORTFOLIO
```

| Stage | Script |
|---|---|
| 01 | `scripts/pipeline/01_download_data.py` |
| 02 | `scripts/pipeline/02_etl_prices.py` |
| 03 | `scripts/pipeline/03_build_features.py` |
| 04 to 09 | `scripts/pipeline/04_generate_signals.py` … `09_run_backtest.py` |
| 04 to 09 in one command | `scripts/pipeline/run_experiment.py` |

---

## 3. The one rule: no look-ahead

```mermaid
flowchart LR
    A["Close of day t<br/>data known"] --> B["Features and<br/>signal S(t)"]
    B --> C["Weights w(t)"]
    C --> D["Open of day t+1<br/>TRADE (entry)"]
    D --> E["Open of day t+1+h<br/>EXIT"]
```

```
 day:       t                t+1                              t+1+h
            |                 |                                 |
 data up to |  features,      | trade at this open              | label ends here
 this close |  signal, weights|                                 |
            +-----------------+---------------------------------+
                              label = log(open[t+1+h]) - log(open[t+1])
```

- A feature at date t uses data up to the **close of t**. Nothing later.
- The trade is at the **open of t+1**. The label starts at the same open.
- Signal, label and profit use the same clock. A test cuts the prices at a date and checks that no earlier feature changes (`tests/test_features.py`).
- Labels of two neighbour days overlap by h − 1 days. Every statistic in this repo accounts for it (Newey-West lag, non-overlapping Sharpe, purge and embargo).

---

## 4. Which number can I trust?

```mermaid
flowchart LR
    S["SEARCH period<br/>stage 05 selects signals<br/>stage 06 tunes the Elastic Net<br/>scores are out-of-fold"] --> G["GAP<br/>37 days<br/>(embargo)"] --> H["HOLDOUT<br/>last 756 dates (3 years)<br/>never used to select,<br/>tune or fit"]
```

| Period | What the score is | Can I quote a result from it? |
|---|---|---|
| Search | Out-of-fold. The model that scored a row never trained on it, but it trained on blocks BEFORE and AFTER the row. Not what you could have traded live. | Only as a development number. Alpha and l1_ratio were picked on these folds. |
| Gap | Final model. Too close to the search period (labels overlap). | No. |
| **Holdout** | Final model, on dates it never saw. | **Yes. This is the number.** |

Stage 09 prints the holdout block. No parameter is changed because of what the holdout shows.
The holdout length is `HOLDOUT_DATES` in `config/constants.py` (756 dates, 3 years): the 95% interval of a Sharpe ratio is about +-1.96 / sqrt(years), so +-1.1 on 3 years (it was +-2.2 with the old 200 dates). Set it once, before the first real run.

---

## 5. Quick start

```bash
git clone https://github.com/qlemoal/quant_alpha_lab.git
cd quant_alpha_lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/pipeline/01_download_data.py      # Wikipedia + Yahoo, one CSV per ticker (needs network)
python scripts/pipeline/02_etl_prices.py         # ohlcv.parquet
python scripts/pipeline/03_build_features.py     # features.parquet

# Stages 04 to 09 in one command, one experiment (stops at the first failure):
python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default

# Part of the chain:
python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default --from 07
python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag default --only 09

pytest -q                                        # unit and regression tests, a few seconds
```

### Survivorship-free data (dead companies, point-in-time universe)

Yahoo gives only today's survivors. The fix needs data of the dead companies (CRSP through WRDS is free with an EPFL account).
The code side is ready: `01_import_crsp.py`, `02b_build_universe.py` (universe rule + audit verdict), and the labels of stage 04
keep the crash of a dying stock. See [docs/survivorship.md](docs/survivorship.md).

```bash
python scripts/demos/survivorship_lab.py            # about 5 min: the same market with and without its dead stocks
```

### Synthetic market (same data on every machine)

```bash
python scripts/demos/run_synthetic_reference.py     # fake market with known effects, stages 02 to 09, PASS/FAIL table
```

See [docs/synthetic_market.md](docs/synthetic_market.md). The real data are never touched.

### Benchmarks: cheating signals and placebo signals

Two options test the pipeline itself, with signals whose true strength is **known**:

```bash
python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag placebo --placebo           # 20 signals of pure noise
python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag cheat --cheat               # future return + noise
python scripts/pipeline/run_experiment.py --date 2026-11-07 --tag cheat_placebo --cheat --placebo
```

| Option | What is added | What it checks |
|---|---|---|
| `--placebo` | `PLACEBO_COUNT` signals of pure noise (true IC = 0, no return used) | Stage 05 must select none of them. Stage 06 must give them no weight. About 1 in 20 may look significant at the 5% level by chance. |
| `--cheat` | signals built from the **future** return plus noise, with a known IC (`CHEAT_SIGNALS`: 0.01, 0.02, 0.03, 0.05) | Does the chain find a signal of a known strength, and what Sharpe does it give after costs? |

- Edit `CHEAT_SIGNALS`, `PLACEBO_COUNT` and the noise persistence in `04_generate_signals.py`. Typical real signal: IC 0.02.
- The tag **must** contain `cheat` or `placebo`, so that a benchmark run never replaces a real run.
- A cheat run is a sanity check of the chain. It is **not** a strategy: it uses the future.
- The noise of every signal is independent (`src/signals/cheat.py`, tested). With a shared noise, a linear model could cancel it and rebuild the future return.
- The noise changes slowly (`CHEAT_NOISE_DAYS = 20`, placebos 1 to 60 days), like a real signal. With a new noise every day, the signal would reshuffle daily and look too significant.
- Stage 05 prints how many placebos were selected, and how the real signals' selection changes with and without the benchmarks (an FDR step lets more weak signals pass when sure signals are in the family). Stage 06 prints the share of the score variance by group.

Read the **HOLDOUT** block printed by stage 09. It gives the net Sharpe, its 95% interval, the annual return, the drawdown, the market beta and the Sharpe at higher costs.

---

## 6. Stage by stage

Each stage has a diagram (what happens), a **why**, and a **guard** (what stops a silent error).
The formulas and the reasoning are in [docs/methodology.md](docs/methodology.md).

### 01 · Download

```mermaid
flowchart LR
    A["Wikipedia<br/>S&P 500 table"] --> B["BRK.B → BRK-B"] --> C["Yahoo<br/>3 tries each"] --> D["one CSV<br/>per ticker"]
    C --> E["failure list<br/>in config.json"]
```
- **Why:** Yahoo wants a dash in the share class. Without the fix, BRK.B and BF.B are silently missing.
- **Guard:** the script stops if more than 5% of the tickers fail. A network problem never gives a silent half-universe.

### 02 · ETL

```mermaid
flowchart LR
    A["raw CSVs"] --> B["read as text"] --> C["drop bad rows<br/>(counted)"] --> D["one row per<br/>(ticker, date)"] --> E["open_adj =<br/>open × close / close_raw"]
```
- **Why `open_adj`:** we trade at the open. The open must be on the same adjusted scale as the close. If not, open-to-open returns jump at each dividend.
- **Guard:** each removed row is counted by reason (unreadable, price or volume ≤ 0, duplicate). Nothing is dropped in silence.

### 03 · Features

```mermaid
flowchart LR
    A["ohlcv"] --> B["log return"]
    B --> C["mom 5…252"]
    B --> D["vol 5…252"]
    B --> E["beta 60, 252"]
    A --> F["close_raw × volume<br/>= dollar volume"] --> G["log_adv 5…252"]
```
- **Why `close_raw`:** dollars traded = split-adjusted close × split-adjusted volume. The dividend-adjusted close understates old dollar volume.
- **Guard:** no-look-ahead test. The script stops on duplicate rows, bad prices, NaN or inf.

### 04 · Signals

```mermaid
flowchart LR
    A["feature"] --> B["clean<br/>NaN, inf → null"] --> C["transform across the stocks<br/>of the SAME date"] --> D["signal column"]
    A --> E["labels fwdret 1, 5, 10, 20"]
```
- **Transforms:** `zscore_tanh`, `zscore_clip`, `rank`, `decile`.
- **Why cross-sectional:** the strategy bets on the order of stocks on one date, not on the market level.
- **Guard:** stage 04 never measures return prediction (no IC, no Sharpe). The holdout cannot influence which signals you build. A check proves that no label crosses from one ticker to the next.

### 05 · Evaluate

```mermaid
flowchart LR
    A["signals<br/>(search period)"] --> B["daily<br/>Spearman IC"] --> C["studentized block bootstrap<br/>one p per signal"] --> D["Romano-Wolf<br/>+ earlier trials"] --> F["admitted<br/>prior, sign, p_all < 5%"]
```
- **Why a bootstrap:** labels of consecutive days overlap by h − 1 days, and slow signals add memory. On simulated data Newey-West says "significant" 9% to 22% of the time at a nominal 5%; the block bootstrap keeps 5% (`scripts/research/calibrate_tests.py`).
- **Why Romano-Wolf:** it controls the chance of admitting ANY false signal and uses the real correlation between signals. The signals of earlier runs are counted from the runs folder (`src/evaluation/trials.py`), so a forgotten try still counts.
- **Guard:** Newey-West, the FDR rules and the deflated Sharpe are printed as cross-checks. Selection uses the search period only. See [docs/selection.md](docs/selection.md).

### 06 · Combine

```mermaid
flowchart TB
    A["selected signals"] --> B["standardise"] --> C["weight by (1 − q)"] --> D["Elastic Net<br/>CPCV: 45 folds"]
    D --> E["out-of-fold score<br/>(search period)"]
    D --> F["final model<br/>fit on search period"] --> G["gap and holdout score"]
```
- **Why out-of-fold:** a model that scores the data it trained on gives a score that looks too good.
- **Guard:** the holdout labels can be destroyed without changing the model (test).

### 07 · Risk model

```mermaid
flowchart LR
    A["252 days<br/>of returns"] --> B["correlation"] --> C["Marchenko-Pastur<br/>cleaning"] --> D["Ledoit-Wolf<br/>shrinkage"] --> E["Σ = D·C·D"]
    B --> F["Louvain<br/>clusters"]
```
- **Why:** 500 stocks over 252 days give a noisy correlation matrix. Cleaning keeps the market and sector factors and removes noise.
- **Guard:** the diagonal of Σ equals the stock variances (test). Shrinkage is checked on a simulation with a known truth.

### 08 · Weights

```mermaid
flowchart LR
    A["score"] --> B["raw weights"] --> C["cluster caps<br/>2×"] --> D["neutralise<br/>long = short"] --> G["beta-neutral<br/>beta' w = 0"] --> E["vol target<br/>10%"] --> F["leverage<br/>cap 4"]
```
- **Units:** weights are fractions of capital. gross = Σ|w|. gross 1 = 50% long + 50% short.
- **Beta-neutral:** the book has zero exposure to the equal-weight market (feature `beta252`, shrunk toward 1).
- **Guard:** the stage stops if the book is not dollar-neutral, not beta-neutral, not finite, or above the leverage cap.

### 09 · Backtest

```mermaid
flowchart LR
    A["weights<br/>(signal date)"] --> B["trade at<br/>open t+1"] --> C["weights drift<br/>until next rebalance"] --> D["costs on<br/>the change"] --> E["net returns<br/>and metrics"]
```
- **Costs:** half-spread + square-root market impact + commission.
- **Dead stocks:** the day after its last row, a dead stock is marked at its last adjusted close (which holds the delisting return). Forward-filled prices are never traded.
- **Alpha:** the return after the market exposure, with a Newey-West t-stat, and a year-by-year table.
- **Guard:** the Sharpe uses √(252/h) for h-day returns. The drawdown uses a compounded curve. Both were wrong in an earlier version.

---

## 7. How the data is stored

```
data/
├── raw/yfinance/equities/US/SP500/daily/ohlcv/*.csv      immutable, as downloaded
└── clean/equities/US/SP500/daily/
    ├── ohlcv/         ohlcv.parquet            one file, shared by all runs
    ├── features/      features.parquet         one file, shared by all runs
    └── runs/{run_id}/                          one folder per experiment
        ├── signals/                            signals.parquet, config.json
        ├── signal_eval/                        ic_summary, ic_decay, fdr_report, selected_signals.json
        ├── en_scores/                          en_scores.parquet
        ├── en_model/                           model.json, stability.parquet
        ├── risk_model/                         cov, corr_clean, clusters, summary.json
        ├── weights/                            weights.parquet, weights_diag.parquet
        └── backtest/                           returns, trades, metrics.json, equity_curve.png
```

- `run_id = {date}_{tag}`, for example `2026-11-07_default`. A new tag keeps the old result.
- To delete an experiment, delete `runs/{run_id}/`. It still counts as a trial if you used its result to choose anything.
- Each run saves its provenance: git commit, hash of the input file, hash of the parameters.
- Raw data is never edited. Parquet files are git-ignored. Small JSON summaries can be committed.

---

## 8. Repository map

```
quant_alpha_lab/
├── config/                  paths.py (all paths in one place), constants.py
├── scripts/
│   ├── pipeline/            01 … 09, run_experiment.py      thin scripts, heavy comments
│   ├── research/            standalone research scripts
│   ├── archive/             old scripts, kept for reference
│   └── demos/               inspect_signals.py, GBM vs EN (PBO), coefficient stability
├── src/
│   ├── data/                download.py, prices_etl.py                       stages 01, 02
│   ├── features/            returns, momentum, volatility, adv, beta         stage 03
│   ├── signals/             combine, normalize, ranking, signal_pipeline,    stage 04
│   │                        cheat (benchmark signals: known IC, placebo)
│   ├── evaluation/signals/  ic/, FDR.py, performance.py, report.py,          stage 05
│   │                        benchmarks.py (reads cheat and placebo signals)
│   ├── validation/          cpcv.py (+ PBO), walk_forward_cv.py
│   ├── models/              elastic_net_combiner.py (06), gbm_combiner.py
│   ├── risk/                risk_model, covariance, correlation_cleaning,    stages 07, 08
│   │                        clustering, portfolio_construction, weights_pipeline
│   ├── portfolio/           weights_backtest.py (09), costs.py,
│   │                        backtest.py, optimization.py (library, see below)
│   └── utils/               helpers, panels, stats
├── tests/                   unit tests, regression tests, edge-case fixtures
└── docs/                    methodology.md, findings.md, tips_and_tricks.md
```

**Library modules that are not in the main pipeline** (tested pieces, not wired into 04 to 09):
`optimization.py` (HRP, ERC, Black-Litterman, cost-aware MVO), `gbm_combiner.py` with the PBO comparison, `walk_forward_cv.py`, and the older engine `backtest.py`.
`scripts/archive/build_portfolio_legacy.py` is the old portfolio script, kept for reference only.

---

## 9. Status

| Stage | Code | Tests | Notes |
|---|---|---|---|
| 01 Download | rewritten | fake downloader | needs network to run |
| 02 ETL | rewritten | yes | |
| 03 Features | rewritten | no-look-ahead test | |
| 04 Signals | rewritten | label alignment | |
| 05 Evaluate | rewritten | FDR, Newey-West | selection on the search period only |
| 06 Combine | rewritten | holdout untouched | |
| 07 Risk model | rewritten | covariance, shrinkage | |
| 08 Weights | rewritten | partial | checks at every date |
| 09 Backtest | rewritten | partial | costs are assumptions (section 10) |
| PBO, walk-forward, HRP, ERC, BL, MVO | library | partial | not wired into the pipeline |

All stages were run end to end on synthetic data with a known truth. **They have not yet been run on the real data after the fixes.**
Earlier outputs came from code with the label bug (section 11) and are not valid. Rerun 02 → 09.

---

## 10. Known limitations

These are written down on purpose.

1. **Survivorship bias.** The universe is today's S&P 500 members, applied to the past. Companies that left the index are missing. Backtests look better than reality, mostly before 2015. A point-in-time list needs CRSP or Compustat.
2. **Data source.** Yahoo Finance is free and unofficial. `Adj Close` is restated at each corporate action, so a new download can differ slightly.
3. **Costs are assumptions.** AUM 100 million dollars, half-spread 3 bps, impact coefficient 0.5, commission 1 bp, leverage cap 4. The backtest prints the Sharpe at 1×, 1.5×, 2× and 3× costs. Borrow cost, financing cost and delisting returns are **not** modelled. They make the result optimistic.
4. **One holdout path.** The holdout is 3 years of one history. The Sharpe interval is about +-1.1, and the output shows it. It is printed at every run: once you change something because of it, it is no longer a clean test.
5. **Correlated candidates.** Transforms of one feature are not independent tests. BH can be too permissive. BY and the non-overlapping t-statistic are the cross-checks.
6. **Beta proxy.** The market is the equal-weighted mean of the stocks in the file, not the index.
7. **Scope.** US equities, daily bars. No intraday data, no other asset class, no fundamentals.

---

## 11. Bugs found by review, and the test that guards each

| # | Where | What was wrong | Effect | Guard |
|---|---|---|---|---|
| 1 | `features/returns.py` | The label shift ran over the whole table, not per ticker. | The end of each ticker held the prices of the next ticker, including the last dates (holdout). | regression test + `check_labels` in stage 04 |
| 2 | `performance.py` | Sharpe of overlapping h-day returns annualised with √252. | Sharpe too large by about √h. | `test_performance` |
| 3 | `performance.py` | Drawdown on a cumulated sum of overlapping returns. | Drawdown wrong by a large factor. | `test_performance` |
| 4 | `ic/metrics.py` | Newey-West lag too short for the label overlap. | Too many false positives. | simulation, `test_newey_west` |
| 5 | stage 05 | Selection used all dates, holdout included. | Holdout leaked into the choice of signals. | search-period rule shared with stage 06 |
| 6 | stage 06 | One static model scored the whole history. | In-sample scores looked too good. | out-of-fold scores, `test_en_combiner` |
| 7 | `risk_model.py` | The shrunk correlation was returned as covariance. | Volatility target wrong by a large factor. | `test_risk_model` (diagonal = variance) |
| 8 | `covariance.py` | Ledoit-Wolf intensity lacked the division by N. | Matrix collapsed to the identity: error 848 against 56 for the sample matrix. | `test_covariance` |
| 9 | `covariance.py` | The OAS formula was wrong. | Intensity near 0. | test against sklearn |
| 10 | `liquidity.py` | Dollar volume used the adjusted close. | Old liquidity too small for dividend payers. | `test_dollar_volume_uses_the_raw_close` |
| 11 | `02_etl_prices.py` | `SELECT DISTINCT` kept duplicates that differed in one value. | Two rows for one (ticker, date). | `test_prices_etl` |
| 12 | `01_download_data.py` | Tickers with a dot were not converted. | BRK.B and BF.B silently missing. | `test_to_yahoo_symbol` |
| 13 | `run_experiment.py` | It crashed at import and after a good run. | No one-command pipeline. | run from another directory |
| 14 | stage 06 | NaN labels passed the null filter. | Holdout IC was NaN. | `is_not_nan` filters, test |
| 15 | `weights_backtest.py` | Prices were forward-filled at the open; the last close of a dead stock (with its delisting return) was never booked. Stale prices were also "tradable". | Longs in dying stocks avoided the crash; the labels saw it, the P&L did not. | `tests/test_weights_backtest.py` |
| 16 | stage 05 | The gates (Newey-West t, non-overlapping t, q-value, DSR) had an unknown false-positive rate. | Up to 22% false positives at a nominal 5% on slow signals. | `tests/test_bootstrap.py`, `calibrate_tests.py` |

---

## 12. Design principles

- **No look-ahead.** Signal at the close of t, trade at the open of t+1, label from the same open.
- **Few free parameters.**
  - Rank IC over raw backtest Sharpe: harder to overfit.
  - Newey-West lag from the label overlap: not tuned per signal.
  - Storey q-value over a fixed α: π₀ is estimated from the data.
  - Louvain over k-means: there is no *k* to choose.
- **The holdout is not used to select, tune or fit.**
- **Thin scripts, tested libraries.**
- **Fail loudly.** A check stops the run on a broken book or a broken label. It never saves garbage.
- **Every number has a unit.** Weights are fractions of capital. Volatilities are annualised. The code says so.

> **On the use of language models.** `correlation_cleaning.py` was written by hand on purpose, to understand every decision.
> Models are then used for code generation, discussion, debugging and review.
> Every design decision is mine. Every suggestion is read, questioned and checked against a second implementation or a simulation with a known truth.

---

## 13. Testing

`pytest -q` runs the whole suite in a few seconds.

- **Regression tests** for every bug in section 11.
- **Simulations with a known truth:** a planted signal that the Elastic Net must recover, a known correlation matrix that shrinkage must improve, a market with a known beta.
- **The "Musée des Horreurs":** edge-case fixtures in `tests/conftest.py`, used by the signal and FDR tests.

| Fixture | What it catches |
|---|---|
| `panel_unsorted` | a missing `.sort()` |
| `panel_ragged` | IPOs and delistings: tickers not on every date |
| `panel_single_ticker` | group of size 1: std = 0, degenerate rank |
| `panel_identical_values` | all equal: std = 0, all ranks tied |
| `panel_with_nulls` | missing features |
| `panel_uneven_group` | 7 tickers do not divide into 10 deciles |
| `panel_with_ties` | tied values in quantile buckets |

---

## 14. Roadmap

- [ ] Run 02 → 09 on the real data and fill in a results section
- [ ] Point-in-time constituents (a free approximation, then CRSP if available)
- [ ] Index as market proxy for beta
- [x] Cost-aware construction: partial trading toward the target (`trade_rate` in 09). On the synthetic holdout, turnover 73× to 14× a year, net Sharpe +0.4 to +3.3
- [x] Borrow fee on the short leg (`borrow_bps` in 09). Financing is still left out
- [x] Trial registry: 05 counts earlier signals and 09 widens the holdout Sharpe range for every holdout look, both from the runs folder. Sharpe range by block bootstrap
- [ ] Factor attribution (style, sector)
- [ ] Wire PBO and walk-forward into the pipeline
- [ ] Fundamentals, seasonality, intraday
- [ ] Regime-aware construction

---

## 15. References

| Area | Reference |
|---|---|
| FDR | Benjamini & Hochberg (1995) · Benjamini & Yekutieli (2001) · Storey (2002), Storey & Tibshirani (2003) |
| Autocorrelation | Newey & West (1987, 1994) |
| Purged CV, CPCV | López de Prado (2018), *Advances in Financial Machine Learning*, ch. 7 and 12 |
| Backtest overfitting | Bailey, Borwein, López de Prado & Zhu (2017), *J. Computational Finance* 20(4) |
| Random matrix theory | Marchenko & Pastur (1967) · Laloux, Cizeau, Bouchaud & Potters (1999), *PRL* 83(7) |
| Shrinkage | Ledoit & Wolf (2003, 2004) · Chen, Wiesel, Eldar & Hero (2010), *IEEE TSP* 58(10) (OAS) |
| Number of factors | Bai & Ng (2002), *Econometrica* 70(1) |
| Clustering | Blondel, Guillaume, Lambiotte & Lefebvre (2008), *J. Stat. Mech.* (Louvain) |
| Risk parity | López de Prado (2016), *J. Portfolio Management* 42(4) (HRP) |
| Trading costs | Almgren & Chriss (2000), *J. Risk* 3(2) · Gârleanu & Pedersen (2013), *J. Finance* 68(6) |
| Sharpe uncertainty | Lo (2002), *Financial Analysts Journal* 58(4) |
| Multiple testing in finance | Harvey, Liu & Zhu (2016), *Review of Financial Studies* 29(1) |

---

## License

MIT. See `LICENSE`.