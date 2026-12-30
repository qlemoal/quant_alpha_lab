# quant_alpha_lab

### Is this strategy skill, or luck?

A research lab for equity long-short strategies. It takes **one idea** from raw prices to a **portfolio of strategies**, and at each step it tries to prove that the idea does not work. What survives is worth a paper trade.

**Quentin Le Moal** · PhD in Mathematics (Quantitative Finance), EPFL · looking for a **Quantitative Researcher** role in Switzerland
[qs.lemoal@gmail.com](mailto:qs.lemoal@gmail.com) · [LinkedIn](https://www.linkedin.com/in/qlemoal/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/map-dark.svg">
  <img alt="Map of the lab. Data: sources, clean, universe, features. Strategy: write, test, evaluate, read. Book: choose, share, build, read, add. Two guards: the ledger and the holdout." src="docs/images/map-light.svg" width="100%">
</picture>

**Go to:** [Four things to look at](#four-things-to-look-at) · [Design a strategy](#1-design-a-strategy) · [Build a book](#2-build-a-book) · [Add a strategy](#3-add-a-strategy-to-the-book) · [Other ways to work](#4-other-ways-to-work) · [Proof](#can-you-trust-the-lab) · [Methods](#methods-where-and-why) · [Limits](#what-it-cannot-say-yet) · [Run it](#run-it)

> **The same tour, interactive:** open [`docs/index.html`](docs/index.html) in a browser. It has 35 steps with a diagram, the method, the reason and the trap of each one.

> **Read this first.** The numbers on this page come from a **synthetic market** (300 stocks, 10 years), where I planted the effects and know the true answer. A Sharpe of 4 means "the lab finds what is there". It is not a promise. I quote **no result on real data**, because free data contain only the companies that survived.

---

## Four things to look at

| | What | Why it matters |
|---|---|---|
| **1** | On pure noise, my test says "real" about **4%** of the time. The usual Newey-West test says it up to **22%** of the time | I test the test before I use it · [proof](#can-you-trust-the-lab) |
| **2** | A strategy with a Sharpe of **0.3** alone moves the book from **4.20 to 4.44**. The lab also says why: cancelled trades, not new alpha | The question of a multi-strategy fund is "is the book better with it?" · [example](#3-add-a-strategy-to-the-book) |
| **3** | Boosted trees have a Sharpe of **3.6**, and the report still warns: a linear regression predicts as well | A complex model must earn its place · [machine learning](#4-other-ways-to-work) |
| **4** | One command builds everything again on a new computer, with the **same Sharpe ratios** | A result that nobody can repeat is not a result · [run it](#run-it) |

---

## 1. Design a strategy

*One idea, alone. Is it real, and does it earn?*

| Step | You | The lab | Why |
|---|---|---|---|
| **1 Write** | One Python file: a reason, a direction, a paper, a function `signal(d)` | Shows the features you can use | A direction chosen after the result always "works" |
| **2 Test** | Press *Test*, as often as you like | 8 checks for bugs. It cuts the later data and looks if an old value changes | Finds look-ahead. No performance is shown, so it is not a trial |
| **3 Evaluate** | Press *Evaluate* | Writes the trial in the ledger, **then** computes the results | You cannot look first and forget to count |
| **4 Read** | Stop, change it, or keep it | One line per check, with the number and the limit | The same rules for all ideas |

A complete strategy is this short:

```python
FAMILY, SIGN = 'momentum', +1                      # a high past return is good
INTUITION = 'Investors react too slowly to news.'
REFERENCE = 'Jegadeesh and Titman (1993)'

def signal(d):
    return d['logret'].ts_sum(231).ts_lag(21)      # the return from 252 to 21 days ago
```

What happens when you press *Evaluate*:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/evaluate-dark.svg">
  <img alt="Evaluate: the file, then the ledger, then the score. Two questions: does it predict, does it earn." src="docs/images/evaluate-light.svg" width="100%">
</picture>

Prediction and money are **two different questions**. In this example the reversal signal predicts well, but it changes its mind each week. The costs take almost all of its return.

---

## 2. Build a book

*Many ideas, one portfolio.* A book is a portfolio of strategies.

| Step | You | The lab | Why |
|---|---|---|---|
| **1 Choose** | Tick strategies that are already evaluated | Freezes their code | A book page never changes a strategy |
| **2 Share** | Give each one a share of the risk | Shows correlations and independent bets. **It hides the Sharpe** | Else you tune the shares until the past looks good |
| **3 Build** | Press *Build* (1 trial) | Adds the positions, then runs one new backtest of the sum | Opposite trades cancel, so the costs are lower |
| **4 Read** | Look at risk, costs and drawdowns | Shows who brings the return and who brings the risk | Two strategies can be one bet |

From a score to positions, each week:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/weights-dark.svg">
  <img alt="From a score to a book: score, balance, neutralise, scale, trade 25 percent, pay costs." src="docs/images/weights-light.svg" width="100%">
</picture>

The page of the example book, `core` (momentum + low volatility + illiquidity, one third of the risk each):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/app-book-dark.jpg">
  <img alt="Screenshot of the app: the book page with its key numbers, checks, growth and members" src="docs/images/app-book-light.jpg" width="100%">
</picture>

---

## 3. Add a strategy to the book

*Is the book better with it?* A weak strategy that earns at other times can be worth more than a strong one that repeats the book.

| Step | Question | Method |
|---|---|---|
| **1** | How good must it be? | Needed Sharpe = correlation with the book × Sharpe of the book |
| **2** | How much of it? | Backtest with costs for 12 shares from 0% to 100%. The lab takes half of the best share |
| **3** | Is the gain luck? | Paired block bootstrap: the same days for both, so the common noise cancels |
| **4** | Does it hold out of sample? | Choose the share on one half of the history, measure the gain on the other half |
| **5** | Add or refuse? | You decide. The old version of the book is kept |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/add-dark.svg">
  <img alt="Sharpe of the book against the share of risk given to reversal: 4.20 alone, 4.44 with 10 percent, 0.29 for reversal alone" src="docs/images/add-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/growth-dark.svg">
  <img alt="Growth of 100 dollars on a logarithmic axis for the book, the new strategy and both together" src="docs/images/growth-light.svg" width="100%">
</picture>

<details>
<summary><b>See this page in the app</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/app-add-dark.jpg">
  <img alt="Screenshot of the app: add a strategy to a book, with six checks and a comparison table" src="docs/images/app-add-light.jpg" width="100%">
</picture>

</details>

---

## 4. Other ways to work

<details>
<summary><b>Data and features</b>: from files to measurements, with the right clock</summary>

<br>

| Step | What happens | The trap it avoids |
|---|---|---|
| **Connect** a table or tick files | One entry in `config/sources.json`. The files are never copied and never changed | The same ticker for another company (DD was DuPont in 2006) |
| **Set the clock** | `lag_days` = days between the date in the file and the day you could read it | A balance sheet of March used in March, but published in May |
| **Write a feature** | One function `feature(d, window)`, tested like a strategy | Cleaning with the mean of the full history, which contains the future |
| **Use ticks** | `SOURCE` + `daily(t)`: the trades of one day become one number | The jump between bid and ask, which looks like volatility |

Example: [`custom_features/realised_vol.py`](custom_features/realised_vol.py) measures volatility from every trade of 87 US stocks, 2004 to 2008. The tick files are not in this repository.

</details>

<details>
<summary><b>Machine learning</b>: did I need it?</summary>

<br>

| Step | Method | Why |
|---|---|---|
| **Inputs** | Each feature becomes a rank inside its date | The model must compare stocks, not guess the market |
| **Fit** | A new model each year, on earlier years only, with a gap of 37 days | This is how a model lives in production |
| **Choose** | Purged cross-validation, then the simplest model within one standard error of the best | The difference between good models is smaller than its error |
| **Compare** | A linear regression gets the same data and the same calendar | Here: rank IC 0.064 for the trees, 0.069 for the straight line, p = 0.82. **The trees are not needed** |
| **Open the box** | Permutation importance, shape of each effect | If you cannot explain it, you will not know when it stops |

</details>

<details>
<summary><b>The pipeline</b>: the full machine in nine scripts</summary>

<br>

| Stage | Question | Method |
|---|---|---|
| **01-03** Data, universe, features | Who was there on that date? | Point-in-time universe, delisting returns, survivorship audit |
| **04** Signals | Which measurements become opinions? | z-score inside the date, `tanh` against extreme values |
| **05** Select | Which signals are not luck? | Rank IC, block bootstrap, Romano-Wolf, earlier runs counted |
| **06** Combine | How do I make one score? | Family averages, Elastic Net with weights ≥ 0, purged CPCV (45 folds) |
| **07** Risk model | Which stocks move together? | Marchenko-Pastur, Ledoit-Wolf, Louvain clusters |
| **08** Weights | Which risks do I refuse? | Projection on zero market, cluster and unwanted style exposure |
| **09** Backtest | Would I paper-trade this? | Drift, partial trading, four costs, checklist on the holdout |

One card per stage (problem, solution, why, how): [`docs/methodology.md`](docs/methodology.md). Commands and settings: [`docs/user_guide.md`](docs/user_guide.md).

</details>

<details>
<summary><b>The final exam</b>: three locked years</summary>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/clock-dark.svg">
  <img alt="The clock: signal at the close of day t, trade at the open of day t+1. The years: search period, 37 days of gap, three years of holdout." src="docs/images/clock-light.svg" width="100%">
</picture>

- The app shows nothing from the last 756 days until you open them, and it writes the look down first.
- The 95% error of a Sharpe on 3 years is about ±1.1. After 3 looks it is ±1.4, after 10 looks ±1.6.
- So a holdout that you open again and again can never give a clear PASS.

</details>

---

## Can you trust the lab?

A judge must be tested too.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/proof-dark.svg">
  <img alt="Left: false alarms on noise for three tests. Right: 3 of 4 cheating signals admitted, 0 of 20 random signals, 3 of 15 usual signals." src="docs/images/proof-light.svg" width="100%">
</picture>

| Check | What must happen | Result |
|---|---|---|
| **Noise** | A 5% test is wrong about 5% of the time | 3.7% to 4.3% (Newey-West: 8.7% to 22.0%) |
| **Placebo and cheat signals** | Random signals are refused, signals built from the future are found | 0 of 20 admitted, 3 of 4 found |
| **A market with a known answer** | The planted effects are found | Momentum, reversal and illiquidity: yes. Low volatility: missed, too weak for the test |
| **The locked years** of that market | The score still predicts | Rank IC 0.071, Sharpe 3.22 after costs [1.96, 4.48], beta 0.02 |
| **Costs** | Still positive if my cost assumption is wrong by 2× | Sharpe 2.14 |
| **Known bugs** | Each one has a test | About 350 tests |

<details>
<summary><b>Bugs found by review, and the guard for each</b></summary>

<br>

Several of them made a result look better than it was.

| # | What was wrong | Effect | Guard |
|---|---|---|---|
| 1 | The label shift ran over the whole table, not per stock | The end of each stock held the prices of the next one | regression test, and stage 04 stops |
| 2 | Sharpe of overlapping 20-day returns × √252 | Too large by about √20 | `test_performance` |
| 3 | Drawdown on a sum of overlapping returns | Wrong by a large factor | `test_performance` |
| 4 | Selection used the holdout | The exam was known in advance | one search-period rule for 05 and 06 |
| 5 | The gates had unknown false-alarm rates | Up to 22% instead of 5% | `test_bootstrap`, `calibrate_tests.py` |
| 6 | One model scored its own training years | In-sample scores looked too good | out-of-fold scores, `test_en_combiner` |
| 7 | The shrunk correlation was used as a covariance | Risk target wrong by a large factor | diagonal = variance test |
| 8 | Ledoit-Wolf intensity without the division by N | The matrix became the identity | `test_covariance` |
| 9 | Wrong OAS formula | Almost no shrinkage | test against scikit-learn |
| 10 | Dollar volume used the dividend-adjusted close | Old liquidity too small | `test_dollar_volume_uses_the_raw_close` |
| 11 | `SELECT DISTINCT` kept almost equal rows | Two rows for one stock and day | `test_prices_etl` |
| 12 | Tickers with a dot were not converted | BRK.B and BF.B missing | `test_to_yahoo_symbol` |
| 13 | NaN labels passed the null filter | Holdout IC was NaN | filters and a test |
| 14 | The last return of a dead stock was never booked | Long positions avoided the crash | `test_weights_backtest` |
| 15 | Sharpe range computed with the annual Sharpe | Range about 2× too wide at Sharpe 3 | bootstrap, test against Lo (2002) |
| 16 | Log returns averaged across stocks | About 10% error on the return of one day | simple returns for all money |

</details>

---

## Methods, where and why

| Problem | Method | Why this one | Code |
|---|---|---|---|
| Neighbour days share 19 of 20 days of return | Studentized stationary block bootstrap, Politis-White length | Keeps the memory of the data. A t-test ignores it | [`bootstrap.py`](src/evaluation/signals/bootstrap.py) |
| The best of many signals is lucky | Romano-Wolf step-down | Uses the real correlation of the signals. Bonferroni is too strict for near copies | [`selection.py`](src/evaluation/signals/selection.py) |
| The tries of last month | Append-only ledger, p × all trials | A person forgets, a file does not | [`ledger.py`](src/lab/ledger.py), [`trials.py`](src/evaluation/trials.py) |
| The best of many Sharpe ratios | Deflated Sharpe ratio | Compares with the best of N lucky books | [`dsr.py`](src/evaluation/signals/dsr.py) |
| Leaks in cross-validation | Combinatorial purged CV with an embargo | A random split puts the answer in the training data | [`cpcv.py`](src/validation/cpcv.py) |
| Signals that are near copies | Family averages, then a non-negative Elastic Net | Few parameters, and the sign keeps its economic meaning | [`family_combiner.py`](src/models/family_combiner.py) |
| 300 stocks, 252 days: a noisy correlation matrix | Marchenko-Pastur cleaning, then Ledoit-Wolf | Keeps only the eigenvalues above the noise limit | [`correlation_cleaning.py`](src/risk/correlation_cleaning.py) |
| Groups of similar stocks | Louvain clusters, after the market mode is removed | Needs no sector codes and no number of groups | [`clustering.py`](src/risk/clustering.py) |
| Hidden bets | Projection on zero exposure | The smallest change of the book that removes them | [`factors.py`](src/portfolio/factors.py) |
| Trading costs | 3 bps half-spread, √-impact, 1 bp commission, 50 bps borrow. Trade 25% of the way each week | A signal that looks 20 days ahead does not need a full trade every 5 days | [`costs.py`](src/portfolio/costs.py), [`weights_backtest.py`](src/portfolio/weights_backtest.py) |

---

## What it cannot say yet

| Limit | Effect | Next step |
|---|---|---|
| No clean real data | Yahoo has only the survivors, so results are too good | Run on CRSP (the import is written, not tested on a live account) |
| Costs are assumptions | The Sharpe can be wrong | I show the Sharpe at 2× costs. Real fills would replace the guess |
| No size, value or sector data | A part of the alpha can be a known factor | Needs market caps and accounts |
| One flat borrow fee, no financing cost | Hard-to-borrow stocks cost more | A fee per stock |
| Work outside the lab is not counted | A notebook can hide a trial | Discipline |
| Nothing runs live | A backtest is not trading | Paper trading, with rules written before the first day |

A longer review, with what a professional desk does that this lab does not: [`docs/trust_review.md`](docs/trust_review.md).

---

## Run it

Python 3.11 or later. No download of market data, no account.

```bash
git clone https://github.com/qlemoal/quant_alpha_lab.git
cd quant_alpha_lab
python -m venv .venv && source .venv/bin/activate
pip install -e .

python scripts/demos/build_demo.py      # the market, 7 strategies, 3 books
streamlit run app/dashboard.py          # the app
pytest -q                               # the tests
```

<details>
<summary><b>More commands</b>: the same work without the app, the pipeline, the checks of the machine</summary>

```bash
# Strategies and books from a terminal. The ledger counts these too
python -m src.lab.cli test     momentum_12_1 --dataset SYNTH_NL
python -m src.lab.cli evaluate momentum_12_1 --dataset SYNTH_NL
python -m src.lab.cli addvalue --book book:core --cand eval:ID --dataset SYNTH_NL

# Check the machine
python scripts/demos/run_synthetic_reference.py      # stages 02 to 09, compared with golden numbers
python scripts/research/calibrate_tests.py           # false alarms on noise
python scripts/demos/survivorship_lab.py             # the same market with and without its dead stocks

# The pipeline on Yahoo data (survivors only: good to learn, not to conclude)
python scripts/pipeline/01_download_data.py
python scripts/pipeline/02_etl_prices.py
python scripts/pipeline/02b_build_universe.py
python scripts/pipeline/03_build_features.py
python scripts/pipeline/run_experiment.py --date 2026-12-30 --tag my_idea

# Draw the images of this page and docs/index.html again
python scripts/demos/build_docs.py
```

</details>

<details>
<summary><b>Where is what</b></summary>

```
app/                the Streamlit app: data | strategy | book | guide
strategies/         one file = one idea
custom_features/    one file = one measurement
src/
  lab/              engine of the app: test, evaluate, ML, book, ledger
  evaluation/       IC, bootstrap, Romano-Wolf, deflated Sharpe, trial counting
  risk/             correlation cleaning, covariance, clusters, weights
  portfolio/        backtest, costs, factor neutrality
  models/  validation/  signals/  features/  universe/  data/
scripts/
  pipeline/         stages 01 to 09, run_experiment.py, walk_forward.py
  demos/            demo, synthetic reference, survivorship lab
  research/         test calibration, IC profiles, overnight split, model comparison
tests/              one test for each bug above, and simulations with a known truth
docs/               index.html (the tour), methodology, user guide, selection, survivorship, trust review
```

</details>

---

## How it was made

I designed the project and I made every research decision: the questions, the methods, the priors, the limits. I also looked for the bugs. From stage 04 on, **a language model wrote most of the code**. I wrote [`correlation_cleaning.py`](src/risk/correlation_cleaning.py) by hand, to understand every line of it.

So I trust the code only where something can prove it wrong: a simulation with a known truth, a second implementation, or a test for a bug that really happened.

<details>
<summary><b>References</b></summary>

| Subject | Paper |
|---|---|
| Multiple testing | Romano and Wolf (2005) · Harvey, Liu and Zhu (2016) |
| Bootstrap | Politis and Romano (1994) · Politis and White (2004) |
| Sharpe ratio | Lo (2002) · Bailey and López de Prado (2014) · Bailey, Borwein, López de Prado and Zhu (2017) |
| Cross-validation | López de Prado (2018), *Advances in Financial Machine Learning* |
| Random matrices, shrinkage | Marchenko and Pastur (1967) · Laloux et al. (1999) · Ledoit and Wolf (2004) · Chen et al. (2010) |
| Clusters | Blondel et al. (2008) |
| Costs and trading speed | Almgren and Chriss (2000) · Gârleanu and Pedersen (2013) |
| Machine learning | Gu, Kelly and Xiu (2020) |
| Effects | Jegadeesh (1990) · Jegadeesh and Titman (1993) · Amihud (2002) · Ang et al. (2006) · Nagel (2012) · Frazzini and Pedersen (2014) |

</details>
