# User guide: how to run the lab

What to launch, what to change, and where. For **why** each stage exists, read [methodology.md](methodology.md).

All commands use the conda environment:

```bash
conda activate quantlab311
```

---

## 0. The app

```bash
python scripts/demos/build_demo.py       # first time only: synthetic market, example strategies and books
streamlit run app/dashboard.py
```

| Menu | Page | What you do there |
|---|---|---|
| Data | Data sources, Features | connect files, write a feature |
| Strategy | Design, Report | write → test → evaluate (1 trial) → read |
| Book | My books, Build, Add a strategy | choose → share → build (1 trial) → read → add or refuse |
| More | Guide, Runs | worked examples, the pipeline runs |

Each step with its method and its reason: open [index.html](index.html) in a browser. The rest of this file is about the pipeline (stages 01 to 09).

---

## 1. The workflow

```
 ONCE PER DATASET                         ONCE PER IDEA (an "experiment")
 ────────────────                         ─────────────────────────────────
 choose the dataset (config/*.json)       edit SIGNAL_SPECS (04) or a knob (06-09)
        │                                          │
 01 download / import                             v
 02 clean                                 run_experiment.py --date D --tag NEW_TAG
 02b universe                                      │
 03 features                                      v
        │                                 read the RESULT block at the end
        └──────────────>──────────────────> KEEP / DROP / try again (count the trial!)
```

- **One experiment = one new `--tag`.** A run folder is never overwritten, and the project hook refuses to overwrite one.
- **Each new try counts, automatically.** The runs folder is the record of your search (`src/evaluation/trials.py`):
  - 05 counts the distinct signals of the earlier runs: the more you tried, the harder the test;
  - 09 counts the earlier runs that looked at the holdout and widens the Sharpe range for all of them;
  - so **never delete a run folder to make a result pass.** Runs with `--cheat` or `--placebo` are not holdout looks.

---

## 2. Choose the dataset

| File | What | When to change |
|---|---|---|
| `config/dataset_config.json` | the real dataset (default: Yahoo S&P 500) | to switch to CRSP or a vendor file |
| `config/dataset_synthetic.json` | the synthetic market with planted effects | to test the machine itself |

Choose the synthetic market for one command:

```bash
QAL_DATASET_CONFIG=config/dataset_synthetic.json python scripts/pipeline/run_experiment.py --date 2026-11-27 --tag test
```

In `dataset_config.json`, set `"universe_mode"` to:
- `"all"` for synthetic data only;
- `"rule"` for real data that includes delisted stocks (CRSP), which is recommended;
- `"membership"` when you have a vendor index list.

See `docs/survivorship.md`.

---

## 3. Scripts to launch

### Data (once per dataset)

| Script | Options | Why |
|---|---|---|
| `01_download_data.py` | none | Yahoo prices. Survivors only: fine to learn with, biased for results. |
| `01_import_crsp.py` | `--wrds_user`, `--start`, `--end`, `--min_cap` (thousands of $), `--probe`, `--dry_run` | CRSP with the dead stocks: removes survivorship bias. Free through a university WRDS account. |
| `01_import_vendor_data.py` | `--file`, `--source`, `--universe`, `--preset` or `--map` | Any other vendor CSV. |
| `02_etl_prices.py` | none | Clean prices, adjusted open. |
| `02b_build_universe.py` | `--mode`, `--top_n`, `--adv_window`, `--min_adv`, `--reconstitute_every` | The stocks you could trade on each date. Read its audit verdict. |
| `03_build_features.py` | none | Momentum, volatility, liquidity and beta features. |

### Experiments (stages 04 to 09)

```bash
python scripts/pipeline/run_experiment.py --date 2026-11-27 --tag my_idea
```

| Option | What it does | When |
|---|---|---|
| `--brief` | numbers and verdicts only, no "why", no notes | once you know the pipeline |
| `--from 07` | start at stage 07 (reuse 04 to 06) | you changed only a risk, weight or backtest knob |
| `--only 09` | run one stage | you changed only a backtest knob |
| `--check` | check the input files, run nothing | before a long run |
| `--cheat` | add signals that peek at the future (tag must contain `cheat`) | to test that the pipeline finds a known effect |
| `--placebo` | add pure-noise signals (tag must contain `placebo`) | to test that the pipeline rejects noise |

`--brief` also works for one stage: `QAL_BRIEF=1 python scripts/pipeline/09_run_backtest.py --date ... --tag ...`

### Walk-forward (after a finished run)

```bash
python scripts/pipeline/walk_forward.py --date 2026-12-03 --tag my_idea      # writes the run 2026-12-03_my_idea_wf
```

`--min_train_years` (default 4): the past needed before the first test year. It counts as one more holdout look.

### ML signals in the walk-forward

```bash
python scripts/pipeline/walk_forward.py --date 2026-12-03 --tag my_idea --model gbm     # one model: run ..._wf_gbm
python scripts/research/compare_models.py --date 2026-12-03 --tag my_idea               # all models, one table
```

The models see every signal of the base run. To give them more features, add rows to `SIGNAL_SPECS` (stage 04) and make a new base run.

### The non-linear synthetic market

```bash
export QAL_DATASET_CONFIG=config/dataset_synthetic_nl.json
python scripts/demos/make_synthetic_market.py      # writes to data/synthetic/, never data/raw/
```

The effect sizes are in the `"synthetic"` block of the dataset file. `"raw_root"` sets where its raw files live.

### Checks and tools (any time)

| Script | Why |
|---|---|
| `scripts/demos/run_synthetic_reference.py` | Full run on the synthetic market, compared with the golden numbers. Run it after any change to `src/`. Add `--update-golden` only after an intended change of the results. |
| `scripts/research/calibrate_tests.py [--sims 1000]` | Shows that the stage 05 test says "significant" about 5% of the time on noise. |
| `scripts/demos/inspect_signals.py list` / `stats --run R` / `compare --runs A B` | Look at the signal runs. |
| `scripts/demos/survivorship_lab.py` | Measures how much survivorship bias changes a result. |
| `scripts/research/embargo_selection.py` | Re-estimates `EMBARGO_WINDOW` from the market's autocorrelation. Rarely needed. |
| `pytest -q` | All tests (about 300, about 25 s). |

---

## 4. Parameters: what to change, where, and in what range

**Legend**
- 🔒 **set once**, before the first real run. Changing it after you saw a holdout result is snooping.
- 🔧 **knob**: an experiment may change it. Each change is a new tag and counts as a trial.

### Global: `config/constants.py`

| Parameter | Default | Range | Effect | |
|---|---|---|---|---|
| `HOLDOUT_DATES` | 756 (3 years) | 504 to 1260 | Length of the final test. Longer gives a narrower Sharpe range but fewer years to search on. | 🔒 |
| `EMBARGO_WINDOW` | 16 | 10 to 30 | Extra unused days between the search period and the holdout, and around the CV test blocks. | 🔒 |

### 04 Signals: `scripts/pipeline/04_generate_signals.py`

| Parameter | Default | Range | Effect | |
|---|---|---|---|---|
| `SIGNAL_SPECS` | 16 signals | list of `(feature, method, params)` | The candidates. **Comment out, do not delete**, a signal you tried: it still counts as a trial. | 🔧 |
| method | `zscore_tanh` | `zscore_tanh`, `zscore_clip`, `rank`, `decile` | `tanh`: smooth features. `clip`: noisy ones. `rank`: very noisy ones. | 🔧 |
| `PLACEBO_COUNT` | 20 | 10 to 50 | Number of noise benchmarks with `--placebo`. | 🔧 |

A new **feature** goes in `03_build_features.py`. It also needs a **prior** in `src/signals/priors.py`, or stage 05 rejects it.
Example, 12-1 momentum (`mom252_21`):
- 03: `'momentum_skip': [(252, 21)]` builds `close[t-21] / close[t-252] − 1`;
- 04: `('mom252_21', 'zscore_tanh', {})` in `SIGNAL_SPECS`;
- priors: the rule `mom{w}_{s}` → family momentum, sign +1.
- Other skip pairs, for example `(126, 21)`, need only the first two lines.

### 05 Selection: command-line options of `05_evaluate_signals.py`

| Option | Default | Range | Effect | |
|---|---|---|---|---|
| `--n_trials_extra` | counted | ≥ 0 | Signals tried in earlier runs on the same data. Default: counted from the runs folder. Set it only to count tries the folder cannot see (deleted runs, notebooks). | never lower it |
| `--fwer_alpha` | 0.05 | 0.01 to 0.10 | The chance that any kept signal is luck. | 🔒 |
| `--n_boot` | 1000 | 1000 to 5000 | More resamples give more precise p-values but take longer. The smallest p-value possible is 1 / (n_boot + 1). | 🔧 |
| `--horizon` | 20 | 5, 10, 20 | The label: the forward return in days. | 🔒 |
| `--no_require_prior` | off | flag | Lets signals without a story through. Exploration only, never for a result. | |
| `--mode legacy` | strict | flag | The old FDR rule. Exploration only. | |

`run_experiment.py` calls 05 with the defaults. To change an option, run 05 alone, then continue with `--from 06`:

```bash
python scripts/pipeline/05_evaluate_signals.py --date D --tag T --n_boot 5000
python scripts/pipeline/run_experiment.py --date D --tag T --from 06
```

### 06 Combiner: `EN_CONFIG` in `06_fit_combiner.py`

| Parameter | Default | Range | Effect | |
|---|---|---|---|---|
| `n_blocks`, `n_test_blocks` | 10, 2 | 6 to 12, 1 to 3 | CPCV folds. More blocks give more folds and a slower fit. | 🔒 |
| `family_l1_grid` | 0.1 to 1 | values in (0, 1] | Lasso (1) or Ridge-like (close to 0) mix. | 🔧 |
| `target` | `csdemean` | `csdemean`, `rank`, `raw` | What the model predicts. Keep `csdemean` for a dollar-neutral book. | 🔒 |
| `--combine` (option) | `auto` | `family`, `signal` | `family` averages the signals inside a family first (recommended). | 🔧 |

### 07 Risk model: `RISK_CONFIG` in `07_estimate_risk_model.py`

| Parameter | Default | Range | Effect | |
|---|---|---|---|---|
| `rebalance_freq` | `weekly` | `weekly`, `monthly` | How often a new book is built. Monthly means fewer trades and slower reaction. | 🔧 |
| `lookback_window` | 252 | 126 to 504 | Days of returns for the correlations. | 🔧 |
| `cov_method` | `ledoit_wolf` | `ledoit_wolf`, `oas`, `factor`, `sample` | Never use `sample` with many stocks. | 🔧 |
| `cluster_resolution` | 1.0 | 0.5 to 2.0 | Higher gives more and smaller clusters. | 🔧 |
| `cluster_min_size` | 5 | 3 to 10 | Smaller clusters are not capped. | 🔧 |

### 08 Weights: `PORTFOLIO_CONFIG` in `08_construct_weights.py`

| Parameter | Default | Range | Effect | |
|---|---|---|---|---|
| `target_vol` | 0.10 | 0.05 to 0.15 | Risk of each target book. With partial trading the held book is calmer, about 0.6 × target. | 🔧 |
| `max_gross_leverage` | 4.0 | 2 to 6 | Borrowing limit. Set it to what a prime broker would give you. | 🔒 |
| `beta_neutral` | True | True / False | Removes the market exposure. Keep it True. | 🔒 |
| `remove_styles` | `unintended` | `unintended`, `none`, or a list of `momentum`, `low_volatility`, `illiquidity`, `reversal` | Styles removed from the book. `unintended` = those 05 did not admit. | 🔒 |
| `cluster_neutral` | True | True / False | Long = short inside each cluster. | 🔒 |
| `max_cluster_multiple` | 2.0 | 1.5 to 3 | A cluster may hold at most this multiple of its fair share of the gross. | 🔧 |
| `signal_method` | `proportional` | `proportional`, `inv_vol`, `rank` | How a score becomes a weight. | 🔧 |

### 09 Backtest: `BACKTEST_CONFIG` in `09_run_backtest.py`

| Parameter | Default | Range | Effect | |
|---|---|---|---|---|
| `trade_rate` | 0.25 | 0.1 to 1 | Share of the way to the target traded at each rebalance. Prior: rebalance interval / horizon = 5 / 20. On the synthetic market, 1 gives a turnover of 73× a year and a net Sharpe of +0.4. 0.25 gives 14× and +3.3. | 🔒 |
| `aum` | $100M | $10M to $1B | Book size. A bigger book pays more market impact. | 🔒 |
| `spread_kwargs.spread_bps` | 3.0 | 1 to 10 | Half bid-ask spread. About 1 to 3 for large caps, more for small caps. | 🔒 |
| `impact_kappa` | 0.5 | 0.3 to 1.0 | Strength of the market impact. | 🔒 |
| `commission_bps` | 1.0 | 0.5 to 2 | Broker fee. | 🔒 |
| `borrow_bps` | 50 | 25 to 300 | Yearly fee on the value of the shorts. About 25 to 50 for large caps, much more for hard-to-borrow stocks. | 🔒 |

The cost knobs are 🔒: **never lower costs to make a strategy pass.** Check the line "survives higher costs" instead.

---

## 5. Five rules that keep the results honest

```
 1. new idea          -> new --tag                 (never overwrite a run)
 2. never delete runs -> the runs folder counts    (every signal tried, every holdout look)
 3. 🔒 parameters     -> set before the first real run, then leave them
 4. holdout result    -> read it ONCE per idea     (changing things after reading it turns it into search data)
 5. after src/ change -> run_synthetic_reference.py (does the machine still find the planted effects?)
```

---

## 6. Reading the result

```
 RESULT OF THE EXPERIMENT
   CHECKLIST: would you paper-trade this?
   [PASS] not luck in the search period     05 kept at least one signal
   [PASS] predicts the holdout              06 holdout IC > 0
   [PASS] skill after costs                 09 holdout Sharpe range above 0 (widened for every holdout look)
   [PASS] survives higher costs             09 Sharpe > 0 at 2x costs
   [PASS] market neutral                    09 beta between -0.1 and +0.1
   [PASS] ALL CHECKS PASS                   -> paper-trade it (live prices, no money). Not more.
```

| What you see | What it means | What to try |
|---|---|---|
| 0 signals kept | No idea survived the luck test. | A new idea with a prior, not a looser test. |
| IC > 0 but costs ≈ gross return | The signal is real but trades too much. | A lower `trade_rate` or `monthly` rebalancing. |
| Holdout Sharpe range includes 0 | It could be luck. | Nothing on this data. A longer history would help. |
| Beta not between −0.1 and +0.1 | The book bets on the market. | Check `beta_neutral` and the beta feature. |
| One year carries the result | Fragile. | Look at what happened that year. |
