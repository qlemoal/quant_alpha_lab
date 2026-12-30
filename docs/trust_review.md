# Trust review: would I paper-trade a strategy that passes?

An honest review of the lab (first written 2026-12-02, status updated 2026-12-30). What is solid, what is missing, and what a top-tier fund does that this lab does not.

---

## 1. The verdict in one picture

```
                            how much I trust it
                            low ──────────────────── high
 the clock (no look-ahead)                     ████████  tested by cutting the data
 "is it luck?" (stage 05)                      ████████  calibrated on noise: 5% at 5%
 the combiner (stage 06)                      ███████   purged CPCV, few inputs, sign fixed
 the holdout verdict (09)                     ███████   bootstrap range, every look counted
 the costs                              ████            assumptions, not measured fills
 the data (Yahoo, survivors)        ██                  biased up; CRSP path ready, not run
 "is it really NEW alpha?"          ████                clusters and styles; no size, value, sector
 ready to run live                  █                   no live data, orders or monitoring
```

**In short:**
- **The statistics: I trust them.** A PASS on clean data is very unlikely to be luck. The selection test is calibrated, every trial and every holdout look is counted, and the machine finds planted effects and rejects noise.
- **The inputs and the meaning: not yet.** A PASS can still be (a) a survivorship artefact, (b) a known style premium, or (c) eaten by real costs. These are the next steps, in this order.

---

## 2. What would make me trust it more, in order

| # | Step | Why it matters | Size |
|---|---|---|---|
| 1 | **Run 01 to 09 on CRSP data** (dead stocks, point-in-time universe) | Yahoo survivors make every long-side signal look better. Nothing on real data counts until this runs | data access, no code |
| 2 | **Factor-neutral result** (done for market, clusters, price styles; size, value and sectors need data) | Low-vol, illiquidity and momentum are KNOWN premia. A fund pays for the residual (alpha), not for a cheap factor ETF | small: one regression in 09 |
| 3 | **Walk-forward backtest** (done: `walk_forward.py`; to run on CRSP) | Live trading refits. One frozen model on one 3-year holdout is one path. Walk-forward gives ~15 out-of-sample years | medium |
| 4 | **Capacity curve** (done: in each strategy report): Sharpe after costs from $10M to $10B | Illiquidity signals buy the least liquid names: impact grows with √(trade / ADV) | done |
| 5 | **Paper-trading protocol, written BEFORE it starts** | Without rules written in advance, paper trading becomes a new search | a page of text |
| 6 | **Live pipeline**: daily data, target book, orders, fills, P&L vs backtest | Paper trading needs it. The gap between live and backtest P&L is the real test of the cost model | large |

**The paper-trading protocol (step 5), as I would write it:**

```
 before day 1:  freeze the code (git tag), the signals, the parameters
 every day:     compute the book from yesterday's close, "trade" at today's open, log it
 every month:   live P&L vs the backtest of the same days (same code, same data)
                 └─ tracking error too large? -> stop, find the cause (data, costs, a bug)
 after 6 to 12 months:
                 live Sharpe inside the holdout range?          yes -> small real money
                 live costs within 1.5x the assumption?          no  -> stop
 stop at once:  drawdown deeper than 2x the worst holdout drawdown
```

---

## 3. What top-tier funds do that this lab does not

```
 THIS LAB                                   A TOP-TIER EQUITY STAT-ARB DESK
 ─────────                                  ───────────────────────────────
 price and volume features only        ->   fundamentals, analyst revisions, news NLP, alternative data
 linear, family-averaged combiner      ->   many weak signals, nonlinear models (boosting, neural nets), strong shrinkage
 target = return minus the day's mean  ->   target = RESIDUAL return (after a full factor model)
 RMT + Ledoit-Wolf covariance          ->   commercial factor risk model (Barra, Axioma) or an in-house one
 heuristic sizing + partial trading    ->   multi-period optimizer: alpha, risk and costs in one objective
 assumed costs                         ->   costs fitted on the fund's own fills (TCA)
 one horizon (20 days)                 ->   several horizons blended by their decay speed
 backtest only                         ->   live monitoring: P&L attribution, decay and crowding alarms
```

The five that matter most, with the one-line idea:

1. **Residual returns and factor neutrality.** Predict the return that factors do not explain, and keep the book neutral to styles and industries. *Why:* the fund already owns cheap factor exposure, so it pays only for the residual.
2. **Cost-aware multi-period optimization** (Gârleanu-Pedersen 2013). Trade toward an "aim portfolio" at a speed set by alpha decay and costs. *Why:* our fixed `trade_rate = 0.25` is the simple version of this; the optimal speed differs per stock (liquid names move faster).
3. **Many weak signals, combined with machine learning** (Gu, Kelly and Xiu 2020). Hundreds of features, gradient boosting or neural nets, careful CV. *Why:* each signal has a tiny IC; breadth comes from many of them.
4. **Alternative and fundamental data, point in time.** Earnings, revisions, news sentiment, supply chains. *Why:* price signals are crowded; new information is where alpha still lives.
5. **Execution and TCA.** Measure the cost of every fill, fit the impact model, choose the execution algorithm. *Why:* for a 15×-a-year book, costs decide whether the strategy lives.

What the lab does at or above common practice: test calibration on noise, Romano-Wolf with a block bootstrap, the automatic trial registry, purged CPCV, and a synthetic market with a golden reference. Many desks do not have these.
