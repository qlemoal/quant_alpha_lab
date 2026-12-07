'''
GOAL: remove the KNOWN factors from the book (stage 08), and measure what is left (stage 09).

A factor is a common force that moves many stocks together. You can buy it cheaply (an ETF), so it is not skill.

    EXPOSURE of a stock to a style = the z-score of its feature across the stocks of the same date

        style            feature       long side of the factor
        momentum         mom252_21     past winners
        low_volatility   vol252        (feature x -1) calm stocks
        illiquidity      log_adv60     (feature x -1) little-traded stocks
        reversal         mom20         (feature x -1) past-month losers

    The industry is not in the data. The Louvain clusters of stage 07 stand in for it.

INTENDED AND UNINTENDED BETS
    This lab TRADES styles: if stage 05 admits a momentum signal, momentum is the bet. Removing it removes the bet.
    So stage 08 removes the styles whose family was NOT admitted (accidental bets) and leaves the others.
    Stage 09 then regresses the P&L on ALL styles, so you also see how much of the result is style return.

NO LOOK-AHEAD
    style_returns: the return open[k-1] -> open[k] uses the exposure at the close of row k-2, the same clock as
    the book (signal at the close of t, trade at the open of t+1). No costs: the factors are paper portfolios.

Size, value, quality and official industries need market caps, accounts and sector codes: not in this data.
'''

import numpy as np
import polars as pl

STYLES = {                      # family of src/signals/priors.py -> (feature, sign)
    'momentum': ('mom252_21', +1),
    'low_volatility': ('vol252', -1),
    'illiquidity': ('log_adv60', -1),
    'reversal': ('mom20', -1),
}


def zscore(x: np.ndarray) -> np.ndarray:
    '''Cross-sectional z-score of one date, clipped to +-3. A missing value or a constant feature gives 0.'''
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    z = np.zeros_like(x)
    if ok.sum() > 1 and x[ok].std() > 0:
        z[ok] = np.clip((x[ok] - x[ok].mean()) / x[ok].std(), -3.0, 3.0)
    return z


def styles_to_remove(admitted_families) -> list:
    '''The styles nobody asked for: those whose family was not admitted by stage 05.'''
    return [s for s in STYLES if s not in set(admitted_families)]


def cluster_dummies(clusters: np.ndarray) -> np.ndarray:
    '''One 0/1 row per cluster (id -1 = no cluster: no row). Shape (n_clusters, n).'''
    ids = np.unique(clusters[clusters >= 0])
    return (clusters[None, :] == ids[:, None]).astype(float)


def style_returns(panel, features: pl.DataFrame) -> dict:
    '''
    {style: (T,) daily return} of a long-short portfolio per style: weights = z / sum|z| x 2 (1 long, 1 short).
    panel: PricePanel of weights_backtest. features: [date, ticker, <style features>].
    '''
    ret = np.full(panel.open.shape, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        ret[1:] = panel.open[1:] / panel.open[:-1] - 1.0
    ret[1:][~(panel.marked[1:] & panel.marked[:-1])] = np.nan          # a stale price is not a return
    T, N = ret.shape
    grid = pl.DataFrame({'date': panel.dates})
    out = {}
    for style, (feat, sign) in STYLES.items():
        wide = features.pivot(on='ticker', index='date', values=feat, aggregate_function='first')
        wide = grid.join(wide.with_columns(pl.col('date').cast(grid.schema['date'])), on='date', how='left',
                         maintain_order='left')
        wide = wide.with_columns([pl.lit(None).cast(pl.Float64).alias(t) for t in panel.tickers if t not in wide.columns])
        X = wide.select(list(panel.tickers)).to_numpy().astype(float)
        f = np.full(T, np.nan)
        for k in range(2, T):
            ok = np.isfinite(ret[k]) & np.isfinite(X[k - 2])
            if ok.sum() < 20:
                continue
            z = zscore(X[k - 2][ok])
            z = sign * (z - z.mean())                                  # clipping moved the mean a little
            gross = np.abs(z).sum()
            if gross > 0:
                f[k] = 2.0 * float(z @ ret[k][ok]) / gross
        out[style] = f
    return out
