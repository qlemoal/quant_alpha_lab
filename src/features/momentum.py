'''
Momentum features: the past return over w trading days.

    mom{w}[t] = close[t] / close[t-w] - 1        (adjusted close, so splits and dividends are included)

    mom{w}_{s}[t] = close[t-s] / close[t-w] - 1  (SKIP momentum: from w days ago to s days ago)

        t-252                                t-21        t
          |-------- mom252_21 (12-1) ---------|-- skipped --|
                                                 last month: short-term REVERSAL lives here,
                                                 it pulls the other way, so it is left out

Uses the close of day t at the latest: known when the signal is computed. The first w rows of each
ticker are null.
Reference: Jegadeesh and Titman (1993); the 12-1 form is the standard UMD factor (Carhart 1997).
'''

from polars import col as c

from src.utils.helpers import as_list


def add_momentum(lf, window=20):
    '''Add mom{w} for one window or a list of windows.'''
    return lf.sort(['ticker', 'date']).with_columns(
        [c('close').pct_change(w).over('ticker').alias(f'mom{w}') for w in as_list(window)]
    )


def add_skip_momentum(lf, pairs=((252, 21),)):
    '''Add mom{w}_{s} for each (w, s): the return from w days ago to s days ago (needs w > s).'''
    for w, s in pairs:
        if not w > s > 0:
            raise ValueError(f'skip momentum needs w > s > 0, got ({w}, {s})')
    return lf.sort(['ticker', 'date']).with_columns(
        [(c('close').shift(s) / c('close').shift(w) - 1).over('ticker').alias(f'mom{w}_{s}') for w, s in pairs]
    )