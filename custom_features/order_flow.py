'''Who was in a hurry today, the buyers or the sellers? (tick rule)'''
import polars as pl

GROUP = 'liquidity'
DESCRIPTION = 'Volume of buyers minus volume of sellers, divided by all volume, average over the window. +1 = only buyers. Ticks 2004 to 2008.'
SOURCE = 'trades'
WINDOWS = [1, 5]


def daily(t):
    # tick rule (Lee and Ready 1991): a trade above the last price is a buyer in a hurry, below it a seller
    side = t['price'].diff().sign()
    side = pl.select(pl.when(side != 0).then(side)).to_series().fill_null(strategy='forward')
    return (side * t['volume']).sum() / t['volume'].sum() if t.height > 50 else None


def feature(d, window):
    return d['day'].ts_mean(window)
