'''Volatility measured inside the day, from every trade (5-minute steps). It reacts much faster than vol20.'''
import polars as pl

GROUP = 'volatility'
DESCRIPTION = 'Realised volatility of the trading hours, from 5-minute returns, average over the window, per year. Ticks 2004 to 2008.'
SOURCE = 'trades'
WINDOWS = [5, 20]


def daily(t):
    # last price of each 5 minutes: tick by tick, the bounce between bid and ask would look like volatility
    price = t.filter(pl.col('price') > 0).group_by_dynamic('time', every='5m').agg(pl.col('price').last())['price']
    r = price.log().diff().drop_nulls()
    return (252 * (r ** 2).sum()) ** 0.5 if len(r) > 30 else None


def feature(d, window):
    return d['day'].ts_mean(window)
