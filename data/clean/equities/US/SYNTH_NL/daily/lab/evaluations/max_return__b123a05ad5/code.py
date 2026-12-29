'''
Lottery stocks: the biggest daily gain of the last month.

The shape of a strategy file is explained in src/signals/strategy.py. Copy this file to start a new idea.
The value of date t may use only data known at the close of t (04 checks it, and refuses the file if not).
'''
import polars as pl

FAMILY = 'lottery'
SIGN = -1        # a HIGH max return predicts a LOW future return
INTUITION = ('Investors overpay for stocks with lottery-like jumps. Constraints on leverage and short selling '
             'stop arbitrageurs from fully correcting it, so these stocks earn less afterwards.')
REFERENCE = 'Bali, Cakici and Whitelaw (2011), Maxing out: stocks as lotteries, JFE 99(2)'
TRANSFORM = 'zscore_tanh'


def signal(f):
    # logret of date t = log(close t / close t-1): known at the close of t
    return pl.col('logret').rolling_max(21).over('ticker')
