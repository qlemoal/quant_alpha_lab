'''Skewness of the daily returns: many small losses and a few big gains, or the opposite?'''
GROUP = 'volatility'
DESCRIPTION = 'Skewness of the daily returns over the window. High = a few big jumps up (lottery-like).'
WINDOWS = [60, 252]


def feature(d, window):
    return d['logret'].ts_skew(window)
