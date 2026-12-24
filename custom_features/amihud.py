'''Amihud illiquidity: how much does the price move for one dollar traded?'''
GROUP = 'liquidity'
DESCRIPTION = 'Average of |return| / dollar volume over the window, in log. High = a small trade moves the price.'
WINDOWS = [20, 60]


def feature(d, window):
    return (abs(d['logret']) / d['dollar_volume']).ts_mean(window).log()
