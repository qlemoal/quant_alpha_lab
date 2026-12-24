'''Short-term reversal, stronger in volatile stocks. An interaction of two features.'''
FAMILY = 'reversal'
SIGN = +1        # the signal is already turned: a HIGH value is a stock to buy
INTUITION = ('Traders who need to sell fast push a price down and pay for liquidity: the price comes back in some days. '
             'The payment is larger when the stock is risky to hold, so the effect should grow with volatility.')
REFERENCE = 'Nagel (2012), Evaporating liquidity, RFS 25(7)'
TRANSFORM = 'zscore_tanh'
GRID = {'days': [3, 5, 10], 'vol_days': [20, 60]}      # neighbours to look at: a plateau or a spike?


def signal(d, days=5, vol_days=60):
    fall = -d['logret'].ts_sum(days).cs_zscore()           # how much the stock fell, against the others
    risky = d['logret'].ts_std(vol_days).cs_rank()         # -1 calm ... +1 volatile
    return fall * (1 + risky)
