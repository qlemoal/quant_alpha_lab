'''Starting points for a new file in the app. Each one runs as it is (tests/test_lab.py checks it).'''

RULE = """'''One sentence: what is the idea?'''
FAMILY = 'reversal'          # the group of ideas it belongs to: reversal, momentum, low_volatility, illiquidity, or your own word
SIGN = -1                    # -1: a HIGH value should predict a LOW return.   +1: a HIGH value should predict a HIGH return
INTUITION = 'Who loses money on the other side of this trade, and why do they accept it?'
REFERENCE = 'Paper, or "own idea"'


def signal(d):
    # one number per stock and day, known at the close of the day
    return d['logret'].ts_sum(5)
"""

COMBINATION = """'''Two features that work together. GRID checks the neighbours: a plateau, or a lucky spike?'''
FAMILY = 'reversal'
SIGN = +1                    # the code below already turns it: high = buy
INTUITION = 'Reversal pays for liquidity, and liquidity is worth more in risky stocks.'
REFERENCE = 'Nagel (2012), RFS 25(7)'
TRANSFORM = 'zscore_tanh'    # raw value -> score. Or: zscore_clip, rank, decile
GRID = {'days': [3, 5, 10], 'vol_days': [20, 60]}       # each combination is one more trial


def signal(d, days=5, vol_days=60):
    fall = -d['logret'].ts_sum(days).cs_zscore()        # cs_ = against the other stocks of the day
    risky = d['logret'].ts_std(vol_days).cs_rank()      # ts_ = along the past of one stock
    return fall * (1 + risky)
"""

PANDAS = """'''Free code: a pandas table (dates x stocks) in, a pandas table out.'''
FAMILY = 'momentum'
SIGN = +1
INTUITION = 'Investors react slowly to news. A stock that rises smoothly gets less attention than one that jumps.'
REFERENCE = 'Da, Gurun and Warachka (2014), Frog in the pan, RFS 27(7)'


def signal(d):
    r = d['logret'].wide()                              # index = dates, columns = stocks
    path = r.rolling(231, min_periods=120).sum().shift(21)
    smooth = (r > 0).rolling(231, min_periods=120).mean().shift(21) - 0.5
    return path * smooth.where(path > 0, -smooth)       # shift(-1) here would be the future: the Test finds it
"""

LINEAR = """'''A weighted sum of features. The weights are learned, small ones are set to zero.'''
from sklearn.linear_model import ElasticNet

KIND = 'model'
FAMILY = 'machine_learning'
INTUITION = 'Several weak known effects add up. A linear model weighs them and ignores the useless ones.'
REFERENCE = 'Zou and Hastie (2005), elastic net, JRSS B 67(2)'
FEATURES = ['mom5', 'mom20', 'mom252_21', 'vol20', 'vol60', 'log_adv60', 'beta252']
HORIZON = 20                 # days to predict


def model():
    # a list = candidates, simplest first. The lab keeps the simplest one within one standard error of the best.
    return [ElasticNet(alpha=a, l1_ratio=0.5, max_iter=5000) for a in (1e-3, 1e-4, 1e-5)]
"""

TREES = """'''Boosted trees: can learn thresholds and "it depends on".'''
from sklearn.ensemble import HistGradientBoostingRegressor

KIND = 'model'
FAMILY = 'machine_learning'
INTUITION = 'Known effects may depend on each other: reversal may be stronger in volatile stocks. Trees can learn it.'
REFERENCE = 'Gu, Kelly and Xiu (2020), RFS 33(5)'
FEATURES = ['mom5', 'mom20', 'mom252_21', 'vol20', 'vol60', 'log_adv60', 'beta252']
HORIZON = 20


def model():
    return [HistGradientBoostingRegressor(max_depth=depth, learning_rate=0.05, max_iter=150, min_samples_leaf=1000,
                                          l2_regularization=1.0, random_state=0) for depth in (2, 3)]
"""

NETWORK = """'''A small neural network, average of 3 starting points (one network alone is unstable).'''
from sklearn.ensemble import VotingRegressor
from sklearn.neural_network import MLPRegressor

KIND = 'model'
FAMILY = 'machine_learning'
INTUITION = 'The link between features and returns is smooth but not a straight line.'
REFERENCE = 'Gu, Kelly and Xiu (2020), RFS 33(5)'
FEATURES = ['mom5', 'mom20', 'mom252_21', 'vol60', 'log_adv60', 'beta252']
HORIZON = 20


def model():
    def network(decay):
        return VotingRegressor([(f'seed{s}', MLPRegressor((32, 16), alpha=decay, max_iter=20, early_stopping=True,
                                                          random_state=s)) for s in range(3)])
    return [network(1e-2), network(1e-3)]
"""

FEATURE = """'''One sentence: what does it measure?'''
GROUP = 'volatility'
DESCRIPTION = 'Average size of the daily range (high - low) over the window. High = the price moves a lot inside the day.'
WINDOWS = [20, 60]           # one column per window. Remove this line for a feature without a window


def feature(d, window):
    return ((d['high'] - d['low']) / d['close_raw']).ts_mean(window)
"""

TICKS = """'''From tick data: one number per stock and day, then an average over some days.'''
import polars as pl

GROUP = 'liquidity'
DESCRIPTION = 'Average size of one trade in shares, over the window.'
SOURCE = 'trades'            # a "ticks" source of the page Data. The dataset must have the same stocks (SP500)
WINDOWS = [5, 20]


def daily(t):
    # t = the ticks of ONE stock on ONE day: a polars table, sorted, with the column time (New York) and the ones of the source
    return t['volume'].mean()


def feature(d, window):
    return d['day'].ts_mean(window)          # d['day'] = the number that daily() returned
"""

OUTSIDE = """'''A series from another data source, mixed with the stocks of this dataset.'''
GROUP = 'risk'
DESCRIPTION = 'Correlation of the stock with long US bonds over the window. High = it moves like a bond.'
WINDOWS = [60]


def feature(d, window):
    bonds = d.source('us_prices', 'close', only='TLT').ts_return(1)      # one series, the same for every stock
    return d['logret'].ts_corr(bonds, window)
"""

FEATURES = {'From the prices of the dataset': FEATURE, 'From tick data': TICKS, 'Mixed with another data source': OUTSIDE}
STRATEGIES = {'A simple rule': RULE, 'Two features together, with a GRID': COMBINATION, 'Free pandas code': PANDAS,
              'ML: elastic net (linear)': LINEAR, 'ML: boosted trees': TREES, 'ML: small neural network': NETWORK}
