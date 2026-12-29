'''Boosted trees on a broad set of features. They can find thresholds and interactions that a sum cannot.'''
from sklearn.ensemble import HistGradientBoostingRegressor

KIND = 'model'
FAMILY = 'machine_learning'
INTUITION = ('Known effects (reversal, momentum, low volatility, illiquidity) may depend on each other: for example '
             'reversal may be stronger in volatile stocks. Trees can learn such conditions, a weighted sum cannot.')
REFERENCE = 'Gu, Kelly and Xiu (2020), Empirical asset pricing via machine learning, RFS 33(5)'
FEATURES = ['mom5', 'mom20', 'mom252_21', 'vol20', 'vol60', 'log_adv60', 'beta252', 'skew60']
HORIZON = 20


def model():
    # simplest first: the lab takes the simplest one that is within one standard error of the best
    return [HistGradientBoostingRegressor(max_depth=d, learning_rate=0.05, max_iter=150, min_samples_leaf=1000,
                                          l2_regularization=1.0, random_state=0) for d in (2, 3)]
