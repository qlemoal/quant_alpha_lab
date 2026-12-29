'''The honest rival of the trees: a weighted sum of the same features.'''
from sklearn.linear_model import ElasticNet

KIND = 'model'
FAMILY = 'machine_learning'
INTUITION = 'Reversal, momentum, low volatility and illiquidity are weak alone and different from each other. Their sum should be strong.'
REFERENCE = 'Zou and Hastie (2005), Regularization and variable selection via the elastic net, JRSS B 67(2)'
FEATURES = ['mom5', 'mom20', 'mom252_21', 'vol20', 'vol60', 'log_adv60', 'beta252', 'skew60']
HORIZON = 20


def model():
    # simplest first (most shrinkage): the lab takes the simplest one that is within one standard error of the best
    return [ElasticNet(alpha=a, l1_ratio=0.5, max_iter=5000) for a in (1e-3, 1e-4, 1e-5)]
