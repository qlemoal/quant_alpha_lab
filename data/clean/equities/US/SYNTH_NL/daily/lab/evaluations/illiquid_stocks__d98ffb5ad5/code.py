'''Illiquidity premium. Uses a feature of our own: custom_features/amihud.py.'''
FAMILY = 'illiquidity'
SIGN = +1        # HARD to trade today = a HIGH future return
INTUITION = 'A stock that is hard to sell must pay its owner for the trouble. The premium is the price of patience.'
REFERENCE = 'Amihud (2002), Illiquidity and stock returns, Journal of Financial Markets 5(1)'
TRANSFORM = 'rank'


def signal(d):
    return d['amihud60']
