'''Momentum: the winners of last year go on winning.'''
FAMILY = 'momentum'
SIGN = +1        # a HIGH past return predicts a HIGH future return
INTUITION = ('Investors react too slowly to news, so a price moves for months in the same direction. '
             'The last month is left out: over a month, prices tend to come back.')
REFERENCE = 'Jegadeesh and Titman (1993), Returns to buying winners and selling losers, JF 48(1)'


def signal(d):
    return d['logret'].ts_sum(231).ts_lag(21)          # the return from 252 to 21 days ago
