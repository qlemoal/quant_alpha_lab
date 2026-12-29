'''Low volatility: calm stocks earn more than their risk deserves.'''
FAMILY = 'low_volatility'
SIGN = -1        # a HIGH volatility predicts a LOW future return
INTUITION = ('Many investors may not borrow. To earn more they buy risky stocks instead, and push their price up. '
             'So the calm stocks are left too cheap.')
REFERENCE = 'Ang, Hodrick, Xing and Zhang (2006), JF 61(1); Frazzini and Pedersen (2014), JFE 111(1)'
GRID = {'days': [20, 60, 120]}


def signal(d, days=60):
    return d['logret'].ts_std(days)
