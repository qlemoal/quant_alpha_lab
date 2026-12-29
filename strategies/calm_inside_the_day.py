'''Low volatility, measured with TICK DATA. Dataset SP500, years 2004 to 2008 only (the years of the ticks).'''
FAMILY = 'low_volatility'
SIGN = -1        # a HIGH volatility predicts a LOW future return
INTUITION = ('Same reason as low_volatility: investors who may not borrow overpay for risky stocks. '
             'The volatility inside the day is known faster and with less noise than the one from daily closes.')
REFERENCE = 'Ang, Hodrick, Xing and Zhang (2006), JF 61(1); Andersen, Bollerslev, Diebold and Labys (2003), Econometrica 71(2)'
TRANSFORM = 'rank'


def signal(d):
    return d['realised_vol20']           # custom_features/realised_vol.py: 5-minute returns made from every trade
