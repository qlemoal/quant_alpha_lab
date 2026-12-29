'''Does the stock move like a long government bond? Two data sources mixed: the stocks of the dataset, and an ETF.'''
GROUP = 'risk'
DESCRIPTION = 'Correlation of the daily return with long US bonds (ETF TLT) over the window. High = moves like a bond. 2002 to 2020.'
WINDOWS = [60]


def feature(d, window):
    bonds = d.source('us_prices', 'close', only='TLT').ts_return(1)
    return d['logret'].ts_corr(bonds, window)
