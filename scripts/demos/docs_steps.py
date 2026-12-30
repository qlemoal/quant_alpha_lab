'''
The text of docs/index.html: every way to work with the lab, step by step. Called by build_docs.py.

    MODES   one entry per way of working: (id, colour, name, question, steps)
    step    title, question, figure, what YOU do, what THE LAB does, methods, WHY, TRAP, code files
'''
from html import escape

import docs_figures as F

GH = 'https://github.com/qlemoal/quant_alpha_lab/blob/main/'
ICON = {'pass': '✓', 'warn': '!', 'fail': '✕'}


def code(text):
    return lambda c, R: f'<pre>{escape(text)}</pre>'


def checks(rows, note):
    def draw(c, R):
        return ('<div class="checks">' + ''.join(f'<div class="{s}"><b>{ICON[s]}</b><span><strong>{escape(t)}</strong><br>{escape(x)}</span></div>'
                for s, t, x in rows(R)) + f'</div><p class="cap">{escape(note)}</p>')
    return draw


def step(t, q, fig, you, lab, how, why, trap, files):
    return dict(t=t, q=q, fig=fig, you=you, lab=lab, how=how, why=why, trap=trap, files=files)


STRATEGY = [
    step('Write', 'What is the idea, and why should it work?',
         code('''FAMILY    = 'reversal'
SIGN      = +1        # high value = buy
INTUITION = 'Traders who must sell fast pay for liquidity.
             The price comes back in some days. ...'
REFERENCE = 'Nagel (2012), RFS 25(7)'
GRID      = {'days': [3, 5, 10], 'vol_days': [20, 60]}

def signal(d, days=5, vol_days=60):
    fall  = -d['logret'].ts_sum(days).cs_zscore()
    risky = d['logret'].ts_std(vol_days).cs_rank()
    return fall * (1 + risky)'''),
         'Write one Python file: a reason, a direction, a paper, and a function that gives one number per stock and day.',
         'Shows the features you can use, and gives you the object d: d[\'logret\'] is a table of days and stocks. ts_ works over time, cs_ works across stocks.',
         ['economic prior', 'sign fixed before the test'],
         'If you choose the direction after you see the result, every idea works. A written reason also tells you when the idea should stop working.',
         'A signal with a good p-value and no story. It is usually luck, and nobody can say when to switch it off.',
         ['strategies/reversal_in_volatile_stocks.py', 'src/lab/panel.py']),
    step('Test', 'Is there a bug? Does the code see the future?', F.truncation,
         'Press Test. As often as you like.',
         'Runs 8 checks: the file loads, the reason is written, it runs, no future data, coverage, sane values, outliers, and "is it a copy of a feature?".',
         ['truncation test', 'rank correlation with known features'],
         'No return is shown on this screen. So a test is not a trial, and it costs nothing in the statistics.',
         'Look-ahead. One wrong shift gives a wonderful backtest. Here the last check gave a warning: this signal has a rank correlation of −0.95 with the plain 5-day return.',
         ['src/lab/check.py']),
    step('Count the trial', 'How many ideas did I try before this one?', F.ledger,
         'Press Evaluate.',
         'Writes one line in the ledger for the strategy, and one for each value of GRID. Only then it computes the results.',
         ['append-only ledger', 'Bonferroni over earlier trials'],
         'The best of 50 random ideas looks good. The p-value can only correct for the 50 if it knows them. A person forgets, a file does not.',
         'To delete a failed try. The statistics then become wrong, in your favour.',
         ['src/lab/ledger.py', 'src/evaluation/trials.py']),
    step('Does it predict?', 'Do the stocks with a high score earn more?', F.deciles,
         'Read the rank IC and the ten groups.',
         'Each day it compares the order of the scores with the order of the returns of the next 20 days. This is the rank IC. It repeats this for 1 to 60 days, per year, and per group of liquidity.',
         ['daily rank IC (Spearman)', 'deciles', 'decay over the horizon'],
         'The IC uses all the stocks and has no portfolio choice in it. So it tells you about the idea, not about the way you trade it.',
         'To read only the average. Here most of the effect is in the lowest groups: the signal knows better what to sell than what to buy.',
         ['src/evaluation/signals/ic/core.py', 'src/lab/evaluate.py']),
    step('Is it luck?', 'Could noise give the same result?', F.bootstrap,
         'Read one p-value. The limit is 0.05.',
         'Draws 1000 new histories from blocks of days. It tests all versions of the GRID together, then multiplies the p-value for the earlier trials.',
         ['studentized stationary block bootstrap', 'Politis-White block length', 'Romano-Wolf step-down'],
         'Two neighbour days share 19 of 20 days of return. The usual t-test thinks they are two proofs. On slow signals it is wrong 22% to 31% of the time instead of 5%.',
         'To correct with Bonferroni inside one GRID. The versions are almost copies, so it would be too strict. Romano-Wolf uses their real correlation.',
         ['src/evaluation/signals/bootstrap.py', 'scripts/research/calibrate_tests.py']),
    step('Does it earn?', 'What is left after costs?', F.cost_steps,
         'Read the Sharpe after costs, and its range.',
         'Builds a neutral book each week and simulates each day: trades at the open, positions that drift, spread, impact, commission and borrow fee.',
         ['square-root impact', 'bootstrap range of the Sharpe', 'deflated Sharpe', 'style regression'],
         'Prediction and money are two different questions. This signal predicts well, but it changes its mind each week, and each change must be paid.',
         'To forget the size. With 10 M$ this strategy has a Sharpe of 2.7. With 100 M$ it has 0.3, because impact grows with the size of the trade.',
         ['src/portfolio/weights_backtest.py', 'src/portfolio/costs.py', 'src/evaluation/signals/dsr.py']),
    step('Read the report and decide', 'Stop, change it, or keep it?',
         checks(lambda R: R['verdict'](R['reversal']), 'The real report of this example. Synthetic market, holdout not opened.'),
         'Decide. A change of the code is a new trial.',
         'Shows one line per check, with the number and the limit. It never says "buy".',
         ['8 to 10 checks', 'same limits for all strategies'],
         'Alone, this strategy is not worth its costs. But a book is not a list of the best strategies. Continue with "Add to a book" to see what happens.',
         'To change one parameter until all lines are green. The ledger counts it, and the p-value line becomes red.',
         ['app/views/strategy.py'])]

BOOK = [
    step('Choose the members', 'Which strategies go in the book?', F.intervals,
         'Tick strategies that are already evaluated. Their code is frozen.',
         'Lists the reports. A run of the pipeline can also be a member.',
         ['95% range, not one number'],
         'The ranges overlap a lot. So "the one with the best Sharpe" is a weak reason. A better reason is: the ideas are different.',
         'To take the best five of fifty. The best five were also the luckiest five.',
         ['app/views/build.py', 'src/lab/book.py']),
    step('Set the shares', 'How much risk for each member?', F.corr,
         'Give each strategy a share of the risk. The default is equal.',
         'Shows the correlations and the number of independent bets. It hides the Sharpe on purpose.',
         ['equal risk', 'effective number of bets'],
         'Equal shares need no estimate. Shares fitted on past returns follow noise, because a mean return is known very badly.',
         'Two strategies that look different and are the same bet. The two ML strategies count as about one.',
         ['src/lab/book.py']),
    step('Add the positions', 'What does the book really trade?', F.netting,
         'Press Build. It counts as 1 trial.',
         'Adds the positions of the members stock by stock, scales the sum to the target risk, and runs a new backtest of the sum.',
         ['netting of positions', 'one backtest of the sum'],
         'If one strategy buys and the other sells, no trade is needed. An average of two return series would miss this and count the costs twice.',
         'To add Sharpe ratios in a spreadsheet. The costs and the leverage limit belong to the sum, not to the parts.',
         ['src/lab/book.py', 'src/portfolio/weights_backtest.py']),
    step('Make it neutral and safe', 'Which risks do I refuse?', F.weights,
         'Choose the size, the target risk and the trading speed. Or keep the defaults.',
         'Estimates the covariance each week from past data. Removes the exposure to the market, to groups of similar stocks and to styles you did not choose. Then it scales the book.',
         ['Marchenko-Pastur cleaning', 'Ledoit-Wolf shrinkage', 'Louvain clusters', 'projection on zero exposure'],
         'A fund pays for alpha. It does not pay for a hidden bet on the market or on calm stocks.',
         'To believe that long dollars = short dollars means neutral. If the longs have a high beta, the book falls with the market.',
         ['src/risk/weights_pipeline.py', 'src/risk/correlation_cleaning.py', 'src/portfolio/factors.py']),
    step('Read the book', 'Is the book better than its best member?', F.growth,
         'Read the checks, the growth (logarithmic axis), the drawdowns, the costs and who brings what.',
         'Splits the risk and the return between the members, and tests the Sharpe against the best of N lucky books.',
         ['risk contribution', 'deflated Sharpe', 'drawdowns', 'capacity'],
         'Three weak ideas with low correlation beat one strong idea. In this example: Sharpe 1.6, 1.8 and 2.3 alone, 4.2 together, on the same dates.',
         'To believe the 4.2. The market is synthetic and the effects were planted, and the three ideas are known to be there. Real books are far lower.',
         ['app/views/books.py'])]

ADD = [
    step('Ask the right question', 'How good must a new strategy be?', F.needed,
         'Choose the book and the new strategy.',
         'Computes the correlation on the same days, and the Sharpe that the new strategy needs.',
         ['marginal Sharpe rule'],
         'The question is not "is it good?". The question is "is the book better with it?". For a small share: it helps if its Sharpe is above correlation × Sharpe of the book.',
         'To compare two Sharpe ratios from different dates. The lab cuts both to the days that they share.',
         ['src/lab/book.py']),
    step('Mix and pay again', 'How much of it?', lambda c, R: F.add_curve(c, R),
         'Leave the share on automatic, or choose it.',
         'Adds the positions for each share from 0% to 100% and runs the backtest with costs each time.',
         ['12 full backtests', 'same target risk'],
         'Reversal alone has a Sharpe near 0.3. With 10% of the risk the book goes up. The curve is flat near the top, so the exact share is not important.',
         'To take the top of the curve. The lab takes half of the best share, because the top is where luck helped most.',
         ['src/lab/book.py', 'app/views/addvalue.py']),
    step('Is the gain luck?', 'Is +0.24 different from zero?', F.draws,
         'Read the range of the gain, not of the Sharpe.',
         'Draws the same days for the book and for the mix, 1000 times, and looks at the difference. Then it corrects for each candidate tried on this book.',
         ['paired block bootstrap', 'trials per book'],
         'Each Sharpe has an error near ±0.9. But both have the same good and bad days, so the difference is known much better.',
         'To say "4.44 is inside the range of 4.20, so there is no gain". This ignores that the two are paired.',
         ['src/lab/book.py']),
    step('Does it hold out of sample?', 'Did I choose the share after I saw the answer?', F.halves,
         'Look at two numbers. Both must be above 0.',
         'Chooses the best share on one half, measures the gain on the other half, then changes the halves.',
         ['two-fold cross-fitting'],
         'The share is a parameter. A parameter chosen on the full history is not a proof on the full history.',
         'One half with a big gain and one half with a loss. The average looks good, but the gain is not stable.',
         ['src/lab/book.py']),
    step('Add or refuse', 'What do I tell the portfolio manager?',
         checks(lambda R: R['verdict_add'](R['add_reversal']), 'The real page for core + reversal. Synthetic market, holdout not opened.'),
         'Add it: a new version of the book is saved, and the old one stays in its history. Or do nothing.',
         'Shows the reason of the gain. Here: not new alpha (t = −0.1 after the book), but trades that cancel each other.',
         ['alpha after the book', 'cost saved by netting'],
         'The reason decides what happens next. A gain from cancelled trades disappears if you trade the strategy in another account.',
         'To call it alpha. It is a cost saving, and the page says so.',
         ['app/views/addvalue.py'])]

DATA = [
    step('Connect a source', 'Which facts do I have?', F.sources,
         'Give a name, a path and the date column, on the page Data sources.',
         'Reads some rows, shows the columns, and writes one entry in a config file.',
         ['read-only', 'one config entry per source'],
         'Data of another project stays where it is. One copy means one truth.',
         'The same ticker for another company. DD was DuPont in 2006. The entry can rename it.',
         ['src/lab/sources.py', 'config/sources.json']),
    step('Set the clock', 'When could I know this number?', F.lag,
         'Say how many days pass between the date in the file and the day you could read it.',
         'Joins each stock and day with the last value that was known. After a time without news, the value becomes missing.',
         ['point-in-time join', 'maximum age'],
         'A date in a file is often the date of the event, not the date of the news.',
         'To use a file without a lag. The backtest looks brilliant and cannot be repeated live.',
         ['src/lab/sources.py']),
    step('Write a feature', 'What do I measure?',
         code('''GROUP       = 'liquidity'
DESCRIPTION = 'Average of |return| / dollar volume, in log.
               High = a small trade moves the price.'
WINDOWS     = [20, 60]

def feature(d, window):
    return (abs(d['logret']) / d['dollar_volume'])
           .ts_mean(window).log()'''),
         'Write one function with a window. This one is the Amihud illiquidity.',
         'Tests it like a strategy: future data, coverage, outliers, correlation with the other features. Then every strategy can use it: d[\'amihud20\'].',
         ['truncation test'],
         'A feature is a measurement, without an opinion. So one feature can serve many strategies.',
         'To clean outliers with the mean of the whole history. The whole history contains the future.',
         ['custom_features/amihud.py', 'src/lab/features.py']),
    step('Use the trades inside the day', 'Does the day hide information?', F.tick,
         'Add SOURCE and a function daily(t) that turns the trades of one stock and one day into one number.',
         'Runs it on every file in parallel and keeps the result.',
         ['5-minute realised volatility', 'signed order flow'],
         'A volatility from every trade reacts in one day. A volatility from daily closes needs weeks.',
         'Not enough stocks. My tick data has 87 stocks from 2004 to 2008. It is good to learn the method, but too small to prove an effect.',
         ['custom_features/realised_vol.py', 'custom_features/order_flow.py'])]

ML = [
    step('Prepare the inputs', 'What does the model see?', F.ranks,
         'List the features and return a scikit-learn model, or a list from simple to complex.',
         'Turns each feature into a rank inside its date. The target is the rank of the 20-day return.',
         ['cross-sectional ranks'],
         'The model must learn which stock is better than another, not whether the market goes up.',
         'To scale with the mean of all the years. The model would then know the level of the future.',
         ['strategies/gbm_all_features.py', 'src/lab/ml.py']),
    step('Fit on the past only', 'Who predicts 2021?', F.walk,
         'Nothing. The calendar is fixed.',
         'Fits a new model each year on all earlier years, leaves a gap, and predicts the next year.',
         ['expanding walk-forward', '37-day gap'],
         'This is the life of a real model: it knows the past and nothing else.',
         'A random train-test split. Day t in the fit and day t+5 in the test share 15 days of return.',
         ['src/lab/ml.py', 'src/models/ml_signal.py']),
    step('Choose the model', 'Is the complex one really better?', F.one_se,
         'Give the candidates in order, the simplest first.',
         'Compares them by purged cross-validation inside the past, and takes the simplest one within one standard error of the best.',
         ['purged and embargoed CV', 'one-standard-error rule'],
         'The difference between good models is smaller than its error. Then simple is the safe choice.',
         'To choose with the test years. They would no longer be a test.',
         ['src/lab/ml.py', 'src/validation/cpcv.py']),
    step('Compare with a straight line', 'Did I need machine learning?', F.versus,
         'Read one line of the report.',
         'Gives the same data and the same calendar to a linear regression, and tests the difference of the daily ICs.',
         ['linear benchmark', 'block bootstrap of the difference'],
         'The trees have a Sharpe of 3.6 here. That sounds good, until you see that a straight line does the same.',
         'To show the Sharpe of the network and to forget the benchmark.',
         ['src/lab/evaluate.py']),
    step('Open the box', 'What did it learn?', F.importance,
         'Compare the picture with your economic reason.',
         'Shuffles one feature at a time and measures the loss. Draws the shape of each effect, and of the strongest pair.',
         ['permutation importance', 'partial dependence'],
         'If the model uses something you cannot explain, you will not know when it stops.',
         'Two features that measure the same thing. The importance is shared between them, so both look weak.',
         ['src/lab/ml.py'])]

PIPE = [
    step('01 to 03 · Data and features', 'Are the prices right, and who was there on that date?',
         F.flow([('Raw', 'never edited', 'blue'), ('Clean', 'one row per stock and day', 'blue'), ('Universe', 'members known on that date', 'blue'), ('Features', 'only past data', 'blue')],
                'Dead stocks stay in the sample until their last day, and their last return is booked.', 'Raw, clean, universe, features'),
         'Run three scripts, or one command for the demo.',
         'Adjusts prices for splits and dividends, removes doubles, and builds the list of stocks for each date. It gives a verdict: FAIL if no stock ever dies.',
         ['point-in-time universe', 'survivorship audit'],
         'A list of the companies of today is a list of winners.',
         'Yahoo has only the survivors. So I quote no result on it. CRSP is supported, and not yet run.',
         ['scripts/pipeline/02_etl_prices.py', 'scripts/pipeline/02b_build_universe.py', 'docs/survivorship.md']),
    step('04 · Signals', 'Which measurements become opinions?',
         F.flow([('Feature', 'volatility = 25%', 'blue'), ('Compare', 'with the stocks of the same day', 'violet'), ('Limit', 'tanh: no extreme value', 'violet'), ('Signal', 'between −1 and +1', 'violet')],
                'The comparison is inside one date, so it needs no future data.', 'From a feature to a signal'),
         'List the signals in one table of the script.',
         'Normalises them inside each date, adds the labels, and saves the settings, the code version and the hash of the data.',
         ['z-score inside the date', 'tanh', 'provenance'],
         'A run that you cannot repeat is not a result.',
         'A label that crosses from one stock to the next. This was bug 1 of this project. A check now stops the run.',
         ['scripts/pipeline/04_generate_signals.py', 'src/signals/combine.py']),
    step('05 · Select', 'Which signals are not luck?', lambda c, R: F.proof(c, R),
         'Read the table of admitted signals.',
         'Three gates: a written reason, the right sign, and a p-value below 0.05 after all signals and all earlier runs.',
         ['Romano-Wolf', 'block bootstrap', 'placebo and cheat signals'],
         'I test the test. Random signals must be refused, and signals built from the future must be found.',
         'A test that finds everything. Newey-West looks powerful only because it says "yes" too often.',
         ['scripts/pipeline/05_evaluate_signals.py', 'src/evaluation/signals/selection.py', 'docs/selection.md']),
    step('06 · Combine', 'How do I make one score from many signals?', F.cpcv,
         'Nothing.',
         'Averages the signals of one family, then fits an Elastic Net with weights that cannot be negative.',
         ['combinatorial purged CV', 'Elastic Net', 'one-SE rule'],
         'The signals of one family are almost copies. A free regression gives +5 to one and −5 to its twin.',
         'To quote the score of the search period. The folds use days after the test block. Only the holdout is like live trading.',
         ['scripts/pipeline/06_fit_combiner.py', 'src/models/family_combiner.py', 'src/validation/cpcv.py']),
    step('07 · Risk model', 'Which stocks move together?', F.eigen,
         'Nothing. It runs each week on the last 252 days.',
         'Removes the noise from the correlation matrix, shrinks it, and finds groups of stocks.',
         ['Marchenko-Pastur', 'Ledoit-Wolf', 'Louvain without the market mode'],
         'An optimiser loves the errors of a covariance matrix. It puts money where the risk looks too small.',
         'To look for groups before the market is removed. All stocks then look like one or two big groups.',
         ['src/risk/correlation_cleaning.py', 'src/risk/clustering.py']),
    step('08 · Weights', 'From a score to positions', F.weights,
         'Set the target risk and the leverage limit.',
         'Balances, neutralises and scales. Stops with an error if the book is not neutral.',
         ['projection', 'volatility target', 'leverage limit'],
         'The projection is the smallest change of the book that makes each unwanted exposure zero.',
         'To remove a style you want. If you selected momentum, then momentum is the bet, and it stays.',
         ['scripts/pipeline/08_construct_weights.py', 'src/portfolio/factors.py']),
    step('09 · Backtest', 'Would I paper-trade this?', F.multipliers,
         'Read the checklist at the end.',
         'Simulates each day, books the last return of dead stocks, pays all costs, and gives the holdout Sharpe with a range that counts the looks.',
         ['partial trading', 'cost stress', 'walk-forward'],
         'My costs are assumptions. So the question is not "what is the Sharpe?", but "is it still positive if I am wrong by a factor of 2?".',
         'To rebalance fully each week. On an earlier version, trading only 25% of the way cut the turnover from 73× to 14× a year.',
         ['scripts/pipeline/09_run_backtest.py', 'scripts/pipeline/run_experiment.py', 'scripts/pipeline/walk_forward.py'])]

HOLD = [
    step('Finish the search', 'Am I ready to use my only exam?',
         F.flow([('Search', 'all ideas, all trials', 'blue'), ('Freeze', 'code, shares and costs', 'violet'), ('Open', 'one look, written first', 'red')],
                'Everything before this step uses only the search period.', 'Search, freeze, open'),
         'Decide what you will do if it passes and if it fails. Then open it.',
         'Asks you to confirm, and writes the look in the ledger before it computes the result.',
         ['locked last 756 days'],
         'A period that you look at ten times is a part of your search.',
         'To change the strategy after the exam and open it again. The lab permits it, and counts it.',
         ['src/lab/evaluate.py']),
    step('Read the result', 'What can three years prove?', F.looks,
         'Read the range before the number.',
         'Makes the range wider for each look that anybody took on this dataset.',
         ['Bonferroni over the looks', 'bootstrap range'],
         'Even with one look, a Sharpe on 3 years has an error of ±1.1. A true Sharpe of 0.8 can show −0.3.',
         'To feel safe with a good holdout. It is one path of history.',
         ['src/portfolio/weights_backtest.py'])]

MODES = [('strategy', 'violet', 'Design a strategy', 'One idea, alone. Is it real, and does it earn?', STRATEGY),
         ('book', 'orange', 'Build a book', 'Many ideas, one portfolio.', BOOK),
         ('add', 'yellow', 'Add a strategy to a book', 'Is the book better with it?', ADD),
         ('data', 'blue', 'Data and features', 'From files to measurements, with the right clock.', DATA),
         ('ml', 'magenta', 'Machine learning', 'Did I need it?', ML),
         ('pipeline', 'aqua', 'The pipeline', 'The full machine in nine scripts.', PIPE),
         ('holdout', 'red', 'The final exam', 'Three locked years.', HOLD)]

SHORT = {'strategy': 'Strategy', 'book': 'Book', 'add': 'Add to a book', 'data': 'Data', 'ml': 'Machine learning', 'pipeline': 'Pipeline', 'holdout': 'Final exam'}

BUGS = [('A label crossed from one stock to the next', 'The last 20 days of each stock used prices of another company', 'src/features/returns.py'),
        ('Sharpe of overlapping returns × √252', 'Sharpe too large by about √20', 'src/evaluation/signals/performance.py'),
        ('The holdout was used to select signals', 'The exam was known in advance', 'scripts/pipeline/05_evaluate_signals.py'),
        ('The shrunk correlation was used as a covariance', 'The risk target was wrong by a large factor', 'src/risk/risk_model.py'),
        ('The crash of a dead stock was never booked', 'Long positions in dying stocks lost nothing', 'src/portfolio/weights_backtest.py'),
        ('Log returns were averaged across stocks', 'About 10% error in the return of one day of a basket', 'docs/findings.md')]


def _step(m, col, k, s, c, R):
    fig = s['fig'](c, R)
    wide = '' if isinstance(fig, str) or fig.w < 900 else ' wide'
    fig = fig if isinstance(fig, str) else fig.svg(False)
    row = lambda cls, a, b: f'<div class="row {cls}"><dt>{a}</dt><dd>{escape(b)}</dd></div>'
    links = ''.join(f'<a href="{GH}{p}">{p}</a>' for p in s['files'])
    chips = ''.join(f'<span class="chip">{escape(x)}</span>' for x in s['how'])
    return f'''<article class="step" id="{m}-{k}"><header><span class="n">{k}</span><div><h3>{escape(s["t"])}</h3><p class="q">{escape(s["q"])}</p></div></header>
<div class="cols{wide}"><figure>{fig}</figure><dl>{row("", "You", s["you"])}{row("", "The lab", s["lab"])}<div class="row"><dt>Methods</dt><dd>{chips}</dd></div>
{row("why", "Why", s["why"])}{row("trap", "Trap", s["trap"])}<div class="row"><dt>Code</dt><dd class="files">{links}</dd></div></dl></div></article>'''


def page(R, C) -> str:
    c = {k: f'var(--{k})' for k in C['light']}
    css = lambda p: ';'.join(f'--{k}:{v}' for k, v in p.items())
    tabs = ''.join(f'<a href="#{i}" style="--k:var(--{col})">{SHORT[i]}</a>' for i, col, n, _, _ in MODES)
    cards = ''.join(f'<a class="mode" href="#{i}" style="--k:var(--{col})"><b>{escape(n)}</b><span>{escape(q)}</span><i>{len(s)} steps</i></a>' for i, col, n, q, s in MODES)
    body = ''.join(f'''<section class="path" id="{i}" style="--k:var(--{col})"><h2>{escape(n)}</h2><p class="lead">{escape(q)}</p>
<nav class="track" aria-label="Steps">{"".join(f'<a href="#{i}-{k}"><b>{k}</b>{escape(s["t"])}</a>' for k, s in enumerate(S, 1))}</nav>
{"".join(_step(i, col, k, s, c, R) for k, s in enumerate(S, 1))}
<div class="pager"><button type="button" data-go="-1">← Back</button><span></span><button type="button" data-go="1">Next →</button></div></section>''' for i, col, n, q, S in MODES)
    bugs = ''.join(f'<tr><td>{escape(a)}</td><td>{escape(b)}</td><td><a href="{GH}{p}">{p.split("/")[-1]}</a></td></tr>' for a, b, p in BUGS)
    h = R['reference']['holdout']
    fig = lambda f: f(c, R).svg(False)
    return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>quant_alpha_lab, step by step</title>
<meta name="description" content="A research lab for equity long-short strategies: every step, method and reason, with diagrams.">
<!-- Made by scripts/demos/build_docs.py. Change the text in scripts/demos/docs_steps.py, not here. -->
<style>
:root{{{css(C["light"])};color-scheme:light}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{{css(C["dark"])};color-scheme:dark}}}}
:root[data-theme=dark]{{{css(C["dark"])};color-scheme:dark}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth;scroll-padding-top:70px}}
body{{margin:0;background:var(--bg);color:var(--text);font:17px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
a{{color:inherit}} a:focus-visible,button:focus-visible{{outline:3px solid var(--blue);outline-offset:2px}}
main,.bar>div{{max-width:1180px;margin:0 auto;padding:0 24px}}
.bar{{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--grid)}}
.bar>div{{display:flex;gap:4px;align-items:center;overflow-x:auto;scrollbar-width:none}}
.bar a{{padding:14px 10px 11px;font-size:14.5px;text-decoration:none;white-space:nowrap;border-bottom:3px solid transparent}}
.bar a:hover,.bar a.on{{border-color:var(--k,var(--text))}}
button{{font:inherit;font-size:15px;color:var(--text);background:var(--card);border:1px solid var(--line);border-radius:999px;padding:7px 18px;cursor:pointer}}
button:disabled{{opacity:.35;cursor:default}} .bar button{{margin-left:auto;font-size:14px;padding:4px 14px;flex:none}}
h1{{font-size:clamp(34px,5.4vw,58px);line-height:1.06;letter-spacing:-.03em;margin:72px 0 18px;max-width:17ch;text-wrap:balance}}
h2{{font-size:36px;letter-spacing:-.02em;line-height:1.15;margin:0 0 6px}} h3{{font-size:24px;margin:0;letter-spacing:-.01em}}
.lead{{font-size:20px;color:var(--sub);margin:0 0 22px;max-width:62ch}} section{{padding:64px 0 0}}
.modes{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px;margin:30px 0 0}}
.mode{{display:grid;gap:4px;align-content:start;padding:18px 20px;border-radius:16px;background:var(--card);text-decoration:none;box-shadow:inset 0 0 0 1.5px var(--k);transition:transform .15s}}
.mode:hover{{transform:translateY(-3px)}} .mode b{{font-size:18px}} .mode span,.mode i{{color:var(--sub);font-size:15px;font-style:normal}}
.fig{{background:var(--bg);border:1px solid var(--grid);border-radius:18px;padding:10px;margin:18px 0;overflow-x:auto}} .fig svg{{min-width:680px}} svg{{display:block;width:100%;height:auto}}
.track{{display:flex;gap:8px;margin:0 0 18px;overflow-x:auto;padding:3px}}
.track a{{flex:1 1 0;min-width:118px;display:flex;gap:9px;align-items:center;text-decoration:none;font-size:14.5px;line-height:1.25;padding:10px 12px;border-radius:12px;background:var(--card);border:2px solid transparent}}
.track b,.n{{flex:none;display:grid;place-items:center;width:26px;height:26px;border-radius:50%;box-shadow:inset 0 0 0 2px var(--k);font-size:14px}}
.track a.on{{border-color:var(--k)}} .track a.on b,.track a.done b{{background:var(--k);color:var(--bg)}}
.step{{background:var(--card);border-radius:20px;padding:26px 28px;margin:0 0 18px;border-top:5px solid var(--k)}}
.step header{{display:flex;gap:16px;align-items:center;margin-bottom:18px}} .step .n{{width:44px;height:44px;font-size:21px;font-weight:700}}
.q{{margin:2px 0 0;color:var(--sub);font-size:18px}}
.cols{{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,1fr);gap:30px;align-items:start}}
figure{{overflow-x:auto;margin:0;background:var(--bg);border-radius:14px;padding:12px;min-width:0}} figure svg{{min-width:480px}} dl{{margin:0;display:grid;gap:12px}}
.wide{{grid-template-columns:minmax(0,1fr)}} .wide svg{{min-width:640px}}
.row{{display:grid;grid-template-columns:82px 1fr;gap:12px}} dt{{font-weight:650;font-size:15px;padding-top:1px}} dd{{margin:0;font-size:16px;min-width:0}}
.why,.trap{{border-radius:12px;padding:10px 12px;margin:0 -12px}} .why{{background:color-mix(in srgb,var(--green) 16%,transparent)}} .trap{{background:color-mix(in srgb,var(--red) 13%,transparent)}}
.chip{{display:inline-block;border-radius:999px;box-shadow:inset 0 0 0 1.3px var(--k);padding:2px 11px;margin:0 6px 6px 0;font-size:14.5px}}
.files a{{display:block;font:13px/1.6 "SF Mono",Menlo,Consolas,monospace;overflow-wrap:anywhere}}
pre{{margin:0;padding:10px;font:14px/1.55 "SF Mono",Menlo,Consolas,monospace;overflow-x:auto}} code{{font:.88em "SF Mono",Menlo,Consolas,monospace}}
.checks{{display:grid;gap:6px;font-size:14.5px;line-height:1.35}} .checks>div{{display:flex;gap:10px;padding:7px 10px;border-radius:9px;background:var(--card)}}
.checks b{{width:18px;flex:none;text-align:center}} .pass b{{color:var(--good)}} .warn b{{color:var(--warn)}} .fail b{{color:var(--bad)}} .cap{{font-size:14px;color:var(--sub);margin:10px 4px 2px}}
.pager{{display:none;justify-content:space-between;align-items:center;color:var(--sub);font-size:15px}} .js .pager{{display:flex}} .js .path:not(.all) .step:not(.on){{display:none}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}} .panel{{background:var(--card);border-radius:16px;padding:20px 22px}} .panel h3{{font-size:19px;margin-bottom:6px}} .panel p{{margin:0}}
table{{border-collapse:collapse;width:100%;font-size:15.5px}} td,th{{text-align:left;padding:10px 12px 10px 0;border-bottom:1px solid var(--grid);vertical-align:top}} .scroll{{overflow-x:auto}}
footer{{padding:64px 0 48px;color:var(--sub);font-size:15px}}
@media (max-width:860px){{.cols{{grid-template-columns:minmax(0,1fr)}} .step{{padding:20px 16px}} h1{{margin-top:44px}} .row{{grid-template-columns:1fr;gap:2px}} main,.bar>div{{padding:0 16px}}}}
@media (prefers-reduced-motion:reduce){{*{{transition:none!important;scroll-behavior:auto!important}}}}
@media print{{.bar,.pager,.track{{display:none!important}} .js .step{{display:block!important;break-inside:avoid}}}}
</style></head><body>
<nav class="bar" aria-label="Ways of working"><div><a href="#top">Map</a>{tabs}<a href="#proof">Proof</a><a href="#run">Run it</a><button type="button" id="theme">Dark / light</button></div></nav>
<main id="top"><h1>Is this strategy skill, or luck?</h1>
<p class="lead">quant_alpha_lab is a research lab for equity long-short strategies. It takes one idea from raw prices to a portfolio, and it tries to prove at each step that the idea does not work. This page shows each step: what I do, what the lab does, which method, and why.</p>
<div class="modes">{cards}</div>
<section><h2>The whole lab in one picture</h2><p class="lead">Data become measurements. One idea becomes a strategy. Many strategies become a book.</p><div class="fig">{fig(F.big_map)}</div></section>
<section><h2>One clock for everything</h2><p class="lead">The signal is known at the close. The trade is at the next open. The return to predict starts at the same open.</p><div class="fig">{fig(F.clock)}</div></section>
<section><h2>How to read the numbers</h2><div class="two">
<div class="panel"><h3>The market is synthetic</h3><p>300 stocks, 10 years, and effects that I planted myself. I know the true answer, so I can check the lab. A Sharpe of 4 here says that the lab finds what is there. It is not a promise.</p></div>
<div class="panel"><h3>No result on real data yet</h3><p>Free price data contain only the companies that survived. A result on them would be too good. I quote none until the lab runs on data with dead stocks (CRSP).</p></div>
<div class="panel"><h3>One example goes through the page</h3><p>Reversal: stocks that fell fast come back. It predicts well, it does not pay its costs alone, and it still makes the book better. Follow it from "Design a strategy" to "Add a strategy to a book".</p></div></div></section>
{body}
<section id="proof"><h2>Can you trust the lab?</h2><p class="lead">A judge must be tested too. So the lab is tested on noise, on planted effects and on its own old bugs.</p>
<div class="fig">{fig(F.proof)}</div>
<div class="two"><div class="panel"><h3>A market with a known answer</h3><p>The reference run must find the planted momentum, reversal and illiquidity. On its holdout: rank IC {R["golden"]["holdout_ic"]:.3f}, Sharpe {h["sharpe"]:.2f} after costs (95% range {h["sharpe_ci95"][0]:.2f} to {h["sharpe_ci95"][1]:.2f}), beta {h["market_beta"]:.2f}. A golden file guards these numbers. The planted low-volatility effect is missed: it is too weak for the test. I prefer a miss to a false alarm.</p></div>
<div class="panel"><h3>The same numbers on your computer</h3><p>The demo builds the market, the strategies and the books again from the code. I built it in a clean copy: the ten Sharpe ratios were equal to six decimals.</p></div></div>
<h3 style="margin:34px 0 8px">Bugs found by review, and what they did</h3><p style="margin:0 0 8px;color:var(--sub)">Six of them. The full list, with the tests, is in the README.</p>
<div class="scroll"><table><tr><th>Bug</th><th>Effect</th><th>Where</th></tr>{bugs}</table></div></section>
<section id="run"><h2>Run it</h2><p class="lead">Python 3.11 or later. No data to download, no account.</p>
<div class="panel"><pre>git clone https://github.com/qlemoal/quant_alpha_lab.git
cd quant_alpha_lab
pip install -e .
python scripts/demos/build_demo.py     # builds the market, 7 strategies and 3 books
streamlit run app/dashboard.py         # the app</pre></div></section>
<footer>Quentin Le Moal, PhD in Mathematics (Quantitative Finance), EPFL · <a href="https://github.com/qlemoal/quant_alpha_lab">Code and README</a> · <a href="https://www.linkedin.com/in/qlemoal/">LinkedIn</a></footer>
</main>
<script>
(() => {{
  const root = document.documentElement, $ = (s, e = document) => [...e.querySelectorAll(s)];
  root.classList.add('js');
  document.getElementById('theme').onclick = () => {{
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme:dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
  }};
  const now = {{}};
  function show(path, k) {{                       // one step of one path
    const steps = $('.step', path), n = steps.length;
    k = now[path.id] = Math.max(1, Math.min(n, k));
    steps.forEach((s, i) => s.classList.toggle('on', i + 1 === k));
    $('.track a', path).forEach((a, i) => {{ a.classList.toggle('on', i + 1 === k); a.classList.toggle('done', i + 1 < k); a.toggleAttribute('aria-current', i + 1 === k); }});
    const [back, next] = $('.pager button', path);
    back.disabled = k === 1; next.disabled = k === n;
    $('.pager span', path)[0].textContent = `Step ${{k}} of ${{n}}`;
  }}
  $('.path').forEach(path => {{
    show(path, 1);
    $('.track a', path).forEach((a, i) => a.onclick = e => {{ e.preventDefault(); show(path, i + 1); history.replaceState(null, '', a.hash); }});
    $('.pager button', path).forEach(b => b.onclick = () => {{ show(path, now[path.id] + +b.dataset.go); path.scrollIntoView(); }});
  }});
  const open = () => {{ const m = location.hash.match(/^#([a-z]+)-(\\d+)$/), p = m && document.getElementById(m[1]); if (p) {{ show(p, +m[2]); p.scrollIntoView(); }} }};
  addEventListener('hashchange', open); open();
  const mark = new IntersectionObserver(es => es.forEach(e => {{ if (e.isIntersecting) $('.bar a').forEach(a => a.classList.toggle('on', a.hash === '#' + e.target.id)); }}), {{rootMargin: '-20% 0px -70% 0px'}});
  $('.path, #proof, #run').forEach(s => mark.observe(s));
}})();
</script></body></html>
'''
