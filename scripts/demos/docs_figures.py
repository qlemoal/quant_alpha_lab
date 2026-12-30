'''
The diagrams of README.md and docs/index.html. Called by build_docs.py.

One function = one figure. It gets a palette c: hex colours for the README images (light and dark files),
CSS variables for the page (so the page can change its theme). Numbers come from the saved results (R), never typed.
'''
import math
import textwrap
from html import escape

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'SF Mono', Menlo, Consolas, monospace"


class Fig:
    def __init__(self, c: dict, w: int, h: int, label: str):
        self.c, self.w, self.h, self.label, self.p = c, w, h, label, []

    def t(self, x, y, s, size=14, fill='text', anchor='start', bold=False, mono=False):
        style = (' font-weight="650"' if bold else '') + (f' font-family="{MONO}"' if mono else '')
        self.p.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.c[fill]}" text-anchor="{anchor}"{style}>{escape(str(s))}</text>')

    def para(self, x, y, s, width, size=14, fill='sub', lead=1.32, anchor='start'):
        '''Text on several lines. Returns the y of the next line.'''
        for line in textwrap.wrap(s, max(6, int(width / (size * 0.515)))):
            self.t(x, y, line, size, fill, anchor)
            y += size * lead
        return y

    def box(self, x, y, w, h, col=None, fill='card', r=12, op=1.0, sw=1.5, dash=False):
        self.p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{self.c[fill]}" fill-opacity="{op}"'
                      + (f' stroke="{self.c[col]}" stroke-width="{sw}"' if col else '') + (' stroke-dasharray="5 4"' if dash else '') + '/>')

    def line(self, x1, y1, x2, y2, col='line', sw=1.5, dash=False):
        self.p.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.c[col]}" stroke-width="{sw}"'
                      ' stroke-linecap="round"' + (' stroke-dasharray="4 4"' if dash else '') + '/>')

    def arrow(self, x1, y1, x2, y2, col='line', sw=2):
        a = math.atan2(y2 - y1, x2 - x1)
        self.line(x1, y1, x2 - 5 * math.cos(a), y2 - 5 * math.sin(a), col, sw)
        pts = ' '.join(f'{x2 - 9 * math.cos(a + d):.1f},{y2 - 9 * math.sin(a + d):.1f}' for d in (0.5, -0.5))
        self.p.append(f'<polygon points="{x2:.1f},{y2:.1f} {pts}" fill="{self.c[col]}"/>')

    def dot(self, x, y, r=5, col='blue'):
        self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.c[col]}" stroke="{self.c["bg"]}" stroke-width="1.5"/>')

    def path(self, pts, col='blue', sw=2.2, dash=False):
        self.p.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{self.c[col]}" stroke-width="{sw}"'
                      ' stroke-linejoin="round"' + (' stroke-dasharray="6 4"' if dash else '') + '/>')

    def svg(self, frame: bool) -> str:
        '''frame: an image for the README, with its own background. Else a drawing inside the page.'''
        size = f'width="{self.w}" height="{self.h}" ' if frame else ''
        back = f'<rect width="{self.w}" height="{self.h}" rx="16" fill="{self.c["bg"]}"/>' if frame else ''
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" {size}role="img" aria-label="{escape(self.label)}" '
                f'font-family="{FONT}">{back}{"".join(self.p)}</svg>')


# ============================================================================= README and page
def big_map(c, R):
    f = Fig(c, 1000, 584, 'Map of the lab: data, one strategy, one book, and the two guards')
    rows = [('DATA', 'facts', 'blue', [
                ('Sources', 'Daily prices, every trade of the day, your own files'),
                ('Clean', 'Adjusted prices. Dead stocks stay in the sample'),
                ('Universe', 'Only the stocks you could know on that date'),
                ('Features', 'Measurements: volatility, momentum, liquidity')]),
            ('STRATEGY', 'one idea, alone', 'violet', [
                ('1 Write', 'A reason, a sign, one Python function'),
                ('2 Test', 'Search for bugs. No performance is shown'),
                ('3 Evaluate', 'Rank IC, bootstrap, costs. Counts as 1 trial'),
                ('4 Read', 'Luck or skill? Stop, change or keep')]),
            ('BOOK', 'many ideas, together', 'orange', [
                ('1 Choose', 'Evaluated strategies'),
                ('2 Share', 'Risk per member. No Sharpe on screen'),
                ('3 Build', 'Positions add, opposite trades cancel'),
                ('4 Read', 'Risk, costs, who brings what'),
                ('5 Add?', 'Is the book better with it?')])]
    y = 22
    for name, sub, col, boxes in rows:
        f.box(20, y, 132, 118, None, col, op=0.16)
        f.box(20, y, 7, 118, None, col, r=3)
        f.t(40, y + 52, name, 17, 'text', bold=True)
        f.para(40, y + 74, sub, 105, 13.5)
        n, gap = len(boxes), 20
        w = (980 - 170 - gap * (n - 1)) / n
        for i, (a, b) in enumerate(boxes):
            x = 170 + i * (w + gap)
            f.box(x, y, w, 118, col, op=0.75)
            f.t(x + 14, y + 32, a, 17, 'text', bold=True)
            f.para(x + 14, y + 58, b, w - 22, 14)
            if i < n - 1:
                f.arrow(x + w + 3, y + 59, x + w + gap - 2, y + 59, col)
        if name != 'BOOK':
            f.arrow(575, y + 122, 575, y + 144, 'line')
        y += 148
    f.box(20, y, 470, 96, 'magenta', op=0.0, dash=True)
    f.t(40, y + 32, 'The ledger', 17, 'text', bold=True)
    f.para(40, y + 57, 'Each try is written down before its result exists. The more you try, the harder it is to pass.', 440, 14)
    f.box(510, y, 470, 96, 'red', op=0.0, dash=True)
    f.t(530, y + 32, 'The holdout', 17, 'text', bold=True)
    f.para(530, y + 57, 'The last 3 years are locked. Each look is counted, and each look makes the error range wider.', 440, 14)
    return f


def clock(c, R):
    f = Fig(c, 1000, 322, 'The clock: signal at the close of day t, trade at the next open, and the locked last three years')
    f.t(24, 34, 'One day', 16, bold=True)
    for i, (x, name) in enumerate([(130, 'day t'), (400, 'day t+1'), (760, 'day t+21')]):
        f.box(x, 48, 170, 44, 'line')
        f.t(x + 85, 36, name, 14, 'sub', 'middle')
        f.t(x + 10, 75, 'open', 13, 'sub')
        f.t(x + 160, 75, 'close', 13, 'sub', 'end')
    f.t(665, 76, '· · ·', 18, 'sub', 'middle')
    f.dot(300, 70, 8, 'violet')
    f.dot(400, 70, 8, 'aqua')
    f.dot(760, 70, 8, 'aqua')
    f.t(296, 116, 'signal known', 14, 'text', 'end', True)
    f.t(404, 116, 'trade', 14, 'text', 'start', True)
    f.t(764, 116, 'label ends', 14, 'text', 'start', True)
    f.arrow(404, 134, 756, 134, 'aqua')
    f.t(580, 154, 'the return that the signal must predict', 14, 'sub', 'middle')

    f.t(24, 200, 'All the years', 16, bold=True)
    f.box(24, 214, 640, 46, 'blue', 'blue', op=0.16)
    f.t(344, 243, 'Search period: look as often as you like, each try is counted', 14.5, 'text', 'middle')
    f.box(668, 214, 50, 46, 'red', 'red', op=0.22)
    f.box(722, 214, 254, 46, 'yellow', 'yellow', op=0.2)
    f.t(849, 243, 'Holdout: 3 years, locked', 14.5, 'text', 'middle')
    f.t(693, 282, 'gap: 37 days', 13.5, 'sub', 'middle')
    f.t(24, 306, 'Why the gap: a 20-day return that starts in the search period would end in the holdout.', 14, 'sub')
    return f


def evaluate(c, R):
    r = R['reversal']
    f = Fig(c, 1000, 452, 'What happens when you press Evaluate: count the trial, then two questions')
    steps = [('Your file', 'one number per stock and day', 'violet'),
             ('The ledger', 'the trial is written now, before any result', 'magenta'),
             ('Score', 'compared with the other stocks', 'blue')]
    for i, (a, b, col) in enumerate(steps):
        x = 20 + i * 330
        f.box(x, 20, 300, 78, col)
        f.t(x + 16, 48, a, 17, bold=True)
        f.t(x + 16, 74, b, 13.5, 'sub')
        if i < 2:
            f.arrow(x + 304, 59, x + 326, 59)
    f.arrow(700, 102, 255, 128)
    f.arrow(830, 102, 745, 128)
    sides = [(20, 'Does it predict?', 'no portfolio, no costs', 'aqua',
              [('Rank IC', 'does the order of the scores match the order of the returns?'),
               ('Block bootstrap', 'is it luck? Overlapping returns stay together'),
               ('Romano-Wolf', 'the best of several versions gets a harder test'),
               ('All trials', 'the p-value grows with each earlier try')]),
             (510, 'Does it earn?', 'real positions, all costs', 'orange',
              [('Neutral book', 'no bet on the market, on groups or on unwanted styles'),
               ('Costs', 'spread, market impact, commission, borrow fee'),
               ('Sharpe range', '95% range from resampled days, not one number'),
               ('Deflated Sharpe', 'can it beat the best of N lucky books?')])]
    for x, a, b, col, items in sides:
        f.box(x, 132, 470, 250, col, op=0.55)
        f.t(x + 18, 162, a, 18, bold=True)
        f.t(x + 452, 162, b, 13.5, 'sub', 'end')
        for i, (k, s) in enumerate(items):
            yy = 196 + i * 46
            f.box(x + 18, yy - 12, 4, 34, None, col, r=2)
            f.t(x + 32, yy, k, 14.5, bold=True)
            f.t(x + 32, yy + 19, s, 13.5, 'sub')
    m, p = r['pnl']['metrics'], r['predictive']
    f.t(20, 412, f'Example, {r["name"]}:', 14, bold=True)
    f.t(20, 434, f'it predicts (IC {p["mean_ic"]:+.3f}, p = {R["p_all"](r):.3f} after {r["trials"]} trials)', 14, 'sub')
    f.t(510, 434, f'but alone it earns little: Sharpe {m["sharpe_gross"]:.2f} before costs, {m["sharpe"]:.2f} after', 14, 'sub')
    return f


def weights(c, R):
    f = Fig(c, 1000, 268, 'From a score to a safe book, in six steps')
    steps = [('Score', 'one number per stock', 'violet'), ('Balance', 'dollars long = dollars short', 'blue'),
             ('Neutralise', 'remove market, groups and styles you did not choose', 'blue'), ('Scale', 'aim at 10% risk, at most 4× capital', 'aqua'),
             ('Trade 25%', 'go a quarter of the way each week', 'orange'), ('Pay', 'spread, impact, commission, borrow', 'red')]
    w = 145
    for i, (a, b, col) in enumerate(steps):
        x = 20 + i * (w + 18)
        f.box(x, 20, w, 124, col)
        f.t(x + 12, 48, a, 16, bold=True)
        f.para(x + 12, 72, b, w - 18, 13.5)
        if i < 5:
            f.arrow(x + w + 2, 82, x + w + 16, 82)
    f.t(20, 180, 'Why neutralise', 14, bold=True)
    f.para(20, 201, 'A book that is long calm stocks can look like skill. It is a known style, and a fund can buy it cheaper.', 300, 13.5)
    f.t(350, 180, 'Why a risk model', 14, bold=True)
    f.para(350, 201, 'With 300 stocks and 252 days, most correlations are noise. The noise is removed before the book is sized.', 300, 13.5)
    f.t(680, 180, 'Why trade only 25%', 14, bold=True)
    f.para(680, 201, 'The signal looks 20 days ahead, the book trades every 5 days: 5 / 20. A choice made before the test.', 300, 13.5)
    return f


def _axis(f, x0, x1, y0, y1, ticks, fmt, ymin, ymax, log=False):
    g = math.log if log else (lambda v: v)
    Y = lambda v: y1 - (g(v) - g(ymin)) / (g(ymax) - g(ymin)) * (y1 - y0)
    for v in ticks:
        f.line(x0, Y(v), x1, Y(v), 'grid', 1)
        f.t(x0 - 8, Y(v) + 4.5, fmt(v), 13, 'sub', 'end')
    return Y


def add_curve(c, R):
    a = R['add_reversal']
    f = Fig(c, 1000, 380, 'Sharpe of the book against the share of risk given to the new strategy')
    f.t(24, 34, 'A strategy that is weak alone can still help the book', 17, bold=True)
    f.t(24, 57, 'Sharpe ratio after costs, against the share of the risk given to the new strategy (reversal)', 14, 'sub')
    x0, x1, y0, y1 = 70, 610, 82, 322
    Y = _axis(f, x0, x1, y0, y1, [0, 1, 2, 3, 4, 5], str, 0, 5)
    X = lambda s: x0 + s * (x1 - x0)
    pts = [(X(p['share']), Y(p['sharpe'])) for p in a['curve']]
    base = a['curve'][0]['sharpe']
    f.line(x0, Y(base), x1, Y(base), 'sub', 1.4, True)
    f.path(pts, 'violet', 2.6)
    for s in (0, 0.25, 0.5, 0.75, 1):
        f.t(X(s), 344, f'{s:.0%}', 13, 'sub', 'middle')
    pick = next(p for p in a['curve'] if p['share'] == a['share'])
    f.dot(X(0), Y(base), 6, 'blue')
    f.dot(X(a['share']), Y(pick['sharpe']), 7, 'orange')
    f.dot(X(1), Y(a['curve'][-1]['sharpe']), 6, 'violet')
    f.t(x1, Y(base) - 8, f'book alone {base:.2f}', 13.5, 'text', 'end')
    f.t(X(0.84), Y(a['curve'][-1]['sharpe']) + 5, f'new strategy alone {a["curve"][-1]["sharpe"]:.2f}', 13.5, 'text', 'end')
    f.t(X(a['share']) + 4, Y(pick['sharpe']) - 14, f'{a["share"]:.0%} of the risk: {pick["sharpe"]:.2f}', 13.5, 'text')
    g = a['gain']
    items = [('The gain is measured on the same days', f'{g["value"]:+.2f}, 95% range {g["lo"]:+.2f} to {g["hi"]:+.2f}'),
             ('The best share is checked out of sample', 'chosen on one half, gain on the other: ' + ' and '.join(f'{x["gain"]:+.2f}' for x in a['cross'])),
             ('The lab says where the gain comes from', f'Alone it is too weak for its correlation (Sharpe {a["curve"][-1]["sharpe"]:.2f}, needed {a["needed"]:.2f}). '
              f'It helps because its trades cancel trades of the book.')]
    y = 100
    for k, s in items:
        f.box(645, y - 15, 4, 58, None, 'orange', r=2)
        f.t(660, y, k, 14.5, bold=True)
        y = f.para(660, y + 21, s, 325, 13.5) + 22
    f.t(24, 368, 'Synthetic market, before the holdout. A real alpha would have to pass the same page.', 13, 'sub')
    return f


CAL = {1: (8.7, 6.3, 3.7), 20: (9.7, 11.7, 4.3), 60: (22.0, 31.0, 4.3)}         # printed by scripts/research/calibrate_tests.py


def proof(c, R):
    f = Fig(c, 1000, 432, 'Two checks of the machine: false alarms on noise, and planted signals found')
    f.t(24, 34, '1. On pure noise, how often does a test say "real"?', 16.5, bold=True)
    f.t(24, 56, 'It should be 5%. 300 simulated signals per bar.', 13.5, 'sub')
    y1, y0 = 350, 112
    Y = _axis(f, 62, 470, y0, y1, [0, 10, 20, 30], lambda v: f'{v}%', 0, 33)
    f.line(62, Y(5), 470, Y(5), 'red', 1.6, True)
    names = [('Newey-West', 'yellow'), ('every 20th day', 'violet'), ('this lab', 'blue')]
    for i, (mem, vals) in enumerate(CAL.items()):
        for j, v in enumerate(vals):
            x = 80 + i * 134 + j * 36
            f.box(x, Y(v), 33, y1 - Y(v), None, names[j][1], r=3)
            f.t(x + 16.5, min(Y(v), Y(5)) - 6, f'{v:.0f}', 13, 'text', 'middle')
        f.t(80 + i * 134 + 52, 370, f'{mem} day{"s" if mem > 1 else ""}', 13.5, 'sub', 'middle')
    f.t(266, 392, 'how long the signal remembers', 13.5, 'sub', 'middle')
    x = 62
    for n, col in names:
        f.box(x, 80, 12, 12, None, col, r=3)
        f.t(x + 17, 91, n, 13.5)
        x += 17 + len(n) * 7.2 + 22

    f.t(520, 34, '2. Does it find what I planted, and only that?', 16.5, bold=True)
    f.t(520, 56, 'One run: 15 usual signals, 4 cheats, 20 of pure noise.', 13.5, 'sub')
    groups = [('cheat', 'Cheats', 'built from the future'), ('placebo', 'Placebos', 'random numbers'), ('real', 'Usual signals', 'some are planted')]
    X = lambda ic: 660 + ic / 0.06 * 310
    for i, v in enumerate((0, 0.02, 0.04, 0.06)):
        f.line(X(v), 112, X(v), 350, 'grid', 1)
        f.t(X(v), 370, f'{v:.2f}', 13.5, 'sub', 'middle')
    f.t(815, 392, 'strength: rank IC in the written direction', 13.5, 'sub', 'middle')
    for i, (key, a, b) in enumerate(groups):
        G = [g for g in R['gates'] if (g['family'] if g['family'] in ('cheat', 'placebo') else 'real') == key]
        yy = 152 + i * 78
        f.t(520, yy - 2, a, 14.5, bold=True)
        f.t(520, yy + 17, b, 12, 'sub')
        for k, g in enumerate(sorted(G, key=lambda g: (g['selected'], g['mean_ic'] * (g['sign'] or 1)))):
            ic = g['mean_ic'] * (g['sign'] or 1)
            f.dot(X(max(ic, -0.01)), yy + (k % 3 - 1) * 12, 7 if g['selected'] else 5, 'blue' if g['selected'] else 'line')
        n = sum(g['selected'] for g in G)
        f.t(X(0.06), yy - 26, f'{n} of {len(G)} admitted', 13.5, 'text', 'end')
    f.dot(526, 86, 7, 'blue')
    f.t(538, 91, 'admitted', 13.5)
    f.dot(616, 86, 5, 'line')
    f.t(628, 91, 'refused', 13.5)
    f.t(24, 420, 'The weakest cheat (IC 0.01) is refused: too small to separate from luck here. That is the price of few false alarms.', 13.5, 'sub')
    return f


def growth(c, R):
    a = R['add_reversal']['returns']
    f = Fig(c, 1000, 380, 'Growth of 100 dollars, log axis: the book, the new strategy, and both together')
    n = len(a['date'])
    series = {}
    for k in ('mix', 'book', 'candidate'):
        v, out = 100.0, [100.0]
        for i, r in enumerate(a[k]):
            v *= 1 + r
            if i % 10 == 9 or i == n - 1:
                out.append(v)
        series[k] = out
    top = max(max(s) for s in series.values())
    f.t(24, 34, 'Growth of 100 $ after costs, logarithmic axis', 17, bold=True)
    f.t(24, 57, f'Synthetic market, {a["date"][0]} to {a["date"][-1]}. The holdout is not in this chart.', 14, 'sub')
    ticks = [100, 150, 200, 300, 400]
    Y = _axis(f, 70, 690, 80, 336, ticks, lambda v: f'{v} $', 85, max(top * 1.08, 400), True)
    years = {}
    for i, d in enumerate(a['date']):
        years.setdefault(d[:4], i)
    for y, i in years.items():
        if i > 30:
            f.t(70 + 620 * i / n, 358, y, 13, 'sub', 'middle')
    rep = R['add_reversal']['reports']
    text = {'mix': ('book + 10% reversal', 'orange', -9), 'book': ('book alone', 'blue', 16), 'candidate': ('reversal alone', 'violet', 0)}
    for k in ('candidate', 'book', 'mix'):
        s, (name, col, dy) = series[k], text[k]
        f.path([(70 + 620 * i / (len(s) - 1), Y(v)) for i, v in enumerate(s)], col, 2)
        f.line(700, Y(s[-1]) + dy, 716, Y(s[-1]) + dy, col, 4)
        f.t(724, Y(s[-1]) + dy + 5, name, 14, bold=True)
        f.t(890, Y(s[-1]) + dy + 5, f'Sharpe {rep[k]["metrics"]["sharpe"]:.2f}', 13, 'sub')
    return f


# ============================================================================= page only (narrower)
def _bars(f, rows, x0, x1, y, dy, vmax, fmt, col='blue', lo=0.0):
    '''Horizontal bars: rows = [(name, value, colour or None)].'''
    X = lambda v: x0 + (v - lo) / (vmax - lo) * (x1 - x0)
    for name, v, cc in rows:
        f.t(x0 - 10, y + dy * 0.36, name, 14, 'text', 'end')
        f.box(min(X(v), X(0)), y, max(2, abs(X(v) - X(0))), dy * 0.55, None, cc or col, r=3)
        f.t(max(X(v), X(0)) + 7, y + dy * 0.36, fmt(v), 13.5, 'text')
        y += dy
    return y


def truncation(c, R):
    f = Fig(c, 640, 262, 'The look-ahead test: cut the later data, the values must not change')
    for y, a, x1, col in ((56, 'all the data', 610, 'blue'), (138, 'later data removed', 380, 'aqua')):
        f.t(24, y - 14, a, 14.5, bold=True)
        f.box(24, y, x1 - 24, 34, col, col, op=0.2)
        pts = [(24 + i * 8, y + 17 - 9 * math.sin(i / 3.1) - 4 * math.sin(i / 1.3)) for i in range(int((x1 - 24) / 8) + 1)]
        f.path(pts, col, 2)
    f.line(380, 36, 380, 190, 'red', 2, True)
    f.t(388, 186, 'cut', 14)
    f.para(24, 218, 'The signal before the cut must be the same in both. If a value changes, the code used the future. Three cut dates.', 590, 14)
    return f


def ledger(c, R):
    r = R['reversal']
    f = Fig(c, 640, 262, 'The ledger: one line per try, then the p-value grows')
    f.box(24, 20, 592, 104, 'magenta')
    for i, (a, b) in enumerate([('strategy', r['name']), ('variant', 'days=3, vol_days=20'), ('variant', 'days=10, vol_days=60')]):
        f.t(42, 48 + i * 28, a, 14, 'sub', mono=True)
        f.t(140, 48 + i * 28, b, 14, 'text', mono=True)
    f.t(600, 104, '+ 3 more', 13.5, 'sub', 'end')
    p = r['predictive']
    f.t(24, 164, 'p after all trials  =  p of this test  ×  all trials / trials of this test', 14.5)
    f.t(24, 196, f'{R["p_all"](r):.3f}  =  {p["p_rw"]:.3f}  ×  {r["trials"]} / {p["k"]}', 20, bold=True)
    f.t(24, 236, 'The line is written before the result. You cannot look and then forget to count.', 14, 'sub')
    return f


def deciles(c, R):
    r = R['reversal']
    d = r['predictive']['deciles']
    f = Fig(c, 640, 300, 'Return of the ten groups of stocks, from the lowest to the highest score')
    f.t(24, 30, 'Return of ten groups of stocks, against the average, per year', 15, bold=True)
    m = max(abs(v) for v in d) * 1.15
    Y = _axis(f, 64, 616, 50, 246, [-0.08, -0.04, 0, 0.04], lambda v: f'{v:+.0%}' if v else '0', -m, m * 0.55)
    for i, v in enumerate(d):
        x = 74 + i * 54
        f.box(x, min(Y(v), Y(0)), 44, max(2, abs(Y(v) - Y(0))), None, 'blue', r=3)
        f.t(x + 22, 268, str(i + 1), 13.5, 'sub', 'middle')
    f.t(64, 291, 'lowest score', 13.5, 'sub')
    f.t(616, 291, 'highest score', 13.5, 'sub', 'end')
    return f


def bootstrap(c, R):
    b = R['reversal']['predictive']['block']
    f = Fig(c, 640, 268, 'Block bootstrap: resample blocks of days, not single days')
    f.t(24, 30, 'The real history, cut in blocks of days', 14.5, bold=True)
    cols = ['blue', 'aqua', 'violet', 'orange', 'yellow', 'magenta']
    order = [3, 0, 0, 5, 2, 3]
    for y, idx in ((42, range(6)), (122, order), (172, [1, 4, 2, 2, 5, 0])):
        for i, k in enumerate(idx):
            f.box(24 + i * 99, y, 95, 34, None, cols[k], op=0.55, r=6)
            f.t(24 + i * 99 + 47, y + 22, str(k + 1), 14, 'text', 'middle', True)
    f.t(24, 112, 'New histories, drawn at random (1000 of them)', 14.5, bold=True)
    f.para(24, 234, f'Neighbour days share 20-day returns, so they are not independent. A block keeps them together. Length from the data (Politis-White), here {b:.0f} days on average.', 595, 13.5)
    return f


def cost_steps(c, R):
    p = R['reversal']['pnl']
    k = p['costs']
    gross = p['metrics']['gross_return_simple_ann']
    f = Fig(c, 640, 300, 'Return per year before costs, each cost, and what is left')
    f.t(24, 30, 'Where the money goes, per year', 15, bold=True)
    rows = [('before costs', gross, None), ('spread', k['spread'], 1), ('market impact', k['impact'], 1), ('commission', k['commission'], 1),
            ('borrow fee', k['borrow'], 1), ('left', gross - sum(k.values()), None)]
    X = lambda v: 140 + v / gross * 420
    left, y = gross, 52
    for name, v, cost in rows:
        f.t(130, y + 18, name, 14, 'text', 'end')
        a, b = (left - v, left) if cost else (0, v)
        f.box(X(a), y, max(2, X(b) - X(a)), 24, None, 'red' if cost else 'blue', r=3)
        f.t(X(b) + 8, y + 18, f'{-v:.1%}' if cost else f'{v:.1%}', 13.5)
        left = left - v if cost else left
        y += 36
    f.t(24, 288, f'Impact = 0.5 × daily volatility × √(trade / daily volume), for 100 M$.', 13.5, 'sub')
    return f


def intervals(c, R):
    f = Fig(c, 640, 306, 'Sharpe ratio of each evaluated strategy with its 95 percent range')
    f.t(24, 30, 'Sharpe after costs, with its 95% range', 15, bold=True)
    X = lambda v: 330 + v / 5 * 270
    for v in (-2, 0, 2, 4):
        f.line(X(v), 46, X(v), 250, 'line' if v == 0 else 'grid', 1.2)
        f.t(X(v), 270, f'{v:+d}' if v else '0', 13, 'sub', 'middle')
    core = ('momentum_12_1', 'low_volatility', 'illiquid_stocks')
    for i, r in enumerate(sorted(R['evals'], key=lambda r: -r['pnl']['metrics']['sharpe'])):
        m, y = r['pnl']['metrics'], 62 + i * 29
        lo, hi = m['sharpe_ci95']
        col = 'orange' if r['name'] in core else 'line'
        f.t(24, y + 5, r['name'].replace('_in_volatile_stocks', ''), 13.5, bold=r['name'] in core)
        f.line(X(lo), y, X(hi), y, col, 3)
        f.dot(X(m['sharpe']), y, 6, col)
    f.t(330, 296, 'orange = the three members of the example book', 13, 'sub', 'middle')
    return f


def corr(c, R):
    m = R['core']['report']['members']
    names = [n.split(':')[1].rsplit('__', 1)[0] for n in m['names']]
    f = Fig(c, 640, 268, 'Correlation of the three members')
    f.t(24, 30, 'Correlation of the daily returns', 15, bold=True)
    short = {'momentum_12_1': 'momentum', 'low_volatility': 'low vol.', 'illiquid_stocks': 'illiquid'}
    for i, a in enumerate(names):
        f.t(118, 82 + i * 50, short[a], 14, 'text', 'end')
        f.t(166 + i * 88, 218, short[a], 13.5, 'sub', 'middle')
        for j in range(3):
            v = m['corr'][i][j]
            f.box(124 + j * 88, 52 + i * 50, 85, 47, None, 'line' if i == j else 'blue', r=6, op=0.25 if i == j else 0.10 + min(0.8, abs(v) * 1.6))
            f.t(166 + j * 88, 81 + i * 50, '1' if i == j else f'{v:+.2f}', 15, 'text', 'middle')
    f.t(420, 84, f'{min(m["bets"], 3):.0f} members =', 16)
    f.t(420, 110, '3 independent bets', 18, bold=True)
    f.para(420, 140, f'Compare: the two ML strategies have a correlation of {R["twice"]["report"]["members"]["corr"][0][1]:.2f}. '
           f'They count as {R["twice"]["report"]["members"]["bets"]:.2f} bets.', 205, 14)
    f.t(24, 252, 'No Sharpe is on this screen, so you cannot tune the shares until the past looks good.', 13.5, 'sub')
    return f


def netting(c, R):
    f = Fig(c, 640, 268, 'Example: opposite positions cancel before the trade')
    f.t(24, 30, 'Positions add up, then only the sum is traded', 15, bold=True)
    f.t(616, 30, 'invented example', 13, 'sub', 'end')
    for j, h in enumerate(('stock A', 'stock B', 'stock C')):
        f.t(260 + j * 130, 62, h, 14, 'sub', 'middle')
    for i, (name, v, col) in enumerate([('momentum', (30, -20, 10), 'violet'), ('low volatility', (-25, -10, 30), 'aqua'), ('the book trades', (5, -30, 40), 'orange')]):
        y = 76 + i * 48 + (12 if i == 2 else 0)
        f.t(24, y + 25, name, 14.5, bold=i == 2)
        for j, x in enumerate(v):
            f.box(205 + j * 130, y, 110, 38, None, col, op=0.6 if i == 2 else 0.22, r=8)
            f.t(260 + j * 130, y + 25, f'{x:+d} $', 15, 'text', 'middle', i == 2)
    f.line(24, 172, 616, 172, 'line')
    f.para(24, 252, 'Two separate accounts would pay for 125 $. The book pays for 75 $.', 595, 14)
    return f


def needed(c, R):
    f = Fig(c, 640, 270, 'Sharpe that a new strategy needs, against the Sharpe it has')
    f.t(24, 30, 'Needed Sharpe = correlation with the book × Sharpe of the book', 15, bold=True)
    y = 72
    for name, a in (('reversal', R['add_reversal']), ('boosted trees', R['add_gbm'])):
        have, book = a['curve'][-1]['sharpe'], a['curve'][0]['sharpe']
        f.t(24, y, f'{name}: correlation {a["corr"]["daily"]:.2f} × {book:.2f}', 14.5, bold=True)
        _bars(f, [('needed', a['needed'], 'line'), ('has', have, 'blue')], 90, 540, y + 12, 30, 4.2, lambda v: f'{v:.2f}')
        y += 98
    f.t(24, 262, 'A low correlation makes a weak strategy useful. A copy must be almost as good as the book.', 13.5, 'sub')
    return f


def draws(c, R):
    g = R['add_reversal']['gain']
    f = Fig(c, 640, 280, 'Distribution of the Sharpe gain over 1000 resampled histories')
    f.t(24, 30, 'Gain in Sharpe over 1000 resampled histories', 15, bold=True)
    xs, ns = g['draws']['x'], g['draws']['n']
    X = lambda v: 40 + v / 0.4 * 570
    for x, n in zip(xs, ns):
        inside = g['lo'] <= x <= g['hi']
        f.box(X(x) - 4, 226 - n / max(ns) * 160, 8, n / max(ns) * 160, None, 'blue' if inside else 'line', r=1)
    f.line(X(0), 50, X(0), 226, 'red', 2)
    f.t(X(0) + 8, 62, 'no gain', 14)
    for v in (0, 0.1, 0.2, 0.3, 0.4):
        f.t(X(v), 246, f'{v:+.1f}' if v else '0', 13, 'sub', 'middle')
    f.t(24, 272, f'95% range {g["lo"]:+.2f} to {g["hi"]:+.2f}. The same days are drawn for both, so the common noise cancels.', 13.5, 'sub')
    return f


def halves(c, R):
    a = R['add_reversal']['cross']
    f = Fig(c, 640, 250, 'Choose the share on one half of the history, measure on the other half')
    for i, r in enumerate(a):
        y = 34 + i * 92
        for j, name in enumerate(('first half', 'second half')):
            pick = j == i
            f.box(24 + j * 215, y, 208, 52, 'blue' if pick else 'orange', 'blue' if pick else 'orange', op=0.2)
            f.t(128 + j * 215, y + 23, name, 14, 'sub', 'middle')
            f.t(128 + j * 215, y + 43, f'choose the share: {r["share"]:.0%}' if pick else 'measure the gain', 14, 'text', 'middle', True)
        f.arrow(456, y + 26, 482, y + 26)
        f.t(492, y + 33, f'{r["gain"]:+.2f}', 22, bold=True)
    f.para(24, 226, 'The best share of the full history always looks good on the full history. So it is not used as proof.', 595, 13.5)
    return f


def ranks(c, R):
    f = Fig(c, 640, 250, 'Raw values become ranks between minus one and plus one')
    f.t(24, 30, 'One date, one feature, five stocks', 15, bold=True)
    f.t(616, 30, 'invented example', 13, 'sub', 'end')
    raw, rk = (12, 15, 18, 25, 240), (-1, -0.5, 0, 0.5, 1)
    for y, vals, name, col in ((82, raw, 'volatility, %', 'line'), (168, rk, 'rank', 'blue')):
        f.t(24, y + 5, name, 14)
        lo, hi = min(vals), max(vals)
        f.line(150, y, 600, y, 'grid', 2)
        for v in vals:
            x = 160 + (v - lo) / (hi - lo) * 430
            f.dot(x, y, 7, col)
            if v in (12, 25, 240) or name == 'rank':
                f.t(x, y - 14, v, 13, 'sub', 'middle')
    f.arrow(375, 98, 375, 136)
    f.t(24, 230, 'One extreme stock cannot rule the fit. A missing value becomes 0, the average.', 14, 'sub')
    return f


def walk(c, R):
    f = Fig(c, 640, 262, 'Walk-forward: each year is predicted by a model fitted on earlier years')
    f.t(24, 30, 'Each year gets its own model', 15, bold=True)
    for i, y in enumerate((2020, 2021, 2022)):
        yy, x1 = 50 + i * 48, 300 + i * 84
        f.box(24, yy, x1 - 24, 34, 'blue', 'blue', op=0.2)
        f.t(40, yy + 22, 'fit on the past', 14)
        f.box(x1 + 2, yy, 18, 34, None, 'red', op=0.45, r=3)
        f.box(x1 + 22, yy, 82, 34, 'orange', 'orange', op=0.25)
        f.t(x1 + 63, yy + 22, y, 14, 'text', 'middle', True)
    f.box(24, 206, 12, 12, None, 'red', op=0.45, r=3)
    f.t(42, 217, 'gap of 37 days: no label of the past reaches into the predicted year', 14, 'sub')
    f.t(24, 248, 'In a random split, the days before and after a test day would give the answer away.', 14, 'sub')
    return f


def one_se(c, R):
    cv = R['gbm']['model']['years'][0]['cv']
    f = Fig(c, 640, 236, 'One standard error rule between two tree models')
    f.t(24, 30, 'Rank IC in cross-validation, ± 1 standard error', 15, bold=True)
    X = lambda v: 210 + (v - 0.045) / 0.028 * 390
    for v in (0.05, 0.06, 0.07):
        f.line(X(v), 46, X(v), 150, 'grid')
        f.t(X(v), 170, f'{v:.2f}', 13, 'sub', 'middle')
    for i, ((ic, se), name) in enumerate(zip(cv, ('depth 2 (simple)', 'depth 3'))):
        y = 72 + i * 48
        f.t(24, y + 5, name, 14.5, bold=i == 0)
        f.line(X(ic - se), y, X(ic + se), y, 'blue' if i == 0 else 'line', 3)
        f.dot(X(ic), y, 7, 'blue' if i == 0 else 'line')
    f.para(24, 200, 'Rule: take the simplest model within one standard error of the best. Here the simple one is also the best.', 595, 14)
    return f


def versus(c, R):
    y = [k for k in R['gbm']['model']['years'] if 'ic' in k]
    v = R['gbm']['model']['versus_linear']
    f = Fig(c, 640, 286, 'Rank IC per predicted year: trees against a straight line')
    f.t(24, 30, 'Rank IC of each predicted year', 15, bold=True)
    Y = _axis(f, 64, 616, 76, 224, [0, 0.04, 0.08], lambda a: f'{a:.2f}', 0, 0.09)
    for i, k in enumerate(y):
        for j, (val, col) in enumerate(((k['ic'], 'violet'), (k['ic_linear'], 'yellow'))):
            x = 110 + i * 175 + j * 56
            f.box(x, Y(val), 52, 224 - Y(val), None, col, r=3)
            f.t(x + 26, Y(val) - 6, f'{val:.3f}', 13, 'text', 'middle')
        f.t(110 + i * 175 + 54, 243, k['year'], 13.5, 'sub', 'middle')
    for x, n, col in ((64, 'boosted trees', 'violet'), (184, 'linear regression', 'yellow')):
        f.box(x, 46, 12, 12, None, col, r=3)
        f.t(x + 18, 57, n, 13.5)
    f.t(24, 276, f'Average {v["ic"]:.3f} against {v["ic_linear"]:.3f}, p = {v["p"]:.2f}. Here the straight line is enough.', 14, 'sub')
    return f


def importance(c, R):
    f = Fig(c, 640, 290, 'Rank IC lost when one feature is shuffled')
    f.t(24, 30, 'Rank IC lost when one feature is shuffled', 15, bold=True)
    _bars(f, [(k['feature'], k['ic_lost'], None) for k in R['gbm']['model']['importance']], 130, 540, 48, 27, 0.027, lambda v: f'{v:.3f}', 'violet')
    f.t(24, 282, 'Liquidity leads. The market was built with a premium for the 20% least liquid stocks.', 13.5, 'sub')
    return f


def sources(c, R):
    f = Fig(c, 640, 256, 'Three kinds of data source and how a strategy reads them')
    for i, (a, b, code) in enumerate([('Dataset', 'a market of the lab: prices and features', "d['vol20']"),
                                      ('Table', 'one row per day, or per stock and day', "d.source('us_prices', 'close')"),
                                      ('Ticks', 'one file per day, many rows inside the day', "SOURCE = 'trades'")]):
        y = 20 + i * 68
        f.box(24, y, 592, 58, 'blue')
        f.t(42, y + 25, a, 15.5, bold=True)
        f.t(42, y + 45, b, 13.5, 'sub')
        f.t(600, y + 35, code, 13.5, 'text', 'end', mono=True)
    f.t(24, 246, 'The files stay where they are. They are never copied and never changed.', 14, 'sub')
    return f


def lag(c, R):
    f = Fig(c, 640, 220, 'A balance sheet of March is only known in May')
    f.line(30, 90, 610, 90, 'line', 3)
    for x, a, b, col in ((90, '31 March', 'date in the file', 'line'), (380, '30 May', 'first day you may use it', 'aqua')):
        f.dot(x, 90, 9, col)
        f.t(x, 66, a, 15, 'text', 'middle', True)
        f.t(x, 122, b, 14, 'sub', 'middle')
    f.arrow(104, 90, 366, 90, 'red', 3)
    f.t(235, 82, 'lag_days = 60', 14.5, 'text', 'middle', mono=True)
    f.para(24, 168, 'Without the lag, the test would know the profit of a company two months before the market. The lab applies the lag, so a strategy file cannot forget it.', 595, 14)
    return f


def tick(c, R):
    f = Fig(c, 640, 250, 'Many trades of one day become one number, known at the close')
    pts = [(30 + i * 5, 84 - 26 * math.sin(i / 9) - 9 * math.sin(i / 2.3) - 5 * math.sin(i * 1.7)) for i in range(64)]
    f.path(pts, 'blue', 1.6)
    f.t(30, 30, 'every trade of day t', 14.5, bold=True)
    f.t(30, 146, '09:30', 13, 'sub')
    f.t(345, 146, '16:00', 13, 'sub', 'end')
    f.arrow(362, 84, 420, 84)
    f.box(430, 52, 180, 64, 'violet')
    f.t(520, 78, 'volatility of day t', 14, 'sub', 'middle')
    f.t(520, 102, '14% a year', 17, 'text', 'middle', True)
    f.t(520, 146, 'trade at the open of t+1', 13.5, 'sub', 'middle')
    f.para(24, 186, '5-minute steps: from trade to trade the price jumps between bid and ask, and that would look like volatility. The result is saved, so the second run is fast.', 595, 14)
    return f


def looks(c, R):
    f = Fig(c, 640, 262, 'Error range of a three-year Sharpe ratio for 1, 3 and 10 looks')
    f.t(24, 30, 'Error of a Sharpe measured on 3 years, 95% range', 15, bold=True)
    X = lambda v: 350 + v * 140
    for v in (-1, 0, 1):
        f.line(X(v), 46, X(v), 190, 'line' if v == 0 else 'grid')
        f.t(X(v), 210, f'{v:+d}' if v else '0', 13, 'sub', 'middle')
    for i, (n, z) in enumerate(((1, 1.96), (3, 2.394), (10, 2.807))):
        e, y = z / math.sqrt(3), 70 + i * 44
        f.t(24, y + 5, f'{n} look{"s" if n > 1 else ""}', 14.5, bold=True)
        f.line(X(-e), y, X(e), y, 'orange', 5)
        f.t(X(e) + 10, y + 5, f'± {e:.2f}', 14)
    f.t(24, 246, 'Error ≈ z / √years. If you look more often, z grows, and a PASS becomes harder.', 14, 'sub')
    return f


def cpcv(c, R):
    f = Fig(c, 640, 250, 'Purged cross-validation: ten blocks, two are the test')
    f.t(24, 30, '10 blocks of time, 2 are the test: 45 combinations', 15, bold=True)
    for r, test in enumerate(((1, 5), (3, 8), (0, 9))):
        for k in range(10):
            x, y = 24 + k * 60, 48 + r * 46
            t = k in test
            f.box(x, y, 56, 34, None, 'orange' if t else 'blue', op=0.7 if t else 0.2, r=5)
            for s, on in ((x, k - 1 in test), (x + 46, k + 1 in test)):
                if on and not t:
                    f.box(s, y, 10, 34, None, 'red', op=0.7, r=2)
    for x, n, col, op in ((24, 'fit', 'blue', 0.25), (90, 'test', 'orange', 0.7), (170, 'removed: labels overlap the test', 'red', 0.7)):
        f.box(x, 198, 12, 12, None, col, op=op, r=3)
        f.t(x + 18, 209, n, 13.5)
    f.t(24, 240, 'Without the red parts, day t in the fit would share its return with day t+5 in the test.', 13.5, 'sub')
    return f


def eigen(c, R):
    f = Fig(c, 640, 262, 'Eigenvalues below the noise limit are flattened')
    f.t(24, 30, 'Eigenvalues of a correlation matrix (test with a known answer)', 15, bold=True)
    vals = [12.84, 7.21, 3.39, 1.27, 1.1, 1.0, 0.9, 0.8]            # first four: docs/findings.md 2026-09-15; the rest is a sketch
    for i, v in enumerate(vals[:4]):
        h = v / 13 * 150
        f.box(60 + i * 72, 210 - h, 56, h, None, 'blue' if v > 1.69 else 'line', r=3)
        f.t(88 + i * 72, 203 - h, f'{v:.2f}', 13.5, 'text', 'middle')
    f.line(50, 210 - 1.69 / 13 * 150, 350, 210 - 1.69 / 13 * 150, 'red', 2, True)
    f.para(370, 84, '3 groups of stocks were planted. Exactly 3 eigenvalues are above the noise limit of 1.69 (red line).', 250, 14.5, 'text')
    f.t(24, 244, 'Limit for pure noise: (1 + √(stocks / days))². The values below it are replaced by their mean.', 13.5, 'sub')
    return f


def multipliers(c, R):
    m = R['reference']['holdout']['sharpe_vs_cost_multiplier']
    f = Fig(c, 640, 250, 'Holdout Sharpe if the costs are 0, 1, 2 or 3 times the assumption')
    f.t(24, 30, 'Holdout Sharpe if my cost assumption is wrong', 15, bold=True)
    _bars(f, [(f'{k} costs', m[k], 'blue' if k == '1x' else 'line') for k in ('0x', '1x', '2x', '3x')], 110, 540, 56, 40, 4.6, lambda v: f'{v:.2f}')
    f.t(24, 238, 'Reference run on the synthetic market. The check asks: is it still above 0 at 2x?', 13.5, 'sub')
    return f


def flow(items, note, label):
    '''A small chain of boxes with a note under it.'''
    def draw(c, R):
        n = len(items)
        f = Fig(c, 640, 190, label)
        w = (592 - 20 * (n - 1)) / n
        for i, (a, b, col) in enumerate(items):
            x = 24 + i * (w + 20)
            f.box(x, 20, w, 106, col)
            f.t(x + 12, 48, a, 15, bold=True)
            f.para(x + 12, 70, b, w - 18, 13)
            if i < n - 1:
                f.arrow(x + w + 2, 73, x + w + 18, 73)
        f.para(24, 154, note, 595, 14)
        return f
    return draw


README = {'map': big_map, 'clock': clock, 'evaluate': evaluate, 'weights': weights, 'add': add_curve, 'proof': proof, 'growth': growth}
