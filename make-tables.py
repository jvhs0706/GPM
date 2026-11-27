"""Build Tables 2-4 of the paper from the CSV logs.

Reads  $LOG_DIR/{cifar10-da,gm,l2}.csv   (default LOG_DIR: logs)
Writes $TABLE_DIR/table{2,3,4}.tex      (default TABLE_DIR: tables)
       $TABLE_DIR/tables.tex            standalone document that \\input{}s all three

The table{2,3,4}.tex fragments use booktabs + multirow, so they can be dropped
into the paper source in place of the original tables. A plain-text preview of
each table is also printed to stdout.
"""
import math
import os
import sys

import pandas as pd

LOG_DIR = os.environ.get('LOG_DIR', 'logs')
TABLE_DIR = os.environ.get('TABLE_DIR', 'tables')

MODEL_NAMES = {
    'lenet': 'LeNet5',
    'vgg19_bn': 'VGG19',
    'resnet50': 'ResNet50',
    'mobilenet_v2': 'MobileNetV2',
}
CIFAR_MODELS = ['vgg19_bn', 'resnet50', 'mobilenet_v2']
BETAS = [1e-5, 1e-4, 1e-3]
CLIP_NORMS = [4.0, 8.0]


def sig(x, digits=2):
    """Round to `digits` significant figures, as a plain string (e.g. 980, 1.4, 0.025)."""
    if x == 0 or not math.isfinite(x):
        return str(x)
    decimals = digits - 1 - int(math.floor(math.log10(abs(x))))
    return f'{round(x, decimals):.{max(decimals, 0)}f}'


def sig_tex(x, digits=2):
    """Like `sig`, but very small numbers are written in scientific notation for LaTeX."""
    if x != 0 and abs(x) < 1e-3:
        exp = int(math.floor(math.log10(abs(x))))
        return f'${x / 10**exp:.{digits - 1}f} \\times 10^{{{exp}}}$'
    return sig(x, digits)


def params_str(n):
    """Number of parameters, e.g. 38958922 -> 39M, 2236682 -> 2.2M."""
    return f'{sig(n / 1e6)}M'


def load(name):
    path = os.path.join(LOG_DIR, f'{name}.csv')
    if not os.path.exists(path):
        print(f'[skip] {path} not found', file=sys.stderr)
        return None
    return pd.read_csv(path)


def write(name, body):
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, f'{name}.tex')
    with open(path, 'w') as f:
        f.write(body)
    print(f'[wrote] {path}', file=sys.stderr)


# ---------------------------------------------------------------------------
# Table 2: distinguishing attack success rates (%) on DP-SGD with CIFAR-10
# ---------------------------------------------------------------------------
def table2(df):
    df = df.copy()
    df['converged'] = df['converged'].astype(str) == 'True'
    df['sr'] = (df['success_rate'] * 100).round().astype(int)

    missing = []
    for model in CIFAR_MODELS:
        for conv in [False, True]:
            if df[(df.model == model) & (df.converged == conv)].empty:
                missing.append(f'{model} converged={conv}')
    if missing:
        print(f'[warn] Table 2: no rows for {", ".join(missing)}', file=sys.stderr)

    cols = [(c, b) for c in CLIP_NORMS for b in BETAS]
    lines = [
        r'\begin{tabular}{lllcc' + 'c' * len(cols) + '}',
        r'\toprule',
        r'\multirow{2}{*}{Model} & \multirow{2}{*}{$d$} & \multirow{2}{*}{Converged} & '
        r'\multirow{2}{*}{$\varepsilon^*$} & \multirow{2}{*}{$\gamma\,(\times 10^3)$} & '
        r'\multicolumn{3}{c}{$\beta\ (C=4)$} & \multicolumn{3}{c}{$\beta\ (C=8)$} \\',
        r'\cmidrule(lr){6-8} \cmidrule(lr){9-11}',
        r' & & & & & ' + ' & '.join(['$10^{-5}$', '$10^{-4}$', '$10^{-3}$'] * 2) + r' \\',
        r'\midrule',
    ]
    text = []
    for model in CIFAR_MODELS:
        dm = df[df.model == model]
        if dm.empty:
            continue
        n_rows = dm[['converged', 'eps_comp']].drop_duplicates().shape[0]
        d = params_str(dm.num_params.iloc[0])
        gamma = sig(dm.gamma.iloc[0] / 1e3)
        first_model_row = True
        for conv in [False, True]:
            dc = dm[dm.converged == conv]
            if dc.empty:
                continue
            epss = sorted(dc.eps_comp.unique())
            conv_label = r'\ding{51} (' + f'{dc.acc.iloc[0] * 100:.1f}' + r'\%)' if conv else r'\ding{55}'
            for k, eps in enumerate(epss):
                de = dc[dc.eps_comp == eps]
                vals = []
                for c, b in cols:
                    hit = de[(de.clip_norm == c) & ((de.beta - b).abs() < 1e-12)]
                    vals.append(str(hit.sr.iloc[0]) if not hit.empty else '--')
                cells = [
                    rf'\multirow{{{n_rows}}}{{*}}{{{MODEL_NAMES[model]}}}' if first_model_row else '',
                    rf'\multirow{{{n_rows}}}{{*}}{{{d}}}' if first_model_row else '',
                    rf'\multirow{{{len(epss)}}}{{*}}{{{conv_label}}}' if k == 0 else '',
                    f'{eps:g}',
                    rf'\multirow{{{n_rows}}}{{*}}{{{gamma}}}' if first_model_row else '',
                ] + vals
                lines.append(' & '.join(cells) + r' \\')
                text.append(f'{MODEL_NAMES[model]:<12} {d:>5} {"Y" if conv else "N"} '
                            f'{"(%.1f%%)" % (dc.acc.iloc[0] * 100) if conv else "       "} '
                            f'eps={eps:<5g} gamma={gamma:>4}e3  ' + ' '.join(f'{v:>3}' for v in vals))
                first_model_row = False
        lines.append(r'\midrule' if model != CIFAR_MODELS[-1] else r'\bottomrule')
    lines.append(r'\end{tabular}')
    write('table2', '\n'.join(lines) + '\n')
    print('Table 2: success rates (%), columns = C=4 [1e-5 1e-4 1e-3] | C=8 [1e-5 1e-4 1e-3]')
    print('\n'.join(text) + '\n')


# ---------------------------------------------------------------------------
# Table 3: median ||q(D)|| and ||q(D) - q(D')||
# ---------------------------------------------------------------------------
def table3(df):
    df = df.copy()
    df['pretrained'] = df['pretrained'].astype(str) == 'True'
    lines = [
        r'\begin{tabular}{llcccc}',
        r'\toprule',
        r'\multirow{2}{*}{Task} & Model & \multicolumn{2}{c}{$\|q(D)\|$} & \multicolumn{2}{c}{$\|q(D) - q(D^\prime)\|$} \\',
        r'\cmidrule(lr){3-4} \cmidrule(lr){5-6}',
        r' & Converged & \ding{55} & \ding{51} & \ding{55} & \ding{51} \\',
        r'\midrule',
    ]
    print('Table 3: medians        ||q|| (N, Y)        ||q-q\'|| (N, Y)')
    for (dataset, model), g in df.groupby(['dataset', 'model'], sort=False):
        nc, c = g[~g.pretrained], g[g.pretrained]
        if nc.empty or c.empty:
            print(f'[warn] Table 3: incomplete rows for {dataset}/{model}', file=sys.stderr)
            continue
        vals = [nc.l2_median.iloc[0], c.l2_median.iloc[0], nc.l2_diff_median.iloc[0], c.l2_diff_median.iloc[0]]
        task = 'MNIST' if dataset == 'mnist' else 'CIFAR-10'
        lines.append(' & '.join([task, MODEL_NAMES.get(model, model)] + [sig_tex(v) for v in vals]) + r' \\')
        print(f'{task:<9} {MODEL_NAMES.get(model, model):<12} ' + '  '.join(f'{sig(v):>8}' for v in vals))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('table3', '\n'.join(lines) + '\n')
    print()


# ---------------------------------------------------------------------------
# Table 4: l2 errors of GM / GPM vs. the theoretical expectation
# ---------------------------------------------------------------------------
def table4(df):
    epss = sorted(df.eps.unique())
    lines = [
        r'\begin{tabular}{ll' + 'c' * len(epss) + '}',
        r'\toprule',
        r' & $\varepsilon^*$ & ' + ' & '.join(f'{e:g}' for e in epss) + r' \\',
        r'\midrule',
    ]
    print('Table 4: l2 error      ' + ''.join(f'{e:>10g}' for e in epss))
    dims = sorted(df.dim.unique())
    for i, dim in enumerate(dims):
        dd = df[df.dim == dim].set_index('eps')
        for j, (col, label) in enumerate([('expect', 'Expect'), ('gm', 'GM'), ('gpm', 'GPM')]):
            vals = [f'{dd.loc[e, col]:.1f}' if e in dd.index else '--' for e in epss]
            head = rf'\multirow{{3}}{{*}}{{$d = {dim}$}}' if j == 0 else ''
            lines.append(' & '.join([head, label] + vals) + r' \\')
            print(f'd={dim:<6} {label:<7}' + ''.join(f'{v:>10}' for v in vals))
        lines.append(r'\midrule' if i < len(dims) - 1 else r'\bottomrule')
    lines.append(r'\end{tabular}')
    write('table4', '\n'.join(lines) + '\n')
    print()


STANDALONE = r"""\documentclass{article}
\usepackage[margin=1in]{geometry}
\usepackage{booktabs,multirow,pifont,amsmath}
\begin{document}
%s
\end{document}
"""

if __name__ == '__main__':
    built = []
    for name, fn, log in [('table2', table2, 'cifar10-da'), ('table3', table3, 'gm'), ('table4', table4, 'l2')]:
        df = load(log)
        if df is not None:
            fn(df)
            built.append(name)
    captions = {
        'table2': 'Distinguishing attack success rates (\\%) on DP-SGD with CIFAR-10 (paper Table 2).',
        'table3': 'Median magnitude of gradients and of gradient differences (paper Table 3).',
        'table4': 'Actual $\\ell^2$ errors of GM and GPM vs.\\ theoretical expectation (paper Table 4).',
    }
    body = '\n'.join(
        f'\\begin{{table}}[h]\\centering\\small\n\\caption{{{captions[t]}}}\n\\input{{{t}}}\n\\end{{table}}'
        for t in built)
    write('tables', STANDALONE % body)
