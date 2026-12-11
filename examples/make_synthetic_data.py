# -*- coding: utf-8 -*-
"""Write the synthetic example files in ``examples/data``.

Everything here is made up with a fixed random seed so that the examples can be run and the figures
compared; none of it is a measurement of anything. The method, model and data set names are generic on purpose,
so that no number here can be mistaken for a result of a real method.

    python examples/make_synthetic_data.py
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data')
METHODS = ['Baseline', 'Method A', 'Method B', 'Method C', 'Ours']


def main_table(rng):
    """Five methods on three data sets, five seeds shared by all methods, two metrics per run (wide form)."""
    level = {'Baseline': 41.9, 'Method A': 39.6, 'Method B': 39.2, 'Method C': 38.8, 'Ours': 36.9}
    rows = []
    for dataset, shift in (('Dataset A', 0.0), ('Dataset B', -6.0), ('Dataset C', -2.5)):
        for seed in range(1, 6):
            seed_effect = rng.normal(0, 0.35)            # a hard or easy seed moves all methods together
            for m in METHODS:
                rows.append({'method': m, 'dataset': dataset, 'seed': seed,
                             'rare_error': round(level[m] + shift + seed_effect + rng.normal(0, 0.25), 3),
                             'normal_error': round(14.0 + shift / 6.0 + (0.2 if m == 'Ours' else 0.0) + rng.normal(0, 0.1), 3)})
    return rows


def curves(rng):
    """Validation accuracy against the training step: three methods, three tasks, four seeds (long form)."""
    rows = []
    steps = np.arange(1, 31) * 1000
    for task, top in (('Task A', 0.82), ('Task B', 0.64), ('Task C', 0.71)):
        for i, m in enumerate(('Baseline', 'Method C', 'Ours')):
            final = top * (0.93, 0.96, 1.0)[i]
            for seed in range(1, 5):
                offset = rng.normal(0, 0.006)
                for s in steps:
                    rows.append({'method': m, 'task': task, 'seed': seed, 'step': int(s),
                                 'accuracy': round(final * (1 - np.exp(-s / 6000.0)) + offset + rng.normal(0, 0.007), 4)})
    return rows


def many_datasets(rng):
    """Six methods on twelve data sets, three seeds: the shape that calls for ranks."""
    skill = {'Method A': 0.0, 'Method B': 0.03, 'Method C': 0.06, 'Method D': 0.075, 'Method E': 0.05, 'Ours': 0.085}
    rows = []
    for j in range(12):
        base = rng.uniform(0.6, 0.85)
        for m, s in skill.items():
            for seed in range(1, 4):
                rows.append({'method': m, 'dataset': 'D%02d' % (j + 1), 'seed': seed,
                             'accuracy': round(base + s + rng.normal(0, 0.012), 4)})
    return rows


def tradeoff(rng):
    """Accuracy against latency for seven models, three seeds."""
    spec = {'Tiny': (71.9, 4.1), 'Small': (76.1, 9.8), 'Base': (77.4, 17.6), 'Wide': (79.8, 12.4),
            'Large': (81.1, 31.0), 'Slow baseline': (75.0, 22.0), 'Ours': (80.6, 8.9)}
    rows = []
    for m, (acc, ms) in spec.items():
        for seed in range(1, 4):
            rows.append({'method': m, 'seed': seed, 'accuracy': round(acc + rng.normal(0, 0.25), 3),
                         'latency_ms': round(ms * (1 + rng.normal(0, 0.03)), 3)})
    return rows


def returns(rng):
    """Eighty independent evaluation episodes per agent: enough runs to show distributions."""
    rows = []
    for m, draw in (('Baseline', lambda: rng.normal(0.62, 0.05)), ('Variant', lambda: rng.normal(0.66, 0.035)),
                    ('Ours', lambda: 0.70 + 0.03 * rng.standard_t(4))):
        for episode in range(80):
            rows.append({'method': m, 'return': round(float(draw()), 4)})
    return rows


def run_sheet(rng):
    """A run sheet as it looks half-way through a project: one row per planned run, the result columns
    filled in as the jobs finish. Two columns name the method (method and setting), some rows are
    evaluation-only, Bench B is not complete and Bench C has not started."""
    level = {('Baseline', 'default'): 30.0, ('Ours', 'default'): 27.6, ('Ours', 'no-gate'): 29.1}
    rows, run_id = [], 0
    for bench, shift in (('Bench A', 0.0), ('Bench B', 4.0), ('Bench C', -3.0)):
        for seed in range(1, 6):
            seed_effect = rng.normal(0, 0.3)
            for (method, setting), base in level.items():
                run_id += 1
                rare = round(base + shift + seed_effect + rng.normal(0, 0.25), 3)
                normal = round(11.0 + shift / 4.0 + rng.normal(0, 0.1), 3)
                status = 'done'
                if bench == 'Bench C':
                    status = 'queued'
                elif bench == 'Bench B' and ((setting == 'no-gate' and seed >= 4) or (method == 'Baseline' and seed == 5)):
                    status = 'running' if seed == 4 else 'queued'
                done = status == 'done'
                rows.append({'run_id': 'r%03d' % run_id, 'type': 'train', 'method': method, 'setting': setting,
                             'benchmark': bench, 'seed': seed, 'status': status,
                             'err_rare': rare if done else '', 'err_normal': normal if done else ''})
    for bench in ('Bench A', 'Bench B'):                 # evaluation-only rows: a released checkpoint, no training
        for method in ('Baseline', 'Ours'):
            run_id += 1
            rows.append({'run_id': 'r%03d' % run_id, 'type': 'eval-only', 'method': method, 'setting': 'released',
                         'benchmark': bench, 'seed': 0, 'status': 'done',
                         'err_rare': round(31.0 + rng.normal(0, 0.3), 3), 'err_normal': round(11.5 + rng.normal(0, 0.1), 3)})
    return rows


def write(name, rows):
    path = os.path.join(OUT, name)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('wrote %s (%d rows)' % (os.path.relpath(path, os.path.dirname(HERE)), len(rows)))


if __name__ == '__main__':
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    rng = np.random.default_rng(20261211)
    write('synthetic_main.csv', main_table(rng))
    write('synthetic_curves.csv', curves(rng))
    write('synthetic_many_datasets.csv', many_datasets(rng))
    write('synthetic_tradeoff.csv', tradeoff(rng))
    write('synthetic_returns.csv', returns(rng))
    write('synthetic_run_sheet.csv', run_sheet(rng))     # added last: the files above keep their numbers
