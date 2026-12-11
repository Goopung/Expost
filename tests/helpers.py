# -*- coding: utf-8 -*-
"""What the tests share: where the package is found, and synthetic data with fixed seeds (the numbers are the
same on every run).

Every test module imports this one before it imports the package. That puts the ``src`` folder of this checkout
first on the import path, so ``python -m unittest discover -s tests`` tests the source next to this folder,
whether or not a copy of the package is installed. To test an installed copy instead (a built wheel, for
example), set the environment variable ``EXPOST_TEST_INSTALLED=1``.
"""
import csv
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
INSTALLED = os.environ.get('EXPOST_TEST_INSTALLED', '') not in ('', '0')
if not INSTALLED and SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np                                                           # noqa: E402

METHODS = ['Baseline', 'Mixup', 'R-Drop', 'Ours']
LEVEL = {'Baseline': 41.9, 'Mixup': 39.6, 'R-Drop': 38.8, 'Ours': 36.9}
SHIFT = (0.0, -6.0, -2.5, 1.0, 3.0, -4.0, 2.0, -1.0)


def main_records(seed=0, n_seeds=5, methods=METHODS, n_datasets=3):
    """Methods x data sets x shared seeds, two metrics per row (wide form): an error and an accuracy."""
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_datasets):
        for s in range(1, n_seeds + 1):
            common = rng.normal(0, 0.35)                 # a hard or easy seed moves all methods together
            for m in methods:
                rows.append({'method': m, 'dataset': 'D%d' % (j + 1), 'seed': s,
                             'rare_error': LEVEL[m] + SHIFT[j] + common + rng.normal(0, 0.25),
                             'accuracy': 100.0 - (LEVEL[m] + SHIFT[j]) / 2.0 + rng.normal(0, 0.2)})
    return rows


def curve_records(seed=1, n_seeds=4, tasks=('T1', 'T2'), methods=('Baseline', 'Ours'), n_steps=12):
    """Accuracy against the training step (long form)."""
    rng = np.random.default_rng(seed)
    rows = []
    for ti, task in enumerate(tasks):
        for mi, m in enumerate(methods):
            final = (0.8 - 0.15 * ti) * (0.93 + 0.07 * mi)
            for s in range(1, n_seeds + 1):
                for step in range(1, n_steps + 1):
                    rows.append({'method': m, 'task': task, 'seed': s, 'step': step * 1000,
                                 'accuracy': final * (1 - np.exp(-step / 3.0)) + rng.normal(0, 0.01)})
    return rows


def many_dataset_records(seed=2, n_datasets=12, n_seeds=3):
    """Six methods whose order is the same on every data set (clear ranks)."""
    rng = np.random.default_rng(seed)
    skill = {'kNN': 0.0, 'SVM': 0.03, 'Forest': 0.06, 'Boosting': 0.09, 'MLP': 0.12, 'Ours': 0.15}
    rows = []
    for j in range(n_datasets):
        base = rng.uniform(0.55, 0.8)
        for m, s in skill.items():
            for seed_ in range(1, n_seeds + 1):
                rows.append({'method': m, 'dataset': 'D%02d' % (j + 1), 'seed': seed_,
                             'accuracy': base + s + rng.normal(0, 0.002)})
    return rows


def tradeoff_records(seed=3):
    rng = np.random.default_rng(seed)
    spec = {'Small': (71.9, 4.1), 'Medium': (76.1, 9.8), 'Large': (77.4, 17.6), 'Slow': (75.0, 22.0), 'Ours': (80.6, 8.9)}
    rows = []
    for m, (acc, ms) in spec.items():
        for s in range(1, 4):
            rows.append({'method': m, 'seed': s, 'accuracy': acc + rng.normal(0, 0.2),
                         'latency_ms': ms * (1 + rng.normal(0, 0.02))})
    return rows


def many_run_records(seed=4, n=60):
    rng = np.random.default_rng(seed)
    rows = []
    for m, mu in (('Baseline', 0.62), ('Variant', 0.66), ('Ours', 0.70)):
        for _ in range(n):
            rows.append({'method': m, 'return': mu + rng.normal(0, 0.04)})
    return rows


def write_csv(path, rows, delimiter=',', encoding='utf-8'):
    with open(path, 'w', newline='', encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=delimiter, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return path


def src_dir():
    """The ``src`` folder of the checkout: where the tests read the source files from."""
    return SRC


def child_env(**extra):
    """The environment of a subprocess that must import the same copy of the package as the tests do."""
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    if not INSTALLED:
        old = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = SRC + (os.pathsep + old if old else '')
    env.update(extra)
    return env
