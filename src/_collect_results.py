# -*- coding: utf-8 -*-
"""Collect ReChorus run logs into one CSV without duplicate columns or missing seeds.

Usage:  python _collect_results.py [log_dir=../log] [out=../results_clean.csv]
"""
import csv
import glob
import os
import re
import sys

KEYS = [
    'dataset', 'emb_size', 'lr', 'l2', 'batch_size', 'n_layers', 'gamma',
    'cl_rate', 'eps', 'tau',
    'b2', 'reg_weight', 'ssl_reg', 'ctra', 'keep_rate', 'sub_rate', 'refresh_steps',
    'reg_mode', 'pnn_init', 'share_pnn',
    'decouple_dec', 'mae_weight', 'sym_norm', 'true_cir', 'tau_cl',
    'epoch', 'early_stop', 'main_metric', 'test_all', 'num_neg',
]

KNOWN_DATASETS = (
    'Grocery_and_Gourmet_Food',
    'Grocery_sp20', 'Grocery_sp50', 'Grocery_sp80',
    'Grocery_noise10', 'Grocery_noise20', 'Grocery_noise30',
    'ML_1MTOPK', 'MINDTOPK', 'lastfm', 'ifashion', 'Yelp',
)

ARG_RE = re.compile(r'^\s*([a-z_0-9]+)\s*\|\s*(.*?)\s*$')


def parse(path):
    raw = open(path, 'rb').read()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        txt = raw.decode('utf-16', errors='ignore')
    else:
        txt = raw.decode('utf-8', errors='ignore')

    # If a log file contains multiple appended runs, parse the last complete segment
    segments = txt.split("Namespace(model_name=")
    if len(segments) > 1:
        txt = "Namespace(model_name=" + segments[-1]

    row = {'log': os.path.basename(path), 'rel_log': path}
    m = re.search(r"model_name='(\w+)'", txt)
    row['model'] = m.group(1) if m else ''

    for line in txt.splitlines():
        m = ARG_RE.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k == 'random_seed':
            row['seed'] = v
        elif k in KEYS:
            row[k] = v

    ds = row.get('dataset', '')
    if ds.endswith('...'):
        prefix = ds[:-3]
        for full in KNOWN_DATASETS:
            if full.startswith(prefix):
                row['dataset'] = full
                break

    m = re.search(r'Best Iter\(dev\)=\s*(\d+)\s+dev=\((.*?)\)', txt)
    if m:
        row['best_epoch'] = m.group(1)
        row['dev_best'] = m.group(2)
    m = re.search(r'Dev  After Training: \((.*?)\)', txt)
    if m:
        row['dev'] = m.group(1)
    m = re.search(r'Test After Training: \((.*?)\)', txt)
    if m:
        row['test'] = m.group(1)
    return row


def main():
    log_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join('..', 'log')
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join('..', 'results_clean.csv')
    files = sorted(glob.glob(os.path.join(log_dir, '**', '*.txt'), recursive=True))
    rows = []
    for f in files:
        try:
            r = parse(f)
        except Exception as e:  # noqa: BLE001
            print('skip', f, e)
            continue
        if r.get('test'):
            rows.append(r)

    fields = ['log', 'model', 'seed'] + KEYS + ['best_epoch', 'dev_best', 'dev', 'test']
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('wrote %d rows -> %s' % (len(rows), out))


if __name__ == '__main__':
    main()
