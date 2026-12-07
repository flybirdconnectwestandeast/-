# -*- coding: utf-8 -*-
"""Collect ReChorus run logs into one CSV (for the course-project report).

Usage:  python _collect_results.py [log_dir=../log] [out=../results.csv]

Parses every *.txt log under log_dir, extracting: model, dataset, seed, key
hyper-parameters, best dev epoch, dev/test metrics.
"""
import csv
import glob
import os
import re
import sys

KEYS = ['dataset', 'emb_size', 'lr', 'l2', 'batch_size', 'n_layers', 'gamma', 'b2', 'reg_weight',
        'ssl_reg', 'ctra', 'keep_rate', 'sub_rate', 'refresh_steps', 'epoch', 'early_stop',
        'main_metric', 'test_all', 'num_neg']

ARG_RE = re.compile(r'^\s*([a-z_0-9]+)\s*\|\s*(.*?)\s*$')


def parse(path):
    txt = open(path, 'rb').read()
    if txt[:2] in (b'\xff\xfe', b'\xfe\xff'):
        txt = txt.decode('utf-16', errors='ignore')
    else:
        txt = txt.decode('utf-8', errors='ignore')
    row = {'log': os.path.basename(path)}
    m = re.search(r"model_name='(\w+)'", txt)
    row['model'] = m.group(1) if m else ''
    for line in txt.splitlines():
        m = ARG_RE.match(line)
        if m and m.group(1) in KEYS:
            row[m.group(1)] = m.group(2)
    m = re.search(r'Test Before Training: \((.*?)\)', txt)
    if m:
        row['test_before'] = m.group(1)
    # ReChorus' arg printer truncates long values ("Grocery_and_Gourm..."); restore full names
    for full in ('Grocery_and_Gourmet_Food', 'ML_1MTOPK', 'MINDTOPK', 'lastfm', 'ifashion', 'Yelp'):
        ds = row.get('dataset', '')
        if ds and ds != full and full.startswith(ds.replace('...', '')[:len(ds.replace('...', ''))]):
            row['dataset'] = full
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
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join('..', 'results.csv')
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
    fields = ['log', 'model', 'seed', 'dataset'] + KEYS + ['best_epoch', 'dev_best', 'dev', 'test']
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('wrote %d rows -> %s' % (len(rows), out))
    for r in rows:
        print('%-52s %-12s %s' % (r['log'][:52], r.get('model', ''), (r.get('test') or '')[:80]))


if __name__ == '__main__':
    main()
