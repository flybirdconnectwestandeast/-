# -*- coding: utf-8 -*-
"""Aggregate multi-seed experiments into Mean ± Std tables with paired significance tests."""
import csv
import os
import re
import sys
import numpy as np
from scipy import stats


def parse_metric_str(m_str: str):
    out = {}
    if not m_str:
        return out
    for part in m_str.split(','):
        if ':' in part:
            k, v = part.strip().split(':', 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


def summarize(csv_path: str, prefix_filter: str = ''):
    rows = list(csv.DictReader(open(csv_path, encoding='utf-8-sig')))
    groups = {}
    for r in rows:
        log_name = r['log']
        if prefix_filter and not log_name.startswith(prefix_filter):
            continue
        m = re.sub(r'_s\d+\.txt$', '', log_name)
        groups.setdefault((r['dataset'], m, r['model']), []).append(r)

    print(f"{'Dataset':<25} {'Group':<34} {'Seeds':<5} {'HR@20 (Mean±Std)':<20} {'NDCG@20 (Mean±Std)':<20}")
    print('-' * 108)

    by_dataset = {}
    for (ds, grp, model), items in sorted(groups.items()):
        items_sorted = sorted(items, key=lambda x: int(x.get('seed') or 0))
        hr20 = [parse_metric_str(x['test']).get('HR@20', np.nan) for x in items_sorted]
        ndcg20 = [parse_metric_str(x['test']).get('NDCG@20', np.nan) for x in items_sorted]
        hr10 = [parse_metric_str(x['test']).get('HR@10', np.nan) for x in items_sorted]
        ndcg10 = [parse_metric_str(x['test']).get('NDCG@10', np.nan) for x in items_sorted]
        by_dataset.setdefault(ds, {})[grp] = {
            'seeds': [x.get('seed') for x in items_sorted],
            'HR@20': np.array(hr20),
            'NDCG@20': np.array(ndcg20),
            'HR@10': np.array(hr10),
            'NDCG@10': np.array(ndcg10),
        }
        print(f"{ds:<25} {grp:<34} {len(items_sorted):<5} "
              f"{np.mean(hr20):.4f} ± {np.std(hr20, ddof=1) if len(hr20)>1 else 0:.4f}    "
              f"{np.mean(ndcg20):.4f} ± {np.std(ndcg20, ddof=1) if len(ndcg20)>1 else 0:.4f}")

    # Paired t-tests within each dataset against best GFormer group if >= 3 seeds
    print('\n== Paired t-test (NDCG@20 & HR@20) vs GFormer within each dataset ==')
    for ds, gdict in sorted(by_dataset.items()):
        gf_keys = [k for k in gdict if 'gformer' in k.lower() and 'abl' not in k.lower() and 'legacy' not in k.lower()]
        if not gf_keys:
            continue
        # pick highest mean NDCG@20 GFormer key
        ref_key = max(gf_keys, key=lambda k: float(np.mean(gdict[k]['NDCG@20'])))
        ref = gdict[ref_key]
        if len(ref['NDCG@20']) < 3:
            continue
        print(f"\n[{ds}] Reference: {ref_key} (NDCG@20={np.mean(ref['NDCG@20']):.4f}, HR@20={np.mean(ref['HR@20']):.4f})")
        for k, v in sorted(gdict.items()):
            if k == ref_key or len(v['NDCG@20']) != len(ref['NDCG@20']):
                continue
            t_n, p_n = stats.ttest_rel(ref['NDCG@20'], v['NDCG@20'])
            t_h, p_h = stats.ttest_rel(ref['HR@20'], v['HR@20'])
            diff_n = float(np.mean(ref['NDCG@20'] - v['NDCG@20']))
            diff_h = float(np.mean(ref['HR@20'] - v['HR@20']))
            print(f"  vs {k:<32}: dNDCG@20={diff_n:+.4f} (p={p_n:.4f}) | dHR@20={diff_h:+.4f} (p={p_h:.4f})")


if __name__ == '__main__':
    csv_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('..', 'results_clean.csv')
    pref = sys.argv[2] if len(sys.argv) > 2 else ''
    summarize(csv_file, pref)
