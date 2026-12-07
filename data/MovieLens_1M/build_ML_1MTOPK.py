# -*- coding: utf-8 -*-
"""Build the framework's ML_1MTOPK dataset.

Faithful port of data/MovieLens_1M/MovieLens-1M.ipynb (Top-k branch). Jupyter is
not installed in this environment, so the notebook cells are executed here.

Output: data/ML_1MTOPK/{train,dev,test}.csv + item_meta.csv
        (this is where the framework's demo scripts look: --path ../data/ --dataset ML_1MTOPK)
"""
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'ml-1m', 'ml-1m')
OUT = os.path.abspath(os.path.join(HERE, '..', 'ML_1MTOPK'))
NEG_ITEMS = 99


def get_time_range(hour):
    if 5 <= hour <= 8:
        return 0
    if 8 < hour < 11:
        return 1
    if 11 <= hour <= 12:
        return 2
    if 12 < hour <= 15:
        return 3
    if 15 < hour <= 17:
        return 4
    if 18 <= hour <= 19:
        return 5
    if 19 < hour <= 21:
        return 6
    if hour > 21:
        return 7
    return 8


def load_and_5core():
    interactions = []
    user_freq, item_freq = dict(), dict()
    with open(os.path.join(RAW, 'ratings.dat')) as F:
        for line in F:
            uid, iid, rating, time = line.strip().split('::')
            label = 1 if float(rating) >= 4 else 0
            interactions.append([uid, time, iid, label])
            if label == 1:
                user_freq[uid] = user_freq.get(uid, 0) + 1
                item_freq[iid] = item_freq.get(iid, 0) + 1
    print('positives before 5-core: users=%d items=%d' % (len(user_freq), len(item_freq)), flush=True)

    select_uid, select_iid = [], []
    it = 0
    while len(select_uid) < len(user_freq) or len(select_iid) < len(item_freq):
        it += 1
        select_uid = [u for u in user_freq if user_freq[u] >= 5]
        select_iid = [i for i in item_freq if item_freq[i] >= 5]
        print('  iter %d  User: %d/%d, Item: %d/%d' %
              (it, len(select_uid), len(user_freq), len(select_iid), len(item_freq)), flush=True)
        select_uid, select_iid = set(select_uid), set(select_iid)
        user_freq, item_freq = dict(), dict()
        kept = []
        for line in interactions:
            if line[0] in select_uid and line[2] in select_iid:
                kept.append(line)
                if int(line[-1]) == 1:
                    user_freq[line[0]] = user_freq.get(line[0], 0) + 1
                    item_freq[line[2]] = item_freq.get(line[2], 0) + 1
        interactions = kept
    print('after 5-core: interactions=%d users=%d items=%d' %
          (len(interactions), len(select_uid), len(select_iid)), flush=True)
    return interactions


def add_time_features(interactions):
    df = pd.DataFrame(interactions, columns=['user_id', 'time', 'news_id', 'label'])
    ts = [datetime.fromtimestamp(float(t)) for t in df['time'].values]
    df['timestamp'] = ts
    df['hour'] = df['timestamp'].apply(lambda x: x.hour)
    df['weekday'] = df['timestamp'].apply(lambda x: x.weekday())
    df['date'] = df['timestamp'].apply(lambda x: x.date())
    df['period'] = df['hour'].apply(get_time_range)
    min_date = df['date'].min()
    df['day'] = (df['date'] - min_date).apply(lambda x: x.days)
    return df


def generate_negative(data_df, all_items, clicked_item_set, random_seed, neg_item_num=NEG_ITEMS):
    """Same semantics as the notebook, with an incremental 'seen' set (O(n) instead of O(n^2))."""
    np.random.seed(random_seed)
    neg = np.random.choice(all_items, (len(data_df), neg_item_num))
    for i, uid in enumerate(data_df['user_id'].values):
        clicked = clicked_item_set[uid]
        seen = set()
        for j in range(neg_item_num):
            while neg[i][j] in clicked or neg[i][j] in seen:
                neg[i][j] = np.random.choice(all_items, 1)[0]
            seen.add(neg[i][j])
    return neg.tolist()


def main():
    os.makedirs(OUT, exist_ok=True)
    interactions = load_and_5core()
    df = add_time_features(interactions)

    pos = df.loc[df['label'] == 1].copy()
    pos.rename(columns={'hour': 'c_hour_c', 'weekday': 'c_weekday_c', 'period': 'c_period_c',
                        'day': 'c_day_f', 'user_id': 'original_user_id'}, inplace=True)

    max_day = pos.c_day_f.max()
    split1 = int(max_day * 0.8)
    split2 = int(max_day * 0.9)
    train = pos.loc[pos.c_day_f <= split1].copy()
    val_test = pos.loc[pos.c_day_f > split1].copy()
    val_test.sort_values(by='time', inplace=True)
    val = val_test.loc[val_test.c_day_f <= split2].copy()
    test = val_test.loc[val_test.c_day_f > split2].copy()

    train_u, train_i = set(train.original_user_id), set(train.news_id)
    val_sel = val.loc[(val.original_user_id.isin(train_u)) & (val.news_id.isin(train_i))].copy()
    test_sel = test.loc[(test.original_user_id.isin(train_u)) & (test.news_id.isin(train_i))].copy()
    print('split: train=%d val=%d test=%d (days 0..%d, split %d/%d)' %
          (len(train), len(val_sel), len(test_sel), max_day, split1, split2), flush=True)

    all_df = pd.concat([train, val_sel, test_sel], axis=0)
    user2newid = dict(zip(sorted(all_df.original_user_id.unique()),
                          range(1, all_df.original_user_id.nunique() + 1)))
    item2newid = dict(zip(sorted(all_df.news_id.unique()),
                          range(1, all_df.news_id.nunique() + 1)))
    for d in (train, val_sel, test_sel):
        d['user_id'] = d.original_user_id.apply(lambda x: user2newid[x])
        d['item_id'] = d.news_id.apply(lambda x: item2newid[x])
    all_df['user_id'] = all_df.original_user_id.apply(lambda x: user2newid[x])
    all_df['item_id'] = all_df.news_id.apply(lambda x: item2newid[x])

    json.dump({int(k): v for k, v in user2newid.items()},
              open(os.path.join(OUT, 'user2newid.json'), 'w'))
    json.dump({int(k): v for k, v in item2newid.items()},
              open(os.path.join(OUT, 'item2newid.json'), 'w'))

    clicked = {u: set(g['item_id'].values.tolist()) for u, g in all_df.groupby('user_id')}
    all_items = all_df.item_id.unique()
    print('generating %d negatives for dev/test ...' % NEG_ITEMS, flush=True)
    val_sel['neg_items'] = generate_negative(val_sel, all_items, clicked, 1)
    test_sel['neg_items'] = generate_negative(test_sel, all_items, clicked, 2)

    cols = ['user_id', 'item_id', 'time', 'c_hour_c', 'c_weekday_c', 'c_period_c', 'c_day_f']
    train[cols].to_csv(os.path.join(OUT, 'train.csv'), sep='	', index=False)
    val_sel[cols + ['neg_items']].to_csv(os.path.join(OUT, 'dev.csv'), sep='	', index=False)
    test_sel[cols + ['neg_items']].to_csv(os.path.join(OUT, 'test.csv'), sep='	', index=False)

    meta = pd.read_csv(os.path.join(RAW, 'movies.dat'), sep='::',
                       names=['movieId', 'title', 'genres'], encoding='latin-1', engine='python')
    sel = meta.loc[meta.movieId.astype(str).isin(all_df.news_id.unique())].copy()
    sel['item_id'] = sel.movieId.astype(str).apply(lambda x: item2newid[x])
    g2i = dict(zip(sorted(sel.genres.unique()), range(1, sel.genres.nunique() + 1)))
    t2i = dict(zip(sorted(sel.title.unique()), range(1, sel.title.nunique() + 1)))
    sel['i_genre_c'] = sel.genres.apply(lambda g: g2i[g])
    sel['i_title_c'] = sel.title.apply(lambda t: t2i[t])
    sel[['item_id', 'i_genre_c', 'i_title_c']].to_csv(os.path.join(OUT, 'item_meta.csv'),
                                                      sep='	', index=False)

    print('saved to %s' % OUT)
    print('users=%d items=%d train=%d dev=%d test=%d density=%.5f' %
          (all_df.user_id.nunique(), all_df.item_id.nunique(), len(train), len(val_sel),
           len(test_sel), len(all_df) / (all_df.user_id.nunique() * all_df.item_id.nunique())))


if __name__ == '__main__':
    main()
