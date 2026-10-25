"""TF-IDF top-N retrieval followed by user-grouped CatBoost ranking.

No training on import. A row remains a temporal next-item event; group_id is
user_id, so the ranking objective compares rows across that user's contexts.
"""
import gzip
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

FEATURES = [
    'profile_similarity', 'last_item_similarity', 'max_history_similarity',
    'log_past_popularity', 'log_history_length', 'log_item_age_days',
    'reciprocal_retrieval_rank', 'title_nonzero_terms',
]


def top_indices(scores, eligible, count):
    """Deterministic top-N, including deterministic ties at the cutoff."""
    if count <= 0:
        raise ValueError('count must be positive')
    count = min(count, len(eligible))
    if not count:
        return np.array([], dtype=np.int64)
    values = scores[eligible]
    threshold = np.partition(values, len(values) - count)[len(values) - count]
    above = eligible[values > threshold]
    equal = np.sort(eligible[values == threshold])[:count - len(above)]
    selected = np.concatenate([above, equal])
    return selected[np.lexsort((selected, -scores[selected]))]


class PastPopularity:
    """Counts unique positive user-item pairs strictly before each request.

    All validation requests use counts frozen at the train cutoff. A final
    train-period count is never used as a feature for earlier training events.
    """
    def __init__(self, event_times, train_end):
        self.times = [np.sort(np.asarray(t, dtype=np.int64)) for t in event_times]
        self.train_end = train_end

    @classmethod
    def from_reviews(cls, path, item_index, train_end, min_rating=4):
        first = {}
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    item = item_index[row['parent_asin']]
                    user = row['user_id']
                    timestamp = int(row['timestamp'])
                    rating = float(row['rating'])
                    if not isinstance(user, str) or not user or not 1 <= rating <= 5 or timestamp <= 0:
                        continue
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if timestamp >= train_end or rating < min_rating:
                    continue
                key = (user, item)
                first[key] = min(timestamp, first.get(key, timestamp))
        events = [[] for _ in item_index]
        for (_, item), timestamp in first.items():
            events[item].append(timestamp)
        return cls(events, train_end)

    def counts(self, items, timestamp):
        cutoff = min(timestamp, self.train_end)
        return np.array([np.searchsorted(self.times[int(i)], cutoff, side='left') for i in items], dtype=np.float32)


class TwoStageFeatures:
    def __init__(self, catalog, matrix, popularity, retrieval_size=200):
        self.catalog = catalog.reset_index(drop=True)
        self.matrix = csr_matrix(matrix)
        self.index = {item: i for i, item in enumerate(catalog['item_id'])}
        if len(self.index) != len(catalog) or self.matrix.shape[0] != len(catalog):
            raise ValueError('Catalog/matrix mismatch')
        self.times = catalog['first_seen_timestamp'].to_numpy()
        self.popularity = popularity
        self.retrieval_size = retrieval_size

    def event_frame(self, row, event_id):
        history = [self.index[item] for item in row['history_item_ids']]
        if not history or row['item_id'] in row['seen_item_ids']:
            raise ValueError('Invalid input history')
        target = self.index[row['item_id']]
        eligible = self.times < row['timestamp']
        eligible[[self.index[item] for item in row['seen_item_ids']]] = False
        profile = normalize(csr_matrix(self.matrix[history].mean(axis=0)))
        similarity = (self.matrix @ profile.T).toarray().ravel()
        candidates = top_indices(similarity, np.flatnonzero(eligible), self.retrieval_size)
        # Never insert a missing target into the retrieved list.
        history_similarity = (self.matrix[candidates] @ self.matrix[history].T).toarray()
        frame = pd.DataFrame({
            'user_id': row['user_id'], 'event_id': event_id,
            'timestamp': row['timestamp'], 'item_index': candidates,
            'target': (candidates == target).astype(np.int8),
            'profile_similarity': similarity[candidates],
            'last_item_similarity': history_similarity[:, -1],
            'max_history_similarity': history_similarity.max(axis=1),
            'log_past_popularity': np.log1p(self.popularity.counts(candidates, row['timestamp'])),
            'log_history_length': np.log1p(len(history)),
            'log_item_age_days': np.log1p(np.maximum(row['timestamp'] - self.times[candidates], 0) / 86400000),
            'reciprocal_retrieval_rank': 1 / np.arange(1, len(candidates) + 1),
            'title_nonzero_terms': self.matrix[candidates].getnnz(axis=1),
        })
        frame[FEATURES] = frame[FEATURES].astype(np.float32)
        if not np.isfinite(frame[FEATURES].to_numpy()).all():
            raise ValueError('Nonfinite features')
        event = {'event_id': event_id, 'user_id': row['user_id'],
                 'target_available': int(eligible[target]),
                 'target_retrieved': int(target in candidates),
                 'candidate_count': len(candidates),
                 'item_group': 'warm' if self.times[target] < self.popularity.train_end else 'cold',
                 'history_group': '1' if len(history) == 1 else '2–3' if len(history) <= 3 else '4+'}
        return frame, event

    def build(self, rows, progress_every=500):
        frames, events = [], []
        for i, row in enumerate(rows):
            frame, event = self.event_frame(row, i)
            frames.append(frame)
            events.append(event)
            if progress_every and (i + 1) % progress_every == 0:
                print(f'Retrieved {i + 1}/{len(rows)} events', flush=True)
        if not frames:
            raise ValueError('No events')
        return pd.concat(frames, ignore_index=True), pd.DataFrame(events)


def fit_ranker(frame, iterations=300, depth=6, learning_rate=0.05, seed=42):
    from catboost import CatBoostRanker, Pool
    # All-zero user groups have no pairwise learning signal. Evaluation keeps them.
    labels = frame.groupby('user_id')['target'].agg(['min', 'max'])
    informative_users = labels.index[(labels['min'] == 0) & (labels['max'] == 1)]
    training = frame[frame['user_id'].isin(informative_users)].sort_values(
        ['user_id', 'timestamp', 'event_id', 'item_index'], kind='stable',
    )
    if training.empty:
        raise ValueError('No user group contains both a retrieved positive and a negative')
    pool = Pool(training[FEATURES], label=training['target'],
                group_id=training['user_id'].to_numpy())
    model = CatBoostRanker(
        loss_function='YetiRank', iterations=iterations, depth=depth,
        learning_rate=learning_rate, random_seed=seed, verbose=False,
        allow_writing_files=False, thread_count=4,
    )
    # Fixed iteration budget. No selection using candidate-only validation NDCG.
    model.fit(pool)
    report = {'input_users': int(frame['user_id'].nunique()),
              'training_users': len(informative_users), 'training_rows': len(training),
              'input_events': int(frame['event_id'].nunique()),
              'training_events': int(training['event_id'].nunique()),
              'retrieved_positives': int(training['target'].sum())}
    return model, report


def evaluate_pipeline(frame, events, model=None, k=10):
    """Preserve retrieval misses as zero; summarize by event and by user."""
    if k <= 0 or events['event_id'].duplicated().any():
        raise ValueError('Invalid K or duplicate event IDs')
    scored = frame.copy()
    scored['ranker_score'] = model.predict(scored[FEATURES]) if model is not None and len(scored) else scored['profile_similarity']
    records = []
    event_groups = {key: group for key, group in scored.groupby('event_id', sort=False)}
    for event_id in events['event_id']:
        group = event_groups.get(event_id, scored.iloc[:0])
        labels = group['target'].to_numpy()
        if labels.sum() > 1:
            raise ValueError('Expected at most one target per event')
        for name, column in [('TF-IDF', 'profile_similarity'), ('TF-IDF → CatBoostRanker', 'ranker_score')]:
            if model is None and name != 'TF-IDF':
                continue
            top = group.sort_values([column, 'item_index'], ascending=[False, True], kind='stable').head(k)
            positions = np.flatnonzero(top['target'].to_numpy())
            hit = int(len(positions) > 0)
            records.append({'event_id': event_id, 'model': name, 'recall_at_k': hit,
                            'ndcg_at_k': float(1 / np.log2(int(positions[0]) + 2)) if hit else 0.0})
    details = pd.DataFrame(records).merge(events, on='event_id', how='left', validate='many_to_one')
    if len(details) != len(events) * (2 if model is not None else 1):
        raise ValueError('Evaluation dropped events')
    summaries = []
    for name, group in details.groupby('model', sort=False):
        user_metrics = group.groupby('user_id')[['recall_at_k', 'ndcg_at_k', 'target_retrieved']].mean()
        retrieved = int(group['target_retrieved'].sum())
        hits = int(group['recall_at_k'].sum())
        summaries.append({'model': name, 'events': len(group), 'users': group['user_id'].nunique(),
                          'available_targets': int(group['target_available'].sum()),
                          'catalog_target_coverage': float(group['target_available'].mean()),
                          'retrieved_targets': retrieved, 'retrieval_recall': group['target_retrieved'].mean(),
                          f'hits@{k}': hits, f'recall@{k}': group['recall_at_k'].mean(),
                          f'ndcg@{k}': group['ndcg_at_k'].mean(),
                          f'user_macro_recall@{k}': user_metrics['recall_at_k'].mean(),
                          f'user_macro_ndcg@{k}': user_metrics['ndcg_at_k'].mean(),
                          f'conditional_recall@{k}': hits / retrieved if retrieved else None,
                          'mean_candidates': group['candidate_count'].mean()})
    return pd.DataFrame(summaries).set_index('model'), details
