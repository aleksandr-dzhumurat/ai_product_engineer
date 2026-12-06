"""Shared content-classification dataset protocol for HPO and registration."""
import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from recsys.utils import build_content_features, prepare_sampled_pairs
from utils import read_raw_data

HPO_EXPERIMENT_NAME = 'ecom-catboost-content-v1'
MODEL_NAME = 'ecom-content-classifier'
MODEL_PARAM_TYPES = {'iterations': int, 'depth': int, 'learning_rate': float, 'l2_leaf_reg': float}
METADATA_FIELDS = ['parent_asin', 'title', 'main_category', 'categories', 'store',
                   'price', 'details', 'description', 'features', 'images']


def parse_model_params(params):
    return {key: cast(float(params[key])) for key, cast in MODEL_PARAM_TYPES.items()}


def dataset_schema(data_dir, seed=42, user_fraction=0.5):
    """Identify both input bytes and feature/sampling implementations."""
    data_dir = Path(data_dir)
    files = {}
    for name in ['Health_and_Personal_Care.jsonl.gz', 'meta_Health_and_Personal_Care.jsonl.gz']:
        digest = hashlib.sha256()
        with (data_dir / name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        files[name] = digest.hexdigest()
    return {
        'protocol': 'ecom-content-v2', 'seed': seed, 'validation_fraction': 0.2,
        'user_fraction': user_fraction, 'user_selection': 'sorted_ids_rng_without_replacement_v1',
        'negatives_per_positive': 2, 'positive_definition': 'any_observed_review',
        'input_sha256': files,
        'feature_builder_sha256': hashlib.sha256(inspect.getsource(build_content_features).encode()).hexdigest(),
        'sampler_sha256': hashlib.sha256(inspect.getsource(prepare_sampled_pairs).encode()).hexdigest(),
    }


def dataset_signature(schema):
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def compatible_dataset_signatures(schema):
    """Allow the earlier full-data protocol only for an identical full dataset."""
    signatures = [dataset_signature(schema)]
    if (schema.get('user_fraction') == 1.0
            and schema.get('selected_users') == schema.get('input_users')
            and schema.get('selected_interactions') == schema.get('input_interactions')):
        legacy = dict(schema, protocol='ecom-content-v1')
        for key in ['user_fraction', 'user_selection', 'input_users', 'selected_users',
                    'selected_users_sha256', 'input_interactions', 'selected_interactions']:
            legacy.pop(key, None)
        signatures.append(dataset_signature(legacy))
    return signatures


def find_hpo_runs(client, experiment_id, schema, max_results=5):
    """Match current or explicitly compatible legacy signatures, never ignore them."""
    runs = []
    for signature in compatible_dataset_signatures(schema):
        runs.extend(client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=("attributes.status = 'FINISHED' AND tags.stage = 'hpo' "
                           "AND tags.metric_split = 'validation' "
                           f"AND tags.dataset_signature = '{signature}'"),
            max_results=max_results, order_by=['metrics.roc_auc DESC'],
        ))
    return sorted((run for run in runs if 'roc_auc' in run.data.metrics),
                  key=lambda run: run.data.metrics['roc_auc'], reverse=True)[:max_results]


def filter_users(interactions, seed=42, user_fraction=0.5):
    """Select users once; retain all their observed pairs, in original row order."""
    if not 0 < user_fraction <= 1:
        raise ValueError('user_fraction must be in (0, 1]')
    users = np.array(sorted(interactions['CustomerID'].unique()))
    if not len(users):
        raise ValueError('No users to sample')
    count = max(1, int(len(users) * user_fraction))
    chosen = np.sort(np.random.default_rng(seed).choice(users, count, replace=False))
    filtered = interactions[interactions['CustomerID'].isin(chosen)].copy()
    report = {
        'input_users': len(users), 'selected_users': count,
        'selected_users_sha256': hashlib.sha256(json.dumps(chosen.tolist()).encode()).hexdigest(),
        'input_interactions': len(interactions), 'selected_interactions': len(filtered),
    }
    print(f"User filter: {count}/{len(users)} users; "
          f"{len(filtered)}/{len(interactions)} observed pairs")
    return filtered, report


def assemble_pair_features(pairs, content_features, feature_names, desc, batch_size=100_000):
    chunks = []
    with tqdm(total=len(pairs), desc=desc, unit='pairs') as progress:
        for start in range(0, len(pairs), batch_size):
            ids = pairs['ProductID'].iloc[start:start + batch_size]
            chunks.append(content_features.loc[ids, feature_names].reset_index(drop=True))
            progress.update(len(ids))
    return pd.concat(chunks, ignore_index=True)


@dataclass
class EcomDataset:
    train_pool: Pool
    validation_pool: Pool
    validation_target: object
    input_example: pd.DataFrame
    schema: dict
    signature: str


def prepare_ecom_dataset(data_dir, seed=42, user_fraction=0.5):
    """Filter users before splitting products and sampling negatives. No training."""
    data_dir = Path(data_dir)
    schema = dataset_schema(data_dir, seed, user_fraction)
    reviews = read_raw_data(str(data_dir / 'Health_and_Personal_Care.jsonl.gz'),
                            fields=['user_id', 'parent_asin', 'rating'])
    interactions = pd.DataFrame(reviews).rename(
        columns={'user_id': 'CustomerID', 'parent_asin': 'ProductID'},
    ).dropna(subset=['CustomerID', 'ProductID']).drop_duplicates(['CustomerID', 'ProductID'])
    del reviews
    interactions, user_report = filter_users(interactions, seed, user_fraction)
    schema.update(user_report)
    interactions['category'] = 'health'
    train_ids, validation_ids = train_test_split(
        sorted(interactions['ProductID'].unique()), test_size=0.2, random_state=seed,
    )
    train_pairs = prepare_sampled_pairs(
        interactions[interactions.ProductID.isin(train_ids)], seed=seed,
    )
    validation_pairs = prepare_sampled_pairs(
        interactions[interactions.ProductID.isin(validation_ids)], seed=seed,
    )
    required = set(interactions.ProductID)
    metadata = {
        row['parent_asin']: row for row in read_raw_data(
            str(data_dir / 'meta_Health_and_Personal_Care.jsonl.gz'), fields=METADATA_FIELDS,
        ) if row.get('parent_asin') in required
    }
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f'Missing metadata for {len(missing)} products')
    content, features = build_content_features([metadata[item] for item in sorted(required)])
    del metadata
    columns = features['cat'] + features['num']
    X = assemble_pair_features(train_pairs, content, columns, 'Train features')
    example = X.head(3).copy()
    train_pool = Pool(X, label=train_pairs.target.to_numpy(), cat_features=features['cat'])
    del X
    X = assemble_pair_features(validation_pairs, content, columns, 'Validation features')
    target = validation_pairs.target.to_numpy()
    validation_pool = Pool(X, label=target, cat_features=features['cat'])
    schema.update(features=columns, cat_features=features['cat'],
                  feature_builder='recsys.utils.build_content_features',
                  train_pairs=len(train_pairs), validation_pairs=len(validation_pairs),
                  train_products=len(train_ids), validation_products=len(validation_ids))
    if not set(train_ids).isdisjoint(validation_ids):
        raise ValueError('Product split overlap')
    for pool in [train_pool, validation_pool]:
        if set(pool.get_label()) != {0, 1}:
            raise ValueError('Both classes are required in each split')
    return EcomDataset(train_pool, validation_pool, target, example, schema,
                       dataset_signature(schema))
