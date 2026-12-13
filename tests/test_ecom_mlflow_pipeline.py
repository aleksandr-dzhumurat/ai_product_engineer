"""Small local checks; no real-data training or external MLflow services."""
import gzip
import json
import os

import mlflow
import mlflow.catboost
import numpy as np
import pandas as pd
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from catboost import CatBoostClassifier
from mlflow.tracking import MlflowClient

import parameters_tuning
from recsys.ecom_dataset import (
    HPO_EXPERIMENT_NAME, prepare_ecom_dataset, dataset_signature, filter_users, compatible_dataset_signatures,
)
from register_model import train_best_model


def make_dataset(tmp_path):
    reviews, metadata = [], []
    for i in range(20):
        metadata.append({'parent_asin': f'p{i:02}', 'title': f'Product {i}',
                         'store': f'store{i % 3}', 'price': i + 1,
                         'details': {'Brand': f'brand{i % 2}'}})
        for user in range(2):
            reviews.append({'parent_asin': f'p{i:02}', 'user_id': f'u{i % 4}_{user}', 'rating': 5})
    for name, rows in [('Health_and_Personal_Care.jsonl.gz', reviews),
                       ('meta_Health_and_Personal_Care.jsonl.gz', metadata)]:
        with gzip.open(tmp_path / name, 'wt') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
    return tmp_path


def check_dataset_protocol_and_feature_alignment(dataset_dir):
    data = prepare_ecom_dataset(dataset_dir, user_fraction=1.0)
    assert data.train_pool.num_col() == 22
    assert data.validation_pool.num_col() == 22
    assert data.schema['train_products'] == 16
    assert data.schema['validation_products'] == 4
    assert data.schema['train_pairs'] == 96
    assert data.schema['validation_pairs'] == 24
    assert len(data.validation_target) == 24
    assert len(data.train_pool.get_cat_feature_indices()) == 10
    assert not {'rating', 'rating_number', 'average_rating', 'ProductID'} & set(data.schema['features'])
    changed = dict(data.schema, seed=7)
    assert dataset_signature(changed) != data.signature


def check_hpo_and_registration_local(dataset_dir, tmp_path):
    uri = (tmp_path / 'mlruns').as_uri()
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment(HPO_EXPERIMENT_NAME)
    mlflow.set_experiment(HPO_EXPERIMENT_NAME)
    data = prepare_ecom_dataset(dataset_dir, user_fraction=1.0)
    params = {'iterations': 3.0, 'depth': 2.0, 'learning_rate': 0.1, 'l2_leaf_reg': 2.0}

    def tiny_search(fn, **kwargs):
        result = fn(params)
        run = MlflowClient().search_runs([experiment_id])[0]
        assert abs(result['loss'] - (1 - run.data.metrics['roc_auc'])) < 1e-12
        assert run.data.tags['metric_split'] == 'validation'
        return params

    with patch.object(parameters_tuning, 'fmin', tiny_search):
        parameters_tuning.run_optimization(data, num_trials=1)
    # Different dataset signatures do not exclude a completed validation HPO run.
    with mlflow.start_run(tags={'stage': 'hpo', 'metric_split': 'validation',
                               'dataset_signature': 'incompatible'}):
        mlflow.log_params(dict(params, iterations=9))
        mlflow.log_metric('roc_auc', 1.0)
    model_path = dataset_dir / 'models' / 'ecom_best_model.cb'
    model_uri = train_best_model(dataset_dir, model_path, user_fraction=1.0)
    restored = CatBoostClassifier()
    restored.load_model(str(model_path))
    assert restored.tree_count_ == 9
    assert model_path.with_suffix('.schema.json').exists()
    loaded = mlflow.catboost.load_model(model_uri)
    np.testing.assert_allclose(loaded.predict_proba(data.input_example),
                               restored.predict_proba(data.input_example))
    runs = MlflowClient().search_runs([experiment_id], filter_string="tags.stage = 'registration'")
    assert len(runs) == 1
    assert runs[0].data.tags['source_hpo_run_id']


class EcomPipelineTest(unittest.TestCase):
    def test_legacy_full_data_compatibility(self):
        legacy = {'protocol': 'ecom-content-v1', 'seed': 42, 'features': ['price']}
        current = dict(legacy, protocol='ecom-content-v2', user_fraction=1.0,
                       user_selection='sorted_ids_rng_without_replacement_v1',
                       input_users=10, selected_users=10, selected_users_sha256='test',
                       input_interactions=20, selected_interactions=20)
        assert dataset_signature(legacy) in compatible_dataset_signatures(current)
        half = dict(current, user_fraction=0.5, selected_users=5, selected_interactions=10)
        assert dataset_signature(legacy) not in compatible_dataset_signatures(half)
        changed = dict(current, features=['price', 'store'])
        assert dataset_signature(legacy) not in compatible_dataset_signatures(changed)

    def test_user_filter(self):
        frame = pd.DataFrame({'CustomerID': ['a', 'a', 'b', 'c', 'c', 'c', 'd'],
                              'ProductID': list('1234567')})
        selected, report = filter_users(frame)
        reordered, other = filter_users(frame.iloc[::-1])
        assert selected.CustomerID.nunique() == 2
        assert report['selected_users_sha256'] == other['selected_users_sha256']
        pd.testing.assert_frame_equal(selected, frame[frame.CustomerID.isin(selected.CustomerID)])
        assert set(selected.CustomerID) == set(reordered.CustomerID)
        full, _ = filter_users(frame, user_fraction=1)
        pd.testing.assert_frame_equal(full, frame)
        with self.assertRaises(ValueError):
            filter_users(frame, user_fraction=0)

    def test_standalone_train(self):
        from train import train_and_save_model
        with tempfile.TemporaryDirectory() as directory:
            root = make_dataset(Path(directory))
            with patch.dict(os.environ, {'DATA_DIR': str(root / 'artifacts')}):
                path = train_and_save_model(root, user_fraction=1.0, iterations=3)
            model = CatBoostClassifier()
            model.load_model(str(path))
            assert model.tree_count_ == 3
            schema = json.loads(path.with_suffix('.schema.json').read_text())
            metrics = json.loads(path.with_suffix('.metrics.json').read_text())
            assert len(schema['features']) == 22
            assert metrics['validation_pairs'] == 24
            assert 0 <= metrics['validation_roc_auc'] <= 1
            assert not (root / 'model_dockerized.cb').exists()

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            check_dataset_protocol_and_feature_alignment(make_dataset(Path(directory)))

    def test_local_pipeline(self):
        previous_uri = mlflow.get_tracking_uri()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                check_hpo_and_registration_local(make_dataset(path), path)
        finally:
            mlflow.set_tracking_uri(previous_uri)


if __name__ == '__main__':
    unittest.main()
