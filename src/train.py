"""Train an e-commerce content classifier using the same data protocol as HPO."""
import argparse
import json
import os
from pathlib import Path

from project_paths import course_datasets_dir, artifacts_dir

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from recsys.ecom_dataset import prepare_ecom_dataset


def train_and_save_model(data_dir, model_path=None, seed=42, user_fraction=0.5,
                         iterations=150):
    if iterations <= 0:
        raise ValueError('iterations must be positive')
    dataset = prepare_ecom_dataset(data_dir, seed, user_fraction)
    model = CatBoostClassifier(
        loss_function='CrossEntropy', boosting_type='Plain',
        bootstrap_type='Bernoulli', iterations=iterations,
        random_seed=seed, verbose=10, allow_writing_files=False,
    )
    model.fit(dataset.train_pool)
    auc = float(roc_auc_score(
        dataset.validation_target, model.predict_proba(dataset.validation_pool)[:, 1],
    ))
    model_path = Path(model_path) if model_path else artifacts_dir() / 'models' / 'ecom_classifier.cb'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    schema_path = model_path.with_suffix('.schema.json')
    schema_path.write_text(json.dumps(dataset.schema, ensure_ascii=False, indent=2), encoding='utf-8')
    metrics = {'validation_roc_auc': auc, 'dataset_signature': dataset.signature,
               'train_pairs': dataset.train_pool.num_row(),
               'validation_pairs': dataset.validation_pool.num_row()}
    metrics_path = model_path.with_suffix('.metrics.json')
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(f'Validation ROC AUC: {auc:.4f}')
    print(f'Model: {model_path}\nSchema: {schema_path}\nMetrics: {metrics_path}')
    return model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=course_datasets_dir())
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--user-fraction', type=float, default=0.5)
    parser.add_argument('--iterations', type=int, default=150)
    args = parser.parse_args()
    train_and_save_model(args.data_dir, args.model_path, args.seed,
                         args.user_fraction, args.iterations)


if __name__ == '__main__':
    main()
