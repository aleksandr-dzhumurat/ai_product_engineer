"""Hyperopt on e-commerce content features; validation ROC AUC is maximized."""
import argparse
import os
from pathlib import Path

from project_paths import course_datasets_dir

import mlflow
import numpy as np
from catboost import CatBoostClassifier
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.metrics import roc_auc_score

from recsys.ecom_dataset import HPO_EXPERIMENT_NAME, parse_model_params, prepare_ecom_dataset


def run_optimization(dataset, num_trials=12, seed=42):
    if num_trials <= 0:
        raise ValueError('num_trials must be positive')

    def objective(params):
        params = parse_model_params(params)
        with mlflow.start_run(tags={'task': 'ecom_content', 'stage': 'hpo',
                                   'dataset_signature': dataset.signature}):
            mlflow.log_params(params)
            mlflow.log_dict(dataset.schema, 'dataset_schema.json')
            model = CatBoostClassifier(
                **params, loss_function='CrossEntropy', boosting_type='Plain',
                bootstrap_type='Bernoulli', random_seed=seed,
                verbose=50, allow_writing_files=False,
            )
            model.fit(dataset.train_pool)
            scores = model.predict_proba(dataset.validation_pool)[:, 1]
            auc = roc_auc_score(dataset.validation_target, scores)
            mlflow.log_metric('roc_auc', auc)
            mlflow.set_tag('metric_split', 'validation')
        return {'loss': 1.0 - auc, 'status': STATUS_OK}

    best = fmin(
        fn=objective,
        space={'iterations': hp.quniform('iterations', 100, 500, 50),
               'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
               'depth': hp.quniform('depth', 4, 10, 1),
               'l2_leaf_reg': hp.uniform('l2_leaf_reg', 1, 10)},
        algo=tpe.suggest, max_evals=num_trials, trials=Trials(),
        rstate=np.random.default_rng(seed),
    )
    return parse_model_params(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=course_datasets_dir())
    parser.add_argument('--num-trials', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--user-fraction', type=float, default=0.5)
    args = parser.parse_args()
    # Importing this module must not contact MLflow or start a run.
    dataset = prepare_ecom_dataset(args.data_dir, args.seed, args.user_fraction)
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow_container_ui:8000'))
    if mlflow.get_experiment_by_name(HPO_EXPERIMENT_NAME) is None:
        mlflow.create_experiment(HPO_EXPERIMENT_NAME, artifact_location=os.getenv('MLFLOW_ARTIFACT_ROOT', 's3://mlflow'))
    mlflow.set_experiment(HPO_EXPERIMENT_NAME)
    print('Best validation parameters:', run_optimization(dataset, args.num_trials, args.seed))


if __name__ == '__main__':
    main()
