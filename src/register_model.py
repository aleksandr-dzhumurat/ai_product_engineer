"""Retrain the best completed e-commerce trial and register a CatBoost MLflow model."""
import argparse
import json
import os
from pathlib import Path

from project_paths import course_datasets_dir, artifacts_dir

import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier
from mlflow.tracking import MlflowClient
from sklearn.metrics import roc_auc_score

from recsys.ecom_dataset import (
    HPO_EXPERIMENT_NAME, MODEL_NAME, parse_model_params, prepare_ecom_dataset,
)


def train_best_model(data_dir, model_path=None, seed=42, user_fraction=0.5):
    client = MlflowClient()
    experiment = client.get_experiment_by_name(HPO_EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f'Run parameters_tuning.py first: missing {HPO_EXPERIMENT_NAME}')
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=("attributes.status = 'FINISHED' AND tags.stage = 'hpo' "
                       "AND tags.metric_split = 'validation'"),
        max_results=1, order_by=['metrics.roc_auc DESC'],
    )
    if not runs or 'roc_auc' not in runs[0].data.metrics:
        raise ValueError('No completed HPO run with validation ROC AUC; run make run-param-tuning first')
    best = runs[0]
    params = parse_model_params(best.data.params)
    print(f'Selected HPO run: {best.info.run_id}; validation ROC AUC: {best.data.metrics["roc_auc"]:.6f}')
    dataset = prepare_ecom_dataset(data_dir, seed, user_fraction)
    model = CatBoostClassifier(
        **params, loss_function='CrossEntropy', boosting_type='Plain',
        bootstrap_type='Bernoulli', random_seed=seed, verbose=50,
        allow_writing_files=False,
    )
    # Keep validation held out. Refit may use a different user fraction than HPO.
    # Its validation metric is logged separately; it is not an independent test.
    model.fit(dataset.train_pool)
    scores = model.predict_proba(dataset.validation_pool)[:, 1]
    model_path = Path(model_path) if model_path else artifacts_dir() / 'models' / 'ecom_best_model.cb'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    schema_path = model_path.with_suffix('.schema.json')
    schema_path.write_text(json.dumps(dataset.schema, ensure_ascii=False, indent=2), encoding='utf-8')
    with mlflow.start_run(experiment_id=experiment.experiment_id,
                          run_name='register-ecom-best',
                          tags={'task': 'ecom_content', 'stage': 'registration',
                                'dataset_signature': dataset.signature,
                                'source_hpo_run_id': best.info.run_id,
                                'source_hpo_dataset_signature': best.data.tags.get('dataset_signature', 'unknown')}):
        mlflow.log_params(params)
        mlflow.log_params({'refit_user_fraction': user_fraction, 'refit_seed': seed})
        mlflow.log_metric('source_hpo_roc_auc', best.data.metrics['roc_auc'])
        mlflow.log_metric('roc_auc', roc_auc_score(dataset.validation_target, scores))
        mlflow.set_tag('metric_split', 'validation')
        mlflow.log_artifact(str(model_path), artifact_path='native')
        mlflow.log_artifact(str(schema_path), artifact_path='native')
        mlflow.log_dict(dataset.schema, 'dataset_schema.json')
        model_info = mlflow.catboost.log_model(
            model, artifact_path='model', registered_model_name=MODEL_NAME,
            # Feature contract is logged explicitly in dataset_schema.json.
            signature=False,
            code_paths=[str(Path(__file__).resolve().parent / 'recsys')],
        )
    print(f'Source HPO run: {best.info.run_id}; registered model: {model_info.model_uri}')
    return model_info.model_uri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=course_datasets_dir())
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--user-fraction', type=float, default=0.5)
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow_container_ui:8000'))
    train_best_model(args.data_dir, args.model_path, args.seed, args.user_fraction)


if __name__ == '__main__':
    main()
