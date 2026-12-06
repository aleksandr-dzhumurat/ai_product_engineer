"""API preprocessing must match the training feature builder."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from catboost import CatBoostClassifier, Pool
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if 'ml_tools' not in sys.modules:
    package = types.ModuleType('ml_tools')
    package.__path__ = [str(ROOT / 'src')]
    sys.modules['ml_tools'] = package
spec = importlib.util.spec_from_file_location('ecom_api_test', ROOT / 'dockerfiles/api/src/main.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class EcomPredictTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'ecom_classifier.cb'
        self.schema_path = self.path.with_suffix('.schema.json')
        rows = [{'parent_asin': f'p{i}', 'title': f'Product {i}', 'price': i + 1,
                 'store': f's{i % 2}', 'details': {'Brand': f'b{i % 3}'}}
                for i in range(20)]
        frame, groups = api.build_content_features(rows)
        self.columns = groups['cat'] + groups['num']
        self.model = CatBoostClassifier(iterations=3, depth=2, verbose=False,
                                        allow_writing_files=False, thread_count=1)
        self.model.fit(Pool(frame, label=[i % 2 for i in range(20)], cat_features=groups['cat']))
        self.model.save_model(str(self.path))
        self.groups = groups
        self.schema_path.write_text(json.dumps({
            'features': self.columns, 'cat_features': groups['cat'],
            'feature_builder': 'recsys.utils.build_content_features',
        }))
        self.model_patch = patch.object(api, 'MODEL_PATH', self.path)
        self.schema_patch = patch.object(api, 'MODEL_SCHEMA_PATH', self.schema_path)
        self.model_patch.start()
        self.schema_patch.start()

    def tearDown(self):
        self.model_patch.stop()
        self.schema_patch.stop()
        self.temp.cleanup()

    def test_prediction_matches_direct_and_keeps_routes(self):
        with TestClient(api.app) as client:
            loaded = api.app.state.model
            for payload in [{}, {'title': 'Vitamin C', 'price': 12.5,
                                 'details': {'Brand': 'Acme', 'Unit Count': '30 Count'},
                                 'description': ['Daily supplement'],
                                 'features': ['30 capsules']}]:
                response = client.post('/predict', json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                frame, _ = api.build_content_features([api.PredictRequest(**payload).model_dump()])
                expected = self.model.predict_proba(Pool(frame, cat_features=self.groups['cat']))[0, 1]
                self.assertAlmostEqual(response.json()['probability'], expected)
                self.assertEqual(response.json()['prediction'], int(expected >= .5))
                self.assertIs(api.app.state.model, loaded)
            self.assertEqual(client.get('/ping').status_code, 200)
            with patch.object(api, 'search', return_value={'hits': {'hits': []}}):
                self.assertEqual(client.post('/search', json={'text': 'vitamin'}).json(), [])
            for payload in [{'price': -1}, {'price': 'NaN'}, {'description': 123},
                            {'dsp': 'old RTB field'}]:
                self.assertEqual(client.post('/predict', json=payload).status_code, 422)

    def test_missing_model_or_incompatible_schema(self):
        with patch.object(api, 'MODEL_PATH', self.path.parent / 'missing.cb'):
            with self.assertLogs(api.logger, level='ERROR'), TestClient(api.app) as client:
                self.assertEqual(client.post('/predict', json={}).status_code, 503)
                self.assertEqual(client.get('/ping').status_code, 200)
        schema = json.loads(self.schema_path.read_text())
        schema['features'].reverse()
        self.schema_path.write_text(json.dumps(schema))
        with self.assertLogs(api.logger, level='ERROR'), TestClient(api.app) as client:
            self.assertEqual(client.post('/predict', json={}).status_code, 503)


if __name__ == '__main__':
    unittest.main()
