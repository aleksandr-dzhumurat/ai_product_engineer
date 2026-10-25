"""Offline checks: no pretrained downloads, backward pass or training."""
import importlib.util
from pathlib import Path
import unittest
import tempfile
import types
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

MODULE = Path(__file__).resolve().parents[1] / 'src/recsys/two_tower_pretrained.py'
spec = importlib.util.spec_from_file_location('two_tower_v2', MODULE)
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)


class TwoTowerChecks(unittest.TestCase):
    def test_negatives_respect_time_and_full_history(self):
        features = nn.functional.normalize(torch.arange(80, dtype=torch.float32).reshape(20, 4) + 1, dim=-1)
        index = {f'i{i}': i for i in range(20)}
        times = np.arange(20)
        row = {'item_id': 'i10', 'timestamp': 12, 'history_item_ids': ['i2'],
               'seen_item_ids': ['i0', 'i1', 'i2']}
        first = v2.CandidateSampler(features, index, times, 4, 2, 6, 42)
        second = v2.CandidateSampler(features, index, times, 4, 2, 6, 42)
        profile = v2.profile_for(row, features, index)
        ids = first.sample_ids(row, profile)
        self.assertEqual(ids, second.sample_ids(row, profile))
        self.assertEqual(ids[0], 10)
        self.assertEqual(len(set(ids)), 5)
        self.assertFalse(set(ids) & {0, 1, 2})
        self.assertTrue(all(times[item] < 12 for item in ids[1:]))
        scores = (features @ profile).numpy()
        eligible = [i for i in range(12) if i not in {0, 1, 2, 10}]
        # Pool is sampled, but hard choices must be sorted by semantic similarity.
        self.assertGreaterEqual(scores[ids[1]], scores[ids[2]])

    def test_full_catalog_metrics_and_slices(self):
        # Target is closest to historical item; future items must be excluded.
        features = torch.tensor([[1., 0.], [1., .01], [0., 1.], [-1., 0.]])
        features = nn.functional.normalize(features, dim=-1)
        index = {str(i): i for i in range(4)}
        times = np.array([1, 2, 3, 100])
        row = {'item_id': '1', 'timestamp': 10, 'history_item_ids': ['0'], 'seen_item_ids': ['0']}
        class Identity(nn.Module):
            def encode_users(self, x):
                return nn.functional.normalize(x, dim=-1)
            def encode_items(self, x):
                return x
        report = v2.evaluate(Identity(), [row], features, index, times,
                             np.array([3, 2, 1, 0]), 2, 'cpu', 1, 0, 42)
        self.assertEqual(report['mean_candidates'], 2)
        for name in ['frozen_semantic_mean', 'two_tower']:
            self.assertEqual(report['models'][name]['all']['recall@1'], 1.)
            self.assertEqual(report['models'][name]['cold_item']['queries'], 1)
            self.assertEqual(report['models'][name]['warm_item']['queries'], 0)
            self.assertEqual(report['models'][name]['history_1']['ndcg@1'], 1.)

    def test_popularity_counts_unique_past_events(self):
        rows = [{'user_id': 'u', 'seen_item_ids': ['a'], 'item_id': 'b'},
                {'user_id': 'u', 'seen_item_ids': ['a', 'b'], 'item_id': 'c'}]
        counts = v2.population_counts(rows, {'a': 0, 'b': 1, 'c': 2, 'future': 3}, 4)
        np.testing.assert_array_equal(counts, [1, 1, 1, 0])

    def test_unavailable_high_score_target_is_a_miss(self):
        features = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [1., 0.]])
        index = {str(i): i for i in range(4)}
        times = np.array([1, 2, 3, 10])
        row = {'item_id': '3', 'timestamp': 10, 'history_item_ids': ['0'], 'seen_item_ids': ['0']}
        report = v2.evaluate(None, [row], features, index, times,
                             np.zeros(4), 5, 'cpu', 10, 0, 42)
        self.assertEqual(report['models']['frozen_semantic_mean']['all']['recall@10'], 0)
        self.assertEqual(report['models']['frozen_semantic_mean']['all']['queries'], 1)
        self.assertEqual(report['target_unavailable_queries'], 1)
        self.assertEqual(report['catalog_target_coverage'], 0)
        self.assertEqual(report['expected_random_recall'], 0)
        self.assertEqual(report['queries_skipped_short_catalog'], 0)

    def test_embedding_cache_is_bound_to_revision_and_titles(self):
        calls = []
        class FakeEncoder:
            def __init__(self, name, **kwargs):
                calls.append(kwargs['revision'])
            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 3), dtype=np.float32)
        class FakeApi:
            def model_info(self, name, revision):
                return types.SimpleNamespace(sha='resolved-commit')
        with tempfile.TemporaryDirectory() as directory:
            args = types.SimpleNamespace(text_encoder='test/encoder', encoder_revision='main',
                                         encoder_max_tokens=128, encoder_batch_size=8,
                                         embedding_cache=Path(directory))
            catalog = [{'item_id': 'a', 'title': 'Original'}]
            with patch.dict('sys.modules', {
                'sentence_transformers': types.SimpleNamespace(SentenceTransformer=FakeEncoder),
                'huggingface_hub': types.SimpleNamespace(HfApi=FakeApi),
            }):
                features, key1 = v2.text_features(args, catalog, 'cpu')
                _, key2 = v2.text_features(args, catalog, 'cpu')
                self.assertEqual(key1, key2)
                self.assertEqual(calls, ['resolved-commit'])
                _, key3 = v2.text_features(args, [{'item_id': 'a', 'title': 'Changed'}], 'cpu')
                self.assertNotEqual(key1, key3)
                self.assertEqual(args.resolved_encoder_revision, 'resolved-commit')
                self.assertTrue(torch.allclose(features.norm(dim=1), torch.ones(1)))

    def test_residual_initialization_preserves_frozen_scores(self):
        torch.manual_seed(42)
        profiles = torch.randn(4, 6)
        candidates = nn.functional.normalize(torch.randn(4, 5, 6), dim=-1)
        model = v2.ResidualTwoTower(6, 6, dropout=0.0).eval()
        with torch.no_grad():
            expected = (nn.functional.normalize(profiles, dim=-1)[:, None] * candidates).sum(-1) / 0.07
            actual = model(profiles, candidates, 0.07)
            self.assertTrue(torch.equal(actual, expected))
            self.assertLess(abs(v2.semantic_penalty(model, profiles, candidates).item()), 1e-5)
            model.item_head[-1].bias.add_(0.3)
            self.assertGreater(v2.semantic_penalty(model, profiles, candidates).item(), 0.0)
        with self.assertRaises(ValueError):
            v2.ResidualTwoTower(6, 3)

    def test_forward_and_loss_without_weight_updates(self):
        model = v2.ProjectionTwoTower(4, 2).eval()
        before = {k: value.clone() for k, value in model.state_dict().items()}
        with torch.no_grad():
            logits = model(torch.ones(3, 4), torch.ones(3, 5, 4), 0.07)
            loss = nn.functional.cross_entropy(logits, torch.zeros(3, dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (3, 5))
        self.assertTrue(torch.isfinite(loss))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


if __name__ == '__main__':
    unittest.main()
