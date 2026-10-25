import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

path = Path(__file__).resolve().parents[1] / 'src/recsys/two_stage_ranker.py'
spec = importlib.util.spec_from_file_location('two_stage', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TwoStageChecks(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({'item_id': list('abcde'), 'first_seen_timestamp': [1, 2, 3, 4, 5]})
        self.matrix = normalize(csr_matrix([[1., 0.], [.9, .1], [.8, .2], [0., 1.], [.1, .9]]))
        self.pop = m.PastPopularity([[1, 9, 15], [2, 12], [3], [4], [5]], train_end=20)
        self.builder = m.TwoStageFeatures(self.catalog, self.matrix, self.pop, retrieval_size=2)
        self.events = [
            {'user_id': 'u', 'item_id': 'b', 'timestamp': 10, 'history_item_ids': ['a'], 'seen_item_ids': ['a']},
            {'user_id': 'u', 'item_id': 'd', 'timestamp': 11, 'history_item_ids': ['a'], 'seen_item_ids': ['a']},
            {'user_id': 'v', 'item_id': 'b', 'timestamp': 12, 'history_item_ids': ['a'], 'seen_item_ids': ['a']},
            {'user_id': 'w', 'item_id': 'e', 'timestamp': 13, 'history_item_ids': ['a'], 'seen_item_ids': ['a']},
        ]

    def test_time_aware_counts_are_strict_and_frozen(self):
        np.testing.assert_array_equal(self.pop.counts([0, 1], 9), [1, 1])
        np.testing.assert_array_equal(self.pop.counts([0, 1], 100), [3, 2])
        self.assertEqual(self.pop.counts([0], 1)[0], 0)

    def test_top_cutoff_ties_are_deterministic(self):
        np.testing.assert_array_equal(m.top_indices(np.array([1., 1., 1., 2.]), np.arange(4), 2), [3, 0])

    def test_retrieval_misses_are_not_injected_or_dropped(self):
        frame, events = self.builder.build(self.events, progress_every=0)
        self.assertEqual(events['target_retrieved'].sum(), 2)
        self.assertEqual(frame.loc[frame.event_id == 1, 'target'].sum(), 0)
        self.assertNotIn('user_id', m.FEATURES)
        self.assertNotIn('event_id', m.FEATURES)
        class Reverse:
            def predict(self, x):
                return -x['profile_similarity'].to_numpy()
        report, details = m.evaluate_pipeline(frame, events, Reverse(), k=1)
        self.assertEqual(len(details), 8)
        self.assertEqual(report.loc['TF-IDF', 'retrieval_recall'], .5)
        self.assertEqual(report.loc['TF-IDF', 'recall@1'], .5)
        self.assertEqual(report.loc['TF-IDF', 'conditional_recall@1'], 1.)
        self.assertEqual(report.loc['TF-IDF → CatBoostRanker', 'recall@1'], 0.)
        self.assertTrue((report['recall@1'] <= report['retrieval_recall']).all())

    def test_first_seen_target_is_not_injected(self):
        row = dict(self.events[0], item_id='e', timestamp=5)
        frame, event = self.builder.event_frame(row, 0)
        self.assertEqual(event['target_available'], 0)
        self.assertEqual(event['target_retrieved'], 0)
        self.assertNotIn(4, frame['item_index'].tolist())
        self.assertTrue((frame['log_item_age_days'] > 0).all())

    def test_empty_catalog_event_remains_a_miss(self):
        catalog = pd.DataFrame({'item_id': ['a', 'b'], 'first_seen_timestamp': [1, 10]})
        builder = m.TwoStageFeatures(catalog, csr_matrix([[1., 0.], [1., 0.]]),
                                     m.PastPopularity([[1], []], 20), 200)
        row = {'user_id': 'u', 'item_id': 'b', 'timestamp': 10,
               'history_item_ids': ['a'], 'seen_item_ids': ['a']}
        frame, events = builder.build([row], progress_every=0)
        summary, details = m.evaluate_pipeline(frame, events, k=10)
        self.assertEqual(len(details), 1)
        self.assertEqual(summary.loc['TF-IDF', 'events'], 1)
        self.assertEqual(summary.loc['TF-IDF', 'catalog_target_coverage'], 0)
        self.assertEqual(summary.loc['TF-IDF', 'recall@10'], 0)

    def test_ranker_uses_users_as_groups(self):
        frame, events = self.builder.build(self.events, progress_every=0)
        # Tiny integration fit, not training on the user's full dataset.
        model, report = m.fit_ranker(frame, iterations=3, depth=2)
        self.assertEqual(report['training_users'], 2)
        self.assertEqual(report['training_events'], 3)
        metrics, _ = m.evaluate_pipeline(frame, events, model, k=1)
        self.assertTrue(np.isfinite(metrics['ndcg@1']).all())


if __name__ == '__main__':
    unittest.main()
