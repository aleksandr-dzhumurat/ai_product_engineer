"""Regressions for dataset/artifact isolation; no network or real-data training."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.project_paths import artifacts_dir, course_datasets_dir
from src.scraping import scrape_wikiart
from test_ecom_mlflow_pipeline import make_dataset
from train import train_and_save_model


class DatasetPathsTest(unittest.TestCase):
    def test_environment_roots_are_independent(self):
        with patch.dict(os.environ, {'COURSE_DATASETS_DIR': '/inputs', 'DATA_DIR': '/outputs'}):
            self.assertEqual(course_datasets_dir(), Path('/inputs'))
            self.assertEqual(artifacts_dir(), Path('/outputs'))

    def test_training_default_output_does_not_write_to_input_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, outputs = root / 'inputs', root / 'outputs'
            inputs.mkdir()
            make_dataset(inputs)
            before = set(inputs.iterdir())
            with patch.dict(os.environ, {'DATA_DIR': str(outputs)}):
                path = train_and_save_model(inputs, user_fraction=1.0, iterations=2)
            self.assertEqual(path, outputs / 'models' / 'ecom_classifier.cb')
            self.assertTrue(path.is_file())
            self.assertTrue(path.with_suffix('.schema.json').is_file())
            self.assertEqual(set(inputs.iterdir()), before)

    def test_rag_reader_defaults_to_course_datasets(self):
        import gzip
        import json
        from src.rag.files_processing import read_raw_data
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'inputs'
            inputs.mkdir()
            with gzip.open(inputs / 'sample.jsonl.gz', 'wt') as stream:
                stream.write(json.dumps({'text': 'example'}) + '\n')
            with patch.dict(os.environ, {
                'COURSE_DATASETS_DIR': str(inputs), 'DATA_DIR': str(root / 'outputs'),
            }):
                self.assertEqual(read_raw_data('sample.jsonl.gz', limit=1), [{'text': 'example'}])

    def test_wikiart_defaults_split_tables_and_html_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, outputs = root / 'inputs', root / 'outputs'
            functions = ['get_artists_pages', 'get_artists_info', 'collect_artwork_urls',
                         'merge_wikiart_data', 'compute_tags_and_save',
                         'extract_artworks_descriptions', 'build_artworks_json_descriptive_stats']
            from contextlib import ExitStack
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {
                    'COURSE_DATASETS_DIR': str(inputs), 'DATA_DIR': str(outputs),
                }))
                mocks = {name: stack.enter_context(patch.object(scrape_wikiart, name)) for name in functions}
                report = scrape_wikiart.pipeline()
                mocks['get_artists_pages'].assert_called_once_with(inputs / 'artworks/06_artists_pages.csv')
                self.assertEqual(mocks['collect_artwork_urls'].call_args.args[2], outputs / 'artworks')
                mocks['extract_artworks_descriptions'].assert_called_once_with(
                    outputs / 'artworks/artworks_raw_html', inputs / 'artworks/artworks_json', num_workers=2)
                self.assertEqual(report, outputs / 'artworks/artworks_json_descriptive_stats.json')


if __name__ == '__main__':
    unittest.main()
