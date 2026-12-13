"""Run with src/scraping/.venv/bin/python -m unittest discover -s src/scraping/tests."""

import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SCRAPING_DIR = Path(__file__).resolve().parents[1]


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRAPING_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class UsageLoggingTests(unittest.TestCase):
    def setUp(self):
        self.metrics = ModuleType('metrics')
        for name in ('configure_otlp_logging', 'record_llm_request', 'record_llm_tokens'):
            setattr(self.metrics, name, Mock())
        self.modules = patch.dict(sys.modules, {'metrics': self.metrics})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.module = load_module('test_blogfeed_llm_client', 'llm_client.py')
        self.addCleanup(sys.modules.pop, 'test_blogfeed_llm_client', None)

    def run_request(self, text='OK', usage=True, x_groq=True):
        counts = SimpleNamespace(prompt_tokens=31, completion_tokens=7, total_tokens=38)
        chunk = SimpleNamespace(
            id='provider-request-test',
            choices=[SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason='stop')],
            x_groq=SimpleNamespace(usage=counts) if usage and x_groq else None,
            usage=counts if usage and not x_groq else None,
        )
        client = Mock()
        client.chat.completions.create.return_value = iter([chunk])
        return self.module.generate.__wrapped__(
            client, 'private prompt', 'private instructions', model='test-model',
        )

    def test_both_stream_usage_formats_emit_counts_and_no_content(self):
        for x_groq in (True, False):
            with self.subTest(x_groq=x_groq), self.assertLogs(self.module.log, level='INFO') as logs:
                self.assertEqual(self.run_request(x_groq=x_groq).text, 'OK')
            event = json.loads(logs.records[0].getMessage())
            self.assertEqual(event['event'], 'llm_usage')
            self.assertEqual((event['prompt_tokens'], event['completion_tokens'], event['total_tokens']), (31, 7, 38))
            self.assertEqual(event['model'], 'test-model')
            self.assertEqual(event['provider_request_id'], 'provider-request-test')
            self.assertEqual(len(event['request_id']), 32)
            self.assertGreaterEqual(event['duration_ms'], 0)
            self.assertNotIn('private', logs.records[0].getMessage())
            self.metrics.record_llm_tokens.assert_called_with(31, 7, model='test-model')
            self.metrics.configure_otlp_logging.assert_called()

    def test_empty_response_still_records_consumed_tokens(self):
        with self.assertLogs(self.module.log, level='INFO') as logs:
            with self.assertRaises(self.module.RetryableAPIError):
                self.run_request(text=None)
        event = json.loads(logs.records[0].getMessage())
        self.assertEqual(event['total_tokens'], 38)
        self.metrics.record_llm_tokens.assert_called_once()

    def test_missing_usage_is_not_reported_as_zero(self):
        with self.assertLogs(self.module.log, level='INFO') as logs:
            self.run_request(usage=False)
        event = json.loads(logs.records[0].getMessage())
        self.assertEqual(event['event'], 'llm_usage_missing')
        self.assertFalse(event['usage_available'])
        self.assertNotIn('total_tokens', event)
        self.metrics.record_llm_tokens.assert_not_called()


class OtelLoggingSetupTests(unittest.TestCase):
    def test_existing_root_handler_does_not_suppress_info_and_setup_is_idempotent(self):
        module = load_module('test_blogfeed_metrics', 'metrics.py')
        self.addCleanup(sys.modules.pop, 'test_blogfeed_metrics', None)
        root = logging.getLogger()
        old_handlers, old_level = root.handlers[:], root.level
        self.addCleanup(setattr, root, 'handlers', old_handlers)
        self.addCleanup(root.setLevel, old_level)
        root.handlers = [logging.NullHandler()]
        root.setLevel(logging.WARNING)
        records = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = Capture(logging.INFO)
        with patch.object(module, 'GRAFANA_LOGS_TOKEN', 'test'), \
             patch.object(module, 'LoggerProvider'), \
             patch.object(module, 'BatchLogRecordProcessor'), \
             patch.object(module, 'OTLPLogExporter'), \
             patch.object(module._logs, 'set_logger_provider'), \
             patch.object(module.atexit, 'register'), \
             patch.object(module, '_OtelLoggingHandler', return_value=handler):
            self.assertIs(module.configure_otlp_logging(), handler)
            self.assertIs(module.configure_otlp_logging(), handler)
            logging.getLogger('blogfeed.usage.test').info('usage test')
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].getMessage(), 'usage test')
        self.assertEqual(root.handlers.count(handler), 1)
