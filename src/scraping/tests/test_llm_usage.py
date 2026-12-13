"""Run with src/scraping/.venv/bin/python -m unittest discover -s src/scraping/tests."""

import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx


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

    def test_empty_length_response_is_returned_for_caller_to_split(self):
        chunk = SimpleNamespace(
            id='provider-request-test',
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason='length')],
            x_groq=None,
            usage=None,
        )
        client = Mock()
        client.chat.completions.create.return_value = iter([chunk])

        with self.assertLogs(self.module.log, level='WARNING'):
            response = self.module.generate.__wrapped__(
                client,
                'private prompt',
                'private instructions',
                model='openai/gpt-oss-20b',
                max_completion_tokens=64,
                reasoning_effort='low',
            )

        self.assertEqual(response.text, '')
        self.assertEqual(response.finish_reason, 'length')
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request['reasoning_effort'], 'low')
        self.assertEqual(request['max_completion_tokens'], 64)


class DigestBatchingTests(unittest.TestCase):
    def setUp(self):
        self.metrics = ModuleType('metrics')
        for name in ('configure_otlp_logging', 'record_llm_request', 'record_llm_tokens'):
            setattr(self.metrics, name, Mock())
        self.modules = patch.dict(sys.modules, {'metrics': self.metrics})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.module = load_module('test_blogfeed_batched_llm_client', 'llm_client.py')
        self.addCleanup(sys.modules.pop, 'test_blogfeed_batched_llm_client', None)

    def test_batch_split_is_disjoint_and_preserves_input_order(self):
        self.module.DIGEST_SYSTEM_PROMPT = 'system'
        records = [
            json.dumps({'link': f'https://example.test/{i}', 'title': f'article {i}'})
            for i in range(45)
        ]

        batches = self.module._split_jsonl_into_batches(
            '\n'.join(records),
            max_completion_tokens=256,
            tokens_per_minute=5000,
        )

        self.assertEqual([len(batch) for batch in batches], [20, 20, 5])
        self.assertEqual([line for batch in batches for line in batch], records)
        for batch in batches:
            estimated_tokens = self.module._estimate_request_tokens(
                '\n'.join(batch),
                self.module.DIGEST_SYSTEM_PROMPT,
                256,
            )
            self.assertLessEqual(estimated_tokens, int(5000 * 0.8))

    def test_token_budget_waits_until_old_request_expires(self):
        now = [0.0]
        budget = self.module._TokenBudget(tokens_per_minute=1000)

        def sleep(seconds):
            now[0] += seconds

        with patch.object(self.module.time, 'monotonic', side_effect=lambda: now[0]), \
             patch.object(self.module.time, 'sleep', side_effect=sleep):
            budget.wait_for_tokens(500)
            budget.wait_for_tokens(500)

        self.assertGreaterEqual(now[0], 60.0)

    def test_generate_digest_sends_disjoint_batches_and_merges_sections(self):
        records = [
            json.dumps({'link': f'https://example.test/{i}', 'title': f'Article {i}'})
            for i in range(21)
        ]
        generated_prompts = []
        completion_limits = []

        def generate(
            _client,
            user_prompt,
            system_prompt,
            model=None,
            max_completion_tokens=None,
            reasoning_effort=None,
        ):
            generated_prompts.append(user_prompt)
            completion_limits.append(max_completion_tokens)
            self.assertEqual(reasoning_effort, 'low')
            articles = [json.loads(line) for line in user_prompt.splitlines()]
            if len(articles) == 20:
                number, heading, featured_topic = (
                    7,
                    'Data engineering & analytics',
                    'Data engineering & analytics',
                )
            else:
                number, heading, featured_topic = (
                    1,
                    'Agents in production — architecture & patterns',
                    'Agents in production — architecture & patterns',
                )
            featured = (
                f'- **[{featured_topic}]** '
                f'[{articles[0]["title"]}]({articles[0]["link"]})'
            )
            topic_entries = '\n'.join(
                f'- [{article["title"]}]({article["link"]})'
                for article in articles
            )
            digest = (
                '# partial digest\n\n'
                "## Featured — Editor's Choice\n\n"
                f'*{len(articles)} articles total.*\n\n{featured}\n\n'
                f'## {number}. {heading}\n\n{topic_entries}'
            )
            return self.module.GenAIResponse(
                text=digest,
                model=model,
                finish_reason='stop',
            )

        with patch.object(self.module, 'get_client', return_value=object()), \
             patch.object(self.module, 'generate', side_effect=generate), \
             patch.object(self.module._TokenBudget, 'wait_for_tokens'), \
             patch.object(self.module.config, 'GROQ_TPM_LIMIT', 8000), \
             patch.object(self.module.config, 'GROQ_BATCH_MAX_COMPLETION_TOKENS', 3500):
            digest = self.module.generate_digest('\n'.join(records))

        self.assertEqual(len(generated_prompts), 2)
        self.assertEqual(completion_limits, [3500, 3500])
        self.assertEqual(
            [line for prompt in generated_prompts for line in prompt.splitlines()],
            records,
        )
        self.assertIn('# Reading digest by topic — 21 articles', digest)
        self.assertIn('*21 articles total — full topic breakdown in the comments below.*', digest)
        self.assertIn('## 1. Agents in production — architecture & patterns', digest)
        self.assertIn('## 7. Data engineering & analytics', digest)
        topic_content = digest.split("## Featured — Editor's Choice", 1)[1]
        topic_content = topic_content.split('## 1.', 1)[-1]
        for record in records:
            title = json.loads(record)['title']
            self.assertEqual(topic_content.count(f'[{title}]('), 1)

    def test_tpm_413_splits_the_batch_and_retries_its_parts(self):
        response = httpx.Response(
            413,
            request=httpx.Request('POST', 'https://api.groq.com'),
        )
        tpm_error = self.module.groq.APIStatusError(
            'request exceeds TPM',
            response=response,
            body={'error': {'code': 'rate_limit_exceeded'}},
        )
        generated_responses = [
            tpm_error,
            self.module.GenAIResponse(
                '## 1. Agents in production — architecture & patterns\n'
                '- [one](https://example.test/one)',
                'test-model',
                'stop',
            ),
            self.module.GenAIResponse(
                '## 1. Agents in production — architecture & patterns\n'
                '- [two](https://example.test/two)',
                'test-model',
                'stop',
            ),
        ]
        token_budget = self.module._TokenBudget(tokens_per_minute=8000)
        lines = [
            '{"title":"one","link":"https://example.test/one"}',
            '{"title":"two","link":"https://example.test/two"}',
        ]

        with patch.object(self.module, 'generate', side_effect=generated_responses) as generate, \
             patch.object(token_budget, 'wait_for_tokens'):
            with self.assertLogs(self.module.log, level='WARNING'):
                partials = self.module._generate_digest_batch(
                    object(),
                    lines,
                    ['test-model'],
                    max_completion_tokens=512,
                    token_budget=token_budget,
                )

        self.assertEqual(len(partials), 2)
        self.assertEqual(generate.call_count, 3)

    def test_empty_length_response_splits_without_replaying_the_large_batch(self):
        lines = [
            '{"title":"one","link":"https://example.test/one"}',
            '{"title":"two","link":"https://example.test/two"}',
        ]

        def response_for(line):
            article = json.loads(line)
            return self.module.GenAIResponse(
                text=(
                    '## 1. Agents in production — architecture & patterns\n'
                    f'- [{article["title"]}]({article["link"]})'
                ),
                model='test-model',
                finish_reason='stop',
            )

        responses = [
            self.module.GenAIResponse('', 'test-model', 'length'),
            response_for(lines[0]),
            response_for(lines[1]),
        ]
        token_budget = self.module._TokenBudget(tokens_per_minute=8000)

        with patch.object(self.module, 'generate', side_effect=responses) as generate, \
             patch.object(token_budget, 'wait_for_tokens'):
            with self.assertLogs(self.module.log, level='WARNING'):
                partials = self.module._generate_digest_batch(
                    object(),
                    lines,
                    ['test-model'],
                    max_completion_tokens=512,
                    token_budget=token_budget,
                )

        self.assertEqual(len(partials), 2)
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(generate.call_args_list[1].args[1], lines[0])
        self.assertEqual(generate.call_args_list[2].args[1], lines[1])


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
