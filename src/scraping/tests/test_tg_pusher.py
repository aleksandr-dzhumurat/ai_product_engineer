"""Run with src/scraping/.venv/bin/python -m unittest discover -s src/scraping/tests.

Nothing here reaches the network: requests.post and send_message are mocked.
"""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import requests

SCRAPING_DIR = Path(__file__).resolve().parents[1]
WEBHOOK = 'https://discord.test/api/webhooks/1/secret-token'
CHANNEL = {'id': -1001, 'username': 'chan', 'type': 'channel'}


def load_tg_pusher():
    """Load with a stub metrics module, so importing sets up no Grafana export."""
    metrics = ModuleType('metrics')
    metrics.configure_otlp_logging = Mock()
    spec = importlib.util.spec_from_file_location('tg_pusher_under_test', SCRAPING_DIR / 'tg_pusher.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'metrics': metrics}), patch.object(sys, 'path', [str(SCRAPING_DIR), *sys.path]):
        spec.loader.exec_module(module)
    return module


tg_pusher = load_tg_pusher()


class DiscordMirrorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / 'events.jsonl'
        self.discord = Mock(return_value=Mock(status_code=204, ok=True))
        for target, name, value in (
            (tg_pusher.requests, 'post', self.discord),
            (tg_pusher.time, 'sleep', Mock()),
            (tg_pusher, 'DISCORD_WEBHOOK_URL', WEBHOOK),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def telegram(self, chat):
        ids = iter(range(10, 100))
        patcher = patch.object(tg_pusher, 'send_message', lambda *a, **k: {'message_id': next(ids), 'chat': chat})
        patcher.start()
        self.addCleanup(patcher.stop)

    def urls(self):
        return [json.loads(line)['tg_message_url'] for line in self.log.read_text(encoding='utf-8').splitlines()]

    def test_message_url(self):
        for chat, url in (
            (CHANNEL, 'https://t.me/chan/7'),
            ({'id': -1003920594269, 'type': 'supergroup'}, 'https://t.me/c/3920594269/7'),
            ({'id': 42, 'username': 'someone', 'type': 'private'}, None),
            ({'id': -42, 'type': 'group'}, None),
        ):
            with self.subTest(chat=chat):
                self.assertEqual(tg_pusher.build_message_url({'message_id': 7, 'chat': chat}), url)

    def test_html_to_discord(self):
        source = tg_pusher.markdown_to_telegram_html('## R&D\n- [a](https://x.y/?a=1&b=2) **b** `c` <d>')
        self.assertEqual(
            tg_pusher.telegram_html_to_discord(source),
            '**R&D**\n• [a](https://x.y/?a=1&b=2) **b** `c` <d>',
        )

    def test_push_saves_link_and_mirrors(self):
        self.telegram(CHANNEL)
        self.assertEqual(tg_pusher.push_message('<b>hi</b>', chat_id='@chan', events_path=self.log), 10)
        self.assertEqual(self.urls(), ['https://t.me/chan/10'])
        embed = self.discord.call_args.kwargs['json']['embeds'][0]
        self.assertEqual((embed['url'], embed['description']), ('https://t.me/chan/10', '**hi**'))

    def test_private_chat_is_not_mirrored(self):
        self.telegram({'id': 42, 'type': 'private'})
        tg_pusher.push_message('secret', chat_id=42, events_path=self.log)
        self.discord.assert_not_called()

    def test_disabled_without_webhook(self):
        self.telegram(CHANNEL)
        with patch.object(tg_pusher, 'DISCORD_WEBHOOK_URL', ''):
            tg_pusher.push_message('hi', chat_id='@chan', events_path=self.log)
        self.discord.assert_not_called()

    def test_failure_keeps_telegram_result_and_hides_url(self):
        self.telegram(CHANNEL)
        self.discord.side_effect = requests.ConnectionError(f'cannot reach {WEBHOOK}')
        with self.assertLogs(tg_pusher.logger, 'ERROR') as logs:
            self.assertEqual(tg_pusher.push_message('hi', chat_id='@chan', events_path=self.log), 10)
        self.assertIn('ConnectionError', logs.output[0])
        self.assertNotIn('secret-token', ''.join(logs.output))

    def test_rate_limit_is_retried(self):
        limited = Mock(status_code=429, ok=False)
        limited.json.return_value = {'retry_after': 0.1}
        self.discord.side_effect = [limited, Mock(status_code=204, ok=True)]
        self.assertTrue(tg_pusher.send_to_discord('hi', 'https://t.me/chan/1'))
        self.assertEqual(self.discord.call_count, 2)

    def test_digest_comments_link_to_channel_post(self):
        self.telegram(CHANNEL)
        with patch.object(tg_pusher, 'get_linked_discussion_group_id', return_value=-1002), \
                patch.object(tg_pusher, 'wait_for_discussion_thread', return_value=5):
            ids = tg_pusher.send_digest('# T\n## Featured\n- a\n## 1. X\n- b', chat_id='@chan', events_path=self.log)
        self.assertEqual(ids, [10, 11])
        self.assertEqual(self.urls(), ['https://t.me/chan/10', 'https://t.me/chan/10?comment=11'])
        self.assertEqual(self.discord.call_count, 2)


if __name__ == '__main__':
    unittest.main()
