from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import trainer_server as server


class PocketSetupApiTests(unittest.TestCase):
    origin = 'http://trainer.local:8789'

    def setUp(self):
        self.setup = MagicMock()
        self.state = dict(stage='not_ready', ready=False, busy=False,
                          message='Set up Pocket', agreement_url='https://huggingface.co/kyutai/pocket-tts')
        self.setup.status.side_effect = lambda language: dict(self.state)
        self.setup.start.side_effect = lambda action, language: dict(self.state, stage='preparing', busy=True)
        self.patchers = [patch.object(server, '_POCKET_SETUP', self.setup), patch.object(server, '_POCKET_SETUP_OWNER', None)]
        for patcher in self.patchers:
            patcher.start(); self.addCleanup(patcher.stop)
        server._POCKET_SETUP_SHUTDOWN.clear()
        self.client = TestClient(server.app, base_url=self.origin)
        self.addCleanup(self.client.close)

    def initialize(self, client=None):
        return (client or self.client).get('/api/pocket/status?language=en')

    def post(self, action, client=None, **kwargs):
        return (client or self.client).post('/api/pocket/' + action + '?language=en', headers={'origin': self.origin}, **kwargs)

    def test_docker_browser_can_start_pairing_from_remote_host(self):
        response = self.initialize()
        cookie = response.headers['set-cookie']
        self.assertIn('HttpOnly', cookie)
        self.assertIn('SameSite=strict', cookie)
        self.assertIn('Path=/api/pocket', cookie)
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertEqual(self.post('connect').status_code, 200)
        self.setup.start.assert_called_once_with('connect', 'en')

    def test_other_sites_missing_origins_and_missing_cookies_cannot_connect(self):
        self.assertEqual(self.post('connect').status_code, 403)
        self.initialize()
        for origin in ('https://evil.example', 'null', '', 'http://evil.example:8789'):
            response = self.client.post('/api/pocket/connect', headers={'origin': origin})
            self.assertEqual(response.status_code, 403)
        self.setup.start.assert_not_called()

    def test_only_initiating_browser_sees_codes_and_account(self):
        self.initialize(); self.post('connect')
        self.state.update(stage='waiting', busy=True, verification_url='https://hf.co/oauth/device?user_code=ABCD-EFGH', user_code='ABCD-EFGH', account='private-account', expires_at=123)
        own = self.initialize().json()
        self.assertEqual(own['user_code'], 'ABCD-EFGH')
        other = TestClient(server.app, base_url=self.origin)
        self.addCleanup(other.close)
        public = self.initialize(other).json()
        for key in ('verification_url', 'user_code', 'account', 'expires_at'):
            self.assertNotIn(key, public)
        self.assertFalse(public['local_access'])
        self.assertEqual(self.post('cancel', other).status_code, 409)
        self.assertEqual(self.post('connect', other).status_code, 409)
        self.setup.cancel.assert_not_called()
        self.assertEqual(self.post('cancel').status_code, 200)
        self.setup.cancel.assert_called_once()

    def test_ready_survives_server_restart_without_exposing_account(self):
        self.state.update(stage='ready', ready=True, account='private-account')
        response = self.initialize().json()
        self.assertTrue(response['ready'])
        self.assertNotIn('account', response)

    def test_invalid_actions_and_busy_jobs_are_reported(self):
        self.initialize()
        self.assertEqual(self.post('unknown').status_code, 400)
        self.setup.start.side_effect = RuntimeError('Already running')
        self.assertEqual(self.post('connect').status_code, 409)

    def test_shutdown_cancels_only_existing_setup(self):
        with patch.object(server, '_stop_auto_train_worker'), patch.object(server, '_stop_current_training'):
            server.stop_auto_train_worker_event()
        self.setup.cancel.assert_called_once()
        self.initialize()
        self.assertEqual(self.post('connect').status_code, 409)
        server._POCKET_SETUP_SHUTDOWN.clear()


if __name__ == '__main__':
    unittest.main()
