"""Loopback RPC bypasses environment proxies; tests perform no network I/O."""
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import requests

from spatialvln.perception_service import PerceptionError, RemotePerception


PROXY_ENV = {
    'HTTP_PROXY': 'http://127.0.0.1:1', 'http_proxy': 'http://127.0.0.1:1',
    'HTTPS_PROXY': 'http://127.0.0.1:1', 'https_proxy': 'http://127.0.0.1:1',
    'ALL_PROXY': 'http://127.0.0.1:1', 'all_proxy': 'http://127.0.0.1:1',
    'NO_PROXY': '', 'no_proxy': '',
}


def response_for(request, status=200):
    response = requests.Response()
    response.status_code = status
    response.url = request.url
    response.request = request
    response._content = json.dumps({'pid': 123, 'backend': 'unit-test'}).encode()
    return response


class LocalRPCTests(unittest.TestCase):
    def test_health_and_observe_bypass_hostile_proxy_environment(self):
        sent = []

        def send(session, request, **kwargs):
            sent.append((request.method, request.url, kwargs.get('proxies')))
            return response_for(request)

        with patch.dict(os.environ, PROXY_ENV), patch.object(requests.Session, 'send', send):
            # Positive control: this environment would proxy an ordinary Session.
            default = requests.Session()
            self.assertTrue(default.merge_environment_settings('http://127.0.0.1:18765', {}, None, None, None)['proxies'])
            default.close()
            remote = RemotePerception(18765)
            self.assertFalse(remote.session.trust_env)
            remote.observe(np.zeros((12, 2, 2, 3), np.uint8), np.ones((12, 2, 2), np.float32))
            remote.session.close()
        self.assertEqual([item[0] for item in sent], ['GET', 'POST'])
        self.assertTrue(all(item[1].startswith('http://127.0.0.1:18765/') for item in sent))
        self.assertTrue(all(not item[2] for item in sent))

    def test_launcher_health_uses_direct_session(self):
        shell = (Path(__file__).resolve().parents[1]/'scripts/run_eval.sh').read_text()
        code = shell.split("<<'PY'\n", 1)[1].split('\nPY', 1)[0]
        sent = []

        def send(session, request, **kwargs):
            sent.append((session.trust_env, kwargs.get('proxies')))
            return response_for(request)

        with patch.dict(os.environ, PROXY_ENV), patch.object(requests.Session, 'send', send), \
                patch('sys.argv', ['-', '18765', '123']), patch('os.kill'), \
                patch('sys.stdout', new_callable=io.StringIO):
            exec(compile(code, 'run_eval.sh health probe', 'exec'), {})
        self.assertEqual(len(sent), 1)
        self.assertFalse(sent[0][0])
        self.assertFalse(sent[0][1])

    def test_http_health_failure_is_not_accepted_as_backend_metadata(self):
        def send(session, request, **kwargs):
            return response_for(request, status=503)

        with patch.object(requests.Session, 'send', send):
            with self.assertRaises(requests.HTTPError):
                RemotePerception(18765)

    def test_model_error_reports_only_status_and_exception_class(self):
        def send(session, request, **kwargs):
            response = response_for(request, status=200 if request.method=='GET' else 500)
            if request.method=='POST':
                response._content = json.dumps({'error':'OutOfMemoryError',
                                                'private_details':'NOT_FOR_LOGS'}).encode()
            return response
        with patch.object(requests.Session, 'send', send):
            remote = RemotePerception(18765)
            with self.assertRaisesRegex(PerceptionError, r'^Local perception HTTP 500 \(OutOfMemoryError\)$'):
                remote.observe(np.zeros((12,2,2,3),np.uint8),np.ones((12,2,2),np.float32))
            remote.session.close()


if __name__ == '__main__':
    unittest.main()
