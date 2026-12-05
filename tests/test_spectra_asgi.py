import asyncio
import hashlib
import importlib.util
import json
import tempfile
import unittest
from inspect import signature
from pathlib import Path
from unittest.mock import patch


HOST = b'127.0.0.1:8765'


async def get(app, path, *, query=b'', headers=()):
    scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1',
                 method='GET', scheme='http', path=path, root_path='', query_string=query,
                 headers=list(headers), client=('127.0.0.1', 40000), server=('127.0.0.1', 8765))
    messages = []
    sent_request = False

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {'type': 'http.request', 'body': b'', 'more_body': False}
        await asyncio.Future()

    async def send(message):
        messages.append(message)

    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    start, *chunks = messages
    return start['status'], dict(start['headers']), b''.join(chunk.get('body', b'') for chunk in chunks)


@unittest.skipUnless(importlib.util.find_spec('fastapi'), 'Spectra dependencies are optional')
class SpectraASGITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import serve_spectra

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        project = Path(temp.name)
        dist = project / 'frontend/spectra/dist'
        (dist / 'assets').mkdir(parents=True)
        (dist / 'index.html').write_text('<html><title>Spectra test</title></html>')
        self.root = project / 'runs'
        self.run = self.root / 'calibration'
        self.run.mkdir(parents=True)
        self.create_app = serve_spectra.create_app
        project_patch = patch.object(serve_spectra, 'PROJECT', project)
        project_patch.start()
        self.addCleanup(project_patch.stop)

    def seal_calibration(self, status='complete'):
        import numpy as np

        metrics = dict(confusion_matrix=[[0, 1], [1, 0]],
                       support=dict(normal=1, anomaly=1, total=2),
                       precision=0, recall=0, f1_score=0, pr_auc=.5)
        records = {
            'status.json': {'status': status},
            'contract.json': {'scenario': 'cert_r4_2', 'preparation_id': 'synthetic'},
            'lineage.json': {'model': 'hist_gradient_boosting', 'calibration_only': True, 'no_refit': True},
            'operating_points.json': {'b': {'threshold': .5, 'calibration_metrics': metrics}},
        }
        for name, value in records.items():
            (self.run / name).write_text(json.dumps(value))
        np.savez(self.run / 'predictions_calibration.npz', item_ids=['sample-fp', 'sample-fn'],
                 y=[0, 1], scores=[.5, .25], b=[1, 0])
        files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in self.run.iterdir() if path.name != 'complete.json'}
        (self.run / 'complete.json').write_text(json.dumps({'files': files}))

    async def open_session(self, app):
        status, headers, body = await get(app, '/', headers=[(b'host', HOST)])
        self.assertEqual(status, 200)
        self.assertIn(b'Spectra test', body)
        self.assertEqual(headers[b'cache-control'], b'no-store')
        self.assertIn(b"frame-ancestors 'none'", headers[b'content-security-policy'])
        cookie = headers[b'set-cookie']
        self.assertIn(b'httponly', cookie.lower())
        self.assertIn(b'samesite=strict', cookie.lower())
        return cookie.split(b';')[0]

    async def test_real_asgi_session_and_calibration_errors(self):
        self.seal_calibration()
        app = self.create_app(self.root, [self.run], 8765)
        host = [(b'host', HOST)]
        cookie = [(b'cookie', await self.open_session(app))]
        for headers in (host, [(b'host', b'other.invalid')] + cookie,
                        host + cookie + [(b'origin', b'http://other.invalid')],
                        host + cookie + [(b'sec-fetch-site', b'cross-site')]):
            with self.subTest(headers=[name for name, _ in headers]):
                self.assertEqual((await get(app, '/api/v1/runs', headers=headers))[0], 403)
        authorized = host + cookie
        status, _, body = await get(app, '/api/v1/runs', headers=authorized)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), [{'id': 0, 'name': self.run.name}])
        run_path = '/api/v1/runs/0'
        status, _, body = await get(app, run_path, headers=authorized)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['role'], 'calibration')
        errors = run_path + '/errors'
        for kind in ('fp', 'fn'):
            status, _, body = await get(app, errors, query=f'profile=b&kind={kind}'.encode(),
                                        headers=authorized)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)['total'], 1)
            self.assertEqual(json.loads(body)['items'][0]['itemId'], f'sample-{kind}')
        query = b'profile=b&kind=fp'
        (self.run / 'predictions_calibration.npz').unlink()
        self.assertEqual((await get(app, errors, query=query, headers=authorized))[0], 404)
        (self.run / 'complete.json').unlink()
        self.assertEqual((await get(app, run_path, headers=authorized))[0], 404)
        self.seal_calibration(status='running')
        self.assertEqual((await get(app, run_path, headers=authorized))[0], 422)
        self.assertEqual((await get(app, errors, query=query, headers=authorized))[0], 422)

    async def test_asgi_with_constructor_without_telemetry_option(self):
        import serve_spectra

        fastapi = serve_spectra.FastAPI

        def legacy_constructor(*, docs_url, redoc_url, openapi_url):
            options = {}
            if 'telemetry' in signature(fastapi).parameters:
                # Emulate an older server without native instrumentation.
                options['telemetry'] = dict(logs=False, metrics=False, tracing=False, auto_configure=False)
            return fastapi(docs_url=docs_url, redoc_url=redoc_url, openapi_url=openapi_url, **options)

        with patch.object(serve_spectra, 'FastAPI', legacy_constructor):
            app = self.create_app(self.root, [self.run], 8765)
        await self.open_session(app)
