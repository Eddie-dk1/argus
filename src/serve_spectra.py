"""Loopback-only Spectra Lab viewer. Only CLI-registered runs are addressable."""
from inspect import signature
from pathlib import Path
import secrets
from typing import Literal
from zipfile import BadZipFile

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from spectra_errors import error_page
from spectra_overview import PROJECT, catalog, overview


def create_app(root: Path, runs: list[Path], port: int):
    entries = catalog(root, runs)
    assets = PROJECT/'frontend/spectra/dist'
    if not (assets/'index.html').is_file():
        raise ValueError('Build frontend/spectra first (npm ci && npm run build)')
    options = {}
    if 'telemetry' in signature(FastAPI).parameters:
        # Keep the local viewer out of FastAPI's native telemetry and exporter setup.
        options['telemetry'] = dict(logs=False, metrics=False, tracing=False, auto_configure=False)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, **options)
    token = secrets.token_urlsafe(32)
    host = f'127.0.0.1:{port}'

    @app.middleware('http')
    async def local_session(request: Request, call_next):
        if (request.headers.get('host') != host
                or request.headers.get('origin') not in (None, 'http://'+host)
                or (request.url.path != '/' and request.headers.get('sec-fetch-site') == 'cross-site')
                or (request.url.path.startswith('/api/') and request.cookies.get('spectra_session') != token)):
            return JSONResponse({'detail': 'Forbidden'}, status_code=403)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        return response

    @app.get('/')
    def index():
        response = HTMLResponse((assets/'index.html').read_text())
        response.set_cookie('spectra_session', token, httponly=True, samesite='strict')
        return response

    @app.get('/api/v1/runs')
    def list_runs():
        return [dict(id=i, name=name) for i,(name,_,_) in enumerate(entries)]

    @app.get('/api/v1/runs/{index}')
    def get_run(index: int):
        if not 0 <= index < len(entries):
            raise HTTPException(404, 'Запуск не найден.')
        try:
            return JSONResponse(overview(root, entries[index]))
        except FileNotFoundError:
            raise HTTPException(404, 'Артефакт недоступен. Проверьте каталог или подключение диска.')
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise HTTPException(422, 'Не удалось проверить сохранённые метаданные запуска.')

    @app.get('/api/v1/runs/{index}/errors')
    def get_errors(index: int, profile: str, kind: Literal['fp', 'fn', 'tp'],
                   offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)):
        if not 0 <= index < len(entries):
            raise HTTPException(404, 'Запуск не найден.')
        try:
            return error_page(root, entries[index], profile, kind, offset, limit)
        except FileNotFoundError:
            raise HTTPException(404, 'Файл прогнозов или метаданных недоступен.')
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, BadZipFile):
            raise HTTPException(422, 'Не удалось сверить прогнозы с выбранным профилем.')

    app.mount('/assets', StaticFiles(directory=assets/'assets'))
    return app


def serve(root, runs, port):
    import uvicorn
    uvicorn.run(create_app(root, runs, port), host='127.0.0.1', port=port)
