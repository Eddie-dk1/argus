"""Read-only localhost progress view for an existing, bounded CERT study."""
from __future__ import annotations

import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


PAGE = Path(__file__).with_suffix('.html')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def executor_alive(path):
    data = read_json(path) if path else None
    if not data or data.get('status') != 'running':
        return False if data else None
    try:
        os.kill(int(data['pid']), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return None


def job_phase(path):
    if next(path.glob('cert_operating_assessment_*'), None):
        return 'Сохранение оценки'
    if next(path.glob('cert_operating_candidate_*'), None):
        return 'Калибровка и фиксация порогов'
    if next(path.glob('candidate_*'), None):
        return 'Обучение и калибровка'
    return 'Подготовка и проверка данных'


def snapshot(study, cycle='B', executor_state=None, now=None):
    """Only ledger/plan/result metadata; never import the research runtime."""
    now = time.time() if now is None else now
    study = Path(study)
    planned = [j for j in read_json(study/'plan/jobs.json') if j['cycle'] == cycle]
    protocol = read_json(study/'plan/quality_protocol.json')
    maximum_seconds = (protocol['cycle_a_hgb']['maximum_compute_seconds'] if cycle == 'A'
                       else protocol['budget']['cycle_b_maximum_compute_seconds'])
    maximum_fits = 69 if cycle == 'A' else 48
    alive = executor_alive(executor_state)
    records = {}
    for path in (study/'ledger/jobs').iterdir():
        if not path.is_dir():
            continue
        begin = read_json(path/'begin.json')
        if not begin or begin['job']['cycle'] != cycle:
            continue
        end = read_json(path/'end.json')
        status = end['status'] if end else ('running' if alive is True else 'interrupted' if alive is False else 'unfinished')
        metrics = (end or {}).get('metrics') or {}
        records[begin['job']['job_id']] = dict(**begin['job'], status=status,
            reused=begin['reused'], started=begin['started_unix'],
            seconds=max(0., ((end or {}).get('ended_unix', now)-begin['started_unix'])),
            phase=None if end else job_phase(path),
            metrics={k:metrics.get(k) for k in ('precision','recall','f1_score','fp_per_1000_background')},
            reason=(end or {}).get('reason'))
    rows = [records.get(j['job_id'], dict(**j, status='queued', reused=bool(j.get('expected_reuse')), seconds=0)) for j in planned]
    counts = Counter(r['status'] for r in rows)
    finished = sum(counts[s] for s in ('complete','failed','interrupted'))
    elapsed = 0.
    for path in (study/'ledger/sessions').iterdir():
        begin = read_json(path/'begin.json')
        if not begin or begin['cycle'] != cycle:
            continue
        end = read_json(path/'end.json')
        elapsed += end['elapsed_seconds'] if end else max(0., now-begin['started_unix'])
    finalized = read_json(study/f'cycles/{cycle}/summary.json')
    groups = []
    lanes = ([('Внутренние проверки HGB','H','inner'),('Итоговые HGB','H','final')] if cycle=='A' else
             [('Внутренние проверки RF','R','inner'),('Итоговые RF','R','final'),('Сравнение LSTM','L','final')])
    for name, family, stage in lanes:
        subset = [r for r in rows if r['family']==family and r['stage']==stage]
        if subset:
            groups.append(dict(name=name, total=len(subset), finished=sum(r['status'] in ('complete','failed','interrupted') for r in subset), jobs=subset))
    return dict(cycle=cycle, timestamp=now, status=finalized['status'] if finalized else 'running' if alive is True else 'stopped' if alive is False else 'waiting',
        expected=len(planned), finished=finished, complete=counts['complete'],
        failed=counts['failed']+counts['interrupted'], counts=dict(counts),
        fit_attempts=sum(not r['reused'] for r in records.values()),
        reused_completed=sum(r['reused'] and r['status']=='complete' for r in records.values()),
        maximum_new_fits=maximum_fits, elapsed_seconds=elapsed, maximum_seconds=maximum_seconds,
        active=[r for r in rows if r['status'] in ('running','unfinished')], groups=groups,
        recent=sorted([r for r in rows if r['status']=='complete'],key=lambda r:r['started'],reverse=True)[:6],
        independent_confirmation=False, selection_control=False)


def make_handler(study, cycle, executor_state):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            try:
                if route == '/':
                    payload, kind = PAGE.read_bytes(), 'text/html; charset=utf-8'
                elif route == '/state':
                    payload, kind = json.dumps(snapshot(study,cycle,executor_state),ensure_ascii=False,allow_nan=False).encode(), 'application/json; charset=utf-8'
                elif route == '/favicon.ico':
                    self.send_response(204);self.end_headers();return
                else:
                    self.send_error(404);return
                self.send_response(200)
                self.send_header('Content-Type',kind)
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(payload)))
                self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; frame-ancestors 'self'")
                self.end_headers();self.wfile.write(payload)
            except (OSError, ValueError, KeyError) as error:
                self.send_error(503, 'Progress metadata is temporarily unavailable')

        def log_message(self, *args):
            pass
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--cycle',choices=('A','B'),default='B')
    parser.add_argument('--executor-state',type=Path)
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--connection-file',type=Path)
    args=parser.parse_args()
    snapshot(args.study,args.cycle,args.executor_state)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(args.study,args.cycle,args.executor_state))
    url=f'http://127.0.0.1:{server.server_port}/'
    if args.connection_file:
        args.connection_file.write_text(json.dumps(dict(url=url,pid=os.getpid()))+'\n')
    print(url,flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
