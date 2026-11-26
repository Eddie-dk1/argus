"""Exclusive durable attempt/session records; failed jobs never get free retries."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import time
import uuid

from cert_quality_plan import CATEGORIES
from experiment_tracking import payload_sha256
from utils import load_json


def exclusive_json(path, value):
    """Create immutable data atomically; an existing decision is never replaced."""
    import os
    path = Path(path)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with temporary.open('x') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class StudyLedger:
    def __init__(self, study, *, limits=None, maximum=117, cycle_seconds=None, total_seconds=43200):
        self.root = Path(study)/'ledger'
        for name in ('jobs','sessions'):
            (self.root/name).mkdir(parents=True, exist_ok=True)
        self.limits = CATEGORIES if limits is None else limits
        self.maximum = maximum
        self.cycle_seconds = cycle_seconds or {'A':14400, 'B':28800}
        self.total_seconds = total_seconds
        self.active_cycle = None
        self.active_session = None
        self.started_monotonic = None

    def jobs(self):
        result = []
        for path in sorted((self.root/'jobs').glob('*')):
            if not path.is_dir():
                continue
            begin = load_json(path/'begin.json')
            end = load_json(path/'end.json') if (path/'end.json').exists() else dict(status='interrupted', reason='unfinished durable attempt')
            result.append(dict(**begin, result=end, path=str(path)))
        return result

    def elapsed(self, cycle=None):
        total = 0.
        for path in (self.root/'sessions').glob('*'):
            begin = load_json(path/'begin.json')
            if cycle is not None and begin['cycle']!=cycle:
                continue
            if (path/'end.json').exists():
                end = load_json(path/'end.json')
                total += end.get('elapsed_seconds',max(0.,end['ended_unix']-begin['started_unix']))
            elif path == self.active_session:
                total += max(0.,time.monotonic()-self.started_monotonic)
            else:
                total += max(0.,time.time()-begin['started_unix'])
        return total

    def remaining(self, cycle):
        return max(0., min(self.total_seconds-self.elapsed(), self.cycle_seconds[cycle]-self.elapsed(cycle)))

    @contextmanager
    def session(self, cycle):
        with (self.root/'execution.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError('Study already has an active serial executor') from error
            # A killed process leaves no free slot. Charge unfinished sessions
            # conservatively through recovery, including the unknown interval.
            for old in (self.root/'sessions').glob('*'):
                if not (old/'end.json').exists():
                    ended=time.time();begin=load_json(old/'begin.json')
                    exclusive_json(old/'end.json', dict(ended_unix=ended,elapsed_seconds=max(0.,ended-begin['started_unix']),status='interrupted'))
            if self.remaining(cycle)<=0:
                raise ValueError('Compute budget exhausted')
            path = self.root/'sessions'/uuid.uuid4().hex; path.mkdir()
            exclusive_json(path/'begin.json', dict(cycle=cycle, started_unix=time.time()))
            status = 'complete'
            try:
                self.active_cycle = cycle
                self.active_session = path
                self.started_monotonic = time.monotonic()
                yield self
            except BaseException:
                status = 'interrupted'
                raise
            finally:
                exclusive_json(path/'end.json', dict(ended_unix=time.time(),elapsed_seconds=max(0.,time.monotonic()-self.started_monotonic),status=status))
                self.active_cycle = None
                self.active_session = None
                self.started_monotonic = None

    def reserve(self, job, *, reused=False):
        if self.active_cycle != job['cycle']:
            raise ValueError('Reserve attempts only inside the exclusive cycle session')
        if job['category'] not in self.limits or self.remaining(job['cycle'])<=0:
            raise ValueError('Unknown category or exhausted compute budget')
        records = self.jobs()
        if any(r['job']['job_id']==job['job_id'] for r in records):
            raise ValueError('Declared attempt already exists; automatic retries forbidden')
        count = sum(not r['reused'] for r in records)
        category = sum(not r['reused'] and r['job']['category']==job['category'] for r in records)
        cycle = sum(not r['reused'] and r['job']['cycle']==job['cycle'] for r in records)
        cap = 69 if job['cycle']=='A' else 48
        if not reused and (count>=self.maximum or category>=self.limits[job['category']] or cycle>=cap):
            raise ValueError('Fit attempt budget exhausted; failed/interrupted attempts count')
        path = self.root/'jobs'/payload_sha256(job['job_id']); path.mkdir()
        exclusive_json(path/'begin.json', dict(job=job, reused=reused, started_unix=time.time(), research_fit_slot=not reused))
        return path

    def complete(self, attempt, result):
        exclusive_json(Path(attempt)/'end.json', dict(**result, ended_unix=time.time()))

    def status(self):
        jobs = self.jobs()
        return dict(schema_version='argus.cert_quality_ledger.v1', jobs=len(jobs),
            research_fit_attempts=sum(not r['reused'] for r in jobs), reused_jobs=sum(r['reused'] for r in jobs),
            failed_or_interrupted=sum(r['result']['status']!='complete' for r in jobs),
            cumulative_compute_seconds=self.elapsed(), cycle_seconds={c:self.elapsed(c) for c in ('A','B')},
            automatic_retries=False, unassigned_attempts_authorized=False)
