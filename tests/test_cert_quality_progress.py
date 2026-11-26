"""The progress view must distinguish live, failed and reused attempts."""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen
from http.server import ThreadingHTTPServer


spec=importlib.util.spec_from_file_location('quality_progress',Path(__file__).resolve().parents[1]/'tools/cert_quality_progress.py')
progress=importlib.util.module_from_spec(spec);spec.loader.exec_module(progress)


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.study=Path(self.temp.name)
        for name in ('plan','ledger/jobs','ledger/sessions'):(self.study/name).mkdir(parents=True)
        self.jobs=[dict(job_id='rf_inner',cycle='B',family='R',stage='inner',fold=1,rotation=1,seed=42,variant='R0'),
                   dict(job_id='rf_final',cycle='B',family='R',stage='final',fold=1,rotation=None,seed=7,variant='R1'),
                   dict(job_id='lstm_reuse',cycle='B',family='L',stage='final',fold=1,rotation=None,seed=42,variant='L0',expected_reuse=True)]
        self.save('plan/jobs.json',self.jobs)
        self.save('plan/quality_protocol.json',dict(budget=dict(cycle_b_maximum_compute_seconds=28800)))

    def save(self,name,data):
        path=self.study/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))

    def begin(self,index,reused=False):
        path=f'ledger/jobs/{index}';self.save(path+'/begin.json',dict(job=self.jobs[index],reused=reused,started_unix=100))
        return path

    def test_live_attempt_is_not_counted_as_failure_and_roles_stay_separate(self):
        self.begin(0);self.save('ledger/sessions/s/begin.json',dict(cycle='B',started_unix=90))
        with patch.object(progress,'executor_alive',return_value=True):s=progress.snapshot(self.study,now=120)
        self.assertEqual((s['finished'],s['failed'],s['fit_attempts']),(0,0,1))
        self.assertEqual(s['active'][0]['phase'],'Подготовка и проверка данных')
        self.assertEqual([g['total'] for g in s['groups']],[1,1,1])
        self.assertEqual(s['elapsed_seconds'],30)
        self.assertNotIn(str(self.study),json.dumps(s))

    def test_failure_reuse_and_closed_session_accounting(self):
        p=self.begin(0);self.save(p+'/end.json',dict(status='failed',ended_unix=105,reason='fabricated failure'))
        p=self.begin(2,reused=True);self.save(p+'/end.json',dict(status='complete',ended_unix=107,metrics=dict(recall=.25,fp_per_1000_background=2)))
        self.save('ledger/sessions/s/begin.json',dict(cycle='B',started_unix=90))
        self.save('ledger/sessions/s/end.json',dict(elapsed_seconds=17))
        self.save('cycles/B/summary.json',dict(status='incomplete'))
        s=progress.snapshot(self.study,now=999)
        self.assertEqual((s['finished'],s['complete'],s['failed'],s['fit_attempts'],s['reused_completed']),(2,1,1,1,1))
        self.assertEqual(s['elapsed_seconds'],17)
        self.assertEqual(s['status'],'incomplete')

    def test_missing_end_is_explicitly_unfinished_without_executor_evidence(self):
        self.begin(0)
        self.assertEqual(progress.snapshot(self.study,now=120)['active'][0]['status'],'unfinished')
        with patch.object(progress,'executor_alive',return_value=False):s=progress.snapshot(self.study,now=120)
        self.assertEqual((s['failed'],s['finished']),(1,1))
        self.assertEqual(s['active'],[])

    def test_cycle_a_uses_hgb_lanes_and_its_own_budget(self):
        jobs=[dict(self.jobs[0],family='H',cycle='A',variant='H0')]
        self.save('plan/jobs.json',jobs)
        self.save('plan/quality_protocol.json',dict(cycle_a_hgb=dict(maximum_compute_seconds=14400)))
        s=progress.snapshot(self.study,cycle='A',now=120)
        self.assertEqual((s['expected'],s['maximum_new_fits'],s['maximum_seconds']),(1,69,14400))
        self.assertEqual(s['groups'][0]['name'],'Внутренние проверки HGB')

    def test_http_exposes_only_page_and_summary_and_never_changes_study(self):
        before={str(p.relative_to(self.study)):p.read_bytes() for p in self.study.rglob('*') if p.is_file()}
        server=ThreadingHTTPServer(('127.0.0.1',0),progress.make_handler(self.study,'B',None))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            root=f'http://127.0.0.1:{server.server_port}'
            with urlopen(root+'/state') as response:
                self.assertEqual(json.load(response)['expected'],3)
                self.assertEqual(response.headers['Cache-Control'],'no-store')
            with urlopen(root+'/') as response:self.assertIn('Как проходит обучение',response.read().decode())
            with self.assertRaises(HTTPError) as error:urlopen(root+'/plan/jobs.json')
            self.assertEqual(error.exception.code,404)
            error.exception.close()
        finally:
            server.shutdown();server.server_close();thread.join()
        after={str(p.relative_to(self.study)):p.read_bytes() for p in self.study.rglob('*') if p.is_file()}
        self.assertEqual(before,after)


if __name__=='__main__':unittest.main()
