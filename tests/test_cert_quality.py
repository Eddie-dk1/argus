from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cert_quality_ledger import StudyLedger,exclusive_json
from cert_quality_plan import CATEGORIES,inner_roles,job_matrix,select_variant
from cert_quality_worker import preprocessing_recipe,verify_reuse
from experiment import candidate,verify
from experiment_tracking import file_sha256
from frozen_diagnostics import descriptive_metrics
from run_cert_quality_study import dispatch,new_study,execute_cycle
from utils import load_json
from test_cert_context import fixture


PROJECT=Path(__file__).resolve().parents[1]


class QualityProtocolTests(unittest.TestCase):
    def test_matrix_locks_both_cycles_and_preserves_117_new_fit_ceiling(self):
        protocol=load_json(PROJECT/'configs/cert_s4_quality_v1.json');jobs=job_matrix(protocol)
        self.assertEqual(len(jobs),120);self.assertEqual(sum(j.get('expected_reuse',False) for j in jobs),3)
        self.assertEqual(len({j['job_id'] for j in jobs}),120)
        self.assertEqual(sum(j['cycle']=='A' for j in jobs),69)
        self.assertEqual(sum(j['cycle']=='B' and not j.get('expected_reuse',False) for j in jobs),48)

    def test_inner_roles_exclude_outer_groups_and_keep_endpoint_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,raw,_,prep,_=fixture(Path(tmp));outer=load_json(prep/'development.json')
            primary=raw.assign(split='train');actual=inner_roles(primary,outer,seed=343)
            again=inner_roles(primary,outer,seed=343);self.assertEqual(actual,again)
            forbidden={a for a,r in outer['account_roles'].items() if r=='assessment'}
            for r in actual['rotations']:
                self.assertTrue(forbidden.isdisjoint(r['account_roles']))
                self.assertEqual(sum(s['days'] for s in r['support'].values()),actual['pool']['days'])
                self.assertTrue(all(0<s['positive_endpoints']<s['endpoints'] for s in r['support'].values()))

    def test_six_part_ranking_is_inner_only_and_preserves_incomplete_variants(self):
        y=np.r_[np.ones(10,int),np.zeros(1000,int)]
        def metric(tp,fp):
            p=np.r_[np.ones(tp,int),np.zeros(10-tp,int),np.ones(fp,int),np.zeros(1000-fp,int)]
            return descriptive_metrics(y,p,np.linspace(1,0,len(y)))[0]
        reports=[]
        for variant,tp,fp in [('H0',6,2),('H1',5,1),('H2',9,2)]:
            reports += [dict(variant=variant,rotation=i,status='complete',evidence_scope='inner_selection',metrics=metric(tp,fp)) for i in (1,2,3)]
        choice=select_variant(reports,['H0','H1','H2']);self.assertEqual(choice['selected_variant'],'H1')
        reports[3]['status']='failed';choice=select_variant(reports,['H0','H1','H2'])
        self.assertEqual(choice['selected_variant'],'H2');self.assertFalse(choice['candidates'][1]['rankable'])
        for r in reports:r['evidence_scope']='outer_assessment'
        self.assertIsNone(select_variant(reports,['H0','H1','H2'])['selected_variant'])

    def test_failures_interruptions_and_duplicate_attempts_consume_durable_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger=StudyLedger(Path(tmp),limits={'H_inner':2},maximum=2)
            job=dict(job_id='one',category='H_inner',cycle='A')
            with self.assertRaises(ValueError):ledger.reserve(job)
            with ledger.session('A'):
                one=ledger.reserve(job);ledger.complete(one,dict(status='failed',reason='fixture'))
                with self.assertRaisesRegex(ValueError,'retries'):ledger.reserve(job)
                ledger.reserve({**job,'job_id':'two'})
                with self.assertRaisesRegex(ValueError,'budget'):ledger.reserve({**job,'job_id':'three'})
            reloaded=StudyLedger(Path(tmp),limits={'H_inner':2},maximum=2)
            self.assertEqual(reloaded.status()['research_fit_attempts'],2)
            self.assertEqual(reloaded.status()['failed_or_interrupted'],2)
            with self.assertRaises(FileExistsError):exclusive_json(one/'end.json',dict(status='complete'))
            with reloaded.session('A'):
                with self.assertRaises(ValueError):reloaded.reserve({**job,'job_id':'three'})

    def test_compute_deadline_and_reused_jobs_do_not_create_fit_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger=StudyLedger(Path(tmp),limits={'H_final':1},maximum=1,cycle_seconds={'A':1,'B':2},total_seconds=3)
            with patch('cert_quality_ledger.time.monotonic',return_value=100.):
                with ledger.session('A'):
                    path=ledger.reserve(dict(job_id='reuse',category='H_final',cycle='A'),reused=True)
                    ledger.complete(path,dict(status='complete'))
                    with patch('cert_quality_ledger.time.monotonic',return_value=102.):
                        self.assertEqual(ledger.remaining('A'),0)
                        with self.assertRaises(ValueError):ledger.reserve(dict(job_id='new',category='H_final',cycle='A'))
            self.assertEqual(ledger.status()['research_fit_attempts'],0)

    def test_protocol_registry_prevents_budget_reset_in_a_second_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=root/'sealed_plan';plan.mkdir()
            (plan/'summary.json').write_text(json.dumps(dict(quality_protocol_sha256='fixed_protocol')))
            from experiment import finish
            finish(plan)
            with patch('run_cert_quality_study.validate_plan'),patch('run_cert_quality_study.REGISTRY_ROOT',root/'registry'):
                study=new_study(plan,root)
                self.assertTrue((study/'ledger/jobs').is_dir())
                with self.assertRaisesRegex(ValueError,'resetting budgets'):new_study(plan,root)

    def test_cache_identity_covers_roles_inputs_policy_and_source_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,raw,_,prep,config=fixture(Path(tmp));digest=file_sha256(source/'complete.json')
            key=preprocessing_recipe(raw,config,digest,base=prep)
            other=deepcopy(config);other['seed']=7
            self.assertEqual(key,preprocessing_recipe(raw,other,digest,base=prep))
            changed=raw.copy();changed.loc[changed.index[0],'file_events']+=1
            self.assertNotEqual(key,preprocessing_recipe(changed,config,digest,base=prep))
            changed=raw.copy();changed['split']=changed.split.replace({'validation':'assessment','assessment':'validation'})
            self.assertNotEqual(key,preprocessing_recipe(changed,config,digest,base=prep))
            other=deepcopy(config);other['features']['context_variant']='different'
            self.assertNotEqual(key,preprocessing_recipe(raw,other,digest,base=prep))
            trained=candidate(prep,Path(tmp),'random_forest')
            verify_reuse(trained,prep,config,'random_forest')
            other=deepcopy(config);other['seed']=7
            with self.assertRaisesRegex(ValueError,'exact config'):verify_reuse(trained,prep,other,'random_forest')

    def test_serial_worker_prepares_context_fits_calibrates_and_reuses_only_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();processed=data/'processed';processed.mkdir();work=root/'work';work.mkdir()
            source,raw,_,prep,config=fixture(processed)
            plan=work/'plan';(plan/'folds').mkdir(parents=True)
            shutil.copy2(prep/'development.json',plan/'folds/fold_1.json')
            shutil.copytree(PROJECT/'src',plan/'src',ignore=shutil.ignore_patterns('__pycache__','build_practice_*','build_stage*'))
            study=work/'study';(study/'cache').mkdir(parents=True)
            bindings=dict(runs=[dict(series='operating_points',method='hist_gradient_boosting',policy='file_usb_rolling_v4',fold=1,seed=42,
                preparation=str(prep))],preparations={str(prep):dict(manifest_sha256=file_sha256(prep/'complete.json'))})
            protocol=dict(population=dict(days=len(raw)),sources=dict(daily=dict(id=source.name,manifest_sha256=file_sha256(source/'complete.json'))))
            identity=dict(job_id='H_fixture',category='H_final',family='H',fold=1,stage='final',seed=42,rotation=None,cycle='A')
            def tiny(*args):
                c=deepcopy(config);c['features']['context_variant']='cert_s4_file_usb_rolling_context_v1'
                return c,'hist_gradient_boosting'
            ledger=StudyLedger(study,limits={'H_final':2},maximum=2)
            before={str(p):file_sha256(p) for p in processed.rglob('*') if p.is_file()}
            with ledger.session('A'),patch('run_cert_quality_study.model_config',side_effect=tiny):
                first=dispatch(identity,'H4',plan,study,ledger,protocol,processed,bindings)
                self.assertEqual(first['status'],'complete',first)
                second=dispatch({**identity,'job_id':'H_fixture2'},'H5',plan,study,ledger,protocol,processed,bindings)
                self.assertEqual(second['status'],'complete',second)
                self.assertFalse(first['model_reused']);self.assertTrue(second['preparation_reused'])
                self.assertEqual(first['preparation_manifest_sha256'],second['preparation_manifest_sha256'])
                self.assertEqual(len(load_json(Path(first['preparation'])/'feature_state.json')['columns']),79)
                verify(Path(first['frozen']));verify(Path(first['assessment']))
                self.assertEqual(dispatch(identity,'H4',plan,study,ledger,protocol,processed,bindings)['candidate'],first['candidate'])
            self.assertEqual(ledger.status()['research_fit_attempts'],2)
            self.assertEqual(before,{str(p):file_sha256(p) for p in processed.rglob('*') if p.is_file()})

    def test_worker_timeout_is_retained_without_retry_or_free_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study=root/'study';study.mkdir();plan=root/'plan';plan.mkdir()
            ledger=StudyLedger(study,limits={'H_inner':1},maximum=1)
            identity=dict(job_id='timeout',category='H_inner',cycle='A',family='H',stage='inner')
            with ledger.session('A'),patch('run_cert_quality_study.worker_request',return_value=dict(identity=identity)),patch('run_cert_quality_study.subprocess.run',side_effect=subprocess.TimeoutExpired(['fixture'],.01)):
                result=dispatch(identity,'H0',plan,study,ledger,{},root,{})
                self.assertEqual(result['status'],'interrupted')
                self.assertEqual(dispatch(identity,'H0',plan,study,ledger,{},root,{})['status'],'interrupted')
            self.assertEqual(ledger.status()['research_fit_attempts'],1)

    def test_parent_freezes_each_fold_choice_before_outer_and_keeps_failed_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study=root/'study';plan=study/'plan';plan.mkdir(parents=True)
            for name in ('selections','cycles'):(study/name).mkdir()
            jobs=[]
            for fold in (1,2,3):
                for variant in ('H0','H1'):
                    for rotation in (1,2,3):jobs.append(dict(family='H',fold=fold,stage='inner',variant=variant,rotation=rotation,cycle='A'))
                jobs.append(dict(family='H',fold=fold,stage='final',variant='selected_by_inner',rotation=None,cycle='A'))
            (plan/'jobs.json').write_text(json.dumps(jobs))
            protocol=dict(cycle_a_hgb=dict(variant_order=['H0','H1']))
            y=np.r_[np.ones(10,int),np.zeros(1000,int)]
            def dispatch_fixture(job,variant,*args):
                if job['stage']=='final':
                    saved=load_json(study/f"selections/H_fold_{job['fold']}/selection.json")
                    self.assertEqual(saved['selected_variant'],variant)
                    return dict(status='complete',evidence_scope='outer_assessment',metrics=dict(recall=0.))
                if job['fold']==2 and variant=='H1' and job['rotation']==2:
                    return dict(status='failed',reason='fabricated failed rotation')
                tp,fp=(6,1) if variant=='H1' else (8,2)
                predictions=np.r_[np.ones(tp,int),np.zeros(10-tp,int),np.ones(fp,int),np.zeros(1000-fp,int)]
                return dict(status='complete',evidence_scope='inner_selection',metrics=descriptive_metrics(y,predictions,np.linspace(1,0,len(y)))[0])
            with patch('run_cert_quality_study.validate_plan',return_value=(protocol,root/'data/processed',{})),patch('run_cert_quality_study.dispatch',side_effect=dispatch_fixture):
                result=execute_cycle(study,'A')
                self.assertEqual(load_json(result/'summary.json')['status'],'incomplete')
                self.assertEqual([load_json(study/f'selections/H_fold_{fold}/selection.json')['selected_variant'] for fold in (1,2,3)],['H1','H0','H1'])
                digest=file_sha256(study/'selections/H_fold_1/complete.json')
                with self.assertRaisesRegex(ValueError,'finalized'):execute_cycle(study,'A')
                self.assertEqual(file_sha256(study/'selections/H_fold_1/complete.json'),digest)

    def test_worker_cannot_read_assessment_while_fit_is_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);processed=root/'data/processed';processed.mkdir(parents=True);out=root/'output';out.mkdir()
            source,raw,_,prep,config=fixture(processed);cache=out/'cache';cache.mkdir()
            request=dict(identity=dict(job_id='closed'),processed=str(processed),output=str(out),cache=str(cache),
                daily=dict(id=source.name,manifest_sha256=file_sha256(source/'complete.json')),
                account_roles=load_json(prep/'development.json')['account_roles'],expected_days=len(raw),config=config,
                model='hist_gradient_boosting',base_preparation=str(prep),base_manifest_sha256=file_sha256(prep/'complete.json'),reuse=None)
            request_path=out/'request.json';request_path.write_text(json.dumps(request))
            script=("import sys; from pathlib import Path; from unittest.mock import patch; from utils import load_json; "
                    "from cert_quality_worker import execute; job=load_json(Path(sys.argv[1])); "
                    "p=patch('cert_quality_worker.candidate',side_effect=lambda *a,**k: Path(job['base_preparation'],'assessment.csv').read_text()); "
                    "p.start(); execute(job)")
            import os
            result=subprocess.run([sys.executable,'-c',script,str(request_path)],env=dict(os.environ,PYTHONPATH=str(PROJECT/'src')),capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('pre-freeze assessment access',result.stderr)
            self.assertFalse(list(out.glob('candidate_*')))


if __name__=='__main__':unittest.main()
