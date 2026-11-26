import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import run_cert_if_personal as study


class PersonalIsolationForestTests(unittest.TestCase):
    def test_fit_excludes_anomalies_and_preserves_order(self):
        model = Mock()
        x = np.arange(20).reshape(5, 4)
        study.background_fit(model, x, np.array([1, 0, 1, 0, 0]))
        np.testing.assert_array_equal(model.fit.call_args.args[0], x[[1, 3, 4]])
        self.assertEqual(len(model.fit.call_args.args), 1)

    def test_fp1_reject_all_and_missing_class(self):
        spec = study.calibration(np.ones(8), np.tile([0, 1], 4))
        self.assertFalse(spec['eligible_on_calibration'])
        self.assertGreater(spec['threshold'], 1)
        self.assertIsNone(spec['calibration_metrics']['precision'])
        with self.assertRaises(ValueError):
            study.calibration(np.ones(8), np.zeros(8))

    def test_real_scoring_and_reuse_on_fabricated_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'jobs').mkdir()
            key = 'example'
            (root/key).mkdir()
            record = dict(roles={}, files={})
            rng = np.random.default_rng(123)
            y = np.tile([0, 0, 0, 1], 10)
            for role in ('train', 'validation', 'assessment'):
                x = rng.normal(size=(40, 75))
                ids = np.array([f'{role}.{i}' for i in range(40)])
                name = role+'_personal.npy'
                np.save(root/key/name, rng.normal(size=(40,27)))
                record['files'][name] = study.file_sha256(root/key/name)
                path = root/(role+'_inputs.npz')
                np.savez(path, X=x, y=y, item_ids=ids)
                record['roles'][role] = dict(input_sha256=study.file_sha256(path))
                if role == 'train':
                    model = IsolationForest(n_estimators=8, random_state=42).fit(x[y==0])
                    joblib.dump(model, root/'model.joblib')
                if role == 'validation':
                    frame = pd.DataFrame(dict(item_id=ids, y_true=y, score=-model.score_samples(x)))
                    frame.to_csv(root/'predictions_validation.csv', index=False)
                    with self.assertRaises(ValueError):
                        study.saved_scores(root/'predictions_validation.csv', ids[::-1], y)
            entry = dict(rotation=0, train=str(root), assessment=str(root), reuse=dict(path='.',
                         files={n:study.file_sha256(root/n) for n in ['model.joblib','predictions_validation.csv']}))
            for variant in 'AB':
                digest = study.prepare(root, root, root, record, entry, key, variant)
                study.assess(root, root, record, entry, key, variant, digest)
                folder = root/'jobs'/(key+'_'+variant)
                self.assertEqual((folder/'model.joblib').exists(), variant == 'B')
                with np.load(folder/'decisions.npz') as decisions:
                    np.testing.assert_array_equal(decisions['item_ids'], ids)
                    if variant == 'A':
                        np.testing.assert_array_equal(decisions['scores'], -model.score_samples(x))
                with self.assertRaises(ValueError):
                    study.assess(root, root, record, entry, key, variant, 'changed')

    def test_cli_runner_with_fabricated_inputs(self):
        for informative in (False, True):
            with self.subTest(informative=informative), tempfile.TemporaryDirectory() as tempdir:
                project = Path(tempdir)
                root = project/'results/experiments/fixture'
                root.mkdir(parents=True)
                y = np.tile([0, 0, 0, 1], 30)
                base = np.zeros((len(y), 75))
                rng = np.random.default_rng(42)
                record = dict(roles={}, files={})
                keys = {f'fold{i}_rotation{j}': dict(fold=i, rotation=j, train=tempdir,
                                                     assessment=tempdir)
                        for i in range(1,4) for j in range(4)}
                model = IsolationForest(n_estimators=8, n_jobs=1, random_state=42).fit(base[y==0])
                joblib.dump(model, project/'model.joblib')
                for role in ('train','validation','assessment'):
                    ids = np.array([f'{role}.{i}' for i in range(len(y))])
                    path = project/(role+'_inputs.npz')
                    np.savez(path, X=base, y=y, item_ids=ids)
                    record['roles'][role] = dict(input_sha256=study.file_sha256(path))
                    # In the informative fixture only, positives lie outside the background range.
                    personal = np.zeros((len(y),27))
                    if informative:
                        if role == 'train':
                            personal[:] = rng.uniform(-1,1,(len(y),1))
                        personal[y==1] = 10
                    name = role+'_personal.npy'
                    for key in keys:
                        (project/key).mkdir(exist_ok=True)
                        np.save(project/key/name, personal)
                    record['files'][name] = study.file_sha256(project/key/name)
                    if role == 'validation':
                        pd.DataFrame(dict(item_id=ids, y_true=y, score=-model.score_samples(base))).to_csv(
                            project/'predictions_validation.csv', index=False)
                for entry in keys.values():
                    if not entry['rotation']:
                        entry['reuse'] = dict(path='.', files={n:study.file_sha256(project/n)
                            for n in ('model.joblib','predictions_validation.csv')})
                study.write(root/'plan.json', dict(controls=keys))
                study.write(root/'ledger.json', dict(status='pending',attempts=0,calibration_reservations=0,
                            jobs={k+'_'+v:'pending' for k in keys for v in 'AB'}))
                lock = project/'lock.json'
                study.write(lock, dict(study='fixture', sources={}, plan_sha256=study.file_sha256(root/'plan.json'),
                            initial_ledger_sha256=study.file_sha256(root/'ledger.json')))
                def small_forest(**params):
                    return IsolationForest(**(params | {'n_estimators':8}))
                with (patch.object(study,'SEAL',lock), patch.object(study,'PROJECT',project),
                      patch.object(study,'inventory',return_value=(project,dict.fromkeys(keys,record),keys)),
                      patch.object(study,'IsolationForest',side_effect=small_forest),
                      patch.object(study,'disk_usage',return_value=Mock(free=100*1024**3))):
                    study.run(project)
                    with self.assertRaises(ValueError):
                        study.run(project)
                ledger = study.read(root/'ledger.json')
                self.assertEqual(ledger['status'], 'complete' if informative else 'stopped_at_gate')
                self.assertEqual(ledger['attempts'], 21 if informative else 18)

    def test_gate_barrier_failure_and_repeat(self):
        for mode in ('pass', 'stop', 'error'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                controls = {f'{i}_{j}':dict(fold=i, rotation=j) for i in range(1,4) for j in range(4)}
                ledger = dict(jobs={k+'_'+v:'pending' for k in controls for v in 'AB'},
                              attempts=0, calibration_reservations=0)
                def freeze(k, v):
                    (root/'jobs'/(k+'_'+v)).mkdir()
                    if mode == 'error':
                        raise ValueError('interrupted fit')
                    return k+'_'+v
                def evaluate(k, v, digest):
                    self.assertEqual(digest, k+'_'+v)
                    if controls[k]['rotation'] == 0:
                        self.assertEqual(len(study.read(root/'outer_barrier.json')), 6)
                    return (.8 if mode == 'pass' and v == 'B' else .1, 0, .8)
                if mode == 'error':
                    with self.assertRaises(ValueError):
                        study.dispatch(root, controls, ledger, freeze, evaluate)
                else:
                    study.dispatch(root, controls, ledger, freeze, evaluate)
                result = study.read(root/'ledger.json')
                self.assertEqual(result['attempts'], {'pass':21,'stop':18,'error':1}[mode])
                self.assertEqual(result['calibration_reservations'], {'pass':24,'stop':18,'error':1}[mode])
                self.assertEqual(result['status'], {'pass':'complete','stop':'stopped_at_gate','error':'incomplete'}[mode])
                with self.assertRaises(FileExistsError):
                    study.dispatch(root, controls, ledger, freeze, evaluate)
