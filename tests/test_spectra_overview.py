import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from spectra_overview import catalog, overview


class OverviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root/'candidate'
        self.path.mkdir()
        self.metrics = dict(confusion_matrix=[[4, 0], [1, 0]], support=dict(normal=4, anomaly=1,total=5),
                            precision=0, recall=0, f1_score=0, pr_auc=.2)
        self.records = {'status.json': {'status': 'complete'},
                        'contract.json': {'scenario': 'cert_r4_2','preparation_id':'prep'},
                        'selection.json': {'model':'random_forest','test_accessed':False,'threshold':.9},
                        'metrics_validation.json': self.metrics}

    def seal(self):
        files = {}
        for name, value in self.records.items():
            payload = json.dumps(value).encode()
            (self.path/name).write_bytes(payload)
            files[name] = hashlib.sha256(payload).hexdigest()
        (self.path/'complete.json').write_text(json.dumps({'files':files}))
        return catalog(self.root, [self.path])[0]

    def test_single_profile_and_undefined_precision(self):
        row = overview(self.root, self.seal())
        self.assertEqual(row['role'], 'validation')
        self.assertIsNone(row['profiles']['legacy_f1']['precision'])
        self.assertIsNone(row['profiles']['legacy_f1']['eligible'])

    def test_two_explicit_profiles_and_pinned_identity(self):
        del self.records['selection.json']
        self.records['lineage.json'] = dict(model='random_forest', calibration_only=True, no_refit=True)
        self.records['operating_points.json'] = {
            key: dict(threshold=v, calibration_metrics=self.metrics, eligible_on_calibration=False)
            for key,v in [('a',.5),('b',.9)]}
        name,path,_ = self.seal()
        result = overview(self.root, (name,path,None))
        self.assertEqual(set(result['profiles']), {'a','b'})
        self.assertIs(result['profiles']['a']['eligible'],False)
        with self.assertRaises(ValueError):
            overview(self.root, (name,path,'wrong'))

    def test_tampered_metadata_and_outside_root(self):
        entry = self.seal()
        (self.path/'metrics_validation.json').write_text('{}')
        with self.assertRaises(ValueError):
            overview(self.root, entry)
        with self.assertRaises(ValueError):
            catalog(self.root,[self.root.parent])

    def test_incomplete_status_and_decision_semantics(self):
        self.records['status.json']['status'] = 'running'
        with self.assertRaises(ValueError):
            overview(self.root, self.seal())
        self.records['status.json']['status'] = 'complete'
        self.records['contract.json']['decision_operator'] = '<'
        with self.assertRaises(ValueError):
            overview(self.root, self.seal())

    def test_error_pages_use_saved_rows_and_reject_inconsistent_counts(self):
        from spectra_errors import error_page
        entry = self.seal()
        path = self.path/'predictions_validation.csv'
        payload = 'item_id,y_true,score,prediction\na,1,0.1,0\nb,0,0.2,0\nc,0,0.3,0\nd,0,0.4,0\ne,0,0.5,0\n'
        seal = self.path/'complete.json'
        for bad in (False, True):
            path.write_text(payload.replace('a,1', 'a,0') if bad else payload)
            manifest = json.loads(seal.read_text())
            manifest['files'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            seal.write_text(json.dumps(manifest))
            if bad:
                with self.assertRaises(ValueError):
                    error_page(self.root, entry, 'legacy_f1', 'fn')
            else:
                fn = error_page(self.root, entry, 'legacy_f1', 'fn')
                self.assertEqual(fn['items'], [dict(itemId='a', truth=1, decision=0, score=.1)])
                self.assertEqual(error_page(self.root, entry, 'legacy_f1', 'fp')['total'], 0)
                self.assertEqual(error_page(self.root, entry, 'legacy_f1', 'fn', offset=1)['items'], [])

    def test_error_pages_check_each_saved_decision_before_pagination(self):
        import io
        import numpy as np
        from spectra_errors import error_page

        self.metrics.update(confusion_matrix=[[1, 1], [0, 0]],
                            support=dict(normal=2, anomaly=0, total=2))
        threshold = float(np.float32(.8))
        self.records['selection.json'].update(model='lstm_autoencoder', threshold=threshold)
        for role in ('validation', 'calibration'):
            if role == 'calibration':
                del self.records['selection.json']
                self.records['lineage.json'] = dict(model='lstm_autoencoder', calibration_only=True,
                                                    no_refit=True)
                self.records['operating_points.json'] = {
                    'legacy_f1': dict(threshold=threshold, calibration_metrics=self.metrics)}
            for swapped in (False, True):
                with self.subTest(role=role, swapped=swapped):
                    flags = [int(swapped), int(not swapped)]
                    if role == 'validation':
                        name = 'predictions_validation.csv'
                        payload = ('item_id,y_true,score,prediction\n'
                                   f'a,0,0.1,{flags[0]}\nb,0,0.8,{flags[1]}\n').encode()
                    else:
                        name = 'predictions_calibration.npz'
                        buffer = io.BytesIO()
                        np.savez(buffer, item_ids=['a','b'], y=[0,0],
                                 scores=np.array([.1,.8], dtype='f4'), legacy_f1=flags)
                        payload = buffer.getvalue()
                    entry = self.seal()
                    seal = self.path/'complete.json'
                    manifest = json.loads(seal.read_text())
                    (self.path/name).write_bytes(payload)
                    manifest['files'][name] = hashlib.sha256(payload).hexdigest()
                    seal.write_text(json.dumps(manifest))
                    if swapped:
                        with self.assertRaisesRegex(ValueError, 'decisions'):
                            error_page(self.root, entry, 'legacy_f1', 'fp', offset=1)
                    else:
                        page = error_page(self.root, entry, 'legacy_f1', 'fp')
                        self.assertEqual([item['itemId'] for item in page['items']], ['b'])
