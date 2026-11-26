from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import run_cert_rf_personal as rf


class RFPersonal(unittest.TestCase):
    def test_gate(self):
        rows={(i,j,v):(.6,.9,.7) for i in range(1,4) for j in range(1,4) for v in 'AB'}
        self.assertFalse(rf.gate(rows)[0])
        rows[1,1,'A']=(.6,1.1,.7)
        self.assertTrue(rf.gate(rows)[0])
        rows[1,1,'B']=(.59,.8,.9)
        self.assertFalse(rf.gate(rows)[0])
        rows[1,1,'B']=(.6,.8,.69)
        self.assertFalse(rf.gate(rows)[0])
        rows[1,1,'B']=(.6,.8,None)
        with self.assertRaises(ValueError): rf.gate(rows)
        del rows[1,1,'B']
        with self.assertRaises(ValueError): rf.gate(rows)

    def test_locked_study(self):
        for informative in (False,True):
            with self.subTest(informative=informative), TemporaryDirectory() as tmp:
                self.fixture(Path(tmp).resolve(),informative)

    def fixture(self,project,informative):
        root=project/'results/experiments/fixture'
        root.mkdir(parents=True)
        y=np.tile([0,1],20)
        base=np.zeros((len(y),75))
        personal=np.tile((y if informative else y*0)[:,None],(1,27))
        ids=np.arange(len(y))
        record={'roles':{},'files':{}}
        for role in ('train','validation','assessment'):
            name=role+'_inputs.npz'
            np.savez(project/name,X=base,y=y,item_ids=ids)
            record['roles'][role]={'input_sha256':rf.file_sha256(project/name)}
        params=dict(n_estimators=2,random_state=42,n_jobs=1)
        model=RandomForestClassifier(**params).fit(base,y)
        joblib.dump(model,project/'model.joblib')
        scores=model.predict_proba(base)[:,1]
        profiles,_=rf.select_operating_points(scores,y)
        rf.write(project/'operating_points.json',profiles)
        np.savez(project/'predictions_assessment.npz',item_ids=ids,y=y,scores=scores,
                 **{rf.PRIMARY_PROFILE:scores>=profiles[rf.PRIMARY_PROFILE]['threshold']})
        files={n:rf.file_sha256(project/n) for n in ('model.joblib','operating_points.json','predictions_assessment.npz')}
        bundle=dict(path='.',files=files)
        controls={};records={}
        for i in range(1,4):
            for j in range(4):
                key=f'H{i}_inner{j}' if j else f'final{i}'
                controls[key]=dict(inner=bool(j),fold=i,train=str(project),assessment=str(project),
                                   reuse=dict(assessment=bundle,operating_bundle=bundle))
                records[key]=record
                (project/key).mkdir()
                for role in record['roles']:
                    name=role+'_personal.npy'
                    np.save(project/key/name,personal)
                    record['files'][name]=rf.file_sha256(project/key/name)
        rf.write(root/'plan.json',dict(controls=controls,params=params))
        rf.write(root/'ledger.json',dict(status='pending',attempts=0,jobs={k+'_'+v:'pending' for k in controls for v in 'AB'}))
        lock=project/'lock.json'
        rf.write(lock,dict(study='fixture',sources={},plan=rf.file_sha256(root/'plan.json'),ledger=rf.file_sha256(root/'ledger.json')))
        with (patch.object(rf,'RF_LOCK',lock),patch.object(rf,'PROJECT',project),
              patch.object(rf,'sources',return_value=(project,dict(controls=records),controls,params)),
              patch.object(rf,'disk_usage') as disk):
            disk.return_value.free=100*1024**3
            rf.run(root,project)
            with self.assertRaises(ValueError): rf.run(root,project)
        ledger=rf.read(root/'ledger.json')
        self.assertEqual(ledger['attempts'],21 if informative else 18)
        self.assertEqual(ledger['status'],'complete' if informative else 'stopped_at_gate')
        self.assertEqual((root/'outer_barrier.json').exists(),informative)
        self.assertEqual(list(ledger['jobs'].values()).count('skipped_by_gate'),0 if informative else 6)
