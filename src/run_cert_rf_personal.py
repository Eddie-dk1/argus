"""Single-use RF personal-context comparison on the sealed CERT development splits."""
import argparse
import resource
import signal
import sys
import time
from pathlib import Path
from shutil import disk_usage

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from run_cert_s6 import (PROJECT, LOCK, PRIMARY_PROFILE, check, context, extra, file_sha256,
                         inputs, locations, matrix, read, select_operating_points, write)
from utils import compute_classification_metrics

RF_LOCK = PROJECT / 'configs/cert_rf_personal_runtime_v1.json'
PROTOCOL = PROJECT / 'configs/cert_s6_personal_context_v2.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources(processed):
    old = read(LOCK)
    cache = PROJECT/'results/experiments'/old['study_id']/old['directory']
    runtime = context(cache)
    protocol = read(PROTOCOL)
    spec = protocol['sources']['control_bindings']
    runs = read(check(PROJECT/spec['path'], spec['sha256']))['runs']
    controls = {}
    params = None
    for key, record in runtime['controls'].items():
        inner = '_inner' in key
        fold = int(key[1]) if inner else int(key[-1])
        train, _, assess, _ = locations(cache, processed, key, protocol)
        for role, folder in [('train',train),('validation',train),('assessment',assess)]:
            check(folder/(role+'_inputs.npz'), record['roles'][role]['input_sha256'])
        for name, digest in record['files'].items():
            check(cache/key/name,digest)
        row, = [r for r in runs if r['job_id']==f'rf_rolling_seed42_fold{fold}' and r['series']=='operating_points']
        controls[key] = dict(fold=fold,inner=inner,train=str(train),assessment=str(assess))
        if inner:
            continue
        for part in ('trained','operating_bundle','assessment'):
            bundle = row[part]
            folder = processed/bundle['path']
            manifest = read(check(folder/'complete.json',bundle['manifest_sha256']))
            for name,digest in bundle['files'].items():
                check(folder/name,digest)
                require(manifest['files'][name]==digest,'RF manifest mismatch')
        rf = processed/row['operating_bundle']['path']
        digest = row['trained']['files']['model.joblib']
        model = joblib.load(check(rf/'model.joblib',digest))
        actual = model.get_params()
        require(params is None or actual==params,'RF config varies across folds')
        require(actual['random_state']==42 and actual['n_jobs']==1 and actual['n_estimators']==200
                and actual['min_samples_leaf']==1 and actual['max_depth']==10
                and actual['class_weight']=='balanced','Unexpected RF settings')
        params = actual
        for role, part in [('train','trained'),('validation','trained'),('assessment','assessment')]:
            with inputs(train if role!='assessment' else assess,record,role) as base, np.load(
                    processed/row[part]['path']/(role+'_inputs.npz')) as original:
                require(base.files==original.files and all(np.array_equal(base[n],original[n]) for n in base.files),
                        'Rolling RF inputs differ from S6')
        controls[key]['reuse'] = row
    for i in range(1,4):
        name=f'fold_{i}'
        study=PROJECT/'results/experiments'/protocol['fit_population']['s4_study']/'plan'
        for role,folder in [('inner','inner'),('outer','folds')]:
            check(study/folder/(name+'.json'),protocol['roles'][role+'_roles_sha256'][name])
    return cache,runtime,controls,params


def gate(rows):
    expected={(i,j,v) for i in range(1,4) for j in range(1,4) for v in 'AB'}
    require(set(rows)==expected,'Incomplete paired reports')
    values={}
    for v in 'AB':
        a=np.array([rows[i,j,v] for i in range(1,4) for j in range(1,4)],dtype=float)
        require(a.shape==(9,3) and np.isfinite(a).all(),'Undefined inner metrics')
        recall,fp,ap=a.T
        values[v]=(int(((recall>=.5)&(fp<=1)).sum()),float(recall.min()),float(ap.mean()))
    a,b=values['A'],values['B']
    return b[0]>a[0] and b[1]>=a[1] and b[2]>=a[2],values


def run(root,processed):
    seal=read(RF_LOCK)
    require(root.resolve()==PROJECT/'results/experiments'/seal['study'],'Wrong study')
    for path,digest in seal['sources'].items():
        check(PROJECT/path,digest)
    plan=read(check(root/'plan.json',seal['plan']))
    ledger=read(check(root/'ledger.json',seal['ledger']))
    cache,runtime,controls,params=sources(processed)
    require(controls==plan['controls'] and params==plan['params'],'Preflight drift')
    jobs=root/'jobs'
    jobs.mkdir()
    start=time.monotonic()
    def limits(*_):
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        require(peak<=8*1024**3 and time.monotonic()-start<14400 and disk_usage(root).free>=30*1024**3,
                'Resource ceiling reached')
    def status(slot,state):
        ledger['jobs'][slot]=state
        write(root/'ledger.json',ledger)
    def prepare(key,v):
        entry=controls[key]
        slot=key+'_'+v
        folder=jobs/slot
        folder.mkdir()
        reuse=not entry['inner'] and v=='A'
        if not reuse:
            ledger['attempts']+=1
            require(ledger['attempts']<=21,'Fit budget exhausted')
        status(slot,'running')
        record=runtime['controls'][key]
        variant='Q1' if v=='B' else 'Q0'
        if reuse:
            bundle=entry['reuse']['operating_bundle']
            base=processed/bundle['path']
            modelpath=check(base/'model.joblib',bundle['files']['model.joblib'])
            spec=read(check(base/'operating_points.json',bundle['files']['operating_points.json']))[PRIMARY_PROFILE]
        else:
            model=RandomForestClassifier(**params)
            with inputs(Path(entry['train']),record,'train') as z:
                model.fit(matrix(variant,z['X'],extra(cache/key,record,'train',variant)),z['y'])
            modelpath=folder/'model.joblib'
            joblib.dump(model,modelpath)
            with inputs(Path(entry['train']),record,'validation') as z:
                scores=model.predict_proba(matrix(variant,z['X'],extra(cache/key,record,'validation',variant)))[:,1]
                spec=select_operating_points(scores,z['y'])[0][PRIMARY_PROFILE]
                np.savez_compressed(folder/'calibration.npz',item_ids=z['item_ids'],y=z['y'],scores=scores)
        write(folder/'frozen.json',dict(path=str(modelpath),digest=file_sha256(modelpath),profile=spec))
        status(slot,'frozen')
    def assess(key,v,digest):
        entry=controls[key];slot=key+'_'+v;folder=jobs/slot
        frozen=read(check(folder/'frozen.json',digest))
        modelpath=check(Path(frozen['path']),frozen['digest'])
        rec=runtime['controls'][key];variant='Q1' if v=='B' else 'Q0'
        threshold=frozen['profile']['threshold']
        with inputs(Path(entry['assessment']),rec,'assessment') as z:
            if v=='A' and not entry['inner']:
                bundle=entry['reuse']['assessment'];name='predictions_assessment.npz'
                with np.load(check(processed/bundle['path']/name,bundle['files'][name])) as old:
                    scores=old['scores']
                    require(np.array_equal(old['item_ids'],z['item_ids']) and np.array_equal(old['y'],z['y'])
                            and np.array_equal(scores>=threshold,old[PRIMARY_PROFILE]),'RF reuse mismatch')
            else:
                scores=joblib.load(modelpath).predict_proba(matrix(variant,z['X'],extra(cache/key,rec,'assessment',variant)))[:,1]
            np.savez_compressed(folder/'decisions.npz',item_ids=z['item_ids'],y=z['y'],scores=scores)
            metrics=compute_classification_metrics(z['y'],scores>=threshold,scores)
        tn,fp=metrics['confusion_matrix'][0]
        write(folder/'result.json',metrics)
        status(slot,'complete')
        return metrics['recall'],1000*fp/(tn+fp),metrics['pr_auc']
    signal.signal(signal.SIGALRM,limits)
    try:
        limits()
        signal.setitimer(signal.ITIMER_REAL,1,1)
        rows={}
        finals=[]
        for key,e in controls.items():
            for v in 'AB':
                if e['inner']:
                    prepare(key,v)
                    rows[e['fold'],int(key[-1]),v]=assess(key,v,file_sha256(jobs/(key+'_'+v)/'frozen.json'))
                else:
                    finals.append((key,v))
        passed,detail=gate(rows)
        write(root/'gate.json',dict(passed=passed,metrics=detail))
        if passed:
            for key,v in finals:
                prepare(key,v)
            barrier={k+'_'+v:file_sha256(jobs/(k+'_'+v)/'frozen.json') for k,v in finals}
            write(root/'outer_barrier.json',barrier)
            for k,v in finals:
                assess(k,v,barrier[k+'_'+v])
        else:
            for k,v in finals:
                status(k+'_'+v,'skipped_by_gate')
        ledger['status']='complete' if passed else 'stopped_at_gate'
    except BaseException:
        ledger['status']='incomplete'
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        write(root/'ledger.json',ledger)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--processed',required=True,type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root.resolve(),args.processed.resolve())
