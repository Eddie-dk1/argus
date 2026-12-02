"""Bounded development comparison. Run with SSD data root and new output directory."""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import cert_stratified_threshold as c
import cicids2017_threshold_trial as d
import quality_q4 as q
from quality_q4 import ROOT, read, require, sha, verify, save, row_hashes

CONFIG = ROOT/'configs/plan_fix_16_v1.json'


def ids(data):
    seal = read(q.RESULTS/'cohorts.json')
    root = data/'cse-cic-ids2018/s8-6-v1-prepared'
    meta = q.metadata(root, seal, 'train', ['fit','calibration'])
    meta.update(q.metadata(root, seal, 'validation', ['assessment']))
    for role, frame in meta.items():
        name = role+'-77.npy'
        x = np.load(verify(q.OLD/name, seal['files'][name]), mmap_mode='r')[:, :76]
        yield x, frame.family.ne('Benign').to_numpy(), frame.day.to_numpy(), frame.family.to_numpy()


def cic(data):
    prep = data/'cicids2017/processed/s8-v1/preparation'
    prior = read(ROOT/'results/cicids2017_day_transition_v1/summary.json')
    verify(prep/'complete.json', prior['preparation_seal_sha256'])
    _, state = d.state_for(prep)
    cfg = read(ROOT/'configs/cicids2017_day_transition_v1.json')
    days = np.array([m['day'] for m in state['members']])
    x,y,i,_ = d.load_role(prep,'train',state)
    fit = np.isin(days[i['member']],cfg['train_days'])
    g = d.retained_groups(prep,'train')
    cal = (days[i['member']]==cfg['calibration_day']) & ~np.isin(g,g[fit])
    for m in (fit,cal):
        yield x[m],y[m].astype(bool),None,None
    x,y,i,f = d.load_role(prep,'validation',state)
    require(not np.isin(d.retained_groups(prep,'validation'),g).any(),'group overlap')
    names = {v:k for k,v in state['family_codes'].items()}
    yield x,y.astype(bool),days[i['member']],np.array([names[k] for k in f])


def cert(data):
    prep = data/'cert_r4_2/processed'
    cfg = ROOT/'configs'
    lock = read(cfg/'cert_s6_runtime_v2.json')
    root = ROOT/'results/experiments'/lock['study_id']/lock['directory']
    proto = read(cfg/'cert_s6_personal_context_v2.json')
    daily = proto['sources']['daily']
    path = prep/daily['id']
    files = read(verify(path/'complete.json',daily['manifest_sha256']))['files']
    accounts = read(verify(path/'account_split.json',files['account_split.json']))['accounts']
    evidence = c.evidence_index(verify(path/'positive_evidence.jsonl',files['positive_evidence.jsonl']))
    key = 'hgb_rolling_seed42_fold1'
    rec = c.context(root)['controls'][key]
    inner,_,outer,_ = c.locations(root,prep,key,proto)
    seen = set()
    for role,src in zip(('train','validation','assessment'),(inner,inner,outer)):
        with c.inputs(src,rec,role) as z:
            items,y = z['item_ids'],z['y'].astype(bool)
            if role != 'train':
                c.validate_windows(z,items)
            else:
                binding = read(cfg/'cert_s6_fit_bindings_v2.json')['controls'][key]
                c.fit_args('Q1',z,c.identities(items,accounts)[1],
                           c.extra(root/key,rec,role,'Q1'),binding)
            _,groups = c.identities(items,accounts)
            require(seen.isdisjoint(groups),'group overlap')
            seen.update(groups)
            f = [evidence.get(i.split(':',1)[1],{}).get('scenarios',[]) for i in items]
            require(np.array_equal(y,list(map(bool,f))),'scenario mismatch')
            x = c.matrix('Q1',z['X'],c.extra(root/key,rec,role,'Q1'))
            yield x,y,np.repeat('fold1',len(y)),np.array([','.join(sorted(map(str,s))) for s in f])


def audit(xs):
    seen = set()
    for x in xs:
        keys = row_hashes(x)
        require(seen.isdisjoint(keys),'cross-role input collision')
        seen.update(keys)


def cutoff(background):
    k = len(background)//1000+1
    return float(np.nextafter(np.partition(background,-k)[-k],np.inf))


def counts(y,a):
    return dict(p=int(y.sum()),n=int((~y).sum()),tp=int((a&y).sum()),fp=int((a&~y).sum()))


def run(loader,data,out):
    cfg = read(CONFIG)
    out.mkdir()
    roles = list(loader(data))
    xs = [np.asarray(r[0],dtype='float32',order='C') for r in roles]
    audit(xs)
    ys = [r[1] for r in roles]
    _,y,day,family = roles[-1]
    save(out/'cohort.json',dict(x=[d.digest(x) for x in xs],y=[d.digest(v) for v in ys],
         config=sha(CONFIG),script=sha(Path(__file__)),sklearn=sklearn.__version__))
    slices = {}
    for date in np.unique(day):
        m = day==date
        slices[str(date)] = m
        for f in np.unique(family[m&y]):
            slices[f'{date}/{f}'] = m & (family==f) & y
        if loader is ids:
            twin = m.copy()
            twin[m] = q.twin_mask(xs[2][m],y[m])
            slices[f'{date}/twins'] = twin
            slices[f'{date}/other'] = m & ~twin
    decisions = {}
    for name,leaf in cfg['arms'].items():
        print(loader.__name__,name,flush=True)
        folder = out/name
        folder.mkdir()
        start = time.monotonic()
        scaler = None
        if leaf:
            kind,cls = ('RF',RandomForestClassifier) if name.startswith('RF') else ('HGB',HistGradientBoostingClassifier)
            model = cls(random_state=cfg['seed'],min_samples_leaf=leaf,**cfg[kind])
        else:
            scaler = StandardScaler().fit(xs[0].astype('float64'))
            xs = [scaler.transform(x.astype('float64')) for x in xs]
            audit(xs)
            model = LogisticRegression(**cfg['LR'])
        with warnings.catch_warnings(record=True) as notes:
            model.fit(xs[0],ys[0])
        fit_s = time.monotonic()-start
        joblib.dump((scaler,model),folder/'model.joblib')
        curve = {}
        for i in (1,0,2):
            start = time.monotonic()
            s = model.predict_proba(xs[i])[:,1]
            elapsed = time.monotonic()-start
            require(np.isfinite(s).all(),'nonfinite scores')
            np.save(folder/f'{i}.npy',s)
            if i==1:
                t = cutoff(s[~ys[i]])
                save(folder/'freeze.json',dict(threshold=t,model=sha(folder/'model.joblib'),
                     fit_s=fit_s,warnings=[str(w.message) for w in notes]))
            if i!=2:
                curve[['train','cal'][i]] = dict(**counts(ys[i],s>=t),ap=average_precision_score(ys[i],s))
        a = decisions[name] = s>=t
        for key,m in slices.items():
            curve[key] = counts(y[m],a[m])
            if '/' not in key:
                curve[key]['ap'] = average_precision_score(y[m],s[m])
        save(folder/'metrics.json',dict(curve=curve,predict_s=elapsed,
             bytes=(folder/'model.joblib').stat().st_size,scores=[sha(folder/f'{i}.npy') for i in range(3)]))
    pairs = {}
    for ref in ('RF2','HGB20'):
        b = decisions[ref]
        for name,a in decisions.items():
            pairs[ref+'-'+name] = {k:[int((m&z&v).sum()) for z in (y,~y) for v in (a&~b,b&~a)]
                                  for k,m in slices.items()}
    save(out/'pairs.json',pairs)


if __name__=='__main__':
    data,out = map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for name in sys.argv[3:]:
            run(dict(ids=ids,cic=cic,cert=cert)[name],data,out/name)
