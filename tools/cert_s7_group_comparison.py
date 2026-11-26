"""Reproduce S7.1 from frozen outer-development predictions (no model loading)."""
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJECT = Path(__file__).resolve().parents[1]
FP1 = 'fp1_per_1000'


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Changed source: {path}')
    return path


def analyze(processed, output):
    if not __debug__:
        raise ValueError('Run without -O to enable consistency checks')
    pins = read_json(PROJECT/'configs/cert_s7_paired_sources_v1.json')
    bindings = read_json(PROJECT/'configs/cert_s4_control_bindings_v1.json')
    root = PROJECT/'results/experiments'
    hlock = read_json(PROJECT/'configs/cert_s6_runtime_v2.json')
    hgb = root/hlock['study_id']/hlock['directory']
    hpub = read_json(PROJECT/'docs/s6-factorial-results.json')
    hbar = read_json(verified(hgb/'outer_barrier.json', hpub['outer_barrier_sha256']))
    rlock = read_json(PROJECT/'configs/cert_rf_personal_runtime_v1.json')
    rf = root/rlock['study']
    rbar = read_json(verified(rf/'outer_barrier.json', pins['rf_barrier_sha256']))
    daily = bindings['daily']
    accounts = read_json(verified(processed/daily['path']/'account_split.json',
                                  daily['files']['account_split.json']))['accounts']
    models = ('HGB H0', 'HGB S6', 'RF A', 'RF B')
    totals, group_rows, sources = [], [], []
    seen_ids, seen_groups = set(), set()
    for fold in (1, 2, 3):
        key = f'hgb_rolling_seed42_fold{fold}'
        control, = [r for r in bindings['runs'] if r['series']=='operating_points' and r['job_id']==key]
        assessment = control['assessment']
        base = verified(processed/assessment['path']/'predictions_assessment.npz',
                        assessment['files']['predictions_assessment.npz'])
        slot = key+':inner_winner'
        job = hgb/'jobs'/slot.replace(':','_')
        frozen = read_json(verified(job/'frozen.json', hbar[slot]))
        inputs = [(base, control['profiles'][FP1]), (job/'decisions.npz', frozen['profiles'][FP1])]
        for variant in ('A','B'):
            name = key+'_'+variant
            directory = rf/'jobs'/name
            spec = read_json(verified(directory/'frozen.json', rbar[name]))['profile']
            inputs.append((directory/'decisions.npz', spec))
        for model, (path, spec) in zip(models, inputs):
            expected = pins['predictions'][str(fold)][model]
            with np.load(verified(path, expected), allow_pickle=False) as z:
                ids, labels, scores = (z[k] for k in ('item_ids','y','scores'))
                pred = scores >= spec['threshold']
                if model == models[0]:
                    assert np.array_equal(pred,z[FP1]) and len(set(ids)) == len(ids)
                    assert seen_ids.isdisjoint(ids)
                    seen_ids.update(ids)
                    groups = [accounts[s.split(':')[1]]['group'] for s in ids]
                    assert seen_groups.isdisjoint(groups)
                    seen_groups.update(groups)
                    frame = pd.DataFrame({'id':ids, 'group':groups, 'y':labels})
                assert np.array_equal(ids,frame.id) and np.array_equal(labels,frame.y)
                assert np.isin(labels,[0,1]).all() and np.isfinite(scores).all()
            frame[model] = pred
            tn, fp, fn, tp = np.bincount(2*labels+pred,minlength=4).tolist()
            ap = float(average_precision_score(labels,scores))
            if model in models[:2]:
                published = hpub['outer'][fold-1]
                if model == models[0]:
                    published = published['control']
                assert [tn,fp,fn,tp] == [published[k] for k in ('tn','fp','fn','tp')]
                assert np.isclose(ap,published['ap'],rtol=0,atol=1e-12)
            else:
                stored = read_json(path.parent/'result.json')
                assert stored['confusion_matrix'] == [[tn,fp],[fn,tp]]
                assert np.isclose(ap,stored['pr_auc'],rtol=0,atol=1e-12)
            totals.append(dict(fold=fold,model=model,tp=tp,fp=fp,fn=fn,tn=tn,ap=ap,
                               threshold=spec['threshold'],eligible=spec['eligible_on_calibration']))
            sources.append(dict(fold=fold,model=model,predictions_sha256=expected))
        for group, rows in frame.groupby('group',sort=True):
            y = rows.y.to_numpy(bool)
            for left,right in combinations(models,2):
                a,b = rows[left].to_numpy(),rows[right].to_numpy()
                group_rows.append(dict(fold=fold,group=group,left=left,right=right,
                    positive=int(y.sum()),background=int((~y).sum()),
                    tp_left=int((y&a).sum()),tp_right=int((y&b).sum()),
                    fp_left=int((~y&a).sum()),fp_right=int((~y&b).sum()),
                    recovered=int((y&~a&b).sum()),lost=int((y&a&~b).sum()),
                    fixed_fp=int((~y&a&~b).sum()),new_fp=int((~y&~a&b).sum())))
    assert len(seen_ids)==196765 and len(seen_groups)==592
    groups = pd.DataFrame(group_rows)
    pairs = groups.groupby(['left','right'],sort=False).sum(numeric_only=True).drop(columns='fold')
    for (a,b),row in pairs.iterrows():
        assert row.tp_right-row.tp_left == row.recovered-row.lost
        assert row.fp_right-row.fp_left == row.new_fp-row.fixed_fp
        assert (row.positive,row.background)==(646,196119)
    output.mkdir(parents=True, exist_ok=False)
    folds = pd.DataFrame(totals)
    summary = []
    for model, rows in folds.groupby('model', sort=False):
        tp, fp, fn, tn = rows[['tp','fp','fn','tn']].sum()
        # Use exactly one comparison containing this model for each connected group.
        side = 'left' if model == models[0] else 'right'
        partner = models[1] if side == 'left' else models[0]
        other_side = 'right' if side == 'left' else 'left'
        population = groups[(groups[side] == model) & (groups[other_side] == partner)]
        assert len(population) == 592
        gtp, gfp = population['tp_'+side], population['fp_'+side]
        gfn = population.positive - gtp
        assert (gtp.sum(),gfp.sum(),gfn.sum()) == (tp,fp,fn)
        summary.append(dict(model=model,tp=tp,fp=fp,fn=fn,tn=tn,
                            precision=tp/(tp+fp) if tp+fp else None,
                            recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
                            fp1000=1000*fp/(tn+fp),mean_fold_ap=rows.ap.mean(),
                            groups_with_tp=(gtp>0).sum(),groups_with_fp=(gfp>0).sum(),
                            groups_with_fn=(gfn>0).sum(),fn_top3=gfn.nlargest(3).sum()))
    pd.DataFrame(summary).to_csv(output/'models.csv',index=False)
    groups.to_csv(output/'groups.csv',index=False)
    pairs.to_csv(output/'pairs.csv')
    folds.to_csv(output/'folds.csv',index=False)
    pd.DataFrame(sources).to_csv(output/'sources.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('processed', type=Path)
    parser.add_argument('output', type=Path, help='New directory for local research tables')
    args = parser.parse_args()
    analyze(args.processed,args.output)
