"""Verify saved scores without fitting and publish aggregate results only."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import plan_fix_16 as p


def attainable(y, scores):
    background = np.sort(scores[~y])
    cost = len(background) - np.searchsorted(background, scores, side='left')
    return cost <= len(background)//1000


def verify_run(data, root, loader):
    roles = list(loader(data))
    seal = p.read(root/'cohort.json')
    p.verify(p.CONFIG, seal['config'])
    # Network runs preceded the CERT-only train archive compatibility fix.
    original = 'b14479411b0c07bd2bd320208550ec6ace4fbf06f2b2d5e84571a08f7dff5d06'
    revised = '9f3ac0a5919af8a8bcf0ddc8cade7896b2321be4b1db73f8d016f89753aa2982'
    expected = revised if loader is not p.cert and seal['script']==original else seal['script']
    p.verify(Path(p.__file__), expected)
    masks = {}
    x,y,days,family = roles[-1]
    for day in np.unique(days):
        m = days == day
        masks[str(day)] = m
        for name in np.unique(family[m & y]):
            masks[f'{day}/{name}'] = m & y & (family == name)
        if loader is p.ids:
            twin = m.copy()
            twin[m] = p.q.twin_mask(x[m], y[m])
            masks[f'{day}/twins'] = twin
            masks[f'{day}/other'] = m & ~twin
    for i,(x,truth,*_) in enumerate(roles):
        p.require(p.d.digest(x.astype('float32')) == seal['x'][i] and
                  p.d.digest(truth) == seal['y'][i], 'cohort changed')
    arms, decisions = {}, {}
    for name in p.read(p.CONFIG)['arms']:
        folder = root/name
        rec = arms[name] = dict(**p.read(folder/'metrics.json'), **p.read(folder/'freeze.json'))
        p.verify(folder/'model.joblib', rec['model'])
        curve = rec['curve']
        p.require(set(curve) == set(masks) | {'train','cal'}, 'missing slices')
        for i,(_,truth,*_) in enumerate(roles):
            scores = np.load(p.verify(folder/f'{i}.npy',rec['scores'][i]))
            flags = scores >= rec['threshold']
            if i == 1:
                p.require(rec['threshold'] == p.cutoff(scores[~truth]), 'threshold mismatch')
            parts = masks if i == 2 else {('train','cal')[i]:slice(None)}
            for key,m in parts.items():
                row = p.counts(truth[m],flags[m])
                if '/' not in key:
                    row['ap'] = p.average_precision_score(truth[m],scores[m])
                p.require(row == curve[key], 'metrics mismatch')
        decisions[name] = flags
        possible = np.zeros_like(y)
        for day in np.unique(days):
            m = days == day
            possible[m] = attainable(y[m],scores[m])
        rec['rank_bound'] = {key:p.counts(y[m],possible[m]) for key,m in masks.items()}
    pairs = p.read(root/'pairs.json')
    for ref in ('RF2','HGB20'):
        for name,a in decisions.items():
            b = decisions[ref]
            for key,m in masks.items():
                changes = [int((m & z & v).sum()) for z in (y,~y) for v in (a & ~b,b & ~a)]
                p.require(changes == pairs[ref+'-'+name][key], 'pair mismatch')
    if loader is p.cic:
        historical = p.read(p.ROOT/'results/cicids2017_threshold_trial_v1/summary.json')
        prep = data/'cicids2017/processed/s8-v1/preparation'
        _,state = p.d.state_for(prep)
        _,_,ids,_ = p.d.load_role(prep,'validation',state)
        p.require(p.d.digest(ids)==historical['cohort']['assessment_ids'], 'Thursday order')
        old = historical['trials']['7']
        scores = np.load(p.ROOT/'output/plan-fix-10/study/7/thursday.npy')
        p.require(p.d.digest(scores)==old['assessment_scores'], 'historical scores')
        b = scores >= old['B']['threshold']
        for name,a in decisions.items():
            pairs['historical7-'+name] = {
                k:[int((m & z & v).sum()) for z in (y,~y) for v in (a & ~b,b & ~a)]
                for k,m in masks.items()}
    return dict(cohort=seal,arms=arms,pairs=pairs)


def publish(records, dest):
    dest.mkdir()
    p.save(dest/'results.json', records)
    rows = []
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'argus16'})
    fig, axes = plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for col,(dataset,record) in enumerate(records.items()):
        arms = record['arms']
        for name,rec in arms.items():
            for key,r in rec['curve'].items():
                pos,n,tp,fp = [r[k] for k in ('p','n','tp','fp')]
                rows.append(dict(dataset=dataset,arm=name,slice=key,threshold=rec['threshold'],
                    positives=pos,background=n,tp=tp,fp=fp,fn=pos-tp,tn=n-fp,
                    recall=tp/pos if pos else None,precision=tp/(tp+fp) if n and tp+fp else None,
                    f1=2*tp/(pos+tp+fp) if n and pos+tp+fp else None,
                    fp_per_1000=1000*fp/n if n else None,ap=r.get('ap')))
        for index,(kind,leaves) in enumerate([('RF',[2,32]),('HGB',[20,100])]):
            ax = axes[index,col]
            for role,label,color in [('train','Обучение','#255f87'),('cal','Калибровка','#bc4229')]:
                values = [arms[kind+str(k)]['curve'][role]['ap'] for k in leaves]
                ax.plot(leaves,values,'o-',label=label,color=color)
                ax.axhline(arms['LR']['curve'][role]['ap'],color=color,ls=':',label='LR · '+label.lower())
            ax.set(title=f'{dataset} · {kind}',xticks=leaves,ylim=(-.035,1.035))
            ax.grid(alpha=.18)
            if col==0:
                ax.set_ylabel('Average precision')
            if index==1:
                ax.set_xlabel('Минимум объектов в листе')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(dest/'curves.svg',metadata={'Date':None})
    svg = dest/'curves.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    with (dest/'metrics.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    data,root,dest = map(Path,sys.argv[1:])
    publish({label:verify_run(data,root/loader.__name__,loader)
             for label,loader in [('CERT',p.cert),('CICIDS2017',p.cic),('IDS2018',p.ids)]},dest)
