"""One serial bounded quality job: prepare, fit, calibrate, then frozen assess."""
from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import sys
import time

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
import pandas as pd

from cert_quality_ledger import exclusive_json
from datasets.cert_context import augment_preparation
from datasets.cert_experiments import prepare_cert_frame
from experiment import candidate, finish, inputs, verify
from experiment_tracking import file_sha256, payload_sha256
from run_cert_operating_point import assess_operating_candidate, freeze_operating_candidate
from utils import load_json, save_json


PROJECT = Path(__file__).resolve().parents[1]
PREPROCESSORS = ('datasets/cert_experiments.py','datasets/cert_file_usb.py','datasets/cert_context.py')


def preprocessing_recipe(frame, config, daily_sha, *, base=None):
    # Full role/raw identity is deliberately stricter than fit-only reuse:
    # transformed held-out inputs must also belong to the identical recipe.
    return dict(schema_version='argus.cert_preprocessing_reuse.v1', daily_manifest_sha256=daily_sha,
        ordered_fit_ids_sha256=payload_sha256(frame.loc[frame.split.eq('train'),'item_id'].tolist()),
        ordered_role_ids_sha256={r:payload_sha256(frame.loc[frame.split.eq(r),'item_id'].tolist()) for r in ('train','validation','assessment')},
        raw_row_order_sha256=payload_sha256(pd.util.hash_pandas_object(frame,index=False).astype(str).tolist()),
        feature_config={k:config[k] for k in ('scenario','generator','split','features')},
        code_sha256={n:file_sha256(PROJECT/'src'/n) for n in PREPROCESSORS},
        base_manifest_sha256=file_sha256(base/'complete.json') if base else None,
        base_state_sha256=file_sha256(base/'feature_state.json') if base else None)


def subset_context(source, frame, destination):
    import gzip
    wanted=set(frame.day_key);seen=[]
    with gzip.open(source,'rt') as src, gzip.open(destination,'wt',compresslevel=1) as dst:
        for line in src:
            row=json.loads(line)
            if row['day_key'] in wanted:
                seen.append(row['day_key']);dst.write(line)
    if seen!=frame.day_key.tolist():
        raise ValueError('Context subset differs from permitted source row order')


def prepare_cached(frame, config, daily, cache, *, base=None):
    recipe=preprocessing_recipe(frame,config,file_sha256(daily/'complete.json'),base=base)
    key=payload_sha256(recipe);entry=cache/key
    if entry.exists():
        verify(entry)
        record=load_json(entry/'reuse.json')
        prep=Path(record['preparation'])
        if (record['recipe']!=recipe or file_sha256(prep/'complete.json')!=record['manifest_sha256']
                or file_sha256(prep/'feature_state.json')!=record['state_sha256']):
            raise ValueError('Cached preparation/state is not identical to reuse recipe')
        verify(prep)
        return prep,True
    entry.mkdir()
    try:
        current=base
        if current is None:
            ctx=entry/'context.jsonl.gz';subset_context(daily/'day_context.jsonl.gz',frame,ctx)
            common=json.loads(json.dumps(config));common['features'].pop('context_variant',None)
            provenance=dict(scope='development_group_cv',account_roles=dict(zip(frame.account_id,frame.split)),
                group_roles=dict(zip(frame.group,frame.split)),source_population='original primary train only')
            current=prepare_cert_frame(frame,ctx,load_json(daily/'contract.json'),common,daily,entry,development=provenance)
        if config['features'].get('context_variant'):
            current=augment_preparation(current,frame,entry)
        exclusive_json(entry/'reuse.json',dict(recipe=recipe,preparation=str(current),
            manifest_sha256=file_sha256(current/'complete.json'),state_sha256=file_sha256(current/'feature_state.json')))
        finish(entry)
        return current,False
    except BaseException as error:
        save_json(dict(status='failed',reason=str(error)),entry/'status.json')
        raise


def verify_reuse(trained, preparation, config, model):
    """No approximate config/state/cohort match and no fallback training."""
    verify(trained)
    selection=load_json(trained/'selection.json')
    if (load_json(trained/'config.json')!=config or selection['model']!=model
            or selection['preparation_id']!=preparation.name
            or selection['preparation_manifest_sha256']!=file_sha256(preparation/'complete.json')
            or file_sha256(trained/'feature_state.json')!=file_sha256(preparation/'feature_state.json')):
        raise ValueError('Model reuse requires exact config, seed, roles, preparation and state')
    contract=load_json(preparation/'contract.json')
    verify(preparation,['train.csv','validation.csv','contract.json','feature_state.json'])
    train=pd.read_csv(preparation/'train.csv')
    with np.load(trained/'train_inputs.npz',allow_pickle=False) as saved:
        if model=='lstm_autoencoder':
            from features import build_sequences
            seq=build_sequences(train,contract['sequence_columns'],contract['sequence_length'])
            labels=train.set_index('event_id').label.loc[seq['member_ids'].ravel()].to_numpy()
            keep=(labels.reshape(seq['member_ids'].shape)==0).all(axis=1)
            expected={k:seq[k][keep] for k in ('X','y','item_ids','member_ids')}
        else:
            expected=dict(X=train[contract['tabular_columns']].to_numpy(),y=train.label.to_numpy(),item_ids=train.event_id.to_numpy(str))
        if not all(np.array_equal(saved[k],v) for k,v in expected.items()):
            raise ValueError('Original ordered train arrays differ; reuse forbidden')
    x,y,ids,members=inputs(pd.read_csv(preparation/'validation.csv'),contract,model)
    with np.load(trained/'validation_inputs.npz',allow_pickle=False) as saved:
        if not all(np.array_equal(saved[k],v) for k,v in dict(X=x,y=y,item_ids=ids,member_ids=members).items()):
            raise ValueError('Original ordered calibration arrays differ; reuse forbidden')


def execute(job):
    started=time.monotonic();phase='prepare';blocked=[]
    processed,root=Path(job['processed']).resolve(),Path(job['output']).resolve()
    protected=processed.parent
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        test=path.name in {'test.csv','test_inputs.npz','predictions_test.npz','predictions_test.csv','metrics_test.json'}
        outer=path.name in {'assessment.csv','assessment_inputs.npz','predictions_assessment.npz','predictions_assessment.csv','metrics_assessment.json'}
        if test or writing and path.is_relative_to(protected) or not writing and outer and phase=='fit':
            blocked.append(str(path));raise RuntimeError('Closed test/source write or pre-freeze assessment access')
    sys.addaudithook(audit)
    daily=processed/job['daily']['id']
    if file_sha256(daily/'complete.json')!=job['daily']['manifest_sha256']:
        raise ValueError('Daily source changed')
    verify(daily,['account_days.csv','contract.json','day_context.jsonl.gz'])
    primary=pd.concat([c.loc[c.split.eq('train')] for c in pd.read_csv(daily/'account_days.csv',chunksize=50000)],ignore_index=True)
    roles=job['account_roles'];frame=primary.loc[primary.account_id.isin(roles)].copy()
    frame['split']=frame.account_id.map(roles)
    if (len(frame)!=job['expected_days'] or frame.groupby('group').split.nunique().max()!=1
            or frame.groupby('account_id').split.nunique().max()!=1):
        raise ValueError('Unknown role population or group leakage')
    config=job['config'];base=Path(job['base_preparation']) if job.get('base_preparation') else None
    if base is not None and file_sha256(base/'complete.json')!=job['base_manifest_sha256']:
        raise ValueError('Saved base preparation changed')
    if base is not None and not config['features'].get('context_variant'):
        preparation=base;preparation_reused=True
    else:
        preparation,preparation_reused=prepare_cached(frame,config,daily,Path(job['cache']),base=base)
    feature_seconds=time.monotonic()-started
    cfg=root/'config.json';save_json(config,cfg)
    phase='fit';fit_started=time.monotonic()
    if job.get('reuse'):
        trained=Path(job['reuse']['path'])
        if file_sha256(trained/'complete.json')!=job['reuse']['manifest_sha256']:
            raise ValueError('Reused candidate manifest changed')
        verify_reuse(trained,preparation,config,job['model'])
    else:
        trained=candidate(preparation,root,job['model'],cfg)
    fit_seconds=time.monotonic()-fit_started
    calibration_started=time.monotonic()
    frozen=freeze_operating_candidate(trained,preparation,root)
    digest=file_sha256(frozen/'complete.json');calibration_seconds=time.monotonic()-calibration_started
    phase='assessment';assessed=assess_operating_candidate(frozen,preparation,root)
    if blocked or file_sha256(frozen/'complete.json')!=digest:
        raise ValueError('Frozen selection/access boundary changed')
    from frozen_diagnostics import descriptive_metrics
    from cert_operating_point import PRIMARY_PROFILE
    with np.load(assessed/'predictions_assessment.npz',allow_pickle=False) as arrays:
        metrics,undefined=descriptive_metrics(arrays['y'],arrays[PRIMARY_PROFILE],arrays['scores'])
        ids_sha=payload_sha256(arrays['item_ids'].tolist())
    result=dict(schema_version='argus.cert_quality_job.v1',status='complete',job=job['identity'],
        evidence_scope='inner_selection' if job['identity']['stage']=='inner' else 'outer_assessment',
        metrics=metrics,undefined_metrics=undefined,endpoint_ids_sha256=ids_sha,
        history_policy=config['features']['history_policy'],feature_variant=config['features'].get('context_variant'),
        operating_profiles=load_json(frozen/'operating_points.json'),
        score_policy=config.get('lstm_autoencoder',{}).get('score_policy','window_mean_mse_v1') if job['model']=='lstm_autoencoder' else 'positive_class_probability_v1',
        score_direction='higher_is_more_anomalous',decision_operator='>=',
        candidate=str(trained),candidate_manifest_sha256=file_sha256(trained/'complete.json'),
        frozen=str(frozen),frozen_manifest_sha256=digest,assessment=str(assessed),assessment_manifest_sha256=file_sha256(assessed/'complete.json'),
        preparation=str(preparation),preparation_manifest_sha256=file_sha256(preparation/'complete.json'),
        state_sha256=file_sha256(preparation/'feature_state.json'),config_sha256=file_sha256(cfg),
        model_reused=bool(job.get('reuse')),preparation_reused=preparation_reused,
        cost=dict(feature_preparation_seconds=feature_seconds,candidate_fit_calibration_io_seconds=fit_seconds,
            operating_calibration_seconds=calibration_seconds,total_seconds=time.monotonic()-started,
            frozen_inference=load_json(assessed/'timing.json'),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)),
        blocked_attempts=blocked,refit_on_assessment=False,independent_confirmation=False)
    exclusive_json(root/'result.json',result)
    return result


if __name__=='__main__':
    job=load_json(Path(sys.argv[1]))
    try:
        execute(job)
    except BaseException as error:
        save_json(dict(schema_version='argus.cert_quality_failure.v1',status='failed',reason=str(error),job=job['identity']),Path(job['output'])/'failure.json')
        raise
