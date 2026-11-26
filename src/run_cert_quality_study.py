"""Plan and execute the predeclared S4 cycles in isolated serial workers."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __name__=='__main__':
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[variable]='1'

from cert_quality_ledger import StudyLedger, exclusive_json
from cert_quality_plan import ENGINE_SHA256, PROJECT, inner_roles, job_matrix, model_config, read_protocol, select_variant
from experiment import allocate, finish, verify
from experiment_tracking import environment_metadata, file_sha256, payload_sha256
from run_frozen_diagnostics import checked_artifact, read_primary_metadata
from utils import load_json, save_json


REGISTRY_ROOT=PROJECT/'results/experiments/.cert_quality_executions'


def create_plan(processed, root, config):
    engine,protocol,bindings=read_protocol(config)
    processed=Path(processed).resolve();root=Path(root).resolve()
    if root.is_relative_to(processed.parent):
        raise ValueError('Research output must be outside source tree')
    if min(shutil.disk_usage(processed).free,shutil.disk_usage(root).free)<30*2**30:
        raise ValueError('Existing SSD/output root and minimum30GiB required')
    days=processed/protocol['sources']['daily']['id']
    primary,_=read_primary_metadata(days,protocol['sources']['daily']['manifest_sha256'])
    if (payload_sha256(primary.item_id.tolist())!=protocol['population']['ordered_primary_day_ids_sha256']
            or len(primary)!=protocol['population']['days']):
        raise ValueError('Original primary train population changed')
    path=allocate(root,'cert_quality_plan')
    try:
        shutil.copy2(config,path/'engine_protocol.json')
        shutil.copy2(PROJECT/engine['quality_protocol']['path'],path/'quality_protocol.json')
        shutil.copy2(PROJECT/engine['control_bindings']['path'],path/'control_bindings.json')
        save_json(environment_metadata(),path/'environment.json')
        (path/'folds').mkdir();(path/'inner').mkdir()
        for expected in protocol['cross_validation']['folds']:
            fold=expected['fold'];source=processed/protocol['sources']['model_variants']['id']
            spec=protocol['sources']['model_variants']
            checked_artifact(source,spec['manifest_sha256'],[f'folds/fold_{fold}.json'])
            outer_path=source/f'folds/fold_{fold}.json'
            if file_sha256(outer_path)!=expected['outer_assignment_sha256']:
                raise ValueError('Saved outer assignment changed')
            outer=load_json(outer_path)
            roles=inner_roles(primary,outer,seed=expected['inner_partition_seed'])
            if roles['pool']!=expected['pool'] or payload_sha256(roles['group_parts'])!=expected['inner_group_assignment_sha256']:
                raise ValueError('Inner population/group partition differs from step1')
            for actual,declared in zip(roles['rotations'],expected['rotations'],strict=True):
                if {k:v for k,v in actual.items() if k!='account_roles'}!=declared:
                    raise ValueError('Inner rotation support/ordering differs from step1')
            shutil.copy2(outer_path,path/f'folds/fold_{fold}.json');save_json(roles,path/f'inner/fold_{fold}.json')
        jobs=job_matrix(protocol);save_json(jobs,path/'jobs.json')
        implementation={}
        names=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z','--','src'],cwd=PROJECT).decode().split('\0')
        for name in sorted(set(filter(None,names))):
            if name.endswith('.py'):
                target=path/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/name,target)
                implementation[name]=file_sha256(PROJECT/name)
        save_json(implementation,path/'implementation_sha256.json')
        data=dict(schema_version='argus.cert_quality_plan.v1',processed=str(processed),
            engine_protocol_sha256=file_sha256(Path(config)),quality_protocol_sha256=engine['quality_protocol']['sha256'],
            bindings_sha256=engine['control_bindings']['sha256'],evidence_scope='reused_primary_train_development',
            research_fits=0,preprocessing_fits=0,threshold_selections=0,maximum_new_fits=117,
            dispatch_slots=len(jobs),mandatory_reused_lstm_slots=3,inner_rotations_verified=9,
            category_slots=dict(Counter(j['category'] for j in jobs)),both_cycle_matrices_locked=True,
            independent_confirmation=False,model_promotion=False)
        save_json(data,path/'summary.json');finish(path);return path
    except BaseException as error:
        save_json(dict(status='failed',reason=str(error)),path/'status.json');raise


def validate_plan(plan):
    plan=Path(plan).resolve();verify(plan)
    data=load_json(plan/'summary.json')
    if data['schema_version']!='argus.cert_quality_plan.v1' or not data['both_cycle_matrices_locked']:
        raise ValueError('Expected sealed S4 execution plan')
    engine=load_json(plan/'engine_protocol.json')
    if (file_sha256(plan/'engine_protocol.json')!=ENGINE_SHA256
            or file_sha256(plan/'quality_protocol.json')!=engine['quality_protocol']['sha256']
            or file_sha256(plan/'control_bindings.json')!=engine['control_bindings']['sha256']):
        raise ValueError('Study protocol/bindings differ from the frozen source documents')
    current=environment_metadata();old=load_json(plan/'environment.json')
    if current['dependencies']!=old['dependencies'] or current['machine']!=old['machine']:
        raise ValueError('Study requires the pinned dependencies and CPU architecture')
    for name,digest in load_json(plan/'implementation_sha256.json').items():
        if file_sha256(PROJECT/name)!=digest:
            raise ValueError('Runtime changed after planning; do not silently resume with new code')
    protocol=load_json(plan/'quality_protocol.json')
    processed=Path(data['processed'])
    for spec in protocol['sources'].values():
        if isinstance(spec,dict) and 'id' in spec and 'manifest_sha256' in spec:
            if file_sha256(processed/spec['id']/'complete.json')!=spec['manifest_sha256']:
                raise ValueError('Historical source manifest changed')
    if load_json(plan/'jobs.json')!=job_matrix(protocol):
        raise ValueError('Study matrix changed')
    return protocol,processed,load_json(plan/'control_bindings.json')


def new_study(plan,root):
    validate_plan(plan)
    if Path(root).resolve().is_relative_to(Path(plan).resolve()):
        raise ValueError('Mutable study must be outside sealed plan')
    if any((p/'complete.json').exists() for p in [Path(root).resolve(),*Path(root).resolve().parents]):
        raise ValueError('Mutable study cannot be created under a sealed stage/result')
    REGISTRY_ROOT.mkdir(parents=True,exist_ok=True)
    key=load_json(Path(plan)/'summary.json')['quality_protocol_sha256']
    registry=REGISTRY_ROOT/(key+'.json')
    if registry.exists():
        raise ValueError('This frozen protocol already has a study; resume its explicit --study without resetting budgets')
    study=allocate(root,'cert_quality_study')
    shutil.copytree(plan,study/'plan')
    (study/'cache').mkdir();(study/'selections').mkdir();(study/'cycles').mkdir()
    save_json(dict(status='initialized',research_fits=0,plan_manifest_sha256=file_sha256(study/'plan/complete.json')),study/'status.json')
    StudyLedger(study)
    exclusive_json(registry,dict(quality_protocol_sha256=key,study=str(study),plan_manifest_sha256=file_sha256(study/'plan/complete.json')))
    return study


def baseline_binding(bindings,family,fold,seed):
    method=dict(H='hist_gradient_boosting',R='random_forest',L='lstm_endpoint')[family]
    policy='file_usb_frozen_v4' if family=='R' else 'file_usb_rolling_v4'
    rows=[r for r in bindings['runs'] if r['method']==method and r['policy']==policy and r['fold']==fold and r['seed']==seed
          and r['series']==('model_variants' if family=='L' else 'operating_points')]
    if len(rows)!=1:
        raise ValueError('Missing or duplicate exact historical control binding')
    return rows[0]


def worker_request(identity,variant,plan,study,attempt,protocol,processed,bindings):
    config,model=model_config(protocol,identity['family'],variant,identity['seed'])
    fold=identity['fold'];outer=load_json(plan/f'folds/fold_{fold}.json')
    base=None;reuse=None
    if identity['stage']=='inner':
        rotation=load_json(plan/f'inner/fold_{fold}.json')['rotations'][identity['rotation']-1]
        roles={a:dict(fit='train',calibration='validation',selection='assessment')[r] for a,r in rotation['account_roles'].items()}
        expected_days=sum(s['days'] for s in rotation['support'].values())
    else:
        roles=outer['account_roles'];expected_days=protocol['population']['days']
        old=baseline_binding(bindings,identity['family'],fold,42)
        base=processed/old['preparation'];base_sha=file_sha256(base/'complete.json')
        prep_spec=bindings['preparations'][old['preparation']]
        if base_sha!=prep_spec['manifest_sha256']:
            raise ValueError('Historical final preparation changed')
        if variant in ('H0','R0') or variant=='L0' and identity['seed']==42:
            reuse=baseline_binding(bindings,identity['family'],fold,identity['seed'])['trained']
            reuse=dict(path=str(processed/reuse['path']),manifest_sha256=reuse['manifest_sha256'])
    return dict(identity={**identity, 'variant':variant},processed=str(processed),output=str(attempt),cache=str(study/'cache'),
        daily=protocol['sources']['daily'],account_roles=roles,expected_days=expected_days,config=config,model=model,
        base_preparation=str(base) if base else None,base_manifest_sha256=base_sha if base else None,reuse=reuse)


def dispatch(identity,variant,plan,study,ledger,protocol,processed,bindings):
    prior=next((r for r in ledger.jobs() if r['job']['job_id']==identity['job_id']),None)
    if prior is not None:
        return prior['result']
    minimum=protocol.get('budget',{}).get('minimum_free_gib',30)*2**30
    if min(shutil.disk_usage(study).free,shutil.disk_usage(processed).free)<minimum:
        raise ValueError('Minimum free space reached; stop before another fit attempt')
    reused=identity['stage']=='final' and (variant in ('H0','R0') or variant=='L0' and identity['seed']==42)
    attempt=ledger.reserve({**identity,'variant':variant},reused=reused)
    started=time.monotonic()
    try:
        request=worker_request(identity,variant,plan,study,attempt,protocol,processed,bindings)
        exclusive_json(attempt/'request.json',request)
        with (attempt/'worker.log').open('w') as log:
            process=subprocess.run([sys.executable,'-B',str(plan/'src/cert_quality_worker.py'),str(attempt/'request.json')],
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT,timeout=ledger.remaining(identity['cycle']))
        if process.returncode:
            raise RuntimeError(f'Worker exited {process.returncode}; see {attempt}/worker.log')
        result=load_json(attempt/'result.json')
        if result['job']!=request['identity'] or result['model_reused']!=reused:
            raise ValueError('Worker result identity/reuse differs from reserved job')
        for key,digest_key in [('frozen','frozen_manifest_sha256'),('assessment','assessment_manifest_sha256')]:
            checked_artifact(Path(result[key]),result[digest_key])
    except BaseException as error:
        result=dict(status='interrupted' if isinstance(error,(KeyboardInterrupt,subprocess.TimeoutExpired)) else 'failed',
            job={**identity,'variant':variant},reason=str(error),charged_seconds=time.monotonic()-started,
            evidence_scope='inner_selection' if identity['stage']=='inner' else 'outer_assessment')
        ledger.complete(attempt,result)
        if isinstance(error,KeyboardInterrupt):
            raise
        return result
    ledger.complete(attempt,result)
    return result


def execute_cycle(study,cycle):
    study=Path(study).resolve();plan=study/'plan'
    protocol,processed,bindings=validate_plan(plan)
    if study.is_relative_to(processed.parent):
        raise ValueError('Study must be outside source tree')
    if (study/'cycles'/cycle).exists():
        raise ValueError('Cycle already finalized; no post-result retries or expansion')
    if cycle=='B' and not (study/'cycles/A/complete.json').exists():
        raise ValueError('Execute/finalize the predeclared cycle A before cycle B')
    ledger=StudyLedger(study);jobs=load_json(plan/'jobs.json');results=[];complete=True
    try:
        with ledger.session(cycle):
            family='H' if cycle=='A' else 'R'
            order=protocol['cycle_a_hgb' if cycle=='A' else 'cycle_b_rf']['variant_order']
            for fold in range(1,4):
                selection_reports=[]
                for job in [j for j in jobs if j['family']==family and j['fold']==fold and j['stage']=='inner']:
                    if ledger.remaining(cycle)<=0:
                        complete=False;break
                    result=dispatch(job,job['variant'],plan,study,ledger,protocol,processed,bindings);results.append(result)
                    selection_reports.append(dict(variant=job['variant'],rotation=job['rotation'],status=result['status'],
                        evidence_scope='inner_selection',metrics=result.get('metrics'),
                        assessment=result.get('assessment'),assessment_manifest_sha256=result.get('assessment_manifest_sha256')))
                choice=select_variant(selection_reports,order)
                location=study/'selections'/f'{family}_fold_{fold}'
                if location.exists():
                    verify(location)
                    if load_json(location/'selection.json')!=choice:
                        raise ValueError('Previously frozen inner selection differs')
                else:
                    location.mkdir();exclusive_json(location/'selection.json',choice);finish(location)
                if choice['selected_variant'] is None:
                    complete=False;continue
                for job in [j for j in jobs if j['family']==family and j['fold']==fold and j['stage']=='final']:
                    if ledger.remaining(cycle)<=0:
                        complete=False;break
                    results.append(dispatch(job,choice['selected_variant'],plan,study,ledger,protocol,processed,bindings))
            if cycle=='B':
                for job in [j for j in jobs if j['family']=='L']:
                    if ledger.remaining(cycle)<=0:
                        complete=False;break
                    results.append(dispatch(job,job['variant'],plan,study,ledger,protocol,processed,bindings))
    except ValueError as error:
        complete=False;results.append(dict(status='incomplete',reason=str(error)))
    complete=complete and all(r['status']=='complete' for r in results)
    output=study/'cycles'/cycle;output.mkdir()
    save_json(dict(schema_version='argus.cert_quality_cycle.v1',cycle=cycle,status='complete' if complete else 'incomplete',
        results=results,ledger=ledger.status(),evidence_scope='reused_primary_train_development',independent_confirmation=False,
        selection_immutable=True,active_model_changed=False),output/'summary.json')
    finish(output)
    save_json(dict(status='cycle_'+cycle+('_complete' if complete else '_incomplete'),ledger=ledger.status()),study/'status.json')
    return output


def status(plan=None,study=None):
    if study is None:
        validate_plan(plan)
        return dict(**load_json(Path(plan)/'summary.json'),sealed_plan_manifest_sha256=file_sha256(Path(plan)/'complete.json'),execution_started=False)
    study=Path(study);validate_plan(study/'plan')
    return dict(schema_version='argus.cert_quality_status.v1',study=str(study),ledger=StudyLedger(study).status(),
        finalized_cycles=[p.name for p in sorted((study/'cycles').iterdir())],independent_confirmation=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--action',choices=('plan','status','run'),default='plan')
    parser.add_argument('--processed',type=Path);parser.add_argument('--plan',type=Path);parser.add_argument('--study',type=Path)
    parser.add_argument('--cycle',choices=('A','B'))
    parser.add_argument('--config',type=Path,default=PROJECT/'configs/cert_s4_comparison_engine_v1.json')
    args=parser.parse_args(argv)
    input_artifact=args.study or args.plan
    if args.action!='run' and input_artifact and args.root.resolve().is_relative_to(input_artifact.resolve()):
        parser.error('Status output must be outside the immutable input artifact')
    processed=args.processed
    if processed is None and input_artifact:
        source=input_artifact/'plan' if args.study else input_artifact
        processed=Path(load_json(source/'summary.json')['processed'])
    protected=processed.resolve().parent if processed else None
    def guard(event,arguments):
        if event!='open' or not isinstance(arguments[0],(str,bytes,os.PathLike)):
            return
        path=Path(os.fsdecode(arguments[0])).resolve();mode,flags=arguments[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if path.name in {'test.csv','test_inputs.npz','predictions_test.npz','predictions_test.csv','metrics_test.json'} or writing and protected and path.is_relative_to(protected):
            raise RuntimeError('Quality study cannot access prepared test or overwrite sources')
    sys.addaudithook(guard)
    if args.action=='plan':
        if args.processed is None or args.study or args.plan or args.cycle:
            parser.error('plan needs --processed only; it does not execute fits')
        output=create_plan(args.processed,args.root,args.config)
    elif args.action=='status':
        if bool(args.plan)==bool(args.study) or args.processed or args.cycle:
            parser.error('status needs exactly one of --plan/--study')
        output=allocate(args.root,'cert_quality_status');save_json(status(args.plan,args.study),output/'summary.json');finish(output)
    else:
        if not args.cycle or bool(args.plan)==bool(args.study) or args.processed:
            parser.error('run needs --cycle and exactly one of --plan/--study')
        study=args.study if args.study else new_study(args.plan,args.root)
        output=execute_cycle(study,args.cycle)
    print(output,flush=True);return 0


if __name__=='__main__':
    raise SystemExit(main())
