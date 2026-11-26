"""S4 step 3: fit-only normal references and frozen LSTM residuals."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
import pandas as pd

from cert_reference_data import HistoryProof
from cert_references import ReferencePool, ReferenceWindow, endpoint_comparison, residual_summary
from datasets.cert_days import SOURCES
from experiment import allocate, finish
from experiment_tracking import environment_metadata, file_sha256
from inference import batch_from_frame, load_frozen_run
from run_cert_investigation import json_save
from run_frozen_diagnostics import checked_artifact, exact, no_training, read_catalog, read_primary_metadata, TEST_FILES
from utils import load_json, save_json


PROJECT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA256 = 'd8f049b0049a629b5c286a7cbf4752757bccb62ada48517a367c530cbd46ca57'


def source_manifest(processed, bindings, investigation):
    """Retain every step-1 bound source and all step-2 investigation bytes."""
    result = {}
    def add(spec):
        path = processed / spec['path']
        result[str(path / 'complete.json')] = spec['manifest_sha256']
        for name, digest in spec['files'].items():
            filename = str(path / name)
            if filename in result and result[filename] != digest:
                raise ValueError('Inconsistent source bindings')
            result[filename] = digest
    add(bindings['daily'])
    for spec in bindings['preparations'].values():
        add(spec)
    for row in bindings['runs']:
        for key in ('trained', 'operating_bundle', 'assessment'):
            if row[key] is not None:
                add(row[key])
    result[str(investigation / 'complete.json')] = file_sha256(investigation / 'complete.json')
    for name, digest in load_json(investigation / 'complete.json')['files'].items():
        result[str(investigation / name)] = digest
    return result


def check_preparation(path, digest, folds, primary, sources):
    names = ['contract.json', 'feature_state.json', 'train.csv', 'development.json', 'history_dependencies.jsonl.gz']
    files = checked_artifact(path, digest, names)
    contract, state = load_json(path/'contract.json'), load_json(path/'feature_state.json')
    if state['policy'].startswith('cert_causal_file_usb'):
        checked_artifact(path, digest, ['file_usb_dependencies.jsonl.gz'])
        names.append('file_usb_dependencies.jsonl.gz')
    sources.update({str(path/name): files[name] for name in names})
    if (load_json(path/'development.json') != folds or contract['scope'] != 'development_group_cv'
            or contract['sequence_length'] != 5 or contract['preparation_id'] != path.name
            or contract['tabular_columns'] != contract['sequence_columns']
            or contract['sequence_columns'] != state['columns']):
        raise ValueError('Preparation identity, schema or fold differs')
    roles = folds['account_roles']
    expected = primary.loc[primary.account_id.map(roles).eq('train')].sort_values(['account_id', 'date', 'item_id'])
    frame = pd.read_csv(path/'train.csv')
    for actual, wanted, description in ((frame.event_id.to_numpy(str), expected.item_id.to_numpy(str), 'fit IDs'),
            (frame.user_id.to_numpy(str), expected.account_id.to_numpy(str), 'fit accounts'),
            (frame.label.to_numpy(), expected.label.to_numpy(), 'fit labels'),
            (pd.to_datetime(frame.timestamp).to_numpy(), pd.to_datetime(expected.date).to_numpy(), 'fit dates')):
        exact(actual, wanted, description)
    if not frame.user_id.map(roles).eq('train').all():
        raise ValueError('Reference fit population crosses a fold role')
    account_groups = primary.groupby('account_id')['group'].first()
    role_groups = {role: set(account_groups.loc[[a for a, r in roles.items() if r == role]])
                   for role in ('train', 'validation', 'assessment')}
    if any(role_groups[a] & role_groups[b] for a, b in [('train', 'validation'), ('train', 'assessment'), ('validation', 'assessment')]):
        raise ValueError('Incident-connected group leakage')
    return contract, state, files, frame


def verify_pool_training(runtime, batch, selected):
    with np.load(runtime.artifact_path/'train_inputs.npz', allow_pickle=False) as a:
        ids = a['item_ids']
        if len(set(ids)) != len(ids) or np.any(a['y'] != 0):
            raise ValueError('LSTM original train windows are not background')
        positions = {item: i for i, item in enumerate(ids)}
        if any(item not in positions for item in batch.item_ids[selected]):
            raise ValueError('Reference window is outside original model training inputs')
        take = [positions[item] for item in batch.item_ids[selected]]
        exact(a['X'][take], batch.X[selected], 'reference windows vs original LSTM training X', dtype=True)
        exact(a['member_ids'][take], batch.member_ids[selected], 'reference original training membership')


def run(processed, investigation, root, config_path):
    processed, investigation, config_path = (Path(p).resolve() for p in (processed, investigation, config_path))
    if file_sha256(config_path) != PROTOCOL_SHA256:
        raise ValueError('Step-3 protocol differs from its predeclared version')
    config = load_json(config_path)
    for key in ('quality_protocol', 'control_bindings'):
        if file_sha256(PROJECT/config[key]['path']) != config[key]['sha256']:
            raise ValueError('Frozen step-1 protocol/bindings changed')
    if investigation.name != config['investigation']['id']:
        raise ValueError('Use the exact frozen step-2 cases')
    checked_artifact(investigation, config['investigation']['manifest_sha256'])
    if min(shutil.disk_usage(root).free, shutil.disk_usage(processed).free) < config['budget']['minimum_free_gib']*2**30:
        raise ValueError('Insufficient free disk space')
    bindings = load_json(PROJECT/config['control_bindings']['path'])
    quality = load_json(PROJECT/config['quality_protocol']['path'])
    s3 = load_json(PROJECT/'configs/s3_frozen_diagnostics_v1.json')
    catalog, _ = read_catalog(processed/quality['sources']['model_variants']['id'],
        processed/quality['sources']['operating_points']['id'], s3)
    if {(e['series'], e['row']['job_id']) for e in catalog} != {(r['series'], r['job_id']) for r in bindings['runs']}:
        raise ValueError('Control registry coverage changed')
    sources = source_manifest(processed, bindings, investigation)
    days = processed/bindings['daily']['path']
    names = ['quality_report.json', *[s+'_membership.csv.gz' for s in SOURCES]]
    daily_files = checked_artifact(days, bindings['daily']['manifest_sha256'], names)
    sources.update({str(days/name): daily_files[name] for name in names})
    quality_report = load_json(days/'quality_report.json')
    if quality_report['duplicate_source_ids'] != 0 or 'source-qualified unique IDs' not in quality_report['checks']:
        raise ValueError('Missing source-event uniqueness proof; day-token reduction prohibited')
    primary, _ = read_primary_metadata(days, bindings['daily']['manifest_sha256'])
    labels_by_id = primary.set_index('item_id').label.to_dict()
    # Every prepared active day owns at least one globally source-qualified
    # unique event. Therefore disjoint day dependencies imply disjoint events.
    counts = pd.concat([c.loc[c.split.eq('train')] for c in pd.read_csv(days/'account_days.csv',
        usecols=['item_id', 'split', 'total_events'], chunksize=50000)], ignore_index=True)
    exact(counts.item_id.to_numpy(str), primary.item_id.to_numpy(str), 'nonempty primary day proof')
    if not counts.total_events.gt(0).all():
        raise ValueError('Empty account-day invalidates source ownership proof')
    index = load_json(investigation/'case_index.json')
    if len(index) != config['investigation']['case_count'] or len({r['item_id'] for r in index}) != len(index):
        raise ValueError('Missing or duplicate fixed diagnostic case')
    cases = {}
    for entry in index:
        saved = load_json(investigation/entry['file'])
        cases[entry['item_id']] = dict(schema_version='argus.cert_reference_case.v1', case=entry,
            source_case=str(investigation/entry['file']), source_label=saved['source_label'],
            primary_prediction=saved['primary_prediction'], numeric_inputs=saved['numeric_inputs'],
            model_comparisons=saved['model_comparisons'], references={}, residuals=[])
    output = allocate(root, 'cert_references')
    print('OUTPUT '+str(output), flush=True)
    try:
        json_save(config, output/'plan.json')
        json_save(environment_metadata(), output/'environment.json')
        json_save(dict(source_qualified_unique_event_ids=True, nonempty_primary_days=len(primary),
            proof='Source event ownership reduces overlap to exact day dependencies; account roles and connected groups are disjoint.',
            manifest_sha256=bindings['daily']['manifest_sha256'], files={n: daily_files[n] for n in names}), output/'source_event_proof.json')
        implementation = {}
        paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', 'src'], cwd=PROJECT).decode().split('\0')
        for name in sorted(set(filter(None, paths))):
            if name.endswith('.py'):
                destination = output/name; destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PROJECT/name, destination); implementation[name] = file_sha256(PROJECT/name)
        json_save(implementation, output/'implementation_sha256.json')
        (output/'preparations').mkdir(); (output/'residuals').mkdir(); (output/'cases').mkdir()
        summaries, query_count, reconstruction_count = [], 0, 0
        selected_entries = [e for e in catalog if e['series'] == 'model_variants' and e['row']['model'] in ('lstm_autoencoder', 'lstm_endpoint')]
        if len(selected_entries) != 24:
            raise ValueError('Expected all 24 window/endpoint LSTM controls')
        with no_training(), patch('datasets.cert_file_usb.fit_global', side_effect=AssertionError('Refit forbidden')):
            for prep, grouped in groupby(sorted(selected_entries, key=lambda e: e['row']['preparation']), key=lambda e: e['row']['preparation']):
                entries = list(grouped); row = entries[0]['row']; path = Path(prep)
                folds = load_json(entries[0]['source']/f"folds/fold_{row['fold']}.json")
                print(f"PREPARATION fold={row['fold']} policy={row['policy']}: verifying train history", flush=True)
                contract, state, files, train = check_preparation(path, row['preparation_manifest_sha256'], folds, primary, sources)
                proof = HistoryProof(primary, state['policy']); history_checks = proof.verify(path)
                batch = batch_from_frame(train, contract=contract, model='lstm_autoencoder',
                    preparation_manifest_sha256=row['preparation_manifest_sha256'], feature_state_sha256=files['feature_state.json'])
                normal = np.fromiter((all(proof.normal[m] for m in members) for members in batch.member_ids), dtype=bool, count=len(batch.X))
                members_normal = np.fromiter((all(labels_by_id[m] == 0 for m in members) for members in batch.member_ids), dtype=bool, count=len(batch.X))
                selected = np.flatnonzero(normal)
                windows = [ReferenceWindow(str(batch.item_ids[i]), proof.accounts[proof.position[batch.item_ids[i]][0]]['group'],
                    tuple(batch.member_ids[i].tolist()), proof.span(batch.member_ids[i])) for i in selected]
                pool = ReferencePool(path.name, batch.feature_columns, batch.X[selected], windows)
                dest = output/'preparations'/path.name; dest.mkdir()
                cutoff_spec = config['references']['cutoff']
                print(f"POOL {path.name}: {len(selected)}/{len(batch.X)} eligible; calibrating train-only similarity", flush=True)
                calibration = pool.calibrate(maximum=cutoff_spec['maximum_anchors'], minimum=cutoff_spec['minimum_valid_anchors'], minimum_groups=cutoff_spec['minimum_groups'])
                json_save(calibration, dest/'similarity.json')
                np.savez_compressed(dest/'pool_index.npz', item_ids=batch.item_ids, member_ids=batch.member_ids, eligible=normal)
                train_by_id = train.set_index('event_id')
                fold_cases = [c for c in cases.values() if c['case']['fold'] == row['fold']]
                if any(folds['account_roles'][c['case']['account_id']] != 'assessment' for c in fold_cases):
                    raise ValueError('Query is not in the matching assessment role')
                for case in fold_cases:
                    pack = case['numeric_inputs'][row['policy']+':sequence']
                    if (pack['preparation_id'] != path.name or pack['preparation_manifest_sha256'] != row['preparation_manifest_sha256']
                            or pack['feature_state_sha256'] != files['feature_state.json']):
                        raise ValueError('Frozen query preparation differs')
                    values = np.asarray(pack['values'], dtype=np.float32)
                    members = tuple(pack['ordered_member_ids'])
                    item = case['case']['item_id']; account = case['case']['account_id']
                    query = ReferenceWindow(item, proof.accounts[account]['group'], members, proof.span(members))
                    result = pool.search(query, values, preparation_id=path.name, feature_columns=pack['feature_columns'], calibration=calibration)
                    query_endpoint = np.asarray(case['numeric_inputs'][row['policy']+':tabular']['values'], dtype=np.float64)
                    refs = []
                    for found in result['references']:
                        reference = pool.windows[found['index']]
                        detail = proof.details(reference.members)
                        if not detail['all_dependency_labels_background']:
                            raise ValueError('Positive personal dependency entered reference pool')
                        ref_endpoint = train_by_id.loc[reference.item_id, list(batch.feature_columns)].to_numpy(float)
                        refs.append(dict(item_id=reference.item_id, distance=found['distance'], **detail,
                            endpoint_feature_comparison=endpoint_comparison(query_endpoint, ref_endpoint, batch.feature_columns),
                            source_memberships=[str(days/(s+'_membership.csv.gz')) for s in SOURCES]))
                    result['references'] = refs
                    result.update(preparation_id=path.name, preparation_manifest_sha256=row['preparation_manifest_sha256'],
                        feature_state_sha256=files['feature_state.json'], feature_columns=list(batch.feature_columns),
                        query_dependencies=proof.details(members), similarity_file=str((dest/'similarity.json').relative_to(output)),
                        interpretation='Descriptive similarity and HGB/RF endpoint value differences, not a cause of the incident or prediction.')
                    case['references'][row['policy']] = result; query_count += 1
                outer_frame = pd.read_csv(path/'assessment.csv')
                outer = batch_from_frame(outer_frame, contract=contract, model='lstm_autoencoder',
                    preparation_manifest_sha256=row['preparation_manifest_sha256'], feature_state_sha256=files['feature_state.json'])
                outer_positions = {item: i for i, item in enumerate(outer.item_ids)}
                take = np.asarray([outer_positions[c['case']['item_id']] for c in fold_cases])
                for entry in entries:
                    r = entry['row']; runtime = load_frozen_run(r['candidate'], expected_manifest_sha256=r['candidate_manifest_sha256'])
                    verify_pool_training(runtime, batch, selected)
                    assessment = Path(r['assessment'])
                    checked_artifact(assessment, r['assessment_manifest_sha256'])
                    with np.load(assessment/'assessment_inputs.npz', allow_pickle=False) as a:
                        for key in ('X', 'item_ids', 'member_ids'):
                            exact(a[key], getattr(outer, key), 'original full assessment '+key, dtype=key=='X')
                    with np.load(assessment/'predictions_assessment.npz', allow_pickle=False) as a:
                        expected = a['scores']; exact(a['item_ids'], outer.item_ids, 'residual assessment IDs')
                        exact(a['predictions'], (expected >= runtime.spec.threshold).astype(np.int64), 'residual frozen decisions')
                    print('RECONSTRUCT '+r['job_id'], flush=True)
                    reconstruction = runtime.reconstruct(outer)
                    # Score the full original batch, then subset. Small-batch
                    # reconstruction would change float32 numerical semantics.
                    squared, reports = residual_summary(outer.X, reconstruction, outer.feature_columns, runtime.spec.score_policy, expected, indices=take)
                    for position, case, residual_report in zip(take, fold_cases, reports, strict=True):
                        pack = case['numeric_inputs'][r['policy']+':sequence']
                        exact(outer.X[position], np.asarray(pack['values'], np.float32), 'step-2 exact query X', dtype=True)
                        exact(outer.member_ids[position], np.asarray(pack['ordered_member_ids']), 'step-2 query membership')
                        old = next(m for m in case['model_comparisons'] if m['series']=='model_variants' and m['job_id']==r['job_id'])
                        if old['score'] != residual_report['score'] or old['model_manifest_sha256'] != r['candidate_manifest_sha256']:
                            raise ValueError('Residual score differs from step-2 frozen case')
                        report = dict(**residual_report, job_id=r['job_id'], method=r['model'], policy=r['policy'],
                            model_manifest_sha256=r['candidate_manifest_sha256'], threshold=runtime.spec.threshold,
                            decision=int(expected[position]>=runtime.spec.threshold), ordered_member_ids=outer.member_ids[position].tolist(),
                            array_file=f"residuals/case_{case['case']['number']:03d}_{r['policy']}_{r['model']}.npz")
                        np.savez_compressed(output/report['array_file'], X=outer.X[position], reconstruction=reconstruction[position],
                            squared_residuals=squared[position], feature_columns=np.asarray(outer.feature_columns), member_ids=outer.member_ids[position])
                        case['residuals'].append(report)
                    reconstruction_count += 1
                    del reconstruction, squared, reports
                summary = dict(preparation_id=path.name, fold=row['fold'], policy=row['policy'],
                    fit_windows=len(batch.X), eligible_windows=len(selected), excluded_windows=int((~normal).sum()),
                    excluded_positive_window=int((~members_normal).sum()),
                    excluded_background_window_with_positive_history=int((members_normal & ~normal).sum()),
                    eligible_accounts=len({proof.position[pool.windows[i].item_id][0] for i in range(len(pool.windows))}),
                    eligible_groups=len({w.group for w in windows}), history_checks=history_checks,
                    calibration_status=calibration['status'], similarity_cutoff=calibration['cutoff'],
                    valid_anchors=calibration['valid_anchors'], query_count=len(fold_cases),
                    pool_values_sha256=hashlib.sha256(memoryview(np.ascontiguousarray(pool.values))).hexdigest(),
                    exact_original_training_membership=True, train_assessment_group_disjoint=True)
                json_save(summary, dest/'summary.json'); summaries.append(summary)
                del pool, batch, train, train_by_id, outer_frame, outer, proof, windows
        if query_count != 360 or reconstruction_count != 24 or len(summaries) != 12:
            raise ValueError('Incomplete step-3 bounded coverage')
        for case in cases.values():
            if len(case['references']) != 4 or len(case['residuals']) != 8:
                raise ValueError('Incomplete per-case references/residuals')
            del case['numeric_inputs'], case['model_comparisons']
            json_save(case, output/f"cases/case_{case['case']['number']:03d}.json")
        statuses = Counter(r['status'] for c in cases.values() for r in c['references'].values())
        summary = dict(schema_version='argus.cert_references.v1', case_count=len(cases), query_count=query_count,
            reference_status_counts=dict(statuses), reference_count=sum(len(r['references']) for c in cases.values() for r in c['references'].values()),
            lstm_controls=reconstruction_count, residual_case_reports=sum(len(c['residuals']) for c in cases.values()),
            research_fits=0, new_decision_threshold_selections=0, preparations=summaries,
            all_frozen_scores_exact=True, independent_confirmation=False, protocol_sha256=PROTOCOL_SHA256)
        from cert_reference_report import write_report
        write_report(output, summary, list(cases.values()))
        json_save(summary, output/'summary.json')
        json_save(sources, output/'source_preservation_manifest.json')
        print(f'VERIFY {len(sources)} preserved source files', flush=True)
        for name, digest in sources.items():
            if file_sha256(Path(name)) != digest:
                raise ValueError('Original source changed: '+name)
        for name, digest in implementation.items():
            if file_sha256(PROJECT/name) != digest:
                raise ValueError('Implementation changed during run')
        if file_sha256(config_path) != PROTOCOL_SHA256:
            raise ValueError('Step-3 protocol changed during run')
        json_save(dict(files=len(sources), all_unchanged=True), output/'source_preservation_checks.json')
        finish(output)
        return output
    except BaseException as error:
        save_json(dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', reason=str(error)), output/'status.json')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, required=True)
    parser.add_argument('--investigation', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=PROJECT/'configs/cert_s4_references_v1.json')
    args = parser.parse_args()
    protected, investigation = args.processed.resolve().parent, args.investigation.resolve()
    if args.root.resolve().is_relative_to(protected) or args.root.resolve().is_relative_to(investigation):
        raise ValueError('Output root must be outside immutable source trees')
    blocked = []
    def guard(event, arguments):
        if event != 'open' or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve(); mode, flags = arguments[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if path.name in TEST_FILES or writing and (path.is_relative_to(protected) or path.is_relative_to(investigation)):
            blocked.append(str(path)); raise RuntimeError('References cannot read prepared test or overwrite sources')
    sys.addaudithook(guard)
    output = run(args.processed, args.investigation, args.root, args.config)
    json_save(dict(protected_sources=True, prepared_test_guard=True, blocked_attempts=blocked), output/'access_guard.json')
    if blocked:
        raise RuntimeError('Blocked source/test access attempts')
    finish(output); print(output, flush=True)


if __name__ == '__main__':
    main()
